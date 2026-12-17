//! DeepFilterNet3 (Schröter et al., MIT / Apache-2.0): a causal, streaming, 48 kHz full-band speech
//! enhancer, run with the pure-Rust `tract` ONNX engine. Ported from the upstream `libDF`
//! reference (`tract.rs` + `lib.rs`) for a single channel, without its `hdf5` / `rayon` / `ini`
//! dependencies: the tiny `config.ini` is parsed by hand.
//!
//! The model ships as three ONNX graphs inside `DeepFilterNet3_onnx.tar.gz`: an encoder, an ERB-gain
//! decoder and a deep-filter-coefficient decoder. Each is "pulsified" to process one STFT frame per
//! call and keeps its convolution / GRU state in a `tract` state object. Around them we do the
//! STFT, the ERB / complex feature extraction, the mask / deep-filter application and the
//! overlap-add, exactly like the reference.
//!
//! It is the cheapest of Sordino's neural engines (about 0.5 ms per 10 ms frame, i.e. ~5 % of one
//! core) and has built-in local-SNR stage skipping, so it is what the adaptive governor falls back
//! to when the CPU is busy or the room is quiet enough that a heavier model buys nothing.

use crate::dpdfnet::model_dirs;
use anyhow::{anyhow, bail, Context};
use flate2::read::GzDecoder;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::collections::VecDeque;
use std::f32::consts::PI;
use std::io::Read;
use std::sync::{Arc, Mutex};
use tract_onnx::prelude::*;
use tract_onnx::tract_hir::shapefactoid;
use tract_pulse::internal::{PulsedModelExt, ToDim};

type Result<T> = anyhow::Result<T>;

pub const HOP: usize = 480;
/// End-to-end lag of [`DeepFilter3::process`] in hops: 2 hops of model look-ahead (the convolution
/// and deep-filter look-ahead of DeepFilterNet3) plus 1 for the STFT overlap-add. Verified by
/// cross-correlation in `tests/denoise.rs`.
pub const LATENCY_HOPS: usize = 3;
const WIN: usize = 960;
const BINS: usize = WIN / 2 + 1;

/// File name of the model archive, as shipped in the release and by the installer.
pub const FILE_NAME: &str = "DeepFilterNet3_onnx.tar.gz";

/// True when the model can be loaded (embedded, or present in one of the model folders).
pub fn is_installed() -> bool {
    cfg!(feature = "embed-models") || find_model().is_some()
}

fn find_model() -> Option<std::path::PathBuf> {
    model_dirs().into_iter().map(|d| d.join(FILE_NAME)).find(|p| p.is_file())
}

#[cfg(feature = "embed-models")]
fn model_bytes() -> Result<std::borrow::Cow<'static, [u8]>> {
    Ok(std::borrow::Cow::Borrowed(include_bytes!("../models/DeepFilterNet3_onnx.tar.gz")))
}

#[cfg(not(feature = "embed-models"))]
fn model_bytes() -> Result<std::borrow::Cow<'static, [u8]>> {
    let path = find_model().ok_or_else(|| anyhow!("model {FILE_NAME} is not installed (run the installer again and select it)"))?;
    Ok(std::borrow::Cow::Owned(std::fs::read(&path).map_err(|e| anyhow!("reading {}: {e}", path.display()))?))
}

/// Hops this quiet (RMS below about -80 dBFS: true digital silence / a muted mic) ...
const IDLE_RMS: f32 = 1e-4;
/// ... for this many in a row (500 ms) put the model to sleep.
const IDLE_HOPS: u32 = 50;

/// DeepFilterNet3 stage-skipping thresholds on the local SNR estimate (dB), as in `libDF`:
/// below `MIN_DB` the frame is noise only (zero mask), above `MAX_DB_ERB` it is clean (untouched)
/// and above `MAX_DB_DF` the deep-filter stage is skipped.
///
/// `MAX_DB_DF` is the `deep-filter` command-line default (35, i.e. effectively never skipped), not
/// the library default (20). Measured against the upstream binary on clean speech: at 20 every
/// frame the model rates as clean skips the deep filter and the speech comes out 12 dB quieter and
/// hollow (the ERB mask alone is only trained to work together with the filter); at 35 the level
/// is preserved and the noise suppression is the same. The cost is the DF decoder on every frame.
const MIN_DB: f32 = -15.0;
const MAX_DB_ERB: f32 = 35.0;
const MAX_DB_DF: f32 = 35.0;

/// Post-filter strength (0 = off). The reference default is 0.02, which sharpens the mask a little.
/// Measured through the full chain on four of the user's Sound Recorder clips it changes DNSMOS OVRL
/// by +0.02 on average (2.02 -> 2.04: one clip +0.09, the others flat) and it costs extra CPU per
/// frame, so it is off. `post_filter_beta` stays a public field for anyone who wants it.
const POST_FILTER_BETA: f32 = 0.0;

type Plan = TypedRunnableModel;

/// The few `config.ini` values the runtime needs.
#[derive(Clone, Copy, Debug)]
struct Cfg {
    nb_erb: usize,
    nb_df: usize,
    df_order: usize,
    lookahead: usize,
    alpha: f32,
}

/// The three compiled graphs plus the static ERB band layout, shared by every instance.
struct Plans {
    enc: Arc<Plan>,
    erb_dec: Arc<Plan>,
    df_dec: Arc<Plan>,
    cfg: Cfg,
    erb: Vec<usize>,
}

/// Minimal INI parser: `[section]` headers and `key = value` lines.
fn parse_ini(text: &str) -> std::collections::HashMap<(String, String), String> {
    let mut map = std::collections::HashMap::new();
    let mut section = String::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if let Some(s) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            section = s.trim().to_string();
        } else if let Some((k, v)) = line.split_once('=') {
            map.insert((section.clone(), k.trim().to_string()), v.trim().to_string());
        }
    }
    map
}

fn calc_norm_alpha(sr: usize, hop: usize, tau: f32) -> f32 {
    let alpha = f32::exp(-(hop as f32 / sr as f32) / tau);
    let mut a = 1.0f32;
    let mut precision = 3;
    while a >= 1.0 {
        let p = 10f32.powi(precision);
        a = (alpha * p).round() / p;
        precision += 1;
    }
    a
}

fn freq2erb(f: f32) -> f32 {
    9.265 * (f / (24.7 * 9.265)).ln_1p()
}

fn erb2freq(e: f32) -> f32 {
    24.7 * 9.265 * ((e / 9.265).exp() - 1.0)
}

/// Number of FFT bins in each ERB band (same layout as `libDF::erb_fb`).
fn erb_fb(sr: usize, fft_size: usize, nb_bands: usize, min_nb_freqs: usize) -> Vec<usize> {
    let freq_width = sr as f32 / fft_size as f32;
    let erb_low = freq2erb(0.0);
    let erb_high = freq2erb((sr / 2) as f32);
    let step = (erb_high - erb_low) / nb_bands as f32;
    let min_nb_freqs = min_nb_freqs as i32;
    let mut erb = vec![0usize; nb_bands];
    let (mut prev_freq, mut freq_over) = (0i32, 0i32);
    for i in 1..=nb_bands {
        let f = erb2freq(erb_low + i as f32 * step);
        let fb = (f / freq_width).round() as i32;
        let mut nb = fb - prev_freq - freq_over;
        if nb < min_nb_freqs {
            freq_over = min_nb_freqs - nb;
            nb = min_nb_freqs;
        } else {
            freq_over = 0;
        }
        erb[i - 1] = nb as usize;
        prev_freq = fb;
    }
    erb[nb_bands - 1] += 1; // WINDOW/2 + 1 bins
    let total: usize = erb.iter().sum();
    if total > fft_size / 2 + 1 {
        erb[nb_bands - 1] -= total - (fft_size / 2 + 1);
    }
    erb
}

/// Reads the three ONNX graphs and the config out of the `.tar.gz`.
fn read_archive(bytes: &[u8]) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, String)> {
    let mut archive = tar::Archive::new(GzDecoder::new(bytes));
    let (mut enc, mut erb_dec, mut df_dec, mut cfg) = (Vec::new(), Vec::new(), Vec::new(), String::new());
    for e in archive.entries().context("not a DeepFilterNet model archive")? {
        let mut file = e?;
        let name = file.path()?.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match name.as_str() {
            "enc.onnx" => drop(file.read_to_end(&mut enc)?),
            "erb_dec.onnx" => drop(file.read_to_end(&mut erb_dec)?),
            "df_dec.onnx" => drop(file.read_to_end(&mut df_dec)?),
            "config.ini" => drop(file.read_to_string(&mut cfg)?),
            _ => {}
        }
    }
    if enc.is_empty() || erb_dec.is_empty() || df_dec.is_empty() || cfg.is_empty() {
        bail!("DeepFilterNet archive is missing enc.onnx / erb_dec.onnx / df_dec.onnx / config.ini");
    }
    Ok((enc, erb_dec, df_dec, cfg))
}

fn load_graph(bytes: &[u8]) -> Result<InferenceModel> {
    Ok(tract_onnx::onnx().with_ignore_output_shapes(true).model_for_read(&mut &bytes[..])?)
}

/// Pulsifies a decluttered graph to one frame per call and optimizes it.
fn pulse_plan(mut m: InferenceModel, s: Symbol) -> Result<Arc<Plan>> {
    m.analyse(true)?;
    let mut typed = m.into_typed()?;
    typed.declutter()?;
    let pulsed = tract_pulse::internal::PulsedModel::new(&typed, s, &1.to_dim())?;
    Ok(pulsed.into_typed()?.into_optimized()?.into_runnable()?)
}

/// Parses and optimizes the three graphs. The expensive step (hundreds of ms of CPU): done once per
/// process, so restarts and engine switches only have to spawn fresh states.
fn cached_plans() -> Result<Arc<Plans>> {
    static CACHE: Mutex<Option<Arc<Plans>>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(p) = cache.as_ref() {
        return Ok(p.clone());
    }
    let bytes = model_bytes()?;
    let (enc_b, erb_b, df_b, ini_text) = read_archive(&bytes)?;
    let ini = parse_ini(&ini_text);
    let get = |sec: &str, key: &str| -> Result<String> {
        ini.get(&(sec.to_string(), key.to_string())).cloned().ok_or_else(|| anyhow!("config.ini: [{sec}] {key} missing"))
    };
    let num = |sec: &str, key: &str| -> Result<usize> { Ok(get(sec, key)?.parse()?) };
    let model = get("train", "model")?;
    if model != "deepfilternet3" {
        bail!("unsupported DeepFilterNet model type '{model}' (need deepfilternet3)");
    }
    let (sr, fft, hop) = (num("df", "sr")?, num("df", "fft_size")?, num("df", "hop_size")?);
    if (sr, fft, hop) != (48_000, WIN, HOP) {
        bail!("unsupported DeepFilterNet framing: sr {sr}, fft {fft}, hop {hop}");
    }
    let nb_erb = num("df", "nb_erb")?;
    let nb_df = num("df", "nb_df")?;
    let min_nb_erb_freqs = num("df", "min_nb_erb_freqs")?;
    let df_order = num("df", "df_order").or_else(|_| num("deepfilternet", "df_order"))?;
    let conv_lookahead = num("deepfilternet", "conv_lookahead")?;
    let df_lookahead = num("df", "df_lookahead").or_else(|_| num("deepfilternet", "df_lookahead"))?;
    let conv_ch = num("deepfilternet", "conv_ch")?;
    let alpha = match get("df", "norm_alpha") {
        Ok(a) => a.parse()?,
        Err(_) => calc_norm_alpha(sr, hop, get("df", "norm_tau")?.parse()?),
    };
    let cfg = Cfg { nb_erb, nb_df, df_order, lookahead: conv_lookahead.max(df_lookahead), alpha };
    if nb_erb % 4 != 0 || nb_df > BINS {
        bail!("inconsistent DeepFilterNet config");
    }

    // Encoder: [erb feature, complex feature] -> [e0 e1 e2 e3 emb c0 lsnr].
    let enc = {
        let mut m = load_graph(&enc_b)?;
        let s = m.symbols.sym("S");
        let feat_erb = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, 1, s, nb_erb));
        let feat_spec = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, 2, s, nb_df));
        m = m
            .with_input_fact(0, feat_erb)?
            .with_input_fact(1, feat_spec)?
            .with_input_names(["feat_erb", "feat_spec"])?;
        m.select_outputs_by_name(["e0", "e1", "e2", "e3", "emb", "c0", "lsnr"])?;
        pulse_plan(m, s)?
    };
    // ERB decoder: [emb e3 e2 e1 e0] -> per-band gains.
    let erb_dec = {
        let mut m = load_graph(&erb_b)?;
        let s = m.symbols.sym("S");
        let hidden = conv_ch * nb_erb / 4;
        let (q4, q2) = (nb_erb / 4, nb_erb / 2);
        let emb = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, s, hidden));
        let e3 = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, conv_ch, s, q4));
        let e2 = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, conv_ch, s, q4));
        let e1 = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, conv_ch, s, q2));
        let e0 = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, conv_ch, s, nb_erb));
        m = m
            .with_input_fact(0, emb)?
            .with_input_fact(1, e3)?
            .with_input_fact(2, e2)?
            .with_input_fact(3, e1)?
            .with_input_fact(4, e0)?
            .with_input_names(["emb", "e3", "e2", "e1", "e0"])?;
        pulse_plan(m, s)?
    };
    // Deep-filter decoder: [emb c0] -> complex filter coefficients.
    let df_dec = {
        let mut m = load_graph(&df_b)?;
        let s = m.symbols.sym("S");
        let hidden = conv_ch * nb_erb / 4;
        let emb = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, s, hidden));
        let c0 = InferenceFact::dt_shape(f32::datum_type(), shapefactoid!(1, conv_ch, s, nb_df));
        m = m.with_input_fact(0, emb)?.with_input_fact(1, c0)?.with_input_names(["emb", "c0"])?;
        m.select_outputs_by_name(["coefs"])?;
        pulse_plan(m, s)?
    };
    let plans = Arc::new(Plans { enc, erb_dec, df_dec, erb: erb_fb(sr, fft, nb_erb, min_nb_erb_freqs), cfg });
    *cache = Some(plans.clone());
    Ok(plans)
}

fn linspace(from: f32, to: f32, n: usize) -> Vec<f32> {
    let step = (to - from) / (n - 1) as f32;
    (0..n).map(|i| from + i as f32 * step).collect()
}

pub struct DeepFilter3 {
    plans: Arc<Plans>,
    enc: TypedSimpleState,
    erb_dec: TypedSimpleState,
    df_dec: TypedSimpleState,
    window: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    /// Previous input hop (left half of the next analysis window).
    prev: Vec<f32>,
    /// Overlap-add tail of the last synthesis frame.
    ola: Vec<f32>,
    mean_norm: Vec<f32>,
    unit_norm: Vec<f32>,
    /// Last `df_order.max(lookahead)` noisy spectra, oldest first.
    ring: VecDeque<Vec<Complex<f32>>>,
    scratch_in: Vec<f32>,
    spec: Vec<Complex<f32>>,
    enh: Vec<Complex<f32>>,
    time: Vec<f32>,
    feat_erb: Vec<f32>,
    feat_cplx: Vec<f32>,
    /// Idle skipping: consecutive hops quieter than `IDLE_RMS`, and the number of hops skipped so far.
    quiet_run: u32,
    asleep: bool,
    pub skipped: u64,
    pub skip_idle: bool,
    pub post_filter_beta: f32,
    /// Local SNR estimate (dB) of the last processed hop.
    pub lsnr: f32,
}

impl DeepFilter3 {
    pub fn new() -> Result<Self> {
        let plans = cached_plans()?;
        let (enc, erb_dec, df_dec) = (plans.enc.spawn()?, plans.erb_dec.spawn()?, plans.df_dec.spawn()?);
        let window: Vec<f32> = (0..WIN)
            .map(|i| {
                let s = (0.5 * PI * (i as f32 + 0.5) / (WIN as f32 / 2.0)).sin();
                (0.5 * PI * s * s).sin()
            })
            .collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let (fwd, inv) = (planner.plan_fft_forward(WIN), planner.plan_fft_inverse(WIN));
        let n_ring = plans.cfg.df_order.max(plans.cfg.lookahead);
        let cfg = plans.cfg;
        let mut me = Self {
            enc,
            erb_dec,
            df_dec,
            window,
            fwd,
            inv,
            prev: vec![0.0; HOP],
            ola: vec![0.0; WIN - HOP],
            mean_norm: linspace(-60.0, -90.0, cfg.nb_erb),
            unit_norm: linspace(0.001, 0.0001, cfg.nb_df),
            ring: (0..n_ring).map(|_| vec![Complex::new(0.0, 0.0); BINS]).collect(),
            scratch_in: vec![0.0; WIN],
            spec: vec![Complex::new(0.0, 0.0); BINS],
            enh: vec![Complex::new(0.0, 0.0); BINS],
            time: vec![0.0; WIN],
            feat_erb: vec![0.0; cfg.nb_erb],
            feat_cplx: vec![0.0; cfg.nb_df * 2],
            quiet_run: 0,
            asleep: false,
            skipped: 0,
            skip_idle: true,
            post_filter_beta: POST_FILTER_BETA,
            lsnr: MIN_DB,
            plans,
        };
        me.reset();
        Ok(me)
    }

    fn clear_ring(&mut self) {
        for s in self.ring.iter_mut() {
            s.fill(Complex::new(0.0, 0.0));
        }
    }

    /// Back to a clean stream (used when the denoiser is re-enabled after a long gap).
    pub fn reset(&mut self) {
        if let (Ok(a), Ok(b), Ok(c)) = (self.plans.enc.spawn(), self.plans.erb_dec.spawn(), self.plans.df_dec.spawn()) {
            self.enc = a;
            self.erb_dec = b;
            self.df_dec = c;
        }
        let cfg = &self.plans.cfg;
        self.mean_norm = linspace(-60.0, -90.0, cfg.nb_erb);
        self.unit_norm = linspace(0.001, 0.0001, cfg.nb_df);
        self.prev.fill(0.0);
        self.ola.fill(0.0);
        self.clear_ring();
        self.quiet_run = 0;
        self.asleep = false;
        self.lsnr = MIN_DB;
    }

    /// Enhances one 10 ms hop and returns the local SNR estimate (dB). The output lags the input by
    /// [`LATENCY_HOPS`] hops (30 ms).
    pub fn process(&mut self, input: &[f32; HOP], output: &mut [f32; HOP]) -> Result<f32> {
        if input.iter().any(|s| !s.is_finite()) {
            output.fill(0.0);
            self.reset();
            return Ok(MIN_DB);
        }
        if self.skip_idle {
            let rms = (input.iter().map(|s| s * s).sum::<f32>() / HOP as f32).sqrt();
            self.quiet_run = if rms < IDLE_RMS { self.quiet_run.saturating_add(1) } else { 0 };
            if self.quiet_run > IDLE_HOPS {
                self.asleep = true;
                // Asleep: play out the tail of the last frame, then silence. Keep `prev` current so the
                // first frame after waking has the right left half. The network states stay frozen: on
                // near-silence they have settled anyway, so waking up continues seamlessly.
                output.copy_from_slice(&self.ola[..HOP]);
                self.ola.fill(0.0);
                self.prev.copy_from_slice(input);
                self.skipped += 1;
                return Ok(MIN_DB);
            }
            if self.asleep {
                // Waking up: the spectra queued before the gap are stale, don't deep-filter across it.
                self.asleep = false;
                self.clear_ring();
            }
        }
        let c = self.plans.cfg;

        // --- STFT analysis (Vorbis window, normalised so the inverse needs no scaling).
        for i in 0..HOP {
            self.scratch_in[i] = self.prev[i] * self.window[i];
            self.scratch_in[HOP + i] = input[i] * self.window[HOP + i];
        }
        self.prev.copy_from_slice(input);
        self.fwd.process(&mut self.scratch_in, &mut self.spec).map_err(|e| anyhow!("fft: {e}"))?;
        let wnorm = 1.0 / WIN as f32;
        for x in self.spec.iter_mut() {
            *x *= wnorm;
        }
        let mut slot = self.ring.pop_front().unwrap_or_else(|| vec![Complex::new(0.0, 0.0); BINS]);
        slot.copy_from_slice(&self.spec);
        self.ring.push_back(slot);

        // --- Features: ERB log-energies (mean normalised) and unit-normalised complex bins.
        let mut b0 = 0;
        for (b, &size) in self.plans.erb.iter().enumerate() {
            let e: f32 = self.spec[b0..b0 + size].iter().map(|x| x.re * x.re + x.im * x.im).sum::<f32>() / size as f32;
            let db = (e + 1e-10).log10() * 10.0;
            let s = db * (1.0 - c.alpha) + self.mean_norm[b] * c.alpha;
            self.mean_norm[b] = s;
            self.feat_erb[b] = (db - s) / 40.0;
            b0 += size;
        }
        for f in 0..c.nb_df {
            let x = self.spec[f];
            let s = x.norm() * (1.0 - c.alpha) + self.unit_norm[f] * c.alpha;
            self.unit_norm[f] = s;
            let k = 1.0 / s.sqrt();
            self.feat_cplx[f] = x.re * k;
            self.feat_cplx[c.nb_df + f] = x.im * k;
        }

        // --- Encoder.
        let erb_t = Tensor::from_shape(&[1, 1, 1, c.nb_erb], &self.feat_erb)?;
        let cplx_t = Tensor::from_shape(&[1, 2, 1, c.nb_df], &self.feat_cplx)?;
        let mut enc_out = self.enc.run(tvec!(erb_t.into_tvalue(), cplx_t.into_tvalue()))?;
        let lsnr = enc_out.pop().ok_or_else(|| anyhow!("encoder: no lsnr output"))?.try_as_plain_ram()?.as_slice::<f32>()?[0];
        let c0 = enc_out.pop().ok_or_else(|| anyhow!("encoder: no c0 output"))?;
        let emb = enc_out.pop().ok_or_else(|| anyhow!("encoder: no emb output"))?;
        self.lsnr = lsnr;
        let (apply_gains, apply_zeros, apply_df) = apply_stages(lsnr);

        // Stage 1: ERB gains on the (noisy) frame that lines up with the model's look-ahead.
        let idx_noisy = self.ring.len() - c.lookahead - 1;
        self.enh.copy_from_slice(&self.ring[idx_noisy]);
        if apply_gains {
            let e3 = enc_out.pop().ok_or_else(|| anyhow!("encoder: no e3"))?;
            let e2 = enc_out.pop().ok_or_else(|| anyhow!("encoder: no e2"))?;
            let e1 = enc_out.pop().ok_or_else(|| anyhow!("encoder: no e1"))?;
            let e0 = enc_out.pop().ok_or_else(|| anyhow!("encoder: no e0"))?;
            let m = self.erb_dec.run(tvec!(emb.clone(), e3, e2, e1, e0))?;
            let gains_view = m.first().ok_or_else(|| anyhow!("erb decoder: no output"))?.try_as_plain_ram()?;
            let gains = gains_view.as_slice::<f32>()?;
            if gains.len() != c.nb_erb {
                bail!("unexpected ERB mask size {}", gains.len());
            }
            let mut b0 = 0;
            for (&size, &g) in self.plans.erb.iter().zip(gains) {
                for x in &mut self.enh[b0..b0 + size] {
                    *x *= g;
                }
                b0 += size;
            }
        } else if apply_zeros {
            self.enh.fill(Complex::new(0.0, 0.0));
        }

        // Stage 2: deep filtering of the lowest `nb_df` bins over the last `df_order` noisy frames.
        if apply_df {
            let coefs = self.df_dec.run(tvec!(emb, c0))?;
            let coefs_view = coefs.first().ok_or_else(|| anyhow!("df decoder: no output"))?.try_as_plain_ram()?;
            let coefs = coefs_view.as_slice::<f32>()?;
            if coefs.len() != c.nb_df * c.df_order * 2 {
                bail!("unexpected deep-filter size {}", coefs.len());
            }
            let first = self.ring.len() - c.df_order;
            for f in 0..c.nb_df {
                let mut acc = Complex::new(0.0f32, 0.0);
                for t in 0..c.df_order {
                    let k = (f * c.df_order + t) * 2;
                    acc += self.ring[first + t][f] * Complex::new(coefs[k], coefs[k + 1]);
                }
                self.enh[f] = acc;
            }
        }
        if apply_gains && self.post_filter_beta > 0.0 {
            post_filter(&self.ring[idx_noisy], &mut self.enh, self.post_filter_beta);
        }

        // --- STFT synthesis + overlap-add.
        self.enh[0].im = 0.0;
        self.enh[BINS - 1].im = 0.0;
        self.inv.process(&mut self.enh, &mut self.time).map_err(|e| anyhow!("ifft: {e}"))?;
        for i in 0..WIN {
            self.time[i] *= self.window[i];
        }
        for i in 0..HOP {
            output[i] = self.time[i] + self.ola[i];
        }
        // WIN == 2 * HOP: the second half of this frame is the whole overlap-add tail.
        self.ola.copy_from_slice(&self.time[HOP..]);
        if output.iter().any(|s| !s.is_finite()) {
            output.fill(0.0);
            self.reset();
        }
        Ok(lsnr)
    }
}

/// `(apply ERB gains, apply a zero mask, apply deep filtering)` for a local SNR estimate.
fn apply_stages(lsnr: f32) -> (bool, bool, bool) {
    if lsnr < MIN_DB {
        (false, true, false)
    } else if lsnr > MAX_DB_ERB {
        (false, false, false)
    } else if lsnr > MAX_DB_DF {
        (true, false, false)
    } else {
        (true, false, true)
    }
}

/// `libDF`'s mask post-filter: sharpens the per-bin gain curve by `beta`.
fn post_filter(noisy: &[Complex<f32>], enh: &mut [Complex<f32>], beta: f32) {
    let eps = 1e-12f32;
    for (n, e) in noisy.iter().zip(enh.iter_mut()) {
        let g = (e.norm() / (n.norm() + eps)).clamp(eps, 1.0);
        let g_sin = g * (g * PI / 2.0).sin();
        let pf = ((beta + 1.0) * g / (1.0 + beta * (g / g_sin).powi(2))) / g;
        *e *= pf;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn available() -> bool {
        if is_installed() {
            return true;
        }
        eprintln!("DeepFilterNet3 model not installed; skipping");
        false
    }

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn erb_layout_covers_every_bin() {
        let erb = erb_fb(48_000, WIN, 32, 2);
        assert_eq!(erb.iter().sum::<usize>(), BINS);
        assert!(erb.iter().all(|&n| n >= 2));
    }

    #[test]
    fn norm_alpha_matches_the_reference() {
        assert!((calc_norm_alpha(48_000, 480, 1.0) - 0.99).abs() < 1e-6);
    }

    #[test]
    fn ini_parser_reads_sections() {
        let m = parse_ini("[a]\nx = 1\n; c\n[b]\ny=two\n");
        assert_eq!(m[&("a".into(), "x".into())], "1");
        assert_eq!(m[&("b".into(), "y".into())], "two");
    }

    #[test]
    fn basic_noise_stays_finite_and_is_attenuated() {
        if !available() {
            return;
        }
        let mut m = DeepFilter3::new().unwrap();
        let mut rng = Rng(0xdead_beef);
        let (mut e_in, mut e_out) = (0.0f64, 0.0f64);
        for i in 0..400 {
            let input: [f32; HOP] = std::array::from_fn(|_| rng.next() * 0.05);
            let mut out = [0.0f32; HOP];
            let lsnr = m.process(&input, &mut out).unwrap();
            assert!(lsnr.is_finite());
            assert!(out.iter().all(|s| s.is_finite()), "non-finite output at hop {i}");
            if i >= 200 {
                e_in += input.iter().map(|s| (*s as f64).powi(2)).sum::<f64>();
                e_out += out.iter().map(|s| (*s as f64).powi(2)).sum::<f64>();
            }
        }
        let atten_db = 10.0 * (e_in / e_out.max(1e-30)).log10();
        assert!(atten_db > 10.0, "white noise only attenuated by {atten_db:.1} dB");
    }

    #[test]
    fn digital_silence_sleeps_and_stays_silent() {
        if !available() {
            return;
        }
        let mut m = DeepFilter3::new().unwrap();
        let zero = [0.0f32; HOP];
        let mut out = [1.0f32; HOP];
        for _ in 0..(IDLE_HOPS as usize + 60) {
            m.process(&zero, &mut out).unwrap();
        }
        assert!(out.iter().all(|&s| s == 0.0), "silence produced output");
        assert!(m.skipped > 0, "model never went idle");
        // Waking up again must work.
        let mut rng = Rng(5);
        let loud: [f32; HOP] = std::array::from_fn(|_| rng.next() * 0.1);
        for _ in 0..20 {
            m.process(&loud, &mut out).unwrap();
            assert!(out.iter().all(|s| s.is_finite()));
        }
    }

    #[test]
    fn nan_input_resets_instead_of_poisoning_state() {
        if !available() {
            return;
        }
        let mut m = DeepFilter3::new().unwrap();
        let mut bad = [0.1f32; HOP];
        bad[10] = f32::NAN;
        let mut out = [0.0f32; HOP];
        m.process(&bad, &mut out).unwrap();
        assert!(out.iter().all(|&s| s == 0.0));
        let good = [0.05f32; HOP];
        for _ in 0..10 {
            m.process(&good, &mut out).unwrap();
            assert!(out.iter().all(|s| s.is_finite()));
        }
    }

    #[test]
    fn reset_restores_a_fresh_stream() {
        if !available() {
            return;
        }
        let mut rng = Rng(77);
        let sig: Vec<[f32; HOP]> = (0..30).map(|_| std::array::from_fn(|_| rng.next() * 0.05)).collect();
        let run = |m: &mut DeepFilter3| -> Vec<f32> {
            let mut all = vec![];
            for f in &sig {
                let mut out = [0.0f32; HOP];
                m.process(f, &mut out).unwrap();
                all.extend_from_slice(&out);
            }
            all
        };
        let mut m = DeepFilter3::new().unwrap();
        let first = run(&mut m);
        m.reset();
        let second = run(&mut m);
        let diff = first.iter().zip(&second).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "reset did not restore the initial state (max diff {diff})");
    }
}
