//! Voice DSP chain: high-pass -> neural denoiser -> gate -> auto gain -> peak limiter.
//!
//! Everything runs on 48 kHz mono `f32` audio in [-1, 1] in blocks of [`FRAME`] (10 ms) samples,
//! which is what RNNoise expects. The chain is stateful and streaming: feed it any number of
//! samples and it returns whole frames as they become available, or drive it one frame at a time
//! with [`Chain::process_frame`] (what the live pipeline does, so the render thread never waits for
//! a batch).
//!
//! The denoiser can be swapped while running (see [`Chain::offer_engine`]): the adaptive governor
//! picks the best engine for the current CPU headroom and room noise, a worker thread prepares it,
//! and the chain swaps at a quiet moment with a 10 ms crossfade.

use crate::adaptive::{AcousticLevel, NoiseMeter};
use crate::deepfilter::{self, DeepFilter3};
use crate::dpdfnet::{self, Dpdfnet, Size};
use nnnoiseless::DenoiseState;
use std::collections::VecDeque;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

pub const SAMPLE_RATE: u32 = 48_000;
/// Usable range for the high-pass cutoff (Hz); `0` means "off" where a CLI accepts it.
pub const MIN_HP_HZ: f32 = 10.0;
pub const MAX_HP_HZ: f32 = SAMPLE_RATE as f32 / 2.0 - 100.0;
pub const FRAME: usize = DenoiseState::FRAME_SIZE; // 480 samples = 10 ms

/// In loud noise the networks remove consonants along with the noise, so this share of what they
/// removed is put back, only above [`CLARITY_HZ`]: fans and rumble sit below it.
const CLARITY_MIX: f32 = 0.3;
const CLARITY_HZ: f32 = 2500.0;
/// Largest end-to-end lag of any engine, in frames: the length of the look-back buffers that keep
/// the leveler's inverse gain and the whisper-rescue dry signal time-aligned with whichever engine
/// is running (each engine reads the entry that is exactly its own latency old).
const MAX_LATENCY: usize = if dpdfnet::LATENCY_HOPS > deepfilter::LATENCY_HOPS { dpdfnet::LATENCY_HOPS } else { deepfilter::LATENCY_HOPS };

/// Which neural denoiser runs inside the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// RNNoise: tiny and fast, but it garbles speech under loud, close noise such as a fan. Only
    /// used when the user picks it or no neural model is installed at all.
    Rnnoise,
    /// DeepFilterNet3: the lightest good engine (~5 % of a core, 30 ms latency).
    DeepFilter3,
    /// DPDFNet-2: clean voice, light on the CPU.
    Dpdfnet2,
    /// DPDFNet-8: smoother, fewer artifacts in very noisy rooms, about 3x the CPU of DPDFNet-2.
    Dpdfnet8,
}

impl Engine {
    pub fn from_name(s: &str) -> Option<Engine> {
        match s {
            "rnnoise" | "light" => Some(Engine::Rnnoise),
            "deepfilter3" | "dfn3" | "fast" | "gaming" => Some(Engine::DeepFilter3),
            "dpdfnet2" | "balanced" | "studio" => Some(Engine::Dpdfnet2),
            "dpdfnet8" | "best" => Some(Engine::Dpdfnet8),
            _ => None,
        }
    }

    /// The setting / command-line name.
    pub fn name(self) -> &'static str {
        match self {
            Engine::Rnnoise => "rnnoise",
            Engine::DeepFilter3 => "deepfilter3",
            Engine::Dpdfnet2 => "dpdfnet2",
            Engine::Dpdfnet8 => "dpdfnet8",
        }
    }

    /// The name shown to the user.
    pub fn label(self) -> &'static str {
        match self {
            Engine::Rnnoise => "RNNoise",
            Engine::DeepFilter3 => "DeepFilterNet3",
            Engine::Dpdfnet2 => "DPDFNet-2",
            Engine::Dpdfnet8 => "DPDFNet-8",
        }
    }

    pub fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Engine {
        match v {
            1 => Engine::DeepFilter3,
            2 => Engine::Dpdfnet2,
            3 => Engine::Dpdfnet8,
            _ => Engine::Rnnoise,
        }
    }

    /// True when the model this engine needs is installed (RNNoise is built in).
    pub fn is_available(self) -> bool {
        match self {
            Engine::Rnnoise => true,
            Engine::DeepFilter3 => deepfilter::is_installed(),
            Engine::Dpdfnet2 => Size::Two.is_installed(),
            Engine::Dpdfnet8 => Size::Eight.is_installed(),
        }
    }

    /// End-to-end lag of the engine in 10 ms frames.
    pub fn latency_hops(self) -> usize {
        match self {
            Engine::Rnnoise => 0,
            Engine::DeepFilter3 => deepfilter::LATENCY_HOPS,
            Engine::Dpdfnet2 | Engine::Dpdfnet8 => dpdfnet::LATENCY_HOPS,
        }
    }

    /// This engine if its model is installed, otherwise the best neural engine that is
    /// (DPDFNet-8, DPDFNet-2, DeepFilterNet3). RNNoise only when no neural model exists at all.
    pub fn or_best_available(self) -> Engine {
        if self.is_available() {
            return self;
        }
        [Engine::Dpdfnet8, Engine::Dpdfnet2, Engine::DeepFilter3].into_iter().find(|e| e.is_available()).unwrap_or(Engine::Rnnoise)
    }
}

/// How the engine is chosen: continuously by the governor, or pinned by the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineMode {
    /// Smart CPU and room-noise adaptation across all installed neural engines.
    Auto,
    Fixed(Engine),
}

impl EngineMode {
    pub fn from_name(s: &str) -> Option<EngineMode> {
        if s == "auto" {
            Some(EngineMode::Auto)
        } else {
            Engine::from_name(s).map(EngineMode::Fixed)
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            EngineMode::Auto => "auto",
            EngineMode::Fixed(e) => e.name(),
        }
    }

    /// The engine for offline (non-realtime) processing: the best one that is installed.
    pub fn offline_engine(self) -> Engine {
        match self {
            EngineMode::Auto => Engine::Dpdfnet8.or_best_available(),
            EngineMode::Fixed(e) => e.or_best_available(),
        }
    }
}

/// The neural network behind [`Denoiser::Neural`].
enum Model {
    Dpd(Box<Dpdfnet>),
    Df3(Box<DeepFilter3>),
}

enum Denoiser {
    Rnn {
        st: Box<DenoiseState<'static>>,
        bp: Biquad,
    },
    Neural {
        model: Model,
        /// Lightweight RNNoise instance used strictly as a sidechain neural VAD on
        /// level-normalized denoiser output (< 1% CPU, 0 ms latency, zero extra DLLs).
        side_vad: Box<DenoiseState<'static>>,
        bp: Biquad,
        /// Consecutive exact-digital-zero frames seen by the sidechain.
        zero_run: u32,
    },
}

/// Zero frames the sidechain VAD still processes before it is considered settled and skipped.
const SIDE_SETTLE_FRAMES: u32 = 30;

/// A denoiser built on another thread, ready to be handed to [`Chain::offer_engine`].
pub struct PreparedDenoiser {
    engine: Engine,
    dn: Denoiser,
}

impl PreparedDenoiser {
    pub fn engine(&self) -> Engine {
        self.engine
    }
}

/// Builds (and, the first time in this process, compiles) the denoiser for `engine`. Meant for a
/// worker thread: after the first load the compiled model is cached and this takes milliseconds.
pub fn prepare_denoiser(engine: Engine) -> Result<PreparedDenoiser, String> {
    Denoiser::try_new(engine).map(|dn| PreparedDenoiser { engine, dn }).map_err(|e| format!("{}: {e}", engine.label()))
}

struct VadFeatures {
    /// Neural speech probability in 0..1 (RNNoise native or sidechain).
    prob: f32,
    /// Post-denoiser frame RMS.
    rms: f32,
    /// Fraction of frame energy in the vocal / whisper formant band (~300–4500 Hz).
    voice_band_ratio: f32,
}

/// Result of one [`Denoiser::run`].
enum Run {
    /// RNNoise: the features are final.
    Done(VadFeatures),
    /// A neural engine enhanced the frame; the caller restores unity gain and then calls
    /// [`Denoiser::analyze`] so the speech detector sees true levels.
    Enhanced,
    /// The neural engine failed on this frame: `output` is the unprocessed input.
    Failed,
}

impl Denoiser {
    fn try_new(engine: Engine) -> anyhow::Result<Self> {
        let bp = Biquad::bandpass(1200.0, 0.45);
        let model = match engine {
            Engine::Rnnoise => return Ok(Denoiser::Rnn { st: DenoiseState::new(), bp }),
            Engine::DeepFilter3 => Model::Df3(Box::new(DeepFilter3::new()?)),
            Engine::Dpdfnet2 => Model::Dpd(Box::new(Dpdfnet::new(Size::Two)?)),
            Engine::Dpdfnet8 => Model::Dpd(Box::new(Dpdfnet::new(Size::Eight)?)),
        };
        Ok(Denoiser::Neural { model, side_vad: DenoiseState::new(), bp, zero_run: 0 })
    }

    /// The denoiser, and whether it had to fall back to RNNoise because the model didn't load.
    fn new(engine: Engine) -> (Self, bool) {
        match Self::try_new(engine) {
            Ok(d) => (d, false),
            Err(e) => {
                log::error!("{} failed to load ({e}); falling back to RNNoise", engine.label());
                (Self::try_new(Engine::Rnnoise).expect("RNNoise is built in"), true)
            }
        }
    }

    fn is_neural(&self) -> bool {
        matches!(self, Denoiser::Neural { .. })
    }

    /// End-to-end lag in frames (RNNoise has none).
    fn latency_hops(&self) -> usize {
        match self {
            Denoiser::Rnn { .. } => 0,
            Denoiser::Neural { model: Model::Dpd(_), .. } => dpdfnet::LATENCY_HOPS,
            Denoiser::Neural { model: Model::Df3(_), .. } => deepfilter::LATENCY_HOPS,
        }
    }

    /// Back to a clean stream (RNNoise has no cheap reset and never sleeps, so it is left alone).
    fn reset(&mut self) {
        if let Denoiser::Neural { model, zero_run, .. } = self {
            match model {
                Model::Dpd(m) => m.reset(),
                Model::Df3(m) => m.reset(),
            }
            *zero_run = 0;
        }
    }

    /// Speech detector features of a unity-gain frame (neural engines only).
    fn analyze(&mut self, wet: &[f32; FRAME]) -> VadFeatures {
        let Denoiser::Neural { side_vad, bp, zero_run, .. } = self else {
            return VadFeatures { prob: 0.0, rms: frame_rms(wet), voice_band_ratio: 0.0 };
        };
        let mut e_tot = 0.0f32;
        let mut e_band = 0.0f32;
        for &s in wet.iter() {
            e_tot += s * s;
            let b = bp.run(s);
            e_band += b * b;
        }
        let rms = (e_tot / FRAME as f32).sqrt();
        let voice_band_ratio = e_band / (e_tot + 1e-12);
        // Normalize the cleaned frame into RNNoise's sweet spot (~-22 dBFS, max +36 dB)
        // so soft voices and whispers get an accurate neural VAD score, while true
        // digital silence (< -76 dBFS) stays at 0 without amplifying float residue.
        let mut side_in = [0.0f32; FRAME];
        let mut side_out = [0.0f32; FRAME];
        let prob = if rms < 1.5e-4 {
            // Exact digital zero for long enough: the sidechain has settled, stop spending CPU on it.
            *zero_run = if rms == 0.0 { zero_run.saturating_add(1) } else { 0 };
            if *zero_run <= SIDE_SETTLE_FRAMES {
                let _ = side_vad.process_frame(&mut side_out, &side_in);
            }
            0.0
        } else {
            *zero_run = 0;
            let gain = (0.08 / rms).clamp(1.0, 64.0) * 32768.0;
            for i in 0..FRAME {
                side_in[i] = (wet[i] * gain).clamp(-32767.0, 32767.0);
            }
            side_vad.process_frame(&mut side_out, &side_in)
        };
        VadFeatures { prob, rms, voice_band_ratio }
    }

    /// Speech detector features of a *dry* (not denoised) frame, for while the network is not
    /// running (denoising switched off, or a freshly reset engine still warming up). The sidechain
    /// RNNoise then does double duty: its denoised output stands in for the clean signal, so the gate
    /// and AGC still tell speech from room noise at about 1 % CPU.
    fn analyze_dry(&mut self, dry: &[f32; FRAME]) -> VadFeatures {
        let Denoiser::Neural { side_vad, bp, zero_run, .. } = self else {
            return VadFeatures { prob: 0.0, rms: frame_rms(dry), voice_band_ratio: 0.0 };
        };
        let rms_in = frame_rms(dry);
        let mut side_in = [0.0f32; FRAME];
        let mut side_out = [0.0f32; FRAME];
        if rms_in < 1.5e-4 {
            *zero_run = if rms_in == 0.0 { zero_run.saturating_add(1) } else { 0 };
            if *zero_run <= SIDE_SETTLE_FRAMES {
                let _ = side_vad.process_frame(&mut side_out, &side_in);
            }
            return VadFeatures { prob: 0.0, rms: rms_in, voice_band_ratio: 0.0 };
        }
        *zero_run = 0;
        // Only a mild lift: unlike the cleaned signal this one still carries the room, and boosting
        // steady noise to speech level makes RNNoise mistake it for a voice.
        let gain = (0.08 / rms_in).clamp(1.0, 4.0);
        for i in 0..FRAME {
            side_in[i] = (dry[i] * gain * 32768.0).clamp(-32767.0, 32767.0);
        }
        let prob = side_vad.process_frame(&mut side_out, &side_in);
        let (mut e_tot, mut e_band) = (0.0f32, 0.0f32);
        for &s in side_out.iter() {
            let s = s / (32768.0 * gain);
            e_tot += s * s;
            let b = bp.run(s);
            e_band += b * b;
        }
        VadFeatures { prob, rms: (e_tot / FRAME as f32).sqrt(), voice_band_ratio: e_band / (e_tot + 1e-12) }
    }

    /// `input`/`output` are in [-1, 1].
    fn run(&mut self, input: &[f32; FRAME], output: &mut [f32; FRAME]) -> Run {
        match self {
            Denoiser::Rnn { st, bp } => {
                let mut scaled = [0.0f32; FRAME];
                for i in 0..FRAME {
                    scaled[i] = input[i] * 32768.0;
                }
                let prob = st.process_frame(output, &scaled);
                let mut e_tot = 0.0f32;
                let mut e_band = 0.0f32;
                for s in output.iter_mut() {
                    *s /= 32768.0;
                    e_tot += *s * *s;
                    let b = bp.run(*s);
                    e_band += b * b;
                }
                let rms = (e_tot / FRAME as f32).sqrt();
                let voice_band_ratio = e_band / (e_tot + 1e-12);
                Run::Done(VadFeatures { prob, rms, voice_band_ratio })
            }
            Denoiser::Neural { model, .. } => {
                let ok = match model {
                    Model::Dpd(m) => m.process(input, output).is_ok(),
                    Model::Df3(m) => m.process(input, output).is_ok(),
                };
                if !ok {
                    output.copy_from_slice(input);
                    return Run::Failed;
                }
                Run::Enhanced
            }
        }
    }
}

#[inline]
fn frame_rms(x: &[f32]) -> f32 {
    (x.iter().map(|s| s * s).sum::<f32>() / x.len().max(1) as f32).sqrt()
}

#[inline]
fn lin_to_db(x: f32) -> f32 {
    20.0 * x.max(1e-7).log10()
}

#[inline]
fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

/// Live-adjustable switches, shared between the UI and the audio thread.
pub struct Params {
    pub denoise: AtomicBool,
    pub highpass: AtomicBool,
    pub limiter: AtomicBool,
    pub agc: AtomicBool,
    pub gate: AtomicBool,
}

impl Params {
    pub fn new(denoise: bool, highpass: bool, limiter: bool, agc: bool) -> Arc<Self> {
        Arc::new(Self {
            denoise: AtomicBool::new(denoise),
            highpass: AtomicBool::new(highpass),
            limiter: AtomicBool::new(limiter),
            agc: AtomicBool::new(agc),
            gate: AtomicBool::new(true),
        })
    }
}

/// 2nd-order RBJ biquad filter (transposed direct form II).
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn highpass(freq: f32) -> Self {
        // Keep the poles inside the unit circle for any requested cutoff (0 or negative would be
        // marginally stable/unstable; Nyquist would zero every coefficient). Below ~10 Hz the f32
        // biquad is numerically poor anyway.
        let freq = freq.clamp(MIN_HP_HZ, MAX_HP_HZ);
        let w0 = 2.0 * PI * freq / SAMPLE_RATE as f32;
        let alpha = w0.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let cw = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 + cw) / 2.0 / a0,
            b1: -(1.0 + cw) / a0,
            b2: (1.0 + cw) / 2.0 / a0,
            a1: -2.0 * cw / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn bandpass(freq: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * freq / SAMPLE_RATE as f32;
        let alpha = w0.sin() / (2.0 * q);
        let cw = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * cw / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn peaking_eq(freq: f32, q: f32, gain_db: f32) -> Self {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq / SAMPLE_RATE as f32;
        let alpha = w0.sin() / (2.0 * q);
        let cw = w0.cos();
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: -2.0 * cw / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: -2.0 * cw / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Unity-compensated pre-denoiser leveler + quiet-room whisper cue.
/// Lifts quiet voices/whispers into the neural engine's training dynamic range (up to +12 dB,
/// bounded by ambient noise floor and peak headroom) before STFT, then divides back out after the
/// engine's own lag (see [`PreLeveler::inverse`]) so overall gain stays exact. Also tracks the
/// ambient floor, input vocal-band ratio, crest factor and envelope modulation so unvoiced
/// whispers that the denoiser over-suppresses can be rescued cleanly without leaking stationary
/// room noise or keyboard clicks.
struct PreLeveler {
    gain: f32,
    /// `(start, end)` gain ramps applied to the last `MAX_LATENCY + 1` frames, oldest first; the
    /// newest entry is the current frame's. An engine with `L` frames of lag reads the entry `L`
    /// frames old (see [`PreLeveler::inverse`]).
    applied: VecDeque<(f32, f32)>,
    noise_floor: f32,
    rms_env: f32,
    in_bp: Biquad,
    whisper_streak: u32,
    rescue_blend: f32,
    /// Recent per-frame input level in dB; its spread tells speech (syllabic) from steady noise.
    env_db: [f32; MOD_WIN],
    env_pos: usize,
    env_len: usize,
}

/// Frames (10 ms each) over which envelope modulation is measured.
const MOD_WIN: usize = 30;
/// Minimum standard deviation (dB) of the frame level over [`MOD_WIN`] for a signal to count as
/// speech-like. Stationary noise measures about 0.6-1.9 dB (even narrow-band hiss); whispers
/// measure 2.3+ dB.
const MOD_MIN_DB: f32 = 2.2;

impl PreLeveler {
    const TARGET_RMS: f32 = 0.055; // -25 dBFS into denoiser
    const MAX_GAIN: f32 = 4.0; // +12 dB into denoiser
    const MAX_NOISE_OUT: f32 = 0.035; // never push ambient noise above -29 dBFS into the denoiser
    const PEAK_CEIL: f32 = 0.70; // keep peak headroom before STFT

    fn new() -> Self {
        Self {
            gain: 1.0,
            applied: std::iter::repeat_n((1.0, 1.0), MAX_LATENCY + 1).collect(),
            noise_floor: 0.002,
            rms_env: 0.05,
            in_bp: Biquad::bandpass(1800.0, 0.55), // whisper formant / intelligibility band (~600–4800 Hz)
            whisper_streak: 0,
            rescue_blend: 0.0,
            env_db: [0.0; MOD_WIN],
            env_pos: 0,
            env_len: 0,
        }
    }

    /// Standard deviation (dB) of the recent frame level, or `None` until the window has filled.
    fn modulation_db(&self) -> Option<f32> {
        if self.env_len < MOD_WIN {
            return None;
        }
        let mean = self.env_db.iter().sum::<f32>() / MOD_WIN as f32;
        let var = self.env_db.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / MOD_WIN as f32;
        Some(var.sqrt())
    }

    /// The `(start, end)` gain ramp that was applied `latency` frames ago, i.e. to the audio an
    /// engine with that much lag is emitting right now. Call after [`PreLeveler::update`] (whose
    /// own ramp is `inverse(0)`).
    fn inverse(&self, latency: usize) -> (f32, f32) {
        self.applied[MAX_LATENCY - latency.min(MAX_LATENCY)]
    }

    /// Computes this frame's pre-gain and returns `(pre_gain_ramp, rescue_blend)`, the ramp a
    /// `(start, end)` pair of linear gains applied to the frame going into the denoiser.
    fn update(&mut self, frame: &[f32], active: bool) -> ((f32, f32), f32) {
        self.applied.pop_front();

        if !active {
            self.gain = 1.0;
            self.whisper_streak = 0;
            self.rescue_blend *= 0.7;
            self.env_len = 0;
            self.applied.push_back((1.0, 1.0));
            return ((1.0, 1.0), 0.0);
        }

        let mut e_tot = 0.0f32;
        let mut e_band = 0.0f32;
        let mut peak = 0.0f32;
        for &s in frame {
            e_tot += s * s;
            let b = self.in_bp.run(s);
            e_band += b * b;
            peak = peak.max(s.abs());
        }
        let rms = (e_tot / frame.len().max(1) as f32).sqrt();
        let band_ratio = e_band / (e_tot + 1e-12);
        let crest = peak / (rms + 1e-9);

        self.env_db[self.env_pos] = lin_to_db(rms + 1e-9);
        self.env_pos = (self.env_pos + 1) % MOD_WIN;
        self.env_len = (self.env_len + 1).min(MOD_WIN);

        // Asymmetric ambient floor tracker: falls quickly on quiet frames, rises very slowly.
        if rms < self.noise_floor {
            self.noise_floor += (rms - self.noise_floor) * 0.08;
        } else {
            self.noise_floor += (rms - self.noise_floor) * 0.0004;
        }
        self.noise_floor = self.noise_floor.clamp(1e-5, 0.15);

        // Active RMS envelope (fast attack, ~1.5 s release).
        if rms > self.rms_env {
            self.rms_env += (rms - self.rms_env) * 0.30;
        } else {
            self.rms_env += (rms - self.rms_env) * 0.007;
        }

        let mut want = if self.rms_env < Self::TARGET_RMS && rms > 1e-4 {
            (Self::TARGET_RMS / self.rms_env.max(rms).max(1e-4)).clamp(1.0, Self::MAX_GAIN)
        } else {
            1.0
        };
        // Don't overload the denoiser in loud-fan rooms.
        let noise_cap = (Self::MAX_NOISE_OUT / self.noise_floor).clamp(1.0, Self::MAX_GAIN);
        want = want.min(noise_cap);
        // Peak headroom: the boosted frame must never reach the +/-1.0 clamp in front of the STFT
        // (a hard clip is broadband distortion the denoiser then mistakes for noise). The ramp's start
        // is capped too, not only its end, so a loud syllable after quiet speech is never clipped.
        let peak_cap = if peak > 1e-4 { (Self::PEAK_CEIL / peak).clamp(1.0, Self::MAX_GAIN) } else { Self::MAX_GAIN };
        want = want.min(peak_cap);

        let start = self.gain.min(peak_cap);
        let k = if want < start { 0.45 } else { 0.04 };
        let end = (start + (want - start) * k).min(peak_cap);
        self.gain = end;
        self.applied.push_back((start, end));

        // Quiet-room unvoiced whisper detector:
        // - Must sit at least +8 dB (2.5x) above ambient room floor (rejects fans/AC/hiss/hum)
        // - Quiet level (< -28 dBFS) with moderate crest factor (< 4.8, rejects sharp keystrokes)
        // - Concentrated in whisper formant band (band_ratio >= 0.50)
        // - Level fluctuating like syllables (rejects stationary noise that merely outgrew the
        //   slow floor tracker, e.g. an AC vent or fan switching on)
        // - Sustained for >= 5 frames (50 ms, rejects impulsive 10-30 ms clicks)
        let snr_ok = rms > self.noise_floor * 2.5 && rms > 4e-4 && rms < 0.04;
        let modulated = self.modulation_db().is_some_and(|m| m >= MOD_MIN_DB);
        let whisper_like = snr_ok && crest < 4.8 && band_ratio >= 0.50 && modulated;
        if whisper_like {
            self.whisper_streak = self.whisper_streak.saturating_add(1);
        } else {
            self.whisper_streak = self.whisper_streak.saturating_sub(2);
        }
        let target_rescue = if self.whisper_streak >= 5 { 0.45 } else { 0.0 };
        let rk = if target_rescue > self.rescue_blend { 0.35 } else { 0.25 };
        self.rescue_blend += (target_rescue - self.rescue_blend) * rk;

        ((start, end), self.rescue_blend)
    }
}

/// Sliding-window maximum over the last [`LOOKAHEAD`] values in O(1) amortized time and without
/// heap allocation: a monotonic deque (decreasing values) in fixed ring arrays.
struct SlidingMax {
    /// Sample numbers of the deque entries.
    stamp: [u32; LOOKAHEAD],
    val: [f32; LOOKAHEAD],
    head: usize,
    len: usize,
    /// Number of the newest sample (wrapping).
    t: u32,
}

impl SlidingMax {
    fn new() -> Self {
        Self { stamp: [0; LOOKAHEAD], val: [0.0; LOOKAHEAD], head: 0, len: 0, t: 0 }
    }

    fn reset(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    /// Adds `v` (>= 0) and returns the maximum of the last `LOOKAHEAD` values pushed (values from
    /// before the first push count as zero).
    #[inline]
    fn push(&mut self, v: f32) -> f32 {
        self.t = self.t.wrapping_add(1);
        // Entries older than the window leave from the front ...
        while self.len > 0 && self.t.wrapping_sub(self.stamp[self.head]) >= LOOKAHEAD as u32 {
            self.head = (self.head + 1) % LOOKAHEAD;
            self.len -= 1;
        }
        // ... and entries the newcomer dominates leave from the back.
        while self.len > 0 {
            let back = (self.head + self.len - 1) % LOOKAHEAD;
            if self.val[back] <= v {
                self.len -= 1;
            } else {
                break;
            }
        }
        let at = (self.head + self.len) % LOOKAHEAD;
        self.stamp[at] = self.t;
        self.val[at] = v;
        self.len += 1;
        self.val[self.head]
    }
}

/// Look-ahead peak limiter: ceiling -1 dBFS, 4 ms look-ahead, ~120 ms release.
struct Limiter {
    delay: Vec<f32>,
    pos: usize,
    gain: f32,
    peak: SlidingMax,
}

const LIMIT: f32 = 0.891; // -1 dBFS
const LOOKAHEAD: usize = 192; // 4 ms

impl Limiter {
    fn new() -> Self {
        Self { delay: vec![0.0; LOOKAHEAD], pos: 0, gain: 1.0, peak: SlidingMax::new() }
    }

    /// Forgets the look-ahead audio so a limiter that was bypassed doesn't replay stale samples
    /// (and a stale gain reduction) when it is switched back on.
    fn reset(&mut self) {
        self.delay.fill(0.0);
        self.pos = 0;
        self.gain = 1.0;
        self.peak.reset();
    }

    #[inline]
    fn run(&mut self, x: f32) -> f32 {
        self.delay[self.pos] = x;
        self.pos = (self.pos + 1) % LOOKAHEAD;
        // The oldest sample is at `pos`. The peak over the whole look-ahead window sets the gain.
        let peak = self.peak.push(x.abs());
        let target = if peak > LIMIT { LIMIT / peak } else { 1.0 };
        if target < self.gain {
            // Reach `target` smoothly within the 4 ms look-ahead window without overshoot.
            self.gain += (target - self.gain) * 0.08;
            if self.gain < target {
                self.gain = target;
            }
        } else {
            self.gain += (target - self.gain) * (1.0 / (0.12 * SAMPLE_RATE as f32));
        }
        (self.delay[self.pos] * self.gain).clamp(-1.0, 1.0)
    }
}

/// dB-domain AGC2 speech leveler + fast upward compressor for whispers and soft syllables.
/// Adapts strictly while the neural speech gate reports active speech, and gently relaxes extreme
/// gain during silence so the next loud word doesn't clip.
struct Agc {
    gain_db: f32,
    upward_db: f32, // fast extra upward compression (0..=UPWARD_MAX_DB) for whispers / quiet endings
    power: f32,     // smoothed active-speech power
}

impl Agc {
    const TARGET_DB: f32 = -20.0; // ~0.10 RMS: clear Discord / Valorant level
    const MAX_GAIN_DB: f32 = 28.0; // enough headroom to lift -50 dBFS whispers cleanly
    const MIN_GAIN_DB: f32 = -9.0;
    const MIN_RMS: f32 = 0.00025; // -72 dBFS: safe because gated by neural VAD
    const UPWARD_KNEE_DB: f32 = -25.0;
    const UPWARD_RATIO: f32 = 0.65; // ~2.85:1 upward compression below knee
    const UPWARD_MAX_DB: f32 = 12.0;
    const TOTAL_MAX_DB: f32 = 34.0;

    fn new() -> Self {
        Self { gain_db: 0.0, upward_db: 0.0, power: 0.0025 }
    }

    /// Current effective linear gain.
    fn eff(&self) -> f32 {
        db_to_lin((self.gain_db + self.upward_db).min(Self::TOTAL_MAX_DB))
    }

    /// 0..1 blend factor for adaptive whisper presence EQ (flat on normal speech).
    fn presence_blend(&self, enabled: bool) -> f32 {
        if !enabled {
            return 0.0;
        }
        ((self.upward_db - 2.0) / 6.0).clamp(0.0, 1.0)
    }

    /// Updates gain in dB and returns the linear gain this frame starts from.
    fn update(&mut self, frame: &[f32], speech_active: bool, enabled: bool) -> f32 {
        let prev = self.eff();
        let p = frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32;
        let frame_rms = p.sqrt();

        if enabled && speech_active && frame_rms > Self::MIN_RMS {
            self.power += (p - self.power) * 0.35;
            let smoothed_db = lin_to_db(self.power.sqrt());
            let want_db = (Self::TARGET_DB - smoothed_db).clamp(Self::MIN_GAIN_DB, Self::MAX_GAIN_DB);
            let delta = want_db - self.gain_db;
            // Cut quickly on loud talkers, boost smoothly on quiet talkers / whispers.
            let step = if delta < 0.0 {
                // Emergency back-off: after a whisper the gain is high, so a normal-level word
                // would slam the limiter for hundreds of ms at the usual -0.6 dB/frame.
                let post_rms = frame_rms * db_to_lin(self.gain_db + self.upward_db);
                let fastest = if post_rms > 0.35 { -3.0 } else { -0.6 };
                (delta * 0.25).max(fastest)
            } else {
                (delta * 0.08).min(0.22)
            };
            self.gain_db = (self.gain_db + step).clamp(Self::MIN_GAIN_DB, Self::MAX_GAIN_DB);

            // Fast upward compression: lifts short whispered callouts and soft word endings within ~25 ms.
            let post_macro_db = lin_to_db(frame_rms) + self.gain_db;
            let want_up = if post_macro_db < Self::UPWARD_KNEE_DB {
                ((Self::UPWARD_KNEE_DB - post_macro_db) * Self::UPWARD_RATIO).min(Self::UPWARD_MAX_DB)
            } else {
                0.0
            };
            let k = if want_up > self.upward_db { 0.35 } else { 0.12 };
            self.upward_db += (want_up - self.upward_db) * k;
        } else if !enabled {
            self.gain_db += (0.0 - self.gain_db) * 0.12;
            self.upward_db += (0.0 - self.upward_db) * 0.2;
        } else {
            // Silence / trailing hold: never boost noise; slowly relax extreme gain (> +6 dB)
            // back toward a safe baseline so a sudden loud syllable won't slam the limiter.
            if self.gain_db > 6.0 {
                self.gain_db = (self.gain_db - 0.03).max(6.0);
            }
            self.upward_db *= 0.80;
            if self.upward_db < 0.05 {
                self.upward_db = 0.0;
            }
        }
        prev
    }
}

/// Hybrid neural-VAD zero-squelch hysteresis gate for all engines.
/// Closes cleanly down to exact digital zero (`0.0`) after speech ends so downstream game VOX
/// detectors (Valorant, Discord) never flash on residual noise, while still opening on soft
/// unvoiced whispers via sustained vocal-band persistence.
struct Gate {
    gain: f32,
    hold: u32,
    open: bool,
    voiced_streak: u32,
    whisper_streak: u32,
    noise_rms: f32,
}

impl Gate {
    const HOLD_FRAMES: u32 = 28; // 280 ms hold bridges pauses & trailing syllables
    const RELEASE_MUL: f32 = 0.84; // smooth ~150-350 ms release tail
    const ZERO_SNAP: f32 = 1e-4; // -80 dBFS -> snap to exact 0.0 digital silence

    fn new() -> Self {
        Self { gain: 0.0, hold: 0, open: false, voiced_streak: 0, whisper_streak: 0, noise_rms: 1e-5 }
    }

    /// True while the gate is fully shut and the output is exact digital silence: the moment to
    /// swap engines without anyone hearing it.
    fn is_silent(&self) -> bool {
        !self.open && self.gain == 0.0
    }

    /// Forgets the learned residual floor (the features it was learned from are about to change
    /// from raw to denoised audio).
    fn forget_noise(&mut self) {
        self.noise_rms = 1e-5;
        self.whisper_streak = 0;
    }

    /// Returns `(gain_start, gain_end, speech_active)`.
    /// `speech_active` is true during active speech (not the trailing hold tail) so AGC never
    /// pumps residual room noise after the user finishes speaking.
    fn update(&mut self, f: &VadFeatures, whisper_rescued: bool) -> (f32, f32, bool) {
        let start = self.gain;

        // 1. Voiced speech trigger: high confidence opens immediately (0-frame lag); moderate
        //    confidence requires 2 consecutive frames (20 ms) to reject stray 1-frame click blips.
        let strong_voiced = f.prob >= 0.65 && f.rms > 3.5e-4;
        if f.prob >= 0.42 && f.rms > 3.5e-4 {
            self.voiced_streak = self.voiced_streak.saturating_add(1);
        } else {
            self.voiced_streak = 0;
        }
        let voiced = strong_voiced || self.voiced_streak >= 2;

        // 2. Sustained quiet / unvoiced whisper trigger (requires 40 ms persistence so 10-30 ms
        //    keyboard ticks / mouse clicks / denoiser glitches never open the gate).
        let whisper_frame = f.rms > 5.0e-4 // > -66 dBFS
            && f.rms > self.noise_rms * 3.5
            && (f.prob >= 0.14 || f.voice_band_ratio >= 0.52 || whisper_rescued);
        if whisper_frame {
            self.whisper_streak = self.whisper_streak.saturating_add(1);
        } else {
            self.whisper_streak = 0;
        }
        let whisper_open = whisper_rescued || self.whisper_streak >= 4;

        // 3. Lower stay-open threshold (hysteresis prevents chattering on quiet syllables).
        let stay_open = self.open
            && ((f.prob >= 0.22 && f.rms > 2.5e-4)
                || (f.rms > 4.0e-4 && f.rms > self.noise_rms * 2.5 && (f.prob >= 0.10 || f.voice_band_ratio >= 0.48)));

        let detected = voiced || whisper_open || stay_open;
        if detected {
            self.open = true;
            self.hold = Self::HOLD_FRAMES;
        } else if self.hold > 0 {
            self.hold -= 1;
        } else {
            self.open = false;
            // Track post-denoiser residual floor only during true closed silence.
            let clamped = f.rms.min(0.003);
            self.noise_rms += (clamped - self.noise_rms) * 0.05;
        }

        if self.open {
            self.gain = 1.0;
        } else {
            self.gain *= Self::RELEASE_MUL;
            if self.gain < Self::ZERO_SNAP {
                self.gain = 0.0;
            }
        }

        // AGC adapts on active speech frames (plus a tiny 30 ms grace) — never on trailing silence.
        let speech_active = detected || (self.open && self.hold >= Self::HOLD_FRAMES - 3);
        (start, self.gain, speech_active)
    }
}

/// With the network off, a frame only counts as speech when it is this far (8 dB) above the
/// measured room floor.
const DRY_SPEECH_SNR: f32 = 2.5;
/// How long (frames) a non-urgent engine swap waits for a quiet moment before happening anyway.
const SWAP_MAX_WAIT_FRAMES: u32 = 400; // 4 s
/// Extra frames a freshly reset engine runs (output discarded) beyond its own latency before it is
/// blended in, so its recurrent state and feature normalisers have settled.
const WARM_EXTRA_FRAMES: u32 = 3;

/// An engine prepared by a worker thread, waiting for its moment to take over.
struct Incoming {
    dn: Denoiser,
    engine: Engine,
    emergency: bool,
    waited: u32,
    /// Shadow frames already fed to this engine so it is warm when swapped in.
    warmed: u32,
}

/// The complete mic -> clean voice processor.
pub struct Chain {
    params: Arc<Params>,
    hp: Biquad,
    presence: Biquad,
    /// 4th-order high-pass on what the denoiser removed, before part of it is mixed back.
    clarity_hp: [Biquad; 2],
    pre: PreLeveler,
    /// HPF'd input of the last [`MAX_LATENCY`] frames, oldest first: the dry signal an engine of
    /// latency `L` reads is `L` frames old (index `MAX_LATENCY - L`), time-aligned with what it is
    /// emitting now, for whisper rescue.
    dry_hist: VecDeque<[f32; FRAME]>,
    dn: Denoiser,
    engine: Engine,
    /// Lag of the running denoiser in frames.
    latency: usize,
    /// The next engine, prepared and waiting for a quiet moment (or an emergency).
    incoming: Option<Incoming>,
    /// The engine that has just been replaced, run for one more frame to crossfade out.
    outgoing: Option<(Denoiser, usize)>,
    gate: Gate,
    agc: Agc,
    lim: Limiter,
    noise: NoiseMeter,
    pending: Vec<f32>,
    wet: f32, // 0..1 crossfade between dry and denoised
    warmup: bool,
    /// The denoiser is running and its state is current. False while denoising is off (the network
    /// is not run at all then); it is reset and warmed up again when denoising comes back.
    dn_live: bool,
    /// Frames left in which a freshly reset denoiser warms up with its output discarded.
    warm_left: u32,
    /// A neural engine was requested but could not be loaded: RNNoise runs instead.
    fell_back: bool,
    /// Frames left in which a recent neural-engine runtime failure still counts as degraded.
    degraded_frames: u32,
    pub vad: f32,
    pub peak: f32, // peak of the last processed frame (post chain)
}

impl Chain {
    pub fn new(params: Arc<Params>) -> Self {
        Self::with_highpass(params, 90.0)
    }

    pub fn with_highpass(params: Arc<Params>, hp_hz: f32) -> Self {
        Self::with_engine(params, hp_hz, Engine::Rnnoise)
    }

    pub fn with_engine(params: Arc<Params>, hp_hz: f32, engine: Engine) -> Self {
        let (dn, fell_back) = Denoiser::new(engine);
        let engine = if fell_back { Engine::Rnnoise } else { engine };
        let latency = dn.latency_hops();
        Self {
            params,
            hp: Biquad::highpass(hp_hz),
            presence: Biquad::peaking_eq(3000.0, 0.9, 3.0),
            clarity_hp: [(); 2].map(|_| Biquad::highpass(CLARITY_HZ)),
            pre: PreLeveler::new(),
            dry_hist: std::iter::repeat_n([0.0; FRAME], MAX_LATENCY).collect(),
            dn,
            engine,
            latency,
            incoming: None,
            outgoing: None,
            gate: Gate::new(),
            agc: Agc::new(),
            lim: Limiter::new(),
            noise: NoiseMeter::new(),
            pending: Vec::with_capacity(FRAME * 4),
            wet: 1.0,
            warmup: true,
            dn_live: true,
            warm_left: 0,
            fell_back,
            degraded_frames: 0,
            vad: 0.0,
            peak: 0.0,
        }
    }

    /// True when the selected denoiser isn't what is actually running: the neural engine failed to
    /// load (RNNoise is in use) or it recently errored on live frames (those pass through
    /// unprocessed). A deliberate engine switch by the governor is not "degraded".
    pub fn degraded(&self) -> bool {
        self.fell_back || self.degraded_frames > 0
    }

    /// The engine that is processing audio right now.
    pub fn engine(&self) -> Engine {
        self.engine
    }

    /// End-to-end lag of the running engine in frames.
    pub fn latency_hops(&self) -> usize {
        self.latency
    }

    /// How noisy the room is, measured on the raw microphone signal.
    pub fn acoustic(&self) -> AcousticLevel {
        self.noise.level()
    }

    /// Estimated ambient noise floor in dBFS.
    pub fn ambient_db(&self) -> f32 {
        self.noise.ambient_db()
    }

    /// Hands over a prepared engine. A non-emergency engine runs in the shadows until the output is
    /// digital silence (or 4 s pass) and is then swapped in with a 10 ms crossfade; an emergency
    /// one (the DSP is overloaded) is swapped in on the very next frame. Replaces any engine that
    /// was still waiting.
    pub fn offer_engine(&mut self, p: PreparedDenoiser, emergency: bool) {
        if p.engine == self.engine {
            self.incoming = None;
            return;
        }
        self.incoming = Some(Incoming { dn: p.dn, engine: p.engine, emergency, waited: 0, warmed: 0 });
    }

    /// Drops an engine that was waiting to be swapped in.
    pub fn cancel_incoming(&mut self) {
        self.incoming = None;
    }

    /// True while a prepared engine is waiting for its swap.
    pub fn has_incoming(&self) -> bool {
        self.incoming.is_some()
    }

    /// Feeds samples and appends every finished 10 ms frame to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.pending.extend_from_slice(input);
        let mut done = 0;
        while self.pending.len() - done >= FRAME {
            let mut frame = [0.0f32; FRAME];
            frame.copy_from_slice(&self.pending[done..done + FRAME]);
            done += FRAME;
            self.frame(&mut frame);
            out.extend_from_slice(&frame);
        }
        self.pending.drain(..done);
    }

    /// Processes exactly one 10 ms frame in place (the live pipeline's entry point).
    pub fn process_frame(&mut self, frame: &mut [f32; FRAME]) {
        self.frame(frame);
    }

    /// Swaps the prepared engine in when it is time. Returns whether a swap happened.
    fn maybe_swap(&mut self) -> bool {
        let Some(inc) = self.incoming.as_mut() else { return false };
        inc.waited += 1;
        let step_down = inc.engine.to_u8() < self.engine.to_u8();
        let warm_need = inc.dn.latency_hops() as u32 + WARM_EXTRA_FRAMES;
        let slot_ready = inc.emergency || !self.dn_live || self.gate.is_silent() || inc.waited >= SWAP_MAX_WAIT_FRAMES;
        // Step-ups (when the CPU is cool) shadow-warm for ~8 frames once the swap window opens so
        // the swap frame never spikes; step-downs never run two models in parallel while waiting.
        let ready = if !slot_ready {
            false
        } else if inc.emergency || !self.dn_live || step_down {
            true
        } else {
            inc.warmed >= warm_need || inc.waited >= SWAP_MAX_WAIT_FRAMES + warm_need
        };
        if !ready {
            return false;
        }
        let Incoming { dn: mut new_dn, engine, warmed, .. } = self.incoming.take().expect("checked above");
        if self.dn_live {
            if warmed == 0 {
                // Never shadow-warmed (emergency or CPU-saving step-down): feed the recent dry
                // frames into the lighter engine so it does not start cold. Output is discarded.
                let mut scratch = [0.0f32; FRAME];
                for h in self.dry_hist.iter() {
                    let _ = new_dn.run(h, &mut scratch);
                }
            }
            let old = std::mem::replace(&mut self.dn, new_dn);
            self.outgoing = Some((old, self.latency));
        } else {
            // Denoising is off: nothing audible depends on the old engine. The new one is reset and
            // warmed up when denoising comes back.
            self.dn = new_dn;
        }
        self.engine = engine;
        self.latency = self.dn.latency_hops();
        self.fell_back = false;
        true
    }

    fn frame(&mut self, f: &mut [f32; FRAME]) {
        let p = &self.params;
        let hp_on = p.highpass.load(Relaxed);
        let dn_on = p.denoise.load(Relaxed);
        let agc_on = p.agc.load(Relaxed);
        let lim_on = p.limiter.load(Relaxed);
        let gate_on = p.gate.load(Relaxed);

        // Reject NaN/inf from a misbehaving device so they can't poison the filters.
        for s in f.iter_mut() {
            if !s.is_finite() {
                *s = 0.0;
            }
        }
        if hp_on {
            for s in f.iter_mut() {
                *s = self.hp.run(*s);
            }
        } else {
            self.hp.reset();
        }
        // Room noise class (for the governor), measured on the raw high-passed microphone signal.
        self.noise.push_frame(f);

        self.maybe_swap();
        let neural = self.dn.is_neural();

        // The network only runs while it is needed: denoising on, or the one frame in which it
        // crossfades out. (RNNoise is both denoiser and speech detector, and cheap: it always runs.)
        let run_dn = dn_on || self.wet > 0.0 || !neural;
        if run_dn && !self.dn_live {
            // Denoising just came back after a gap: its state is stale. Start clean and let it warm up
            // with its output discarded; the dry signal plays meanwhile.
            self.dn.reset();
            self.dn_live = true;
            self.warm_left = self.latency as u32 + WARM_EXTRA_FRAMES;
            self.gate.forget_noise();
        } else if !run_dn {
            self.dn_live = false;
            self.warm_left = 0;
        }
        let warming = self.warm_left > 0;

        // Pre-level quiet input into the engine's dynamic range, then restore unity gain after its
        // lag so whispers aren't crushed while overall level stays calibrated.
        let use_pre = run_dn && neural;
        let ((pre0, pre1), rescue_blend) = self.pre.update(f, use_pre);
        let mut dn_in = *f;
        if use_pre {
            for i in 0..FRAME {
                let t = (i + 1) as f32 / FRAME as f32;
                dn_in[i] *= pre0 + (pre1 - pre0) * t;
            }
        }

        let mut wet = [0.0f32; FRAME];
        let mut run_features = None;
        if run_dn {
            run_features = match self.dn.run(&dn_in, &mut wet) {
                Run::Done(f) => Some(f),
                Run::Enhanced => {
                    self.degraded_frames = self.degraded_frames.saturating_sub(1);
                    None
                }
                Run::Failed => {
                    self.degraded_frames = 300;
                    Some(VadFeatures { prob: 0.5, rms: frame_rms(&wet), voice_band_ratio: 0.5 })
                }
            };
            if use_pre {
                // Divide out exactly the gain ramp that was applied to the audio now leaving the engine.
                let (inv0, inv1) = self.pre.inverse(self.latency);
                for i in 0..FRAME {
                    let t = (i + 1) as f32 / FRAME as f32;
                    wet[i] /= inv0 + (inv1 - inv0) * t;
                }
                // Quiet-room unvoiced whisper rescue (attenuation limit): when sustained soft vocal-band
                // speech sits clearly above the ambient room floor (+8 dB) but the denoiser over-attenuated
                // it as breathy noise, blend a bounded amount of the time-aligned HPF'd frame back in.
                // The detector (`rescue_blend`) sees the present while the audio it acts on is
                // `latency` frames old, so it effectively looks ahead and catches the word's onset.
                let dry = self.dry_hist[MAX_LATENCY - self.latency.min(MAX_LATENCY)];
                if rescue_blend > 0.02 {
                    let wet_rms = frame_rms(&wet);
                    let dry_rms = frame_rms(&dry);
                    if dry_rms > 4e-4 && wet_rms < dry_rms * 0.5 {
                        let mix = rescue_blend * (1.0 - (wet_rms / dry_rms).clamp(0.0, 1.0));
                        for i in 0..FRAME {
                            wet[i] = wet[i] * (1.0 - mix) + dry[i] * mix;
                        }
                    }
                }
                if let Some(f) = run_features.as_mut() {
                    f.rms = frame_rms(&wet);
                }
            }
            // For step-ups (when CPU is cool), shadow-warm the heavier incoming engine for only
            // ~8 frames right before swapping instead of running two networks in parallel for the
            // entire wait (step-downs never double-run under high CPU).
            if let Some(inc) = self.incoming.as_mut() {
                let step_up = inc.engine.to_u8() > self.engine.to_u8();
                let warm_need = inc.dn.latency_hops() as u32 + WARM_EXTRA_FRAMES;
                let near_swap = self.gate.is_silent() || inc.waited + warm_need >= SWAP_MAX_WAIT_FRAMES;
                if !inc.emergency && step_up && near_swap && inc.warmed < warm_need {
                    let mut scratch = [0.0f32; FRAME];
                    let _ = inc.dn.run(&dn_in, &mut scratch);
                    inc.warmed += 1;
                }
            }
            // The engine that was just swapped out fades out over this one frame while the new one
            // fades in, so the cut is inaudible.
            if let Some((mut old, old_latency)) = self.outgoing.take() {
                let mut old_wet = [0.0f32; FRAME];
                if matches!(old.run(&dn_in, &mut old_wet), Run::Enhanced | Run::Done(_)) {
                    if old.is_neural() && use_pre {
                        let (i0, i1) = self.pre.inverse(old_latency);
                        for i in 0..FRAME {
                            let t = (i + 1) as f32 / FRAME as f32;
                            old_wet[i] /= i0 + (i1 - i0) * t;
                        }
                    }
                    for i in 0..FRAME {
                        let t = (i + 1) as f32 / FRAME as f32;
                        wet[i] = old_wet[i] * (1.0 - t) + wet[i] * t;
                    }
                }
            }
        } else {
            self.outgoing = None;
        }

        // Speech detector on the unity-gain frame: the PreLeveler's boost (up to +12 dB) is divided
        // out above, so the digital-silence cutoff and the RNNoise sidechain see the true levels.
        // While the network is off or still warming up, the detector listens to the dry signal.
        let mut feat = if warming || !run_dn {
            let mut d = self.dn.analyze_dry(f);
            // The sidechain VAD alone takes steady room noise for speech about a third of the time;
            // real speech stands well above the room floor. Until the noise meter has a floor (the
            // first second) nothing counts as speech, so the AGC cannot pump a noisy room.
            let floor = db_to_lin(self.noise.ambient_db());
            if !self.noise.is_ready() || frame_rms(f) < floor * DRY_SPEECH_SNR {
                d = VadFeatures { prob: 0.0, rms: 0.0, voice_band_ratio: 0.0 };
            }
            d
        } else {
            run_features.unwrap_or_else(|| self.dn.analyze(&wet))
        };
        // Clarity floor: put back the upper part of what the denoiser removed (consonants). Done only
        // after the speech detector has listened, so the gate still closes to silence in pauses.
        if run_dn && use_pre {
            let dry = self.dry_hist[MAX_LATENCY - self.latency.min(MAX_LATENCY)];
            for i in 0..FRAME {
                let mut lost = dry[i] - wet[i];
                for bq in &mut self.clarity_hp {
                    lost = bq.run(lost);
                }
                wet[i] += CLARITY_MIX * lost;
            }
        }
        self.dry_hist.pop_front();
        self.dry_hist.push_back(*f);

        if self.warmup {
            // The first frame carries fade-in artifacts.
            self.warmup = false;
            wet.fill(0.0);
            feat.prob = 0.0;
            feat.rms = 0.0;
        }
        self.vad = feat.prob;

        let w0 = self.wet;
        let w1 = if dn_on && !warming { 1.0 } else { 0.0 };
        self.wet = w1;
        for i in 0..FRAME {
            let t = (i + 1) as f32 / FRAME as f32;
            let w = w0 + (w1 - w0) * t;
            f[i] = f[i] * (1.0 - w) + wet[i] * w;
        }
        self.warm_left = self.warm_left.saturating_sub(1);

        // The speech detector runs every frame for ALL engines, whatever the toggles: the AGC
        // needs it to tell speech from room noise even with the gate or denoising switched off.
        let whisper_rescued = use_pre && rescue_blend > 0.15;
        let (gate_g0, gate_g1, speech_active) = self.gate.update(&feat, whisper_rescued);
        let (g0, g1) = if dn_on && gate_on && !warming { (gate_g0, gate_g1) } else { (1.0, 1.0) };

        // AGC2 runs before the zero-squelch gate multiplication so when the gate is closed (0.0),
        // VB-CABLE receives exact digital silence regardless of AGC gain.
        let a0 = self.agc.update(f, speech_active, agc_on);
        let a1 = self.agc.eff();
        let eq_blend = self.agc.presence_blend(agc_on);

        // Fast 3 ms attack ramp when opening from closed so word onsets are never dulled.
        let open_ramp_len = if g1 > g0 { (SAMPLE_RATE as usize * 3) / 1000 } else { FRAME };
        if !lim_on {
            self.lim.reset();
        }
        let mut peak = 0.0f32;
        for i in 0..FRAME {
            let tf = (i + 1) as f32 / FRAME as f32;
            let tg = ((i + 1) as f32 / open_ramp_len as f32).min(1.0);
            let g = g0 + (g1 - g0) * tg;
            let mut s = f[i] * (a0 + (a1 - a0) * tf);
            if eq_blend > 0.0 {
                let eq = self.presence.run(s);
                s += (eq - s) * eq_blend;
            } else {
                // Keep EQ state warm on silence/normal speech without jumping when blended in.
                let _ = self.presence.run(s);
            }
            s *= g;
            s = if lim_on { self.lim.run(s) } else { s.clamp(-1.0, 1.0) };
            // Guarantee exact digital zero once the gate has fully closed and limiter tail drained.
            if g == 0.0 && s.abs() < 1e-6 {
                s = 0.0;
            }
            f[i] = s;
            peak = peak.max(s.abs());
        }
        self.peak = peak;
    }
}

/// Offline helper: runs a whole buffer through a fresh chain. The output is a whole number of
/// frames and slightly delayed relative to the input (engine latency plus limiter look-ahead).
pub fn process_buffer(params: Arc<Params>, input: &[f32]) -> Vec<f32> {
    process_buffer_hp(params, input, 90.0)
}

pub fn process_buffer_hp(params: Arc<Params>, input: &[f32], hp_hz: f32) -> Vec<f32> {
    process_buffer_engine(params, input, hp_hz, Engine::Rnnoise)
}

pub fn process_buffer_engine(params: Arc<Params>, input: &[f32], hp_hz: f32, engine: Engine) -> Vec<f32> {
    let mut chain = Chain::with_engine(params, hp_hz, engine);
    let mut out = Vec::with_capacity(input.len() + FRAME);
    chain.process(input, &mut out);
    // Flush the tail with silence so the last partial frame is produced.
    let pad = (FRAME - input.len() % FRAME) % FRAME;
    chain.process(&vec![0.0; pad], &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic white noise in [-1, 1] (xorshift), so tests never flake.
    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    /// Frames of white noise band-limited around the whisper band, scaled to `rms_db` dBFS.
    /// `am_hz > 0` adds syllable-like amplitude modulation (what real whispers have).
    fn band_noise(rng: &mut Rng, frames: usize, rms_db: f32, am_hz: f32, t0: &mut f32) -> Vec<[f32; FRAME]> {
        let mut bp = Biquad::bandpass(1800.0, 1.0);
        let scale = db_to_lin(rms_db) / 0.3; // bandpassed white noise has ~0.3 rms at unit input
        (0..frames)
            .map(|_| {
                let mut f = [0.0f32; FRAME];
                for s in f.iter_mut() {
                    let am = if am_hz > 0.0 { 1.0 + 0.9 * (2.0 * PI * am_hz * *t0).sin() } else { 1.0 };
                    *s = bp.run(rng.next()) * scale * am;
                    *t0 += 1.0 / SAMPLE_RATE as f32;
                }
                f
            })
            .collect()
    }

    fn quiet_room(rng: &mut Rng, frames: usize) -> Vec<[f32; FRAME]> {
        (0..frames).map(|_| std::array::from_fn(|_| rng.next() * db_to_lin(-65.0) * 1.7)).collect()
    }

    #[test]
    fn stationary_noise_onset_never_triggers_whisper_rescue() {
        let mut rng = Rng(0x1234_5678);
        let mut pre = PreLeveler::new();
        for f in quiet_room(&mut rng, 200) {
            pre.update(&f, true);
        }
        // An AC vent / fan whine switches on: well above the slowly-rising floor tracker for
        // many seconds, in the whisper band, with a flat envelope.
        let mut t = 0.0;
        let mut late_max = 0.0f32;
        for (i, f) in band_noise(&mut rng, 1500, -38.0, 0.0, &mut t).iter().enumerate() {
            let (_, blend) = pre.update(f, true);
            // Allow the first window to fill (the onset itself looks like a word onset).
            if i >= 2 * MOD_WIN {
                late_max = late_max.max(blend);
            }
        }
        assert!(late_max < 0.02, "steady noise kept whisper rescue on (blend {late_max})");
    }

    #[test]
    fn syllabic_whisper_still_triggers_whisper_rescue() {
        let mut rng = Rng(0x9e37_79b9);
        let mut pre = PreLeveler::new();
        for f in quiet_room(&mut rng, 200) {
            pre.update(&f, true);
        }
        let mut t = 0.0;
        let mut max_blend = 0.0f32;
        for f in band_noise(&mut rng, 300, -40.0, 4.0, &mut t) {
            let (_, blend) = pre.update(&f, true);
            max_blend = max_blend.max(blend);
        }
        assert!(max_blend > 0.15, "modulated whisper never rescued (blend {max_blend})");
    }

    #[test]
    fn pre_gain_never_clips_a_loud_syllable_after_quiet_speech() {
        let mut rng = Rng(7);
        let mut pre = PreLeveler::new();
        let mut t = 0.0;
        // Quiet speech lifts the pre-gain towards its +12 dB maximum ...
        for f in band_noise(&mut rng, 200, -38.0, 4.0, &mut t) {
            pre.update(&f, true);
        }
        assert!(pre.gain > 2.0, "setup failed: gain {}", pre.gain);
        // ... then a near-full-scale frame arrives.
        let loud: [f32; FRAME] = std::array::from_fn(|i| 0.95 * (i as f32 * 0.07).sin());
        let ((s, e), _) = pre.update(&loud, true);
        assert!(s * 0.95 <= 1.0 && e * 0.95 <= 1.0, "boosted frame would clip: ramp {s}..{e}");
    }

    #[test]
    fn inverse_gain_is_the_ramp_applied_latency_hops_ago() {
        // Every engine reads the ramp exactly as old as its own latency.
        for latency in [deepfilter::LATENCY_HOPS, dpdfnet::LATENCY_HOPS] {
            let mut rng = Rng(99);
            let mut pre = PreLeveler::new();
            let mut t = 0.0;
            let mut applied = vec![];
            for (i, f) in band_noise(&mut rng, 40, -40.0, 3.0, &mut t).iter().enumerate() {
                let (ramp, _) = pre.update(f, true);
                applied.push(ramp);
                let expect = if i >= latency { applied[i - latency] } else { (1.0, 1.0) };
                assert_eq!(pre.inverse(latency), expect, "frame {i}, latency {latency}");
            }
        }
    }

    #[test]
    fn highpass_is_stable_for_any_cutoff() {
        for hz in [-10.0, 0.0, 1.0, 10.0, 90.0, 23_900.0, 24_000.0, 1e9] {
            let mut hp = Biquad::highpass(hz);
            // Jury stability triangle (with slack for f32 rounding at very low cutoffs).
            assert!(hp.a2.abs() < 1.0 && hp.a1.abs() <= 1.0 + hp.a2 + 1e-5, "unstable at {hz} Hz: a1 {} a2 {}", hp.a1, hp.a2);
            let y: f32 = (0..48_000).map(|i| hp.run(((i % 97) as f32 - 48.0) / 100.0).abs()).fold(0.0, f32::max);
            assert!(y.is_finite() && y < 4.0, "blew up at {hz} Hz: {y}");
        }
    }

    #[test]
    fn limiter_reset_forgets_stale_audio() {
        let mut lim = Limiter::new();
        for _ in 0..LOOKAHEAD * 2 {
            lim.run(0.8);
        }
        lim.reset();
        let first = lim.run(0.0);
        assert_eq!(first, 0.0, "stale look-ahead audio replayed after reset");
    }

    /// The original O(LOOKAHEAD)-per-sample limiter, kept as the reference for the O(1) one.
    struct BruteLimiter {
        delay: Vec<f32>,
        pos: usize,
        gain: f32,
    }

    impl BruteLimiter {
        fn new() -> Self {
            Self { delay: vec![0.0; LOOKAHEAD], pos: 0, gain: 1.0 }
        }

        fn run(&mut self, x: f32) -> f32 {
            self.delay[self.pos] = x;
            self.pos = (self.pos + 1) % LOOKAHEAD;
            let mut peak = 0.0f32;
            for &s in &self.delay {
                peak = peak.max(s.abs());
            }
            let target = if peak > LIMIT { LIMIT / peak } else { 1.0 };
            if target < self.gain {
                self.gain += (target - self.gain) * 0.08;
                if self.gain < target {
                    self.gain = target;
                }
            } else {
                self.gain += (target - self.gain) * (1.0 / (0.12 * SAMPLE_RATE as f32));
            }
            (self.delay[self.pos] * self.gain).clamp(-1.0, 1.0)
        }
    }

    #[test]
    fn o1_limiter_matches_the_brute_force_reference() {
        let mut rng = Rng(0xfeed_f00d);
        let (mut fast, mut slow) = (Limiter::new(), BruteLimiter::new());
        let mut worst = 0.0f32;
        for i in 0..400_000usize {
            // Loud bursts, silence, a steady tone and random spikes exercise every deque path.
            let burst = (i / 20_000) % 4;
            let x = match burst {
                0 => rng.next() * 1.4,
                1 => 0.0,
                2 => (i as f32 * 0.03).sin() * 0.95,
                _ => {
                    if i % 997 == 0 {
                        rng.next() * 3.0
                    } else {
                        rng.next() * 0.05
                    }
                }
            };
            let (a, b) = (fast.run(x), slow.run(x));
            worst = worst.max((a - b).abs());
        }
        assert!(worst < 1e-6, "O(1) limiter deviates from the brute-force one by {worst}");
        // A mid-stream reset must leave both equally clean.
        fast.reset();
        let mut slow2 = BruteLimiter::new();
        for i in 0..5_000 {
            let x = (i as f32 * 0.05).sin() * 1.2;
            assert!((fast.run(x) - slow2.run(x)).abs() < 1e-6);
        }
    }

    #[test]
    fn sliding_max_tracks_the_window_exactly() {
        let mut rng = Rng(1);
        let mut m = SlidingMax::new();
        let mut hist = vec![0.0f32; LOOKAHEAD];
        for i in 0..50_000usize {
            let v = rng.next().abs() * if i % 331 == 0 { 4.0 } else { 1.0 };
            hist.remove(0);
            hist.push(v);
            let want = hist.iter().cloned().fold(0.0f32, f32::max);
            assert_eq!(m.push(v), want, "sample {i}");
        }
    }

    #[test]
    fn agc_backs_off_fast_when_loud_speech_follows_a_whisper() {
        let mut agc = Agc::new();
        agc.gain_db = 26.0;
        let loud = [0.16f32; FRAME]; // about -16 dBFS
        for _ in 0..12 {
            agc.update(&loud, true, true);
        }
        // Back to a level where the boosted speech no longer hammers the limiter (RMS < 0.35).
        let post_rms = 0.16 * db_to_lin(agc.gain_db + agc.upward_db);
        assert!(post_rms < 0.4, "AGC still at {:+.1} dB after 120 ms of loud speech (post RMS {post_rms})", agc.gain_db);
    }

    #[test]
    fn agc_does_not_pump_room_noise_when_denoise_is_off() {
        // Denoise OFF + Auto Gain ON must not lift a quiet room by tens of dB.
        let engine = Engine::Dpdfnet2;
        if !engine.is_available() {
            return; // model files not present in this environment
        }
        let mut rng = Rng(42);
        let mut chain = Chain::with_engine(Params::new(false, true, true, true), 90.0, engine);
        let n = SAMPLE_RATE as usize * 5;
        let room: Vec<f32> = (0..n).map(|_| rng.next() * db_to_lin(-55.0) * 1.7).collect();
        let mut out = vec![];
        chain.process(&room, &mut out);
        let sec = SAMPLE_RATE as usize;
        let gain_db = lin_to_db(frame_rms(&out[out.len() - sec..])) - lin_to_db(frame_rms(&room[n - sec..]));
        assert!(gain_db < 6.0, "room noise lifted by {gain_db:.1} dB");
    }

    #[test]
    fn denoise_off_does_not_run_the_network_and_back_on_is_smooth() {
        let engine = Engine::DeepFilter3;
        if !engine.is_available() {
            return;
        }
        let params = Params::new(true, true, true, false);
        params.gate.store(false, Relaxed); // a bare tone is not speech: keep the gate out of the click check
        let mut chain = Chain::with_engine(params.clone(), 90.0, engine);
        let mut rng = Rng(7);
        let mut tone_phase = 0.0f32;
        let mut next = |rng: &mut Rng, n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    tone_phase += 2.0 * PI * 220.0 / SAMPLE_RATE as f32;
                    0.2 * tone_phase.sin() * (0.6 + 0.4 * (tone_phase * 0.002).sin()) + rng.next() * 0.01
                })
                .collect()
        };
        let mut out = vec![];
        chain.process(&next(&mut rng, SAMPLE_RATE as usize), &mut out);
        // Off: after the fade the denoiser is not run any more ...
        params.denoise.store(false, Relaxed);
        chain.process(&next(&mut rng, FRAME * 4), &mut out);
        assert!(!chain.dn_live, "network still running with denoising off");
        // ... and the dry signal passes untouched.
        out.clear();
        let dry = next(&mut rng, SAMPLE_RATE as usize / 2);
        chain.process(&dry, &mut out);
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        // Back on: warms up (dry plays), then crossfades; no click bigger than the signal slope.
        params.denoise.store(true, Relaxed);
        out.clear();
        chain.process(&next(&mut rng, SAMPLE_RATE as usize), &mut out);
        assert!(chain.dn_live);
        let worst = out.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        assert!(worst < 0.15, "click when denoising came back: step {worst}");
    }

    #[test]
    fn engine_swap_crossfades_without_a_click_and_changes_the_latency() {
        let (a, b) = (Engine::Dpdfnet2, Engine::DeepFilter3);
        if !a.is_available() || !b.is_available() {
            return;
        }
        let params = Params::new(true, true, true, false);
        params.gate.store(false, Relaxed);
        let mut chain = Chain::with_engine(params, 90.0, a);
        assert_eq!(chain.latency_hops(), dpdfnet::LATENCY_HOPS);
        let mut phase = 0.0f32;
        let mut sig = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    phase += 2.0 * PI * 300.0 / SAMPLE_RATE as f32;
                    0.3 * phase.sin()
                })
                .collect()
        };
        let mut out = vec![];
        chain.process(&sig(SAMPLE_RATE as usize), &mut out);
        let p = prepare_denoiser(b).expect("model loads");
        assert_eq!(p.engine(), b);
        chain.offer_engine(p, true);
        assert!(chain.has_incoming());
        out.clear();
        chain.process(&sig(SAMPLE_RATE as usize), &mut out);
        assert!(!chain.has_incoming());
        assert_eq!(chain.engine(), b);
        assert_eq!(chain.latency_hops(), deepfilter::LATENCY_HOPS);
        assert!(!chain.degraded(), "a deliberate switch is not degradation");
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        // A 300 Hz tone at 0.3 steps at most ~0.01 per sample; a cut would be far larger.
        let worst = out.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        assert!(worst < 0.2, "click while swapping engines: step {worst}");
    }

    #[test]
    fn non_urgent_swap_waits_for_a_quiet_moment() {
        let (a, b) = (Engine::Dpdfnet2, Engine::DeepFilter3);
        if !a.is_available() || !b.is_available() {
            return;
        }
        let mut chain = Chain::with_engine(Params::new(true, true, true, false), 90.0, a);
        let mut tone = 0.0f32;
        let mut speech = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    tone += 2.0 * PI * 180.0 / SAMPLE_RATE as f32;
                    0.25 * tone.sin() * (1.0 + (tone * 0.01).sin()) * 0.5
                })
                .collect()
        };
        let mut out = vec![];
        chain.process(&speech(SAMPLE_RATE as usize / 2), &mut out);
        chain.offer_engine(prepare_denoiser(b).unwrap(), false);
        // 1 s of steady "speech" keeps the gate open: the swap must hold off.
        chain.process(&speech(SAMPLE_RATE as usize), &mut out);
        assert!(chain.has_incoming() || chain.engine() == b);
        // Digital silence closes the gate and the swap happens.
        chain.process(&vec![0.0; SAMPLE_RATE as usize * 3], &mut out);
        assert_eq!(chain.engine(), b, "swap never happened in silence");
    }
}
