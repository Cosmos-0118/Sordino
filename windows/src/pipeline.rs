//! Live audio pipeline: physical mic (WASAPI capture) -> DSP thread -> ring buffer -> virtual cable
//! playback endpoint (WASAPI render).
//!
//! Three threads, so a slow neural-network frame can never make WASAPI drop microphone audio:
//! * `sordino-capture` only drains WASAPI (generous 100 ms buffer), downmixes and queues raw mono
//!   audio; it never allocates in its hot loop and never runs the model.
//! * `sordino-dsp` pulls queued audio, runs the [`Chain`] and writes the ring buffer.
//! * `sordino-render` pulls from the ring buffer into the virtual cable.
//!
//! Feedback guard (mirrors the macOS app): the output endpoint is resolved by its stable ID and must
//! be a virtual cable. If it can't be opened, or the mic is itself a virtual cable, nothing starts —
//! processed audio is never sent to a real speaker, and the pipeline never falls back to the default
//! playback device.

use crate::devices::is_virtual_name;
use crate::dsp::{self, Chain, Params, SAMPLE_RATE};
use crate::ring::RingBuffer;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Relaxed, Release}};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use wasapi::{AudioClient, DeviceEnumerator, Direction, EventCallbacks, EventRegistration, Role, SampleType, StreamMode, WaveFormat};

pub struct Config {
    /// Endpoint ID of the microphone; `None` uses the default recording device.
    pub input_id: Option<String>,
    /// Endpoint ID of the virtual cable playback side (required).
    pub output_id: String,
    pub params: Arc<Params>,
    pub engine: dsp::Engine,
    /// Test hook: feed this audio (48 kHz mono) instead of capturing a microphone.
    pub source_samples: Option<Arc<Vec<f32>>>,
}

/// Most raw (pre-DSP) audio kept between capture and the DSP thread. If the DSP thread stalls the
/// oldest audio is dropped instead of letting a backlog snowball into latency.
const RAW_MAX_MS: usize = 120;
/// Capture buffer: draining on every event adds no latency in WASAPI shared mode, while a deep
/// buffer rides out 20-50 ms game / DPC spikes without kernel-side drops.
const CAPTURE_BUFFER_HNS: i64 = 1_000_000;
/// A DSP frame (10 ms of audio) that takes longer than this is counted as slow.
const SLOW_FRAME_US: u32 = 8_000;
/// Block length when waiting on a WASAPI event or the DSP queue; bounds shutdown latency.
const WAIT_MS: u32 = 100;
/// Audio quieter than this peak (about -60 dBFS) counts as "the user is silent".
const QUIET_PEAK: f32 = 1e-3;

/// Bounded single-producer/single-consumer queue of raw mono samples.
struct RawQueue {
    q: Mutex<VecDeque<f32>>,
    cv: Condvar,
    cap: usize,
    /// Times the queue overflowed and the oldest audio was discarded.
    dropped: AtomicU64,
}

impl RawQueue {
    fn new(sample_rate: u32) -> Self {
        let cap = sample_rate as usize * RAW_MAX_MS / 1000;
        // Room for a full WASAPI burst on top of the cap so `push` never reallocates.
        Self { q: Mutex::new(VecDeque::with_capacity(cap + sample_rate as usize / 4)), cv: Condvar::new(), cap, dropped: AtomicU64::new(0) }
    }

    fn push(&self, data: &[f32]) {
        {
            let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
            q.extend(data.iter().copied());
            if q.len() > self.cap {
                let excess = q.len() - self.cap;
                q.drain(..excess);
                self.dropped.fetch_add(1, Relaxed);
            }
        }
        self.cv.notify_one();
    }

    /// Moves everything queued into `out` (appending). Waits up to `timeout` for audio; returns
    /// whether anything was received.
    fn pop_all(&self, out: &mut Vec<f32>, timeout: Duration, stop: &AtomicBool) -> bool {
        let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if q.is_empty() && !stop.load(Relaxed) {
            q = self.cv.wait_timeout_while(q, timeout, |q| q.is_empty() && !stop.load(Relaxed)).unwrap_or_else(|e| e.into_inner()).0;
        }
        if q.is_empty() {
            return false;
        }
        out.extend(q.drain(..));
        true
    }

    fn wake(&self) {
        self.cv.notify_all();
    }
}

pub struct Shared {
    epoch: Instant,
    peak_bits: AtomicU32,
    stop: AtomicBool,
    /// Set once the first processed audio has been written to the virtual mic.
    flowing: AtomicBool,
    error: Mutex<Option<String>>,
    ring: RingBuffer,
    raw: RawQueue,
    /// WASAPI capture buffers flagged `DATA_DISCONTINUITY` (audio lost between reads).
    discontinuities: AtomicU64,
    /// When capture last delivered audio, in ms since `epoch`.
    last_capture_ms: AtomicU64,
    /// When the output was last above [`QUIET_PEAK`], in ms since `epoch`.
    last_loud_ms: AtomicU64,
    /// Smoothed DSP time per 10 ms frame, in microseconds.
    dsp_frame_us: AtomicU32,
    /// DSP frames that took longer than [`SLOW_FRAME_US`].
    dsp_slow_frames: AtomicU64,
    /// The selected denoiser is not what is actually running.
    engine_degraded: AtomicBool,
}

impl Shared {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
            peak_bits: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            flowing: AtomicBool::new(false),
            error: Mutex::new(None),
            ring: RingBuffer::new(SAMPLE_RATE),
            raw: RawQueue::new(SAMPLE_RATE),
            discontinuities: AtomicU64::new(0),
            last_capture_ms: AtomicU64::new(0),
            last_loud_ms: AtomicU64::new(0),
            dsp_frame_us: AtomicU32::new(0),
            dsp_slow_frames: AtomicU64::new(0),
            engine_degraded: AtomicBool::new(false),
        }
    }

    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    fn request_stop(&self) {
        self.stop.store(true, Relaxed);
        self.raw.wake();
    }

    fn set_error(&self, msg: String) {
        let mut e = self.error.lock().unwrap_or_else(|e| e.into_inner());
        if e.is_none() {
            *e = Some(msg);
        }
        drop(e);
        self.request_stop();
    }

    /// Publishes a chunk the DSP just produced: ring buffer, level meter and health counters.
    fn publish(&self, processed: &[f32], degraded: bool, frames: usize, elapsed: Duration) {
        let peak = processed.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        // Exact digital silence (closed gate) lets the ring re-centre its latency click-free.
        self.ring.write_with_silence(processed, peak == 0.0);
        bump_peak(self, peak);
        if peak >= QUIET_PEAK {
            self.last_loud_ms.store(self.now_ms(), Relaxed);
        }
        self.engine_degraded.store(degraded, Relaxed);
        if frames > 0 {
            let per_frame = (elapsed.as_micros() / frames as u128).min(u32::MAX as u128) as u32;
            let prev = self.dsp_frame_us.load(Relaxed);
            self.dsp_frame_us.store(prev + (per_frame.saturating_sub(prev) >> 3) - (prev.saturating_sub(per_frame) >> 3), Relaxed);
            if per_frame > SLOW_FRAME_US {
                self.dsp_slow_frames.fetch_add(1, Relaxed);
            }
        }
        self.flowing.store(true, Release);
    }
}

pub struct Pipeline {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    started: Instant,
}

impl Pipeline {
    /// Opens both endpoints and starts the audio threads. Blocks briefly while they initialise.
    pub fn start(cfg: Config) -> Result<Pipeline, String> {
        if cfg.output_id.is_empty() {
            return Err("No virtual mic found. Install VB-CABLE from vb-audio.com/Cable".into());
        }
        let shared = Arc::new(Shared::new());
        let (tx, rx) = mpsc::channel::<Result<(), String>>();
        let mut threads = vec![];

        // Render first: if the virtual mic can't be opened we never touch the microphone.
        {
            let (sh, tx, id) = (shared.clone(), tx.clone(), cfg.output_id.clone());
            threads.push(thread::Builder::new().name("sordino-render".into()).spawn(move || render_thread(sh, id, tx)).unwrap());
        }
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(abort(shared, threads, e)),
            Err(_) => return Err(abort(shared, threads, "Timed out opening the virtual mic".into())),
        }

        // The DSP thread loads the neural model before the mic is opened; right after a reboot
        // (cold disk, busy CPU) that can take several seconds.
        {
            let (sh, tx) = (shared.clone(), tx.clone());
            let (params, src, engine) = (cfg.params.clone(), cfg.source_samples.clone(), cfg.engine);
            threads.push(
                thread::Builder::new()
                    .name("sordino-dsp".into())
                    .spawn(move || match src {
                        Some(samples) => file_source_thread(sh, samples, params, engine, tx),
                        None => dsp_thread(sh, params, engine, tx),
                    })
                    .unwrap(),
            );
        }
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(abort(shared, threads, e)),
            Err(_) => return Err(abort(shared, threads, "Timed out loading the voice engine".into())),
        }

        if cfg.source_samples.is_none() {
            let (sh, tx, input) = (shared.clone(), tx.clone(), cfg.input_id.clone());
            threads.push(thread::Builder::new().name("sordino-capture".into()).spawn(move || capture_thread(sh, input, tx)).unwrap());
            match rx.recv_timeout(Duration::from_secs(15)) {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(abort(shared, threads, e)),
                Err(_) => return Err(abort(shared, threads, "Timed out opening the microphone".into())),
            }
        }
        Ok(Pipeline { shared, threads, started: Instant::now() })
    }

    /// Output peak since the last call (0..1), for the level meter.
    pub fn take_peak(&self) -> f32 {
        f32::from_bits(self.shared.peak_bits.swap(0, Relaxed))
    }

    /// Set once a device disappears or a stream fails; the owner should stop and rebuild.
    pub fn error(&self) -> Option<String> {
        if let Some(e) = self.shared.error.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return Some(e);
        }
        // An audio thread that died (panic) without reporting would leave a silent virtual mic.
        if !self.shared.stop.load(Relaxed) && self.threads.iter().any(|t| t.is_finished()) {
            return Some("Audio thread stopped unexpectedly".into());
        }
        None
    }

    /// True once cleaned audio is actually reaching the virtual mic (model loaded, mic streaming).
    pub fn is_flowing(&self) -> bool {
        self.shared.flowing.load(Relaxed)
    }

    /// Smoothed audio queued between DSP and the virtual mic, in ms (the buffer's latency).
    pub fn ring_fill_ms(&self) -> f32 {
        self.shared.ring.fill_ms()
    }

    /// (underruns, overflows) of the DSP->render ring buffer.
    pub fn ring_stats(&self) -> (u64, u64) {
        self.shared.ring.stats()
    }

    /// WASAPI capture discontinuities (audio the driver lost between reads).
    pub fn discontinuities(&self) -> u64 {
        self.shared.discontinuities.load(Relaxed)
    }

    /// Every kind of audible glitch so far: underruns, overflows, capture discontinuities and raw
    /// audio dropped because the DSP thread fell behind. The watchdog watches its growth rate.
    pub fn glitch_count(&self) -> u64 {
        let (u, o) = self.ring_stats();
        u + o + self.discontinuities() + self.shared.raw.dropped.load(Relaxed)
    }

    /// Time since the microphone last delivered audio.
    pub fn last_capture_age(&self) -> Duration {
        Duration::from_millis(self.shared.now_ms().saturating_sub(self.shared.last_capture_ms.load(Relaxed)))
    }

    /// Time since the virtual mic last asked for audio.
    pub fn last_render_age(&self) -> Duration {
        Duration::from_millis(self.shared.ring.read_age_ms())
    }

    /// Time since the DSP thread last produced audio.
    pub fn last_dsp_age(&self) -> Duration {
        Duration::from_millis(self.shared.ring.write_age_ms())
    }

    /// How long the output has been continuously (near) silent.
    pub fn silent_for(&self) -> Duration {
        Duration::from_millis(self.shared.now_ms().saturating_sub(self.shared.last_loud_ms.load(Relaxed)))
    }

    /// How long this pipeline has been running.
    pub fn uptime(&self) -> Duration {
        self.started.elapsed()
    }

    /// True when the selected denoiser isn't what is actually running (model missing or failing).
    pub fn engine_degraded(&self) -> bool {
        self.shared.engine_degraded.load(Relaxed)
    }

    /// (smoothed microseconds per 10 ms DSP frame, frames that overran their budget).
    pub fn dsp_timing(&self) -> (u32, u64) {
        (self.shared.dsp_frame_us.load(Relaxed), self.shared.dsp_slow_frames.load(Relaxed))
    }

    pub fn stop(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.shared.request_stop();
        join_bounded(self.threads.drain(..).collect(), Duration::from_secs(3));
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Joins the threads, but never waits longer than `limit` in total: a thread stuck inside a
/// driver call is detached instead of freezing the caller (the UI thread).
fn join_bounded(threads: Vec<JoinHandle<()>>, limit: Duration) {
    let deadline = Instant::now() + limit;
    for t in threads {
        while !t.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        if t.is_finished() {
            let _ = t.join();
        } else {
            log::warn!("audio thread {:?} did not stop in time; detaching it", t.thread().name());
        }
    }
}

fn abort(shared: Arc<Shared>, threads: Vec<JoinHandle<()>>, msg: String) -> String {
    shared.request_stop();
    join_bounded(threads, Duration::from_secs(3));
    msg
}

fn f32_from_bytes(bytes: &[u8], out: &mut Vec<f32>) {
    out.clear();
    out.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
}

/// Flushes x86 subnormal (denormal) floats to zero on this thread so silent/quiet passages don't
/// trigger 10x CPU spikes inside GRU / biquad IIR filters while gaming.
fn enable_ftz_daz() {
    #[cfg(target_arch = "x86_64")]
    #[allow(deprecated)]
    unsafe {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        // Bit 15 = FTZ (Flush-To-Zero), Bit 6 = DAZ (Denormals-Are-Zero).
        _mm_setcsr(_mm_getcsr() | 0x8040);
    }
}

/// Elevates an audio worker thread via Windows MMCSS ("Pro Audio") so heavy game loads don't
/// preempt capture/render and cause buffer underruns.
struct ProAudioGuard(Option<windows::Win32::Foundation::HANDLE>);

impl ProAudioGuard {
    fn enter() -> Self {
        use windows::core::w;
        use windows::Win32::System::Threading::{AvSetMmThreadCharacteristicsW, AvSetMmThreadPriority, AVRT_PRIORITY_HIGH};
        let mut idx = 0u32;
        let h = unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut idx) }.ok();
        if let Some(h) = h {
            // The task class alone leaves the thread at normal priority within it; a game's worker
            // threads then still win the CPU and the audio threads fall behind.
            let _ = unsafe { AvSetMmThreadPriority(h, AVRT_PRIORITY_HIGH) };
        }
        Self(h)
    }
}

impl Drop for ProAudioGuard {
    fn drop(&mut self) {
        if let Some(h) = self.0.take() {
            unsafe {
                let _ = windows::Win32::System::Threading::AvRevertMmThreadCharacteristics(h);
            }
        }
    }
}

/// Downmixes multi-channel WASAPI capture without throwing away 6 dB on 1-mic / 2-ch interfaces.
/// If one channel dominates (e.g. mono XLR/USB mic on Ch 1, dead Ch 2), smoothly selects the
/// active channel at unity gain; otherwise averages balanced channels.
struct Downmixer {
    channels: usize,
    power: Vec<f32>,
    weights: Vec<f32>,
}

impl Downmixer {
    fn new(channels: usize) -> Self {
        let ch = channels.max(1);
        Self { channels: ch, power: vec![0.0; ch], weights: vec![1.0 / ch as f32; ch] }
    }

    fn mix(&mut self, bytes: &[u8], out: &mut Vec<f32>) {
        if self.channels == 1 {
            f32_from_bytes(bytes, out);
            return;
        }
        let ch = self.channels;
        let stride = ch * 4;
        let frames = bytes.len() / stride;
        out.clear();
        out.reserve(frames);

        // Estimate per-channel energy over this packet.
        let mut pkt_e = [0.0f32; 8];
        let use_ch = ch.min(8);
        for f in 0..frames {
            let base = f * stride;
            for c in 0..use_ch {
                let o = base + c * 4;
                let s = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                if s.is_finite() {
                    pkt_e[c] += s * s;
                }
            }
        }
        if frames > 0 {
            for c in 0..use_ch {
                let mean = pkt_e[c] / frames as f32;
                self.power[c] += (mean - self.power[c]) * 0.05;
            }
        }

        // If one channel is >12 dB (16x power) louder than the rest, pick it at unity (+6 dB win).
        let (mut best_c, mut best_p) = (0usize, 0.0f32);
        let mut sum_p = 0.0f32;
        for c in 0..use_ch {
            sum_p += self.power[c];
            if self.power[c] > best_p {
                best_p = self.power[c];
                best_c = c;
            }
        }
        let others = (sum_p - best_p).max(0.0);
        let solo = best_p > 1e-10 && best_p > others * 16.0;

        let mut target = [0.0f32; 8];
        if solo {
            target[best_c] = 1.0;
        } else {
            let w = 1.0 / use_ch as f32;
            for c in 0..use_ch {
                target[c] = w;
            }
        }
        for c in 0..use_ch {
            self.weights[c] += (target[c] - self.weights[c]) * 0.1;
        }

        for f in 0..frames {
            let base = f * stride;
            let mut acc = 0.0f32;
            for c in 0..use_ch {
                let o = base + c * 4;
                let s = f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                // A dead channel's NaN/Inf must not leak in even at weight 0 (NaN * 0.0 is NaN).
                if s.is_finite() {
                    acc += s * self.weights[c];
                }
            }
            out.push(acc);
        }
    }
}

// ---------------------------------------------------------------- render (virtual mic)

/// Reports a session that WASAPI tore down under us (device removed, format changed, the audio
/// service restarted, exclusive-mode takeover) so the owner rebuilds instead of hanging or playing
/// garbage. The registration must outlive the stream and is dropped before the client.
fn watch_session(client: &AudioClient, shared: &Arc<Shared>, what: &'static str) -> Option<EventRegistration> {
    let control = client.get_audiosessioncontrol().ok()?;
    let mut callbacks = EventCallbacks::new();
    let sh = shared.clone();
    callbacks.set_disconnected_callback(move |reason| {
        sh.set_error(format!("{what} was disconnected by Windows ({reason:?})"));
    });
    control.register_session_notification(callbacks).ok()
}

fn render_thread(shared: Arc<Shared>, id: String, ready: mpsc::Sender<Result<(), String>>) {
    let _ = wasapi::initialize_mta();
    enable_ftz_daz();
    let _mmcss = ProAudioGuard::enter();
    let result = (|| -> Result<_, String> {
        let en = DeviceEnumerator::new().map_err(|e| format!("Audio system unavailable: {e}"))?;
        let dev = en.get_device(&id).map_err(|_| "The virtual mic is no longer available. Is VB-CABLE installed?".to_string())?;
        if dev.get_direction() != Direction::Render {
            return Err("Output must be a playback device".into());
        }
        let name = dev.get_friendlyname().unwrap_or_default();
        if !is_virtual_name(&name) {
            return Err(format!("\"{name}\" is a real playback device. Sordino only plays to a virtual mic, to avoid feedback."));
        }
        let mut client = dev.get_iaudioclient().map_err(|e| format!("Couldn't open the virtual mic: {e}"))?;
        // Follow the endpoint's own channel count (stereo CABLE, 16-channel CABLE, ...).
        let ch = client.get_mixformat().map(|f| (f.get_nchannels() as usize).clamp(1, 8)).unwrap_or(2);
        // `autoconvert` makes WASAPI add Microsoft's resampler/channel mixer (SRC_DEFAULT_QUALITY)
        // if the endpoint's native format differs from ours.
        let fmt = WaveFormat::new(32, 32, SampleType::Float, SAMPLE_RATE as usize, ch, None);
        let (period, _) = client.get_device_period().map_err(|e| e.to_string())?;
        client
            .initialize_client(&fmt, Direction::Render, StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: period.max(200_000) }, None)
            .map_err(|e| format!("Couldn't route audio to the virtual mic: {e}"))?;
        let event = client.set_get_eventhandle().map_err(|e| e.to_string())?;
        let render = client.get_audiorenderclient().map_err(|e| e.to_string())?;
        let session = watch_session(&client, &shared, "The virtual mic");
        // Prefill with silence so playback starts with a full buffer.
        let frames = client.get_available_space_in_frames().map_err(|e| e.to_string())? as usize;
        render.write_to_device(&vec![0u8; frames * 4 * ch], None).map_err(|e| e.to_string())?;
        client.start_stream().map_err(|e| e.to_string())?;
        Ok((client, event, render, ch, session))
    })();

    let (client, event, render, ch, _session) = match result {
        Ok(v) => {
            let _ = ready.send(Ok(()));
            v
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };

    let mut mono: Vec<f32> = Vec::with_capacity(4096);
    let mut bytes: Vec<u8> = Vec::with_capacity(4096 * 4 * ch);
    while !shared.stop.load(Relaxed) {
        if event.wait_for_event(WAIT_MS).is_err() {
            continue; // timeout: nothing to do, re-check the stop flag
        }
        let frames = match client.get_available_space_in_frames() {
            Ok(n) => n as usize,
            Err(e) => {
                shared.set_error(format!("Virtual mic stopped: {e}"));
                break;
            }
        };
        if frames == 0 {
            continue;
        }
        mono.resize(frames, 0.0);
        shared.ring.read(&mut mono);
        bytes.clear();
        for s in &mono {
            let b = s.to_le_bytes();
            for _ in 0..ch {
                bytes.extend_from_slice(&b);
            }
        }
        if let Err(e) = render.write_to_device(&bytes, None) {
            shared.set_error(format!("Virtual mic stopped: {e}"));
            break;
        }
    }
    let _ = client.stop_stream();
}

// ---------------------------------------------------------------- capture (physical mic)

/// Drains the microphone and queues raw mono audio. Deliberately does nothing else: no model, no
/// allocation in the loop, so WASAPI is read promptly whatever the CPU is doing.
fn capture_thread(shared: Arc<Shared>, input: Option<String>, ready: mpsc::Sender<Result<(), String>>) {
    let _ = wasapi::initialize_mta();
    enable_ftz_daz();
    let _mmcss = ProAudioGuard::enter();
    let result = (|| -> Result<_, String> {
        let en = DeviceEnumerator::new().map_err(|e| format!("Audio system unavailable: {e}"))?;
        let dev = match &input {
            Some(id) => en.get_device(id).map_err(|_| "The selected microphone is not available".to_string())?,
            None => en.get_default_device_for_role(Direction::Capture, Role::Console).map_err(|_| "No microphone found".to_string())?,
        };
        if dev.get_direction() != Direction::Capture {
            return Err("Input must be a recording device".into());
        }
        let name = dev.get_friendlyname().unwrap_or_default();
        if is_virtual_name(&name) {
            return Err(format!("\"{name}\" is a virtual mic. Pick your real microphone in Sordino."));
        }
        let mut client = dev.get_iaudioclient().map_err(|e| format!("Couldn't open the microphone: {e}"))?;
        // Preserve native channel count (up to 8) so 1-mic / 2-ch USB/XLR interfaces don't lose 6 dB
        // to Windows' blind (L+R)/2 mono downmix.
        let ch = client.get_mixformat().map(|f| (f.get_nchannels() as usize).clamp(1, 8)).unwrap_or(1);
        let fmt = WaveFormat::new(32, 32, SampleType::Float, SAMPLE_RATE as usize, ch, None);
        let (period, _) = client.get_device_period().map_err(|e| e.to_string())?;
        client
            .initialize_client(&fmt, Direction::Capture, StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: period.max(CAPTURE_BUFFER_HNS) }, None)
            .map_err(|e| format!("Couldn't open the microphone (is it in use or blocked by Windows privacy settings?): {e}"))?;
        let event = client.set_get_eventhandle().map_err(|e| e.to_string())?;
        let cap = client.get_audiocaptureclient().map_err(|e| e.to_string())?;
        let session = watch_session(&client, &shared, "The microphone");
        client.start_stream().map_err(|e| e.to_string())?;
        Ok((client, event, cap, ch, session))
    })();

    let (client, event, cap, ch, _session) = match result {
        Ok(v) => {
            let _ = ready.send(Ok(()));
            v
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };

    let mut downmix = Downmixer::new(ch);
    let mut raw: Vec<u8> = vec![0; 48_000 * 4 * ch]; // up to 1 s per read
    let mut samples: Vec<f32> = Vec::with_capacity(48_000);
    // WASAPI flags the very first buffer of a stream as a discontinuity; that isn't a glitch.
    let mut first = true;
    while !shared.stop.load(Relaxed) {
        if event.wait_for_event(WAIT_MS).is_err() {
            continue;
        }
        shared.last_capture_ms.store(shared.now_ms(), Relaxed);
        loop {
            match cap.get_next_packet_size() {
                Ok(Some(0)) | Ok(None) => break,
                Ok(Some(_)) => {}
                Err(e) => {
                    shared.set_error(format!("Microphone stopped: {e}"));
                    break;
                }
            }
            match cap.read_from_device(&mut raw) {
                Ok((frames, info)) if frames > 0 => {
                    if info.flags.data_discontinuity && !first {
                        shared.discontinuities.fetch_add(1, Relaxed);
                    }
                    first = false;
                    downmix.mix(&raw[..frames as usize * ch * 4], &mut samples);
                    shared.raw.push(&samples);
                }
                Ok(_) => break,
                Err(e) => {
                    shared.set_error(format!("Microphone stopped: {e}"));
                    break;
                }
            }
        }
    }
    let _ = client.stop_stream();
}

// ---------------------------------------------------------------- DSP

/// Runs the denoising chain on queued microphone audio and feeds the ring buffer.
fn dsp_thread(shared: Arc<Shared>, params: Arc<Params>, engine: dsp::Engine, ready: mpsc::Sender<Result<(), String>>) {
    enable_ftz_daz();
    // Load the (slow) neural model first, at normal priority: elevating it (MMCSS) would let a
    // boot-time model load starve the audio threads of other apps (browser, games), which then
    // play scrambled audio.
    let mut chain = Chain::with_engine(params, 90.0, engine);
    let _mmcss = ProAudioGuard::enter();
    shared.engine_degraded.store(chain.degraded(), Relaxed);
    let _ = ready.send(Ok(()));

    let mut raw: Vec<f32> = Vec::with_capacity(16_384);
    let mut processed: Vec<f32> = Vec::with_capacity(16_384);
    while !shared.stop.load(Relaxed) {
        raw.clear();
        if !shared.raw.pop_all(&mut raw, Duration::from_millis(WAIT_MS as u64), &shared.stop) {
            continue;
        }
        processed.clear();
        let t = Instant::now();
        chain.process(&raw, &mut processed);
        if !processed.is_empty() {
            shared.publish(&processed, chain.degraded(), processed.len() / dsp::FRAME, t.elapsed());
        }
    }
}

/// Plays a prepared sample buffer through the DSP chain in real time (test/diagnostic source).
fn file_source_thread(shared: Arc<Shared>, samples: Arc<Vec<f32>>, params: Arc<Params>, engine: dsp::Engine, ready: mpsc::Sender<Result<(), String>>) {
    enable_ftz_daz();
    let mut chain = Chain::with_engine(params, 90.0, engine);
    let _mmcss = ProAudioGuard::enter(); // same scheduling as the real DSP thread
    shared.engine_degraded.store(chain.degraded(), Relaxed);
    let _ = ready.send(Ok(()));
    let mut out = Vec::new();
    let chunk = dsp::FRAME;
    let silence = vec![0.0f32; chunk];
    let start = Instant::now();
    let mut pos = 0usize;
    while !shared.stop.load(Relaxed) {
        shared.last_capture_ms.store(shared.now_ms(), Relaxed);
        // Pace to real time, including the silence that keeps the stream alive after the file
        // ends (it must not run ahead of the clock or the ring buffer overflows).
        let due = (start.elapsed().as_secs_f64() * SAMPLE_RATE as f64) as usize;
        while pos < due {
            out.clear();
            let t = Instant::now();
            if pos < samples.len() {
                let end = (pos + chunk).min(samples.len());
                chain.process(&samples[pos..end], &mut out);
                pos = end;
            } else {
                chain.process(&silence, &mut out);
                pos += chunk;
            }
            if !out.is_empty() {
                shared.publish(&out, chain.degraded(), out.len() / dsp::FRAME, t.elapsed());
            }
        }
        thread::sleep(Duration::from_millis(5));
    }
}

fn bump_peak(shared: &Shared, peak: f32) {
    let cur = f32::from_bits(shared.peak_bits.load(Relaxed));
    if peak > cur {
        shared.peak_bits.store(peak.to_bits(), Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(ch0: f32, ch1: f32, frames: usize) -> Vec<u8> {
        (0..frames).flat_map(|i| [(ch0 * (i as f32 * 0.1).sin()).to_le_bytes(), ch1.to_le_bytes()]).flatten().collect()
    }

    #[test]
    fn nan_on_a_dead_channel_does_not_poison_the_mix() {
        let mut dm = Downmixer::new(2);
        let mut out = Vec::new();
        for _ in 0..60 {
            out.clear();
            dm.mix(&packet(0.3, f32::NAN, 480), &mut out);
            assert!(out.iter().all(|s| s.is_finite()), "NaN leaked through the downmix");
        }
        assert!(out.iter().any(|s| s.abs() > 0.1), "live channel lost");
    }

    #[test]
    fn raw_queue_drops_the_oldest_audio_when_dsp_falls_behind() {
        let q = RawQueue::new(48_000);
        let cap = q.cap;
        q.push(&(0..cap).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(q.dropped.load(Relaxed), 0);
        q.push(&[-1.0; 100]); // 100 over the cap: the 100 oldest samples go
        assert_eq!(q.dropped.load(Relaxed), 1);
        let stop = AtomicBool::new(false);
        let mut out = Vec::new();
        assert!(q.pop_all(&mut out, Duration::from_millis(1), &stop));
        assert_eq!(out.len(), cap, "backlog must stay bounded");
        assert_eq!(out[0], 100.0, "oldest audio should have been dropped");
        assert_eq!(*out.last().unwrap(), -1.0, "newest audio must survive");
    }

    #[test]
    fn raw_queue_wakes_on_push_and_on_stop() {
        let q = Arc::new(RawQueue::new(48_000));
        let stop = Arc::new(AtomicBool::new(false));
        let (q2, stop2) = (q.clone(), stop.clone());
        let t = thread::spawn(move || {
            let mut out = Vec::new();
            let got = q2.pop_all(&mut out, Duration::from_secs(10), &stop2);
            (got, out.len())
        });
        thread::sleep(Duration::from_millis(30));
        q.push(&[0.5; 480]);
        assert_eq!(t.join().unwrap(), (true, 480));

        // Shutdown must not wait for the 10 s timeout.
        let (q2, stop2) = (q.clone(), stop.clone());
        let t = thread::spawn(move || {
            let mut out = Vec::new();
            let start = Instant::now();
            let got = q2.pop_all(&mut out, Duration::from_secs(10), &stop2);
            (got, start.elapsed())
        });
        thread::sleep(Duration::from_millis(30));
        stop.store(true, Relaxed);
        q.wake();
        let (got, waited) = t.join().unwrap();
        assert!(!got && waited < Duration::from_secs(2), "stop did not wake the DSP thread ({waited:?})");
    }

    #[test]
    fn join_bounded_detaches_a_stuck_thread() {
        let start = Instant::now();
        let stuck = thread::spawn(|| thread::sleep(Duration::from_secs(5)));
        let quick = thread::spawn(|| {});
        join_bounded(vec![quick, stuck], Duration::from_millis(150));
        assert!(start.elapsed() < Duration::from_secs(2), "shutdown blocked on a stuck thread");
    }

    #[test]
    fn publish_tracks_health_and_silence() {
        let sh = Shared::new();
        sh.publish(&[0.0; 480], false, 1, Duration::from_micros(300));
        assert!(sh.flowing.load(Relaxed));
        assert_eq!(f32::from_bits(sh.peak_bits.load(Relaxed)), 0.0);
        assert_eq!(sh.last_loud_ms.load(Relaxed), 0, "silence must not count as loud");
        sh.publish(&[0.2; 480], true, 1, Duration::from_micros(12_000));
        assert!(sh.engine_degraded.load(Relaxed));
        assert_eq!(sh.dsp_slow_frames.load(Relaxed), 1);
        assert!(sh.dsp_frame_us.load(Relaxed) > 0);
        assert!((f32::from_bits(sh.peak_bits.load(Relaxed)) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn set_error_keeps_the_first_error_and_stops_everything() {
        let sh = Shared::new();
        sh.set_error("first".into());
        sh.set_error("second".into());
        assert_eq!(sh.error.lock().unwrap().as_deref(), Some("first"));
        assert!(sh.stop.load(Relaxed));
    }
}
