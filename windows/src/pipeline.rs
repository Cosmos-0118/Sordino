//! Live audio pipeline: physical mic (WASAPI capture) -> DSP thread -> ring buffer -> virtual cable
//! playback endpoint (WASAPI render).
//!
//! Three threads, so a slow neural-network frame can never make WASAPI drop microphone audio:
//! * `sordino-capture` only drains WASAPI (generous 100 ms buffer), downmixes and queues raw mono
//!   audio; it never allocates in its hot loop and never runs the model.
//! * `sordino-dsp` pulls queued audio one 10 ms frame at a time, runs the [`Chain`] and writes the
//!   ring buffer after every frame. It also hosts the adaptive governor: every 250 ms it looks at the
//!   system CPU, its own frame times and the room noise and, when another engine is called for, has a
//!   short-lived `sordino-prep` thread build it so this thread never blocks on a model load.
//! * `sordino-render` pulls from the ring buffer into the virtual cable.
//!
//! Feedback guard (mirrors the macOS app): the output endpoint is resolved by its stable ID and must
//! be a virtual cable. If it can't be opened, or the mic is itself a virtual cable, nothing starts —
//! processed audio is never sent to a real speaker, and the pipeline never falls back to the default
//! playback device.

use crate::adaptive::{AcousticLevel, Controller, Mode, PressureTracker, Snapshot};
use crate::devices::is_virtual_name;
use crate::dsp::{self, Chain, Engine, EngineMode, Params, FRAME, SAMPLE_RATE};
use crate::power::CpuMonitor;
use crate::ring::RingBuffer;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::{Relaxed, Release}};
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
    /// Smart auto-adaptation across the installed neural engines, or one pinned engine.
    pub engine: EngineMode,
    /// Protect a pinned heavy engine from CPU starvation by stepping it down (and back up).
    pub adaptive_cpu: bool,
    /// Test hook: feed this audio (48 kHz mono) instead of capturing a microphone.
    pub source_samples: Option<Arc<Vec<f32>>>,
}

/// Most raw (pre-DSP) audio kept between capture and the DSP thread. If the DSP thread stalls the
/// oldest audio is dropped, a whole frame at a time, instead of letting a backlog snowball into
/// latency.
const RAW_MAX_MS: usize = 80;
/// Capture buffer: draining on every event adds no latency in WASAPI shared mode, while a deep
/// buffer rides out 20-50 ms game / DPC spikes without kernel-side drops.
const CAPTURE_BUFFER_HNS: i64 = 1_000_000;
/// Render buffer floor: 30 ms, enough to ride out a late wake-up of the render thread.
const RENDER_BUFFER_HNS: i64 = 300_000;
/// A DSP frame (10 ms of audio) that takes longer than this is counted as slow.
const SLOW_FRAME_US: u32 = 7_000;
/// Block length when waiting on a WASAPI event or the DSP queue; bounds shutdown latency.
const WAIT_MS: u32 = 100;
/// Audio quieter than this peak (about -60 dBFS) counts as "the user is silent".
const QUIET_PEAK: f32 = 1e-3;

/// Samples queued between capture and DSP: a fixed ring behind a mutex that is only held for a
/// memcpy of a few hundred samples. Single producer (capture), single consumer (DSP).
struct RawState {
    buf: Vec<f32>,
    head: usize,
    len: usize,
}

struct RawQueue {
    q: Mutex<RawState>,
    cv: Condvar,
    /// Capacity in samples: a whole number of frames.
    cap: usize,
    /// Times the queue overflowed and the oldest audio was discarded.
    dropped: AtomicU64,
    /// Whole frames discarded in total.
    dropped_frames: AtomicU64,
}

impl RawQueue {
    fn new(sample_rate: u32) -> Self {
        let cap = ((sample_rate as usize * RAW_MAX_MS / 1000) / FRAME).max(1) * FRAME;
        Self {
            q: Mutex::new(RawState { buf: vec![0.0; cap], head: 0, len: 0 }),
            cv: Condvar::new(),
            cap,
            dropped: AtomicU64::new(0),
            dropped_frames: AtomicU64::new(0),
        }
    }

    /// Queues `data`. If that would exceed the cap, whole [`FRAME`]-sized chunks are dropped from the
    /// oldest end: the consumer always takes whole frames, so the stream keeps its frame alignment
    /// (the STFT sees a clean jump, not a torn frame) and no time is wasted on stale audio.
    fn push(&self, data: &[f32]) {
        {
            let mut s = self.q.lock().unwrap_or_else(|e| e.into_inner());
            let mut data = data;
            let total = s.len + data.len();
            if total > self.cap {
                let excess = total - self.cap;
                let drop = (excess.div_ceil(FRAME) * FRAME).min(total / FRAME * FRAME);
                let from_queue = drop.min(s.len);
                s.head = (s.head + from_queue) % self.cap;
                s.len -= from_queue;
                data = &data[drop - from_queue..];
                self.dropped.fetch_add(1, Relaxed);
                self.dropped_frames.fetch_add((drop / FRAME) as u64, Relaxed);
            }
            let start = (s.head + s.len) % self.cap;
            let first = data.len().min(self.cap - start);
            s.buf[start..start + first].copy_from_slice(&data[..first]);
            s.buf[..data.len() - first].copy_from_slice(&data[first..]);
            s.len += data.len();
        }
        self.cv.notify_one();
    }

    /// Takes the oldest whole frame. Waits up to `timeout` for one; returns whether it got one.
    fn pop_frame(&self, out: &mut [f32; FRAME], timeout: Duration, stop: &AtomicBool) -> bool {
        let mut s = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if s.len < FRAME && !stop.load(Relaxed) {
            s = self.cv.wait_timeout_while(s, timeout, |s| s.len < FRAME && !stop.load(Relaxed)).unwrap_or_else(|e| e.into_inner()).0;
        }
        if s.len < FRAME {
            return false;
        }
        let first = FRAME.min(self.cap - s.head);
        out[..first].copy_from_slice(&s.buf[s.head..s.head + first]);
        out[first..].copy_from_slice(&s.buf[..FRAME - first]);
        s.head = (s.head + FRAME) % self.cap;
        s.len -= FRAME;
        true
    }

    /// Samples currently queued.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.q.lock().unwrap_or_else(|e| e.into_inner()).len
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
    /// WASAPI capture buffers flagged `DATA_DISCONTINUITY` (audio lost between reads): a real
    /// hardware / driver glitch.
    discontinuities: AtomicU64,
    /// When capture last delivered audio, in ms since `epoch`.
    last_capture_ms: AtomicU64,
    /// When the output was last above [`QUIET_PEAK`], in ms since `epoch`.
    last_loud_ms: AtomicU64,
    /// Smoothed DSP time per 10 ms frame, in microseconds.
    dsp_frame_us: AtomicU32,
    /// DSP frames that took longer than [`SLOW_FRAME_US`].
    dsp_slow_frames: AtomicU64,
    /// The selected denoiser is not what is actually running (model failed to load / keeps failing).
    engine_degraded: AtomicBool,
    // --- adaptive governor telemetry (written by the DSP thread) ---
    sys_cpu_bits: AtomicU32,
    acoustic: AtomicU8,
    ambient_db_bits: AtomicU32,
    active_engine: AtomicU8,
    cpu_limited: AtomicBool,
    // --- governor control (written by the UI) ---
    /// 0 = auto, otherwise 1 + the pinned engine.
    mode_code: AtomicU8,
    protect: AtomicBool,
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
            sys_cpu_bits: AtomicU32::new(0),
            acoustic: AtomicU8::new(AcousticLevel::Moderate.to_u8()),
            ambient_db_bits: AtomicU32::new((-60.0f32).to_bits()),
            active_engine: AtomicU8::new(Engine::Rnnoise.to_u8()),
            cpu_limited: AtomicBool::new(false),
            mode_code: AtomicU8::new(0),
            protect: AtomicBool::new(true),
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

    /// Real hardware / driver glitches (capture discontinuities).
    fn hardware_glitches(&self) -> u64 {
        self.discontinuities.load(Relaxed)
    }

    /// CPU / DSP-induced glitches: ring underruns and overflows, dropped raw audio, slow frames.
    fn dsp_glitches(&self) -> u64 {
        let (u, o) = self.ring.stats();
        u + o + self.raw.dropped.load(Relaxed) + self.dsp_slow_frames.load(Relaxed)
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
                // A late frame means the render side may run dry: keep a bigger cushion for a while.
                self.ring.note_jitter();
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
            let (params, src, mode, protect) = (cfg.params.clone(), cfg.source_samples.clone(), cfg.engine, cfg.adaptive_cpu);
            threads.push(
                thread::Builder::new()
                    .name("sordino-dsp".into())
                    .spawn(move || match src {
                        Some(samples) => file_source_thread(sh, samples, params, mode, protect, tx),
                        None => dsp_thread(sh, params, mode, protect, tx),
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

    /// The adaptive jitter cushion the ring steers towards, in ms (35 idle, up to 65).
    pub fn ring_target_ms(&self) -> f32 {
        self.shared.ring.target_ms()
    }

    /// (underruns, overflows) of the DSP->render ring buffer.
    pub fn ring_stats(&self) -> (u64, u64) {
        self.shared.ring.stats()
    }

    /// WASAPI capture discontinuities (audio the driver lost between reads).
    pub fn discontinuities(&self) -> u64 {
        self.shared.discontinuities.load(Relaxed)
    }

    /// Raw microphone audio dropped because the DSP thread fell behind (events).
    pub fn raw_dropped(&self) -> u64 {
        self.shared.raw.dropped.load(Relaxed)
    }

    /// Real hardware / driver glitches: WASAPI capture discontinuities. This is what the watchdog
    /// rebuilds the devices for; CPU-induced glitches are not it (see [`Pipeline::dsp_glitches`]).
    pub fn hardware_glitches(&self) -> u64 {
        self.shared.hardware_glitches()
    }

    /// Glitches caused by CPU pressure: ring underruns / overflows, dropped raw audio and slow DSP
    /// frames. The adaptive governor and the jitter cushion deal with these; rebuilding the audio
    /// devices would only make them worse.
    pub fn dsp_glitches(&self) -> u64 {
        self.shared.dsp_glitches()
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
    /// An engine the governor chose on purpose is not "degraded".
    pub fn engine_degraded(&self) -> bool {
        self.shared.engine_degraded.load(Relaxed)
    }

    /// (smoothed microseconds per 10 ms DSP frame, frames that overran their budget).
    pub fn dsp_timing(&self) -> (u32, u64) {
        (self.shared.dsp_frame_us.load(Relaxed), self.shared.dsp_slow_frames.load(Relaxed))
    }

    /// The engine that is processing audio right now.
    pub fn active_engine(&self) -> Engine {
        Engine::from_u8(self.shared.active_engine.load(Relaxed))
    }

    /// True while the engine is lower than it would be because the CPU is busy.
    pub fn cpu_limited(&self) -> bool {
        self.shared.cpu_limited.load(Relaxed)
    }

    /// System-wide CPU utilisation as seen by the governor (0..=1, smoothed).
    pub fn sys_cpu(&self) -> f32 {
        f32::from_bits(self.shared.sys_cpu_bits.load(Relaxed))
    }

    /// How noisy the room is.
    pub fn acoustic(&self) -> AcousticLevel {
        AcousticLevel::from_u8(self.shared.acoustic.load(Relaxed))
    }

    /// Estimated ambient noise floor in dBFS.
    pub fn ambient_db(&self) -> f32 {
        f32::from_bits(self.shared.ambient_db_bits.load(Relaxed))
    }

    /// Changes the engine selection live (no stream restart): the governor swaps at a quiet moment.
    pub fn set_engine_mode(&self, mode: EngineMode) {
        self.shared.mode_code.store(encode_mode(mode), Relaxed);
    }

    /// Turns the CPU protection of a pinned engine on or off live.
    pub fn set_adaptive_cpu(&self, on: bool) {
        self.shared.protect.store(on, Relaxed);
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
            .initialize_client(&fmt, Direction::Render, StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: period.max(RENDER_BUFFER_HNS) }, None)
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

/// Encodes an [`EngineMode`] into one byte for the UI -> DSP thread hand-over.
fn encode_mode(m: EngineMode) -> u8 {
    match m {
        EngineMode::Auto => 0,
        EngineMode::Fixed(e) => 1 + e.to_u8(),
    }
}

fn decode_mode(v: u8) -> EngineMode {
    match v {
        0 => EngineMode::Auto,
        n => EngineMode::Fixed(Engine::from_u8(n - 1)),
    }
}

/// Interval of the governor's evaluation (the CPU is sampled on every second tick: ~500 ms).
const GOVERNOR_TICK_S: f64 = 0.25;

/// The OS-facing half of the adaptive governor: samples the machine, feeds the pure
/// [`Controller`], prepares the next engine on a worker thread and hands it to the chain.
/// It never blocks the DSP thread: a model load can take a long time the first time.
struct Governor {
    ctrl: Controller,
    cpu: CpuMonitor,
    pressure: PressureTracker,
    epoch: Instant,
    last_update: f64,
    ticks: u32,
    sys_cpu: f32,
    /// Test hook: pretend the machine is this busy.
    fake_cpu: Option<f32>,
    /// The engine we are trying to get to, and whether it is urgent.
    want: Option<(Engine, bool)>,
    inflight: bool,
    tx: mpsc::Sender<(Engine, Result<dsp::PreparedDenoiser, String>)>,
    rx: mpsc::Receiver<(Engine, Result<dsp::PreparedDenoiser, String>)>,
    last_raw_dropped: u64,
}

impl Governor {
    fn new(mode: EngineMode, protect: bool, sys_cpu: f32, shared: &Shared) -> Self {
        let (tx, rx) = mpsc::channel();
        let g = Governor {
            ctrl: Controller::new(to_mode(mode), protect, Controller::avail_from_models(), sys_cpu),
            cpu: CpuMonitor::new(),
            pressure: PressureTracker::new(),
            epoch: Instant::now(),
            last_update: 0.0,
            ticks: 0,
            sys_cpu,
            fake_cpu: None,
            want: None,
            inflight: false,
            tx,
            rx,
            last_raw_dropped: 0,
        };
        shared.mode_code.store(encode_mode(mode), Relaxed);
        shared.protect.store(protect, Relaxed);
        g
    }

    /// The engine the chain should start with.
    fn start_engine(&self) -> Engine {
        self.ctrl.current()
    }

    fn tick(&mut self, shared: &Shared, chain: &mut Chain) {
        let now = self.epoch.elapsed().as_secs_f64();
        self.tick_at(shared, chain, now);
    }

    /// One evaluation at time `now` (seconds). Cheap when it is not yet time.
    fn tick_at(&mut self, shared: &Shared, chain: &mut Chain, now: f64) {
        self.collect(chain);
        if now - self.last_update < GOVERNOR_TICK_S {
            return;
        }
        self.last_update = now;
        self.ticks = self.ticks.wrapping_add(1);
        if self.ticks % 2 == 0 {
            self.sys_cpu = self.fake_cpu.unwrap_or_else(|| self.cpu.poll());
        } else if let Some(c) = self.fake_cpu {
            self.sys_cpu = c;
        }

        // The user may have changed the selection or the protection toggle.
        let mode = decode_mode(shared.mode_code.load(Relaxed));
        let protect = shared.protect.load(Relaxed);
        if let Some(sw) = self.ctrl.set_mode(now, to_mode(mode), protect) {
            self.request(sw.to, sw.emergency, chain);
        }

        let slow = shared.dsp_slow_frames.load(Relaxed);
        let overruns = shared.raw.dropped.load(Relaxed) + shared.ring.stats().0;
        let dropped = shared.raw.dropped.load(Relaxed);
        if dropped != self.last_raw_dropped {
            self.last_raw_dropped = dropped;
            shared.ring.note_jitter();
        }
        let (slow_2s, over_3s) = self.pressure.update(now, slow, overruns);
        let snap = Snapshot {
            dsp_ema_us: shared.dsp_frame_us.load(Relaxed) as f32,
            slow_frames_2s: slow_2s,
            overruns_3s: over_3s,
            sys_cpu: self.sys_cpu,
            acoustic: chain.acoustic(),
        };
        if let Some(sw) = self.ctrl.update(now, &snap) {
            log::info!("engine {} -> {} ({:?}; cpu {:.0}%, room {}, dsp {} us)", chain.engine().label(), sw.to.label(), sw.why, snap.sys_cpu * 100.0, snap.acoustic.label(), snap.dsp_ema_us);
            // The events the old engine caused must not count against the new one.
            self.pressure.reset(now, slow, overruns);
            self.request(sw.to, sw.emergency, chain);
        }
        self.ensure_prep(chain);

        shared.sys_cpu_bits.store(self.sys_cpu.to_bits(), Relaxed);
        shared.acoustic.store(chain.acoustic().to_u8(), Relaxed);
        shared.ambient_db_bits.store(chain.ambient_db().to_bits(), Relaxed);
        shared.active_engine.store(chain.engine().to_u8(), Relaxed);
        shared.cpu_limited.store(self.ctrl.cpu_limited(), Relaxed);
    }

    /// Records the engine to move to; an urgent request also drops a slower one still waiting.
    fn request(&mut self, to: Engine, emergency: bool, chain: &mut Chain) {
        self.want = Some((to, emergency));
        if emergency {
            chain.cancel_incoming();
        }
        self.ensure_prep(chain);
    }

    /// Starts the worker that builds the wanted engine (at most one at a time).
    fn ensure_prep(&mut self, chain: &mut Chain) {
        let Some((engine, _)) = self.want else { return };
        if engine == chain.engine() && !chain.has_incoming() {
            self.want = None;
            return;
        }
        if self.inflight {
            return;
        }
        let tx = self.tx.clone();
        let spawned = thread::Builder::new().name("sordino-prep".into()).spawn(move || {
            let _ = tx.send((engine, dsp::prepare_denoiser(engine)));
        });
        match spawned {
            Ok(_) => self.inflight = true,
            Err(e) => {
                log::warn!("could not start the engine worker: {e}");
                self.ctrl.switch_failed(engine, chain.engine());
                self.want = None;
            }
        }
    }

    /// Hands engines the worker has finished to the chain (non-blocking).
    fn collect(&mut self, chain: &mut Chain) {
        while let Ok((engine, result)) = self.rx.try_recv() {
            self.inflight = false;
            match result {
                Ok(p) => match self.want {
                    Some((want, emergency)) if want == engine => {
                        chain.offer_engine(p, emergency);
                        self.want = None;
                    }
                    _ => {} // superseded while it was being built
                },
                Err(e) => {
                    log::warn!("could not load {}: {e}", engine.label());
                    self.ctrl.switch_failed(engine, chain.engine());
                    if self.want.is_some_and(|(w, _)| w == engine) {
                        self.want = None;
                    }
                }
            }
            self.ensure_prep(chain);
        }
    }

    /// Compiles the engines the governor may switch to later, on a low-priority thread, so the first
    /// real switch is a few milliseconds instead of a model optimisation.
    fn spawn_prewarm(&self, shared: &Arc<Shared>, current: Engine) {
        let mode = decode_mode(shared.mode_code.load(Relaxed));
        if matches!(mode, EngineMode::Fixed(_)) && !shared.protect.load(Relaxed) {
            return;
        }
        let sh = shared.clone();
        let others: Vec<Engine> = [Engine::DeepFilter3, Engine::Dpdfnet2, Engine::Dpdfnet8]
            .into_iter()
            .filter(|&e| e != current && e.is_available())
            .filter(|&e| match mode {
                EngineMode::Auto => true,
                // A pinned engine only ever steps down (to_u8 increases with CPU cost).
                EngineMode::Fixed(p) => e.to_u8() < p.to_u8(),
            })
            .collect();
        if others.is_empty() {
            return;
        }
        let _ = thread::Builder::new().name("sordino-prewarm".into()).spawn(move || {
            lower_thread_priority();
            // Let the stream settle first; this is not urgent.
            for _ in 0..20 {
                if sh.stop.load(Relaxed) {
                    return;
                }
                thread::sleep(Duration::from_millis(100));
            }
            for e in others {
                if sh.stop.load(Relaxed) {
                    return;
                }
                let _ = dsp::prepare_denoiser(e);
            }
        });
    }
}

fn to_mode(m: EngineMode) -> Mode {
    match m {
        EngineMode::Auto => Mode::Auto,
        EngineMode::Fixed(e) => Mode::Pinned(e),
    }
}

/// Background work (model compilation) must never compete with the audio threads or the game.
fn lower_thread_priority() {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

/// The CPU load the governor starts from: a short sample (the first reading of a monitor has no
/// baseline).
fn measure_start_cpu() -> f32 {
    let mut cpu = CpuMonitor::new();
    thread::sleep(Duration::from_millis(120));
    cpu.poll()
}

/// Builds the chain with the governor's starting engine. A model that fails to load is struck from
/// the ladder and the next installed one tried, so RNNoise is only the last resort.
fn build_chain(params: &Arc<Params>, gov: &mut Governor) -> Chain {
    let mut chain = Chain::with_engine(params.clone(), 90.0, gov.start_engine());
    for _ in 0..3 {
        if !chain.degraded() {
            break;
        }
        let failed = gov.ctrl.current();
        gov.ctrl.switch_failed(failed, Engine::Rnnoise);
        let next = gov.ctrl.replan();
        if next == Engine::Rnnoise {
            break;
        }
        chain = Chain::with_engine(params.clone(), 90.0, next);
    }
    if chain.engine() != gov.ctrl.current() {
        let wanted = gov.ctrl.current();
        gov.ctrl.switch_failed(wanted, chain.engine());
    }
    chain
}

/// Runs the denoising chain on queued microphone audio, one 10 ms frame at a time, and feeds the
/// ring buffer after every frame.
fn dsp_thread(shared: Arc<Shared>, params: Arc<Params>, mode: EngineMode, protect: bool, ready: mpsc::Sender<Result<(), String>>) {
    enable_ftz_daz();
    // Load the (slow) neural model first, at normal priority: elevating it (MMCSS) would let a
    // boot-time model load starve the audio threads of other apps (browser, games), which then
    // play scrambled audio.
    let mut gov = Governor::new(mode, protect, measure_start_cpu(), &shared);
    let mut chain = build_chain(&params, &mut gov);
    let _mmcss = ProAudioGuard::enter();
    shared.engine_degraded.store(chain.degraded(), Relaxed);
    shared.active_engine.store(chain.engine().to_u8(), Relaxed);
    let _ = ready.send(Ok(()));
    gov.spawn_prewarm(&shared, chain.engine());

    let mut frame = [0.0f32; FRAME];
    while !shared.stop.load(Relaxed) {
        if !shared.raw.pop_frame(&mut frame, Duration::from_millis(WAIT_MS as u64), &shared.stop) {
            gov.tick(&shared, &mut chain);
            continue;
        }
        let t = Instant::now();
        chain.process_frame(&mut frame);
        // Publish every frame as soon as it is done: the render thread never waits for a batch.
        shared.publish(&frame, chain.degraded(), 1, t.elapsed());
        gov.tick(&shared, &mut chain);
    }
}

/// Plays a prepared sample buffer through the DSP chain in real time (test/diagnostic source).
fn file_source_thread(shared: Arc<Shared>, samples: Arc<Vec<f32>>, params: Arc<Params>, mode: EngineMode, protect: bool, ready: mpsc::Sender<Result<(), String>>) {
    enable_ftz_daz();
    let mut gov = Governor::new(mode, protect, measure_start_cpu(), &shared);
    let mut chain = build_chain(&params, &mut gov);
    let _mmcss = ProAudioGuard::enter(); // same scheduling as the real DSP thread
    shared.engine_degraded.store(chain.degraded(), Relaxed);
    shared.active_engine.store(chain.engine().to_u8(), Relaxed);
    let _ = ready.send(Ok(()));
    gov.spawn_prewarm(&shared, chain.engine());
    let start = Instant::now();
    let mut pos = 0usize;
    while !shared.stop.load(Relaxed) {
        shared.last_capture_ms.store(shared.now_ms(), Relaxed);
        // Pace to real time, including the silence that keeps the stream alive after the file
        // ends (it must not run ahead of the clock or the ring buffer overflows).
        let due = (start.elapsed().as_secs_f64() * SAMPLE_RATE as f64) as usize;
        while pos + FRAME <= due {
            let mut frame = [0.0f32; FRAME];
            if pos < samples.len() {
                let end = (pos + FRAME).min(samples.len());
                frame[..end - pos].copy_from_slice(&samples[pos..end]);
            }
            let t = Instant::now();
            chain.process_frame(&mut frame);
            shared.publish(&frame, chain.degraded(), 1, t.elapsed());
            gov.tick(&shared, &mut chain);
            pos += FRAME;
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

    /// Pops one frame without waiting.
    fn pop(q: &RawQueue) -> Option<[f32; FRAME]> {
        let stop = AtomicBool::new(false);
        let mut f = [0.0f32; FRAME];
        q.pop_frame(&mut f, Duration::from_millis(1), &stop).then_some(f)
    }

    #[test]
    fn raw_queue_caps_the_backlog_at_80_ms() {
        let q = RawQueue::new(48_000);
        assert_eq!(q.cap, 3_840, "80 ms at 48 kHz");
        assert_eq!(q.cap % FRAME, 0);
    }

    #[test]
    fn raw_queue_sheds_whole_frames_from_the_oldest_end() {
        let q = RawQueue::new(48_000);
        let cap = q.cap;
        // Frame k is filled with the value k, so what survives is easy to read off.
        let frames = |from: usize, n: usize| -> Vec<f32> { (from..from + n).flat_map(|k| vec![k as f32; FRAME]).collect() };
        q.push(&frames(0, cap / FRAME));
        assert_eq!(q.dropped.load(Relaxed), 0);
        q.push(&frames(8, 1)); // one frame over the cap: exactly one whole frame goes
        assert_eq!(q.dropped.load(Relaxed), 1);
        assert_eq!(q.dropped_frames.load(Relaxed), 1);
        assert_eq!(q.len(), cap, "backlog must stay bounded");
        let first = pop(&q).unwrap();
        assert!(first.iter().all(|&s| s == 1.0), "the oldest frame (0) should have been dropped, got {}", first[0]);
        let mut last = first;
        while let Some(f) = pop(&q) {
            // Every popped frame is a whole original frame: framing stays aligned.
            assert!(f.iter().all(|&s| s == f[0]), "frame straddles two source frames");
            last = f;
        }
        assert_eq!(last[0], 8.0, "newest audio must survive");
    }

    #[test]
    fn raw_queue_keeps_alignment_when_input_is_not_frame_sized() {
        let q = RawQueue::new(48_000);
        // Capture delivers odd packet sizes (441 samples = 9.19 ms); a long stall piles up 10 packets.
        let mut n = 0usize;
        for _ in 0..10 {
            q.push(&(0..441).map(|i| (n + i) as f32).collect::<Vec<_>>());
            n += 441;
        }
        assert!(q.len() <= q.cap);
        assert!(q.dropped.load(Relaxed) >= 1);
        // The queue head sits on a frame boundary of the original stream: every sample value is its
        // stream position, so the first popped frame must start at a multiple of FRAME.
        let f = pop(&q).unwrap();
        assert_eq!(f[0] as usize % FRAME, 0, "head not frame aligned: starts at {}", f[0]);
        for w in f.windows(2) {
            assert_eq!(w[1], w[0] + 1.0, "gap inside a frame");
        }
    }

    #[test]
    fn raw_queue_survives_a_burst_larger_than_the_cap() {
        let q = RawQueue::new(48_000);
        let burst: Vec<f32> = (0..48_000).map(|i| i as f32).collect(); // 1 s after a driver stall
        q.push(&burst);
        assert_eq!(q.len(), q.cap);
        let f = pop(&q).unwrap();
        assert_eq!(f[0] as usize % FRAME, 0);
        // The newest audio is what is kept.
        let mut last = f;
        while let Some(f) = pop(&q) {
            last = f;
        }
        assert_eq!(*last.last().unwrap(), 47_999.0);
    }

    #[test]
    fn raw_queue_wraps_around_correctly() {
        let q = RawQueue::new(48_000);
        let mut next = 0.0f32;
        let mut expect = 0.0f32;
        for round in 0..200 {
            let n = [300, 480, 777, 96][round % 4];
            q.push(&(0..n).map(|i| next + i as f32).collect::<Vec<_>>());
            next += n as f32;
            while let Some(f) = pop(&q) {
                for s in f {
                    assert_eq!(s, expect);
                    expect += 1.0;
                }
            }
        }
        assert_eq!(q.dropped.load(Relaxed), 0);
    }

    #[test]
    fn raw_queue_wakes_on_push_and_on_stop() {
        let q = Arc::new(RawQueue::new(48_000));
        let stop = Arc::new(AtomicBool::new(false));
        let (q2, stop2) = (q.clone(), stop.clone());
        let t = thread::spawn(move || {
            let mut f = [0.0f32; FRAME];
            let got = q2.pop_frame(&mut f, Duration::from_secs(10), &stop2);
            (got, f[0])
        });
        thread::sleep(Duration::from_millis(30));
        q.push(&[0.5; FRAME]);
        assert_eq!(t.join().unwrap(), (true, 0.5));

        // Shutdown must not wait for the 10 s timeout.
        let (q2, stop2) = (q.clone(), stop.clone());
        let t = thread::spawn(move || {
            let mut f = [0.0f32; FRAME];
            let start = Instant::now();
            let got = q2.pop_frame(&mut f, Duration::from_secs(10), &stop2);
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
    fn a_slow_dsp_frame_widens_the_ring_cushion() {
        let sh = Shared::new();
        let before = sh.ring.target_ms();
        sh.publish(&[0.1; 480], false, 1, Duration::from_micros(9_000));
        let mut out = [0.0f32; 480];
        sh.ring.read(&mut out); // the reader applies the report
        assert!(sh.ring.target_ms() > before + 9.0, "cushion {} -> {}", before, sh.ring.target_ms());
    }

    #[test]
    fn hardware_glitches_are_counted_apart_from_dsp_pressure() {
        let sh = Shared::new();
        sh.discontinuities.fetch_add(2, Relaxed);
        sh.raw.dropped.fetch_add(5, Relaxed);
        sh.dsp_slow_frames.fetch_add(7, Relaxed);
        assert_eq!(sh.hardware_glitches(), 2);
        assert_eq!(sh.dsp_glitches(), 5 + 7);
    }

    #[test]
    fn mode_codes_round_trip() {
        for m in [EngineMode::Auto, EngineMode::Fixed(Engine::Rnnoise), EngineMode::Fixed(Engine::DeepFilter3), EngineMode::Fixed(Engine::Dpdfnet2), EngineMode::Fixed(Engine::Dpdfnet8)] {
            assert_eq!(decode_mode(encode_mode(m)), m);
        }
    }

    #[test]
    fn set_error_keeps_the_first_error_and_stops_everything() {
        let sh = Shared::new();
        sh.set_error("first".into());
        sh.set_error("second".into());
        assert_eq!(sh.error.lock().unwrap().as_deref(), Some("first"));
        assert!(sh.stop.load(Relaxed));
    }

    // ---- governor glue: drives the real chain with a fake machine

    fn governor_for_tests(sh: &Shared, mode: EngineMode, protect: bool, cpu: f32) -> Governor {
        let mut g = Governor::new(mode, protect, cpu, sh);
        g.fake_cpu = Some(cpu);
        g
    }

    /// Runs `secs` of audio through a chain with a governor, advancing the governor's clock by the
    /// audio time, and returns the engine in use at the end.
    fn run_governed(g: &mut Governor, chain: &mut Chain, sh: &Shared, secs: f32, signal: impl Fn(usize) -> f32) {
        let frames = (secs * 100.0) as usize;
        for k in 0..frames {
            let mut f = [0.0f32; FRAME];
            for (i, s) in f.iter_mut().enumerate() {
                *s = signal(k * FRAME + i);
            }
            chain.process_frame(&mut f);
            sh.publish(&f, chain.degraded(), 1, Duration::from_micros(500));
            g.tick_at(sh, chain, k as f64 * 0.01);
            if g.inflight {
                thread::sleep(Duration::from_millis(2)); // let the prep worker run
            }
        }
    }

    #[test]
    fn governor_steps_down_on_a_busy_cpu_and_swaps_the_engine_for_real() {
        if !(Engine::Dpdfnet2.is_available() && Engine::DeepFilter3.is_available()) {
            return;
        }
        let sh = Shared::new();
        let mut g = governor_for_tests(&sh, EngineMode::Auto, true, 0.3);
        assert_eq!(g.start_engine(), Engine::Dpdfnet2);
        let mut chain = Chain::with_engine(Params::new(true, true, true, false), 90.0, Engine::Dpdfnet2);
        let mut rng = 0x1234_5678u32;
        let noise = move |_: usize| -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            ((rng as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.01
        };
        let mut noise = noise;
        // Calm machine: stays on DPDFNet-2.
        let mut buf = Vec::new();
        for i in 0..2000 {
            buf.push(noise(i));
        }
        run_governed(&mut g, &mut chain, &sh, 5.0, |i| buf[i % buf.len()]);
        assert_eq!(chain.engine(), Engine::Dpdfnet2);
        // The CPU gets pinned (game): proactive step-down to DeepFilterNet3 within a few seconds.
        g.fake_cpu = Some(0.96);
        run_governed(&mut g, &mut chain, &sh, 12.0, |i| buf[i % buf.len()]);
        assert_eq!(chain.engine(), Engine::DeepFilter3, "never stepped down");
        assert!(sh.cpu_limited.load(Relaxed));
        assert!(!chain.degraded());
        assert_eq!(Engine::from_u8(sh.active_engine.load(Relaxed)), Engine::DeepFilter3);
    }

    #[test]
    fn governor_never_blocks_the_dsp_thread_on_a_model_load() {
        // Requesting a switch only spawns a worker; the frame loop keeps running at once.
        if !(Engine::Dpdfnet2.is_available() && Engine::DeepFilter3.is_available()) {
            return;
        }
        let sh = Shared::new();
        let mut g = governor_for_tests(&sh, EngineMode::Fixed(Engine::Dpdfnet2), true, 0.3);
        let mut chain = Chain::with_engine(Params::new(true, true, true, false), 90.0, Engine::Dpdfnet2);
        g.tick_at(&sh, &mut chain, 0.3); // baseline of the pressure windows
        sh.dsp_slow_frames.store(50, Relaxed); // instant overload
        let t = Instant::now();
        g.tick_at(&sh, &mut chain, 0.6);
        assert!(t.elapsed() < Duration::from_millis(50), "tick blocked for {:?}", t.elapsed());
        assert!(g.want.is_some() || g.inflight, "no switch was requested");
    }
}
