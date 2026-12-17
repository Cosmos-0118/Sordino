//! Mono float ring buffer bridging the DSP clock to the render clock.
//!
//! The two clocks never agree exactly, and the DSP side also stalls now and then (a game hogging
//! the CPU, a USB hiccup) and then delivers a burst of audio at once. A plain FIFO turns every such
//! burst into latency that never goes away, and "fixes" long-term drift by cutting audio (clicks)
//! or inserting silence (dropouts). Instead the read side is a servo: it measures the smoothed fill
//! level and plays back a hair faster or slower (at most 0.3 %, cubic-interpolated) so the latency
//! glides back to the target cushion without a single audible discontinuity.
//!
//! The cushion itself is adaptive: it idles at [`TARGET_MS`] (35 ms) and grows by 10-15 ms (up to
//! [`MAX_TARGET_MS`]) whenever the buffer underruns or the DSP thread reports jitter, then relaxes
//! back after 30 s of glitch-free playback. A busy game costs a little latency; a quiet machine
//! gets the low latency back.
//!
//! Two extra mechanisms keep latency from piling up over days of uptime:
//! * while only digital silence is queued (the gate is closed) the read position is re-centred
//!   instantly, which is inaudible and removes any accumulated burst latency between sentences;
//! * hard cuts remain only as a last resort for stalls longer than [`MAX_FILL_MS`], and an
//!   underrun fades out and back in rather than clicking.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

/// Latency the servo steers the buffer towards when things are calm. Leaves headroom for WASAPI
/// render wake-ups that ask for 20-30 ms (960..1440 frames) at once.
const TARGET_MS: f64 = 35.0;
/// Largest cushion the adaptive logic grows to.
const MAX_TARGET_MS: f64 = 65.0;
/// Growth of the cushion after an underrun / after a jitter report from the DSP thread.
const EXPAND_UNDERRUN_MS: f64 = 15.0;
const EXPAND_JITTER_MS: f64 = 10.0;
/// Glitch-free playback (seconds of audio) after which the cushion starts shrinking back ...
const RELAX_AFTER_S: f64 = 30.0;
/// ... at this rate (milliseconds of cushion per second of playback).
const RELAX_MS_PER_S: f64 = 2.0;
/// After an underrun, playback resumes once the cushion minus this much (but at least
/// [`MIN_REPRIME_MS`]) is queued; the servo refills the rest.
const REPRIME_BELOW_TARGET_MS: f64 = 10.0;
const MIN_REPRIME_MS: f64 = 25.0;
/// Beyond this much queued audio (a real stall) the oldest audio is dropped outright.
const MAX_FILL_MS: f64 = 120.0;
/// Largest playback-rate correction: 0.3 % is imperceptible (about 0.05 semitone) yet still absorbs
/// +-3000 ppm of clock drift, thirty times a normal quartz tolerance.
const MAX_TRIM: f64 = 0.003;
/// Seconds over which the servo removes a fill error (smaller = more aggressive).
const SERVO_SECS: f64 = 2.5;
/// Smoothing of the measured fill level, per `read` call (about 0.5 s at 10 ms blocks).
const FILL_ALPHA: f64 = 0.02;
/// Fade length (samples, 2 ms at 48 kHz) used when playback stops or restarts.
const FADE: usize = 96;
/// A silent re-centre only happens when the fill is off target by more than this (5 ms at 48 kHz).
const RECENTER_SLACK: f64 = 240.0;

/// Fill level (ms) at which playback resumes after an underrun, for a given cushion (ms).
fn reprime_ms(target_ms: f64) -> f64 {
    (target_ms - REPRIME_BELOW_TARGET_MS).max(MIN_REPRIME_MS)
}

struct Inner {
    buf: Vec<f32>,
    /// Total samples ever written.
    w: usize,
    /// Fractional read position in the same units as `w`.
    pos: f64,
    primed: bool,
    ever_primed: bool,
    /// Ramp the next output block in (after priming or a drop).
    fade_in: bool,
    fill_avg: f64,
    /// Number of consecutive exact-zero samples at the write head.
    silent_run: usize,
    /// The adaptive cushion, in samples.
    target: f64,
    /// Fill (samples) at which playback resumes after the last underrun: derived from the cushion as
    /// it was *before* that underrun grew it, so the dropout ends as soon as possible and the servo
    /// then builds the larger cushion while playing.
    reprime: f64,
    /// Samples played so far (the clock of the glitch-free timer).
    played: u64,
    /// `played` when the cushion was last expanded.
    last_glitch: u64,
}

pub struct RingBuffer {
    inner: Mutex<Inner>,
    sr: f64,
    /// Idle cushion in samples.
    base_target: f64,
    max_target: f64,
    max_fill: f64,
    epoch: Instant,
    last_write_ms: AtomicU64,
    last_read_ms: AtomicU64,
    underruns: AtomicU64,
    overflows: AtomicU64,
    recenters: AtomicU64,
    /// Jitter reports from the DSP thread not yet applied by the reader.
    jitter: AtomicU32,
}

impl RingBuffer {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate as f64;
        let cap = (sr * 0.5) as usize;
        let base_target = sr * TARGET_MS / 1000.0;
        Self {
            inner: Mutex::new(Inner {
                buf: vec![0.0; cap],
                w: 0,
                pos: 0.0,
                primed: false,
                ever_primed: false,
                fade_in: false,
                fill_avg: 0.0,
                silent_run: 0,
                target: base_target,
                reprime: sr * reprime_ms(TARGET_MS) / 1000.0,
                played: 0,
                last_glitch: 0,
            }),
            sr,
            base_target,
            max_target: sr * MAX_TARGET_MS / 1000.0,
            max_fill: sr * MAX_FILL_MS / 1000.0,
            epoch: Instant::now(),
            last_write_ms: AtomicU64::new(0),
            last_read_ms: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            overflows: AtomicU64::new(0),
            recenters: AtomicU64::new(0),
            jitter: AtomicU32::new(0),
        }
    }

    fn now_ms(&self) -> u64 {
        self.epoch.elapsed().as_millis() as u64
    }

    /// Grows the cushion by `ms` (up to the maximum) and restarts the glitch-free timer.
    fn expand(&self, g: &mut Inner, ms: f64) {
        g.target = (g.target + self.sr * ms / 1000.0).min(self.max_target);
        g.last_glitch = g.played;
    }

    /// The DSP thread fell behind (a slow frame, dropped audio): the render side should keep a
    /// bigger cushion for a while. Lock-free; applied on the next `read`.
    pub fn note_jitter(&self) {
        self.jitter.fetch_add(1, Relaxed);
    }

    /// Appends audio; digital silence is detected by scanning the block.
    pub fn write(&self, data: &[f32]) {
        let silent = data.iter().all(|&s| s == 0.0);
        self.write_with_silence(data, silent);
    }

    /// Appends audio. `is_silent` must only be true when every sample of `data` is exactly `0.0`
    /// (e.g. the gate is fully closed); it lets the buffer re-centre its latency without a click.
    pub fn write_with_silence(&self, data: &[f32], is_silent: bool) {
        self.last_write_ms.store(self.now_ms(), Relaxed);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cap = g.buf.len();
        // A single write bigger than the buffer would wrap over itself; keep only its tail.
        let data = if data.len() > cap { &data[data.len() - cap..] } else { data };
        let w = g.w;
        for (i, s) in data.iter().enumerate() {
            g.buf[(w + i) % cap] = *s;
        }
        g.w += data.len();
        g.silent_run = if is_silent { g.silent_run.saturating_add(data.len()) } else { 0 };

        let fill = g.w as f64 - g.pos;
        if fill > self.max_fill {
            // A stall long enough that catching up by rate trimming would take seconds: skip ahead.
            // The smoothed fill must follow, otherwise it keeps pinning the servo at full trim and
            // the cushion starves into a secondary underrun.
            g.pos = g.w as f64 - g.target;
            g.fill_avg = g.target;
            g.fade_in = true;
            self.overflows.fetch_add(1, Relaxed);
        } else if g.primed && is_silent && (fill - g.target).abs() > RECENTER_SLACK {
            // Only zeros are queued (and the region we jump over is zeros too), so moving the read
            // position is inaudible: no click, no pitch change. Needs every sample between the new
            // and old position, plus the interpolator's lookahead, to be silent.
            let lo = (g.w as f64 - g.target).min(g.pos);
            let span = g.w as f64 - lo + 4.0;
            if g.silent_run as f64 >= span {
                g.pos = g.w as f64 - g.target;
                g.fill_avg = g.target;
                self.recenters.fetch_add(1, Relaxed);
            }
        }
    }

    /// Fills `out`. Silence while priming; a faded edge around any underrun.
    pub fn read(&self, out: &mut [f32]) {
        self.last_read_ms.store(self.now_ms(), Relaxed);
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *g;
        let n = out.len();

        if self.jitter.swap(0, Relaxed) > 0 {
            self.expand(g, EXPAND_JITTER_MS);
        }
        let fill = g.w as f64 - g.pos;

        if !g.primed {
            let base = if g.ever_primed { g.reprime } else { g.target };
            // Always wait for at least a block and a half so the next read cannot underrun at once.
            if fill < base.max(n as f64 * 1.5 + 4.0) {
                out.fill(0.0);
                return;
            }
            g.primed = true;
            g.ever_primed = true;
            g.fade_in = true;
            g.fill_avg = fill;
        }

        // Servo: queued audio above target -> play slightly faster, below -> slightly slower.
        g.fill_avg += (fill - g.fill_avg) * FILL_ALPHA;
        let trim = ((g.fill_avg - g.target) / (self.sr * SERVO_SECS)).clamp(-MAX_TRIM, MAX_TRIM);
        let step = 1.0 + trim;

        let cap = g.buf.len();
        let mut produced = 0;
        for o in out.iter_mut() {
            let idx = g.pos as usize;
            if idx + 2 >= g.w {
                break; // the interpolator needs two samples beyond the read position
            }
            let t = (g.pos - idx as f64) as f32;
            let p0 = if idx > 0 { g.buf[(idx - 1) % cap] } else { g.buf[0] };
            let (p1, p2, p3) = (g.buf[idx % cap], g.buf[(idx + 1) % cap], g.buf[(idx + 2) % cap]);
            // Catmull-Rom cubic: exactly p1 at t = 0, so an undisturbed stream passes bit-exact.
            *o = p1 + 0.5 * t * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)));
            g.pos += step;
            produced += 1;
        }
        g.played += produced as u64;

        if produced < n {
            self.underruns.fetch_add(1, Relaxed);
            g.primed = false;
            g.reprime = self.sr * reprime_ms(g.target / self.sr * 1000.0) / 1000.0;
            self.expand(g, EXPAND_UNDERRUN_MS);
            let m = produced.min(FADE);
            for k in 0..m {
                out[produced - m + k] *= 1.0 - (k + 1) as f32 / m as f32;
            }
            out[produced..].fill(0.0);
        } else if g.target > self.base_target && (g.played - g.last_glitch) as f64 >= RELAX_AFTER_S * self.sr {
            // Glitch-free for long enough: hand the latency back, smoothly (the servo follows, and a
            // closed-gate re-centre removes the rest unheard).
            let give_back = self.sr * RELAX_MS_PER_S / 1000.0 * (produced as f64 / self.sr);
            g.target = (g.target - give_back).max(self.base_target);
        }
        if g.fade_in && produced > 0 {
            for (k, o) in out.iter_mut().take(FADE.min(produced)).enumerate() {
                *o *= (k + 1) as f32 / FADE as f32;
            }
            g.fade_in = false;
        }
    }

    /// (underruns, overflows) since creation, for diagnostics.
    pub fn stats(&self) -> (u64, u64) {
        (self.underruns.load(Relaxed), self.overflows.load(Relaxed))
    }

    /// Number of silent latency re-centres since creation.
    pub fn recenters(&self) -> u64 {
        self.recenters.load(Relaxed)
    }

    /// Milliseconds since audio was last written (or since creation if never).
    pub fn write_age_ms(&self) -> u64 {
        self.now_ms().saturating_sub(self.last_write_ms.load(Relaxed))
    }

    /// Milliseconds since the render side last asked for audio (or since creation if never).
    pub fn read_age_ms(&self) -> u64 {
        self.now_ms().saturating_sub(self.last_read_ms.load(Relaxed))
    }

    /// Smoothed amount of queued audio in milliseconds (the buffer's share of the mic latency).
    pub fn fill_ms(&self) -> f32 {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.primed { (g.fill_avg / self.sr * 1000.0) as f32 } else { 0.0 }
    }

    /// The cushion the buffer currently steers towards, in milliseconds (35..=65).
    pub fn target_ms(&self) -> f32 {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.target / self.sr * 1000.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLOCK: usize = 480; // 10 ms

    /// Drives `blocks` capture/render cycles; every `extra_every` blocks the producer writes
    /// `extra` more (or, when negative, fewer) samples, i.e. its clock runs fast or slow.
    fn run(rb: &RingBuffer, blocks: usize, extra_every: usize, extra: i32) {
        let mut out = vec![0.0f32; BLOCK];
        for i in 0..blocks {
            let n = if extra_every > 0 && i % extra_every == 0 { (BLOCK as i32 + extra) as usize } else { BLOCK };
            rb.write(&vec![0.25; n]);
            rb.read(&mut out);
        }
    }

    #[test]
    fn silence_until_primed_then_passes_audio() {
        let rb = RingBuffer::new(48_000);
        let mut out = [1.0f32; 100];
        rb.read(&mut out);
        assert!(out.iter().all(|&s| s == 0.0));
        rb.write(&vec![0.5; 2000]); // above the 35 ms (1680) cushion
        rb.read(&mut out);
        assert!(out[FADE - 1..].iter().all(|&s| (s - 0.5).abs() < 1e-6), "audio altered");
        assert!(out[0].abs() < 0.05, "no fade-in");
    }

    #[test]
    fn long_stall_drops_old_audio() {
        let rb = RingBuffer::new(48_000);
        rb.write(&vec![0.1; 20_000]); // above 120 ms (5760)
        assert_eq!(rb.stats().1, 1);
        let mut out = [0.0f32; 200];
        rb.read(&mut out);
        assert!(out[FADE..].iter().all(|&s| (s - 0.1).abs() < 1e-6));
    }

    #[test]
    fn overflow_resets_fill_average_without_a_follow_up_underrun() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 20, 0, 0); // primed and steady
        rb.write(&vec![0.25; 10_000]); // burst far above MAX_FILL_MS
        assert_eq!(rb.stats().1, 1);
        let mut out = vec![0.0f32; BLOCK];
        rb.read(&mut out);
        let ms = rb.fill_ms();
        assert!((ms - TARGET_MS as f32).abs() < 2.0, "fill_avg not reset after the overflow: {ms} ms");
        run(&rb, 500, 0, 0);
        assert_eq!(rb.stats(), (0, 1), "starved into an underrun after the overflow");
        assert!((rb.fill_ms() - TARGET_MS as f32).abs() < 5.0, "fill {}", rb.fill_ms());
    }

    #[test]
    fn underrun_fades_out_and_recovers() {
        let rb = RingBuffer::new(48_000);
        rb.write(&vec![0.3; 4000]);
        let mut out = vec![0.0f32; 2500];
        rb.read(&mut out);
        assert_eq!(rb.stats().0, 0);
        rb.read(&mut out); // only about 1500 left: wants more than available
        assert_eq!(rb.stats().0, 1);
        assert!(out[2400..].iter().all(|&s| s == 0.0));
        assert!(out[1000..1300].iter().all(|&s| s.abs() > 0.0), "audio should play up to the end of the data");
        let before = rb.stats().0;
        rb.write(&vec![0.3; 1500]); // refills past the re-prime level (25 ms = 1200)
        let mut o = [0.0f32; 480];
        rb.read(&mut o);
        assert!(o[FADE..].iter().all(|&s| (s - 0.3).abs() < 1e-6), "did not resume");
        assert_eq!(rb.stats().0, before);
    }

    #[test]
    fn oversized_write_does_not_panic() {
        let rb = RingBuffer::new(48_000);
        rb.write(&vec![0.2; 100_000]);
        let mut out = [0.0f32; 10];
        rb.read(&mut out);
    }

    #[test]
    fn follows_a_fast_capture_clock_without_glitches() {
        // +104 ppm for ten minutes.
        let rb = RingBuffer::new(48_000);
        run(&rb, 60_000, 20, 1);
        assert_eq!(rb.stats(), (0, 0));
        assert!((rb.fill_ms() - TARGET_MS as f32).abs() < 5.0, "fill {}", rb.fill_ms());
    }

    #[test]
    fn follows_a_slow_capture_clock_without_glitches() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 60_000, 20, -1);
        assert_eq!(rb.stats(), (0, 0));
        assert!((rb.fill_ms() - TARGET_MS as f32).abs() < 5.0, "fill {}", rb.fill_ms());
    }

    #[test]
    fn tracks_the_maximum_correctable_drift() {
        // +-2500 ppm (6 samples per 5 blocks of 480) is inside MAX_TRIM = 3000 ppm.
        for extra in [6, -6] {
            let rb = RingBuffer::new(48_000);
            run(&rb, 30_000, 5, extra);
            assert_eq!(rb.stats(), (0, 0), "glitches at extra={extra}");
            assert!((rb.fill_ms() - TARGET_MS as f32).abs() < 9.0, "fill {} at extra={extra}", rb.fill_ms());
        }
    }

    #[test]
    fn backlog_after_a_stall_drains_instead_of_sticking() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 20, 0, 0);
        rb.write(&vec![0.25; 2400]); // capture was stalled for 50 ms, then delivered it all
        run(&rb, 100, 0, 0); // the smoothed fill level takes about a second to follow
        assert!(rb.fill_ms() > 60.0, "backlog not visible: {}", rb.fill_ms());
        run(&rb, 4000, 0, 0); // 40 s at <= 0.3 % trim
        assert_eq!(rb.stats(), (0, 0));
        assert!((rb.fill_ms() - TARGET_MS as f32).abs() < 5.0, "latency stuck at {} ms", rb.fill_ms());
    }

    #[test]
    fn silence_gap_recenters_instantly_and_silently() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 20, 0, 0);
        rb.write(&vec![0.25; 3000]); // burst: ~100 ms queued
        let mut out = vec![0.0f32; BLOCK];
        // Speech ends: the gate closes and only exact zeros follow.
        let mut worst_after_silence = 0.0f32;
        let mut played = Vec::new();
        for _ in 0..40 {
            rb.write_with_silence(&vec![0.0; BLOCK], true);
            rb.read(&mut out);
            played.extend_from_slice(&out);
        }
        // The backlog of 0.25 plays out first (~100 ms), then zeros; the re-centre must have fired
        // once the unread region was pure silence.
        assert!(rb.recenters() >= 1, "no silent re-centre happened");
        assert!((rb.fill_ms() - TARGET_MS as f32).abs() < 1.0, "fill {} after recentre", rb.fill_ms());
        assert_eq!(rb.stats(), (0, 0));
        for w in played.windows(2) {
            worst_after_silence = worst_after_silence.max((w[1] - w[0]).abs());
        }
        // Only the audio->silence edge of the original burst may step, never more than the signal.
        assert!(worst_after_silence <= 0.25 + 1e-6, "click of {worst_after_silence}");
    }

    #[test]
    fn recentre_never_jumps_over_audible_audio() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 20, 0, 0);
        rb.write(&vec![0.25; 3000]); // ~100 ms of audible backlog
        let before = rb.recenters();
        rb.write_with_silence(&vec![0.0; 100], true); // too little silence to cover the jump
        assert_eq!(rb.recenters(), before, "skipped over audible samples");
    }

    #[test]
    fn serves_large_render_reads() {
        for n in [960usize, 1440] {
            let rb = RingBuffer::new(48_000);
            let mut out = vec![0.0f32; n];
            for i in 0..2000 {
                // Capture delivers 10 ms at a time; render wakes up for 20-30 ms.
                for _ in 0..(n / BLOCK) {
                    rb.write(&vec![0.25; BLOCK]);
                }
                rb.read(&mut out);
                if i > 5 {
                    assert!(out[FADE..].iter().all(|&s| (s - 0.25).abs() < 1e-3), "gap in block {i} (n={n})");
                }
            }
            assert_eq!(rb.stats(), (0, 0), "n={n}");
        }
    }

    #[test]
    fn liveness_counters_advance() {
        let rb = RingBuffer::new(48_000);
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(rb.write_age_ms() >= 25 && rb.read_age_ms() >= 25);
        rb.write(&[0.1; 10]);
        let mut o = [0.0f32; 4];
        rb.read(&mut o);
        assert!(rb.write_age_ms() < 25 && rb.read_age_ms() < 25);
    }

    #[test]
    fn rate_correction_is_click_free() {
        // A 440 Hz tone while the servo drains a 20 ms backlog and then tracks drift: the largest
        // sample-to-sample step must stay close to the tone's own slope (a cut would be ~10x that).
        let rb = RingBuffer::new(48_000);
        let mut phase = 0usize;
        let mut tone = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let s = 0.5 * (std::f32::consts::TAU * 440.0 / 48_000.0 * phase as f32).sin();
                    phase += 1;
                    s
                })
                .collect()
        };
        rb.write(&tone(1920));
        let mut out = vec![0.0f32; BLOCK];
        rb.read(&mut out);
        rb.write(&tone(960)); // 20 ms burst on top
        let mut all = Vec::new();
        for i in 0..1500 {
            rb.write(&tone(if i % 20 == 0 { BLOCK + 1 } else { BLOCK }));
            rb.read(&mut out);
            all.extend_from_slice(&out);
        }
        assert_eq!(rb.stats(), (0, 0));
        let max_step = all[FADE * 2..].windows(2).map(|p| (p[1] - p[0]).abs()).fold(0.0f32, f32::max);
        let slope = 0.5 * std::f32::consts::TAU * 440.0 / 48_000.0;
        assert!(max_step < slope * 1.1, "discontinuity: step {max_step} vs tone slope {slope}");
    }

    /// Forces one underrun on a primed buffer: a read that wants more than is queued.
    fn force_underrun(rb: &RingBuffer) {
        rb.write(&vec![0.3; 4500]); // enough to (re)prime for a 2400-sample read
        let mut o = vec![0.0f32; 2400];
        rb.read(&mut o); // primes (if needed) and plays 2400
        rb.read(&mut o); // only ~600 left: underrun
    }

    #[test]
    fn cushion_idles_at_35_ms_and_expands_on_underruns_up_to_65() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 100, 0, 0);
        assert!((rb.target_ms() - 35.0).abs() < 1e-3, "idle cushion {}", rb.target_ms());
        force_underrun(&rb);
        assert_eq!(rb.stats().0, 1);
        assert!((rb.target_ms() - 50.0).abs() < 0.01, "one underrun should add 15 ms, got {}", rb.target_ms());
        force_underrun(&rb);
        force_underrun(&rb);
        force_underrun(&rb);
        assert!((rb.target_ms() - 65.0).abs() < 0.01, "cushion must cap at 65 ms, got {}", rb.target_ms());
    }

    #[test]
    fn jitter_reports_expand_the_cushion_by_10_ms() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 50, 0, 0);
        rb.note_jitter();
        run(&rb, 1, 0, 0); // applied by the reader
        assert!((rb.target_ms() - 45.0).abs() < 0.01, "got {}", rb.target_ms());
        // Several reports between two reads count once per read, not once per report.
        for _ in 0..5 {
            rb.note_jitter();
        }
        run(&rb, 1, 0, 0);
        assert!((rb.target_ms() - 55.0).abs() < 0.01, "got {}", rb.target_ms());
    }

    #[test]
    fn the_first_dropout_ends_quickly_even_though_the_cushion_grows() {
        // The re-prime level comes from the cushion as it was before the underrun grew it.
        assert_eq!(reprime_ms(35.0), 25.0);
        assert_eq!(reprime_ms(50.0), 40.0);
        assert_eq!(reprime_ms(65.0), 55.0);
        assert_eq!(reprime_ms(30.0), 25.0);
    }

    #[test]
    fn cushion_relaxes_back_after_30_s_without_glitches() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 100, 0, 0);
        force_underrun(&rb);
        force_underrun(&rb);
        assert!(rb.target_ms() > 60.0);
        let (u0, _) = rb.stats();
        // 25 s of clean playback: nothing happens yet.
        run(&rb, 2500, 0, 0);
        assert!(rb.target_ms() > 60.0, "relaxed after only 25 s: {}", rb.target_ms());
        // From 30 s on it shrinks smoothly (2 ms/s) ...
        run(&rb, 1000, 0, 0); // 35 s
        let mid = rb.target_ms();
        assert!(mid < 60.0 && mid > 35.0, "should be mid-way after 35 s, got {mid}");
        // ... and is back at 35 ms after another 20 s, with the fill following and no glitch.
        run(&rb, 6000, 0, 0);
        assert!((rb.target_ms() - 35.0).abs() < 0.01, "got {}", rb.target_ms());
        assert!((rb.fill_ms() - 35.0).abs() < 6.0, "fill {} did not follow the cushion", rb.fill_ms());
        assert_eq!(rb.stats().0, u0, "relaxing must not cause underruns");
    }

    #[test]
    fn a_new_glitch_restarts_the_relax_timer() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 100, 0, 0);
        force_underrun(&rb);
        run(&rb, 2900, 0, 0); // 29 s
        force_underrun(&rb); // back to 65 ms, timer restarted
        run(&rb, 2900, 0, 0); // another 29 s: still not relaxing
        assert!((rb.target_ms() - 65.0).abs() < 0.01, "got {}", rb.target_ms());
    }

    #[test]
    fn silent_recentre_follows_a_relaxed_cushion() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 100, 0, 0);
        rb.note_jitter();
        rb.note_jitter();
        run(&rb, 1, 0, 0);
        assert!(rb.target_ms() > 40.0);
        // Pure silence while the cushion is above the idle level: the buffer can re-centre inaudibly.
        let mut out = vec![0.0f32; BLOCK];
        for _ in 0..4500 {
            rb.write_with_silence(&vec![0.0; BLOCK], true);
            rb.read(&mut out);
        }
        assert!((rb.target_ms() - 35.0).abs() < 0.01);
        assert!((rb.fill_ms() - 35.0).abs() < 1.5, "fill {}", rb.fill_ms());
    }
}
