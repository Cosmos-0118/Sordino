//! Mono float ring buffer bridging the capture clock to the render clock.
//!
//! The two clocks never agree exactly, and the capture side also stalls now and then (a game
//! hogging the CPU, a USB hiccup) and then delivers a burst of audio at once. A plain FIFO turns
//! every such burst into latency that never goes away, and "fixes" long-term drift by cutting
//! audio (clicks) or inserting silence (dropouts). Instead the read side is a servo: it measures
//! the smoothed fill level and plays back a hair faster or slower (at most 2 %, cubic-interpolated)
//! so the latency always glides back to [`TARGET_MS`] without a single audible discontinuity.
//! Hard cuts remain only as a last resort for stalls longer than [`MAX_FILL_MS`], and an underrun
//! fades out and back in rather than clicking.

use std::sync::Mutex;

/// Latency the servo steers the buffer towards.
const TARGET_MS: f64 = 30.0;
/// After an underrun, playback resumes once this much audio is queued (the servo refills the rest).
const REPRIME_MS: f64 = 15.0;
/// Beyond this much queued audio (a real stall) the oldest audio is dropped outright.
const MAX_FILL_MS: f64 = 200.0;
/// Largest playback-rate correction (2 % is about a third of a semitone, and only while recovering).
const MAX_TRIM: f64 = 0.02;
/// Seconds over which the servo removes a fill error (smaller = more aggressive).
const SERVO_SECS: f64 = 1.0;
/// Smoothing of the measured fill level, per `read` call (about 0.5 s at 10 ms blocks).
const FILL_ALPHA: f64 = 0.02;
/// Fade length (samples, 2 ms at 48 kHz) used when playback stops or restarts.
const FADE: usize = 96;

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
    underruns: u64,
    overflows: u64,
}

pub struct RingBuffer {
    inner: Mutex<Inner>,
    sr: f64,
    target: f64,
    reprime: f64,
    max_fill: f64,
}

impl RingBuffer {
    pub fn new(sample_rate: u32) -> Self {
        let sr = sample_rate as f64;
        let cap = (sr * 0.5) as usize;
        Self {
            inner: Mutex::new(Inner {
                buf: vec![0.0; cap],
                w: 0,
                pos: 0.0,
                primed: false,
                ever_primed: false,
                fade_in: false,
                fill_avg: 0.0,
                underruns: 0,
                overflows: 0,
            }),
            sr,
            target: sr * TARGET_MS / 1000.0,
            reprime: sr * REPRIME_MS / 1000.0,
            max_fill: sr * MAX_FILL_MS / 1000.0,
        }
    }

    pub fn write(&self, data: &[f32]) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cap = g.buf.len();
        // A single write bigger than the buffer would wrap over itself; keep only its tail.
        let data = if data.len() > cap { &data[data.len() - cap..] } else { data };
        let w = g.w;
        for (i, s) in data.iter().enumerate() {
            g.buf[(w + i) % cap] = *s;
        }
        g.w += data.len();
        if g.w as f64 - g.pos > self.max_fill {
            // A stall long enough that catching up by rate trimming would take seconds: skip ahead.
            g.pos = g.w as f64 - self.target;
            g.overflows += 1;
            g.fade_in = true;
        }
    }

    /// Fills `out`. Silence while priming; a faded edge around any underrun.
    pub fn read(&self, out: &mut [f32]) {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let g = &mut *g;
        let n = out.len();
        let fill = g.w as f64 - g.pos;

        if !g.primed {
            let base = if g.ever_primed { self.reprime } else { self.target };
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
        let trim = ((g.fill_avg - self.target) / (self.sr * SERVO_SECS)).clamp(-MAX_TRIM, MAX_TRIM);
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

        if produced < n {
            g.underruns += 1;
            g.primed = false;
            let m = produced.min(FADE);
            for k in 0..m {
                out[produced - m + k] *= 1.0 - (k + 1) as f32 / m as f32;
            }
            out[produced..].fill(0.0);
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
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (g.underruns, g.overflows)
    }

    /// Smoothed amount of queued audio in milliseconds (the buffer's share of the mic latency).
    pub fn fill_ms(&self) -> f32 {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.primed { (g.fill_avg / self.sr * 1000.0) as f32 } else { 0.0 }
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
        rb.write(&vec![0.5; 2000]); // above the 30 ms (1440) cushion
        rb.read(&mut out);
        assert!(out[FADE - 1..].iter().all(|&s| (s - 0.5).abs() < 1e-6), "audio altered");
        assert!(out[0].abs() < 0.05, "no fade-in");
    }

    #[test]
    fn long_stall_drops_old_audio() {
        let rb = RingBuffer::new(48_000);
        rb.write(&vec![0.1; 20_000]); // above 200 ms (9600)
        assert_eq!(rb.stats().1, 1);
        let mut out = [0.0f32; 200];
        rb.read(&mut out);
        assert!(out[FADE..].iter().all(|&s| (s - 0.1).abs() < 1e-6));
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
        rb.write(&vec![0.3; 1000]); // refills past the re-prime level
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
    fn backlog_after_a_stall_drains_instead_of_sticking() {
        let rb = RingBuffer::new(48_000);
        run(&rb, 20, 0, 0);
        rb.write(&vec![0.25; 4800]); // capture was stalled for 100 ms, then delivered it all
        run(&rb, 100, 0, 0); // the smoothed fill level takes about a second to follow
        assert!(rb.fill_ms() > 60.0, "backlog not visible: {}", rb.fill_ms());
        run(&rb, 1500, 0, 0); // 15 s
        assert_eq!(rb.stats(), (0, 0));
        assert!((rb.fill_ms() - TARGET_MS as f32).abs() < 5.0, "latency stuck at {} ms", rb.fill_ms());
    }

    #[test]
    fn rate_correction_is_click_free() {
        // A 440 Hz tone while the servo drains a 120 ms backlog and then tracks drift: the largest
        // sample-to-sample step must stay close to the tone's own slope (a cut would be ~10x that).
        let rb = RingBuffer::new(48_000);
        let mut phase = 0usize;
        let mut tone = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let s = 0.5 * (std::f32::consts::TAU * 440.0 * phase as f32 / 48_000.0).sin();
                    phase += 1;
                    s
                })
                .collect()
        };
        rb.write(&tone(1920));
        let mut out = vec![0.0f32; BLOCK];
        rb.read(&mut out);
        rb.write(&tone(5760)); // 120 ms burst on top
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
}
