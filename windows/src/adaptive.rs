//! Continuous CPU x acoustic-quality governor.
//!
//! Sordino ships three neural engines of very different cost and quality (DeepFilterNet3 ~5 % of one
//! core, DPDFNet-2 ~10 %, DPDFNet-8 ~32 % and much more under cache contention). Which one is *right*
//! depends on two things that change while you play:
//!
//! * how busy the machine is (a game that needs every core makes the heavy models glitch), and
//! * how noisy the room is (in a quiet room the light model sounds as good; a loud fan needs the
//!   heavy one).
//!
//! This module holds the pure, OS-free logic: a [`NoiseMeter`] that classifies the room from the raw
//! microphone signal, a [`PressureTracker`] that turns cumulative glitch counters into sliding
//! windows, and the [`Controller`] state machine that turns [`Snapshot`]s of all of it into engine
//! switches. Everything is deterministic and driven by an explicit clock, so it is unit-tested
//! without audio hardware. The glue (polling the CPU, preparing the next model in the background,
//! the click-free swap) lives in `pipeline.rs` and `dsp.rs`.

use crate::dsp::Engine;
use std::collections::VecDeque;

// ---------------------------------------------------------------- acoustic level

/// How demanding the room is for the denoiser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcousticLevel {
    /// Ambient floor below -48 dBFS: a clean room, the light engine sounds as good.
    Quiet,
    /// -48..=-36 dBFS: a typical room (PC fans, keyboard).
    Moderate,
    /// Above -36 dBFS: a loud desk fan, AC, heavy background noise.
    Heavy,
}

impl AcousticLevel {
    pub fn to_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => AcousticLevel::Quiet,
            2 => AcousticLevel::Heavy,
            _ => AcousticLevel::Moderate,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            AcousticLevel::Quiet => "quiet",
            AcousticLevel::Moderate => "moderate",
            AcousticLevel::Heavy => "heavy",
        }
    }
}

/// Frames (10 ms) per measurement block of the noise meter.
const BLOCK_FRAMES: u32 = 50;
/// Number of recent block minima the ambient estimate is the median of (4 s).
const BLOCKS: usize = 8;
/// The minimum RMS of a 10 ms frame of stationary noise sits a little under its mean: add it back.
const MIN_BIAS_DB: f32 = 1.5;
const QUIET_DB: f32 = -48.0;
const HEAVY_DB: f32 = -36.0;
/// Hysteresis around the two class boundaries (dB).
const HYST_DB: f32 = 2.0;
/// A new class must persist this long before it is adopted (1 s).
const CLASS_DWELL_FRAMES: u32 = 100;

#[inline]
fn lin_to_db(x: f32) -> f32 {
    20.0 * x.max(1e-7).log10()
}

/// Classifies the room's ambient noise from the raw (high-passed, pre-denoiser) microphone signal.
///
/// The ambient level is the median of the last eight 0.5 s block minima of the frame RMS: speech
/// leaves gaps between words, so the block minimum follows the room and not the talker, and the
/// median shrugs off a single quiet or noisy block. Impulsive activity (keyboard, mouse clicks)
/// nudges the estimate up by a few dB. The class has hysteresis and a 1 s dwell so it never flaps.
pub struct NoiseMeter {
    block_min: f32,
    block_frames: u32,
    blocks: [f32; BLOCKS],
    n_blocks: usize,
    pos: usize,
    /// Leaky count of recent impulsive frames (decays over ~2 s).
    impulses: f32,
    ambient_db: f32,
    effective_db: f32,
    level: AcousticLevel,
    candidate: AcousticLevel,
    candidate_frames: u32,
}

impl Default for NoiseMeter {
    fn default() -> Self {
        Self::new()
    }
}

impl NoiseMeter {
    pub fn new() -> Self {
        Self {
            block_min: f32::MAX,
            block_frames: 0,
            blocks: [0.0; BLOCKS],
            n_blocks: 0,
            pos: 0,
            impulses: 0.0,
            ambient_db: -60.0,
            effective_db: -60.0,
            level: AcousticLevel::Moderate,
            candidate: AcousticLevel::Moderate,
            candidate_frames: 0,
        }
    }

    pub fn level(&self) -> AcousticLevel {
        self.level
    }

    /// True once enough audio (1 s) has been heard for the ambient estimate to mean something.
    pub fn is_ready(&self) -> bool {
        self.n_blocks >= 2
    }

    /// Estimated ambient noise floor (dBFS), including the transient-activity nudge.
    pub fn ambient_db(&self) -> f32 {
        self.effective_db
    }

    /// Feeds one 10 ms frame of the raw microphone signal.
    pub fn push_frame(&mut self, frame: &[f32]) {
        let mut e = 0.0f32;
        let mut peak = 0.0f32;
        for &s in frame {
            e += s * s;
            peak = peak.max(s.abs());
        }
        self.push(( e / frame.len().max(1) as f32).sqrt(), peak);
    }

    /// Feeds one frame's RMS and peak.
    pub fn push(&mut self, rms: f32, peak: f32) {
        self.block_min = self.block_min.min(rms);
        self.block_frames += 1;

        // Impulse / transient activity: a sharp peak well above the room that is not a sustained
        // (speech-like) level. Stationary noise and voiced speech have a modest crest factor.
        let amb_lin = 10f32.powf(self.ambient_db / 20.0);
        let impulsive = peak > 0.004 && peak > rms * 6.0 && rms > amb_lin * 1.5;
        self.impulses = self.impulses * 0.995 + if impulsive { 1.0 } else { 0.0 };

        if self.block_frames >= BLOCK_FRAMES {
            self.blocks[self.pos] = self.block_min;
            self.pos = (self.pos + 1) % BLOCKS;
            self.n_blocks = (self.n_blocks + 1).min(BLOCKS);
            self.block_min = f32::MAX;
            self.block_frames = 0;
            let mut sorted = self.blocks;
            let n = self.n_blocks;
            // Only the filled part of the ring takes part (the rest are zeros from `new`).
            let live = &mut sorted[..n];
            live.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let median = if n % 2 == 1 { live[n / 2] } else { 0.5 * (live[n / 2 - 1] + live[n / 2]) };
            self.ambient_db = (lin_to_db(median) + MIN_BIAS_DB).clamp(-100.0, 0.0);
        }
        // Not trusted until two blocks (1 s) exist.
        if self.n_blocks < 2 {
            return;
        }
        let bonus = (self.impulses * 0.75).min(3.0);
        self.effective_db = (self.ambient_db + bonus).min(0.0);

        let want = classify(self.level, self.effective_db);
        if want == self.level {
            self.candidate = want;
            self.candidate_frames = 0;
        } else {
            if want == self.candidate {
                self.candidate_frames += 1;
            } else {
                self.candidate = want;
                self.candidate_frames = 1;
            }
            if self.candidate_frames >= CLASS_DWELL_FRAMES {
                self.level = want;
                self.candidate_frames = 0;
            }
        }
    }
}

/// The class `db` belongs to, with hysteresis around the boundaries relative to the `current` class.
fn classify(current: AcousticLevel, db: f32) -> AcousticLevel {
    use AcousticLevel::*;
    match current {
        Quiet => {
            if db <= QUIET_DB + HYST_DB {
                Quiet
            } else if db > HEAVY_DB + HYST_DB {
                Heavy
            } else {
                Moderate
            }
        }
        Moderate => {
            if db < QUIET_DB - HYST_DB {
                Quiet
            } else if db > HEAVY_DB + HYST_DB {
                Heavy
            } else {
                Moderate
            }
        }
        Heavy => {
            if db >= HEAVY_DB - HYST_DB {
                Heavy
            } else if db < QUIET_DB - HYST_DB {
                Quiet
            } else {
                Moderate
            }
        }
    }
}

// ---------------------------------------------------------------- pressure windows

/// Turns cumulative counters (slow DSP frames, dropped audio, ring underruns) into counts over the
/// last few seconds.
#[derive(Default)]
pub struct PressureTracker {
    samples: VecDeque<(f64, u64, u64)>,
}

/// Window over which slow DSP frames are counted.
pub const SLOW_WINDOW_S: f64 = 2.0;
/// Window over which dropped audio and ring underruns are counted.
pub const OVERRUN_WINDOW_S: f64 = 3.0;

impl PressureTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forgets history, taking the current totals as the new baseline (after an engine switch the
    /// events caused by the old engine must not count against the new one).
    pub fn reset(&mut self, now: f64, slow_total: u64, overrun_total: u64) {
        self.samples.clear();
        self.samples.push_back((now, slow_total, overrun_total));
    }

    /// Records the cumulative totals at `now` (seconds) and returns
    /// `(slow frames in the last 2 s, overruns in the last 3 s)`.
    pub fn update(&mut self, now: f64, slow_total: u64, overrun_total: u64) -> (u32, u32) {
        self.samples.push_back((now, slow_total, overrun_total));
        while self.samples.len() > 2 && now - self.samples[1].0 >= OVERRUN_WINDOW_S {
            self.samples.pop_front();
        }
        // Baseline for a window: the newest sample that is at least `w` old (or the oldest we have).
        let base = |w: f64| -> (u64, u64) {
            let mut b = self.samples[0];
            for s in &self.samples {
                if now - s.0 >= w {
                    b = *s;
                } else {
                    break;
                }
            }
            (b.1, b.2)
        };
        let slow = slow_total.saturating_sub(base(SLOW_WINDOW_S).0);
        let over = overrun_total.saturating_sub(base(OVERRUN_WINDOW_S).1);
        (slow.min(u32::MAX as u64) as u32, over.min(u32::MAX as u64) as u32)
    }
}

// ---------------------------------------------------------------- controller

/// Everything the controller looks at, sampled by the caller.
#[derive(Clone, Copy, Debug)]
pub struct Snapshot {
    /// Smoothed wall time of one 10 ms DSP frame, in microseconds.
    pub dsp_ema_us: f32,
    /// Frames slower than the slow-frame threshold in the last 2 s.
    pub slow_frames_2s: u32,
    /// Dropped raw audio plus ring underruns in the last 3 s.
    pub overruns_3s: u32,
    /// Smoothed system-wide CPU utilisation, 0..=1.
    pub sys_cpu: f32,
    pub acoustic: AcousticLevel,
}

impl Snapshot {
    pub fn calm(acoustic: AcousticLevel) -> Self {
        Self { dsp_ema_us: 500.0, slow_frames_2s: 0, overruns_3s: 0, sys_cpu: 0.2, acoustic }
    }
}

/// How the engine is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Smart: continuously pick the best engine for the CPU headroom and the room.
    Auto,
    /// The user pinned this engine. With CPU protection on it still steps *down* under starvation
    /// and returns to the pinned engine once the CPU recovers.
    Pinned(Engine),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// The DSP thread is missing its deadlines right now.
    Overload,
    /// The CPU is nearly saturated: step down before glitches happen.
    HighCpu,
    /// The room is quiet: the light engine is as good.
    QuietRoom,
    /// Headroom is back (and the room needs it): step up.
    Recovered,
    /// The user changed the selection.
    ModeChange,
    /// The engine failed to load.
    Unavailable,
}

/// An engine change the caller should carry out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Switch {
    pub to: Engine,
    /// Swap immediately (the DSP is overloaded); otherwise wait for a quiet moment.
    pub emergency: bool,
    pub why: Why,
}

// Tunables (see the module docs / task spec).
const OVERLOAD_EMA_US: f32 = 6_500.0;
const OVERLOAD_SLOW_FRAMES: u32 = 5;
const OVERLOAD_OVERRUNS: u32 = 2;
/// Dwell before a proactive (high-CPU) step down.
const PROACTIVE_DWELL_S: f64 = 2.5;
const QUIET_ROOM_S: f64 = 10.0;
const QUIET_ROOM_CPU: f32 = 0.45;
const COOLDOWN_AFTER_PROACTIVE_S: f64 = 15.0;
const COOLDOWN_AFTER_OVERLOAD_S: f64 = 25.0;
const COOLDOWN_AFTER_UP_S: f64 = 10.0;
const UP_TO_2_CPU: f32 = 0.72;
const UP_TO_2_DWELL_S: f64 = 5.0;
const UP_TO_8_CPU: f32 = 0.48;
const UP_TO_8_DWELL_S: f64 = 8.0;
const UP_MAX_EMA_US: f32 = 3_000.0;
/// After a switch the smoothed frame time still reflects the old engine for a moment.
const SETTLE_S: f64 = 0.6;
/// At startup above this CPU load the cheapest engine is chosen.
const START_LOW_CPU: f32 = 0.85;

/// The neural tiers, cheapest first.
const LADDER: [Engine; 3] = [Engine::DeepFilter3, Engine::Dpdfnet2, Engine::Dpdfnet8];

fn tier(e: Engine) -> Option<usize> {
    LADDER.iter().position(|&x| x == e)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Down {
    Overload,
    Proactive,
}

/// The governor state machine. Pure: it only sees [`Snapshot`]s and a clock in seconds.
pub struct Controller {
    mode: Mode,
    protect: bool,
    /// Which ladder tiers can actually be loaded.
    avail: [bool; 3],
    current: Engine,
    limited: bool,
    last_switch: f64,
    last_down: Option<(f64, Down)>,
    last_up: Option<f64>,
    // Sustained-condition timers (start time of the current run of the condition).
    hi_cpu_since: Option<f64>,
    quiet_since: Option<f64>,
    up2_since: Option<f64>,
    up8_since: Option<f64>,
    last_cpu: f32,
}

impl Controller {
    /// `avail[i]` says whether `LADDER[i]` (DeepFilterNet3, DPDFNet-2, DPDFNet-8) is installed.
    /// `sys_cpu` is the current system load, used to pick a safe starting engine.
    pub fn new(mode: Mode, protect: bool, avail: [bool; 3], sys_cpu: f32) -> Self {
        let mut c = Self {
            mode,
            protect,
            avail,
            current: Engine::Rnnoise,
            limited: false,
            last_switch: f64::NEG_INFINITY,
            last_down: None,
            last_up: None,
            hi_cpu_since: None,
            quiet_since: None,
            up2_since: None,
            up8_since: None,
            last_cpu: sys_cpu,
        };
        c.current = c.initial(sys_cpu);
        c
    }

    /// Convenience: availability straight from the installed models.
    pub fn avail_from_models() -> [bool; 3] {
        [Engine::DeepFilter3.is_available(), Engine::Dpdfnet2.is_available(), Engine::Dpdfnet8.is_available()]
    }

    fn any_neural(&self) -> bool {
        self.avail.iter().any(|&a| a)
    }

    fn highest(&self) -> Option<Engine> {
        (0..3).rev().find(|&i| self.avail[i]).map(|i| LADDER[i])
    }

    fn lowest(&self) -> Option<Engine> {
        (0..3).find(|&i| self.avail[i]).map(|i| LADDER[i])
    }

    /// The best available engine at or below `e` (or the lowest available if none is lower).
    fn at_or_below(&self, e: Engine) -> Option<Engine> {
        let t = tier(e)?;
        (0..=t).rev().find(|&i| self.avail[i]).map(|i| LADDER[i]).or_else(|| self.lowest())
    }

    fn initial(&self, sys_cpu: f32) -> Engine {
        if !self.any_neural() {
            return Engine::Rnnoise;
        }
        match self.mode {
            Mode::Pinned(e) => match tier(e) {
                None => e, // RNNoise pinned by the user
                Some(t) if self.avail[t] => e,
                Some(_) => self.at_or_below(e).unwrap_or(Engine::Rnnoise),
            },
            Mode::Auto => {
                if sys_cpu >= START_LOW_CPU {
                    return self.lowest().unwrap_or(Engine::Rnnoise);
                }
                // Start on DPDFNet-2 (fast and safe), else the nearest tier that is installed.
                [Engine::Dpdfnet2, Engine::DeepFilter3, Engine::Dpdfnet8]
                    .into_iter()
                    .find(|&e| self.avail[tier(e).unwrap()])
                    .unwrap_or(Engine::Rnnoise)
            }
        }
    }

    /// The highest engine this selection may use.
    fn ceiling(&self) -> Option<Engine> {
        match self.mode {
            Mode::Auto => self.highest(),
            Mode::Pinned(e) => tier(e).and_then(|_| self.at_or_below(e)),
        }
    }

    /// The engine currently in effect (or being switched to).
    pub fn current(&self) -> Engine {
        self.current
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// True when the engine is lower than it would otherwise be because the CPU is busy.
    pub fn cpu_limited(&self) -> bool {
        self.limited
    }

    /// True when the engine ladder may still move (so the caller keeps feeding snapshots).
    fn adapting(&self) -> bool {
        if tier(self.current).is_none() {
            return false;
        }
        match self.mode {
            Mode::Auto => self.any_neural(),
            Mode::Pinned(_) => self.protect && self.any_neural(),
        }
    }

    fn lower(&self) -> Option<Engine> {
        let t = tier(self.current)?;
        (0..t).rev().find(|&i| self.avail[i]).map(|i| LADDER[i])
    }

    fn higher(&self) -> Option<Engine> {
        let t = tier(self.current)?;
        let cap = self.ceiling().and_then(tier)?;
        (t + 1..=cap).find(|&i| self.avail[i]).map(|i| LADDER[i])
    }

    fn reset_timers(&mut self) {
        self.hi_cpu_since = None;
        self.quiet_since = None;
        self.up2_since = None;
        self.up8_since = None;
    }

    fn go(&mut self, now: f64, to: Engine, why: Why, emergency: bool) -> Switch {
        let up = tier(to) > tier(self.current);
        self.limited = match why {
            Why::Overload => {
                self.last_down = Some((now, Down::Overload));
                true
            }
            Why::HighCpu => {
                self.last_down = Some((now, Down::Proactive));
                true
            }
            Why::QuietRoom => {
                self.last_down = Some((now, Down::Proactive));
                false
            }
            // Recovered, or the user's own choice: no longer throttled.
            Why::Recovered | Why::ModeChange => false,
            Why::Unavailable => self.limited,
        };
        if up {
            self.last_up = Some(now);
        }
        self.current = to;
        self.last_switch = now;
        self.reset_timers();
        Switch { to, emergency, why }
    }

    /// The user changed the engine selection or the CPU-protection toggle.
    pub fn set_mode(&mut self, now: f64, mode: Mode, protect: bool) -> Option<Switch> {
        if mode == self.mode && protect == self.protect {
            return None;
        }
        self.mode = mode;
        self.protect = protect;
        self.last_down = None;
        self.reset_timers();
        let want = self.initial(self.last_cpu.min(START_LOW_CPU - 0.01));
        // A pinned engine is applied as chosen; Auto keeps what it has unless it is not allowed.
        let target = match mode {
            Mode::Pinned(_) => want,
            Mode::Auto => {
                if tier(self.current).is_some() {
                    self.current
                } else {
                    want
                }
            }
        };
        self.limited = false;
        if target != self.current {
            Some(self.go(now, target, Why::ModeChange, false))
        } else {
            None
        }
    }

    /// An engine could not be loaded: never pick it again, and fall back to `running`, the engine
    /// that is actually still processing audio.
    pub fn switch_failed(&mut self, failed: Engine, running: Engine) {
        if let Some(t) = tier(failed) {
            self.avail[t] = false;
        }
        self.current = running;
        self.reset_timers();
    }

    /// After a failed load at startup: the engine to try instead, from what is still installed
    /// (RNNoise only when nothing neural is left).
    pub fn replan(&mut self) -> Engine {
        self.reset_timers();
        self.current = self.initial(self.last_cpu);
        self.current
    }

    /// Evaluates one snapshot at time `now` (seconds). Returns the engine change to perform, if any.
    pub fn update(&mut self, now: f64, s: &Snapshot) -> Option<Switch> {
        self.last_cpu = s.sys_cpu;
        if !self.adapting() {
            return None;
        }
        let settled = now - self.last_switch >= SETTLE_S;
        let auto = self.mode == Mode::Auto;
        // A pinned engine is judged as if the room were loud: the user asked for quality.
        let acoustic = if auto { s.acoustic } else { AcousticLevel::Heavy };

        // 1. Immediate overload step-down: the DSP is already missing deadlines.
        let overloaded = (settled && s.dsp_ema_us > OVERLOAD_EMA_US)
            || s.slow_frames_2s >= OVERLOAD_SLOW_FRAMES
            || s.overruns_3s >= OVERLOAD_OVERRUNS;
        if overloaded {
            if let Some(lower) = self.lower() {
                return Some(self.go(now, lower, Why::Overload, true));
            }
        }

        // 2. Proactive high-CPU step-down, before glitches happen.
        let hi_cpu = match self.current {
            Engine::Dpdfnet8 => s.sys_cpu >= 0.80 || (s.sys_cpu >= 0.65 && acoustic != AcousticLevel::Heavy),
            Engine::Dpdfnet2 => s.sys_cpu >= 0.90 && (acoustic != AcousticLevel::Heavy || s.dsp_ema_us > 4_800.0),
            _ => false,
        };
        if hi_cpu {
            let since = *self.hi_cpu_since.get_or_insert(now);
            if now - since >= PROACTIVE_DWELL_S {
                if let Some(lower) = self.lower() {
                    return Some(self.go(now, lower, Why::HighCpu, false));
                }
            }
        } else {
            self.hi_cpu_since = None;
        }

        // 3. Quiet room (auto only): the light engine is as good, keep CPU and thermals low.
        if auto {
            if s.acoustic == AcousticLevel::Quiet {
                let since = *self.quiet_since.get_or_insert(now);
                let calm_after_up = self.last_up.is_none_or(|t| now - t >= COOLDOWN_AFTER_UP_S);
                if now - since >= QUIET_ROOM_S && s.sys_cpu >= QUIET_ROOM_CPU && calm_after_up && self.current != Engine::DeepFilter3 {
                    if let Some(lower) = self.avail[0].then_some(Engine::DeepFilter3) {
                        return Some(self.go(now, lower, Why::QuietRoom, false));
                    }
                }
            } else {
                self.quiet_since = None;
            }
        }

        // 4. Quality-driven step-up, with anti-flap cooldowns.
        let cooled = self.last_down.is_none_or(|(t, kind)| {
            now - t
                >= match kind {
                    Down::Overload => COOLDOWN_AFTER_OVERLOAD_S,
                    Down::Proactive => COOLDOWN_AFTER_PROACTIVE_S,
                }
        }) && self.last_up.is_none_or(|t| now - t >= COOLDOWN_AFTER_UP_S);
        let quiet_up_block = auto && s.acoustic == AcousticLevel::Quiet;
        let want_up = match self.current {
            Engine::DeepFilter3 => {
                let cond = s.sys_cpu < UP_TO_2_CPU
                    && s.dsp_ema_us < UP_MAX_EMA_US
                    && (!auto || matches!(s.acoustic, AcousticLevel::Moderate | AcousticLevel::Heavy));
                (cond, UP_TO_2_DWELL_S)
            }
            Engine::Dpdfnet2 => {
                let cond = s.sys_cpu < UP_TO_8_CPU
                    && s.dsp_ema_us < UP_MAX_EMA_US
                    && s.slow_frames_2s == 0
                    && s.overruns_3s == 0
                    && (!auto || s.acoustic == AcousticLevel::Heavy);
                (cond, UP_TO_8_DWELL_S)
            }
            _ => (false, 0.0),
        };
        let timer = if self.current == Engine::DeepFilter3 { &mut self.up2_since } else { &mut self.up8_since };
        if want_up.0 && !quiet_up_block {
            let since = *timer.get_or_insert(now);
            if cooled && settled && now - since >= want_up.1 {
                // One tier at a time (`higher` is the next installed tier up to the ceiling).
                if let Some(higher) = self.higher() {
                    return Some(self.go(now, higher, Why::Recovered, false));
                }
            }
        } else {
            *timer = None;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use AcousticLevel::*;

    const ALL: [bool; 3] = [true, true, true];

    fn auto(cpu: f32) -> Controller {
        Controller::new(Mode::Auto, true, ALL, cpu)
    }

    /// Runs the controller with a constant snapshot for `secs` (4 ticks per second), returning the
    /// first switch and when it happened.
    fn run(c: &mut Controller, t: &mut f64, secs: f64, s: Snapshot) -> Option<(f64, Switch)> {
        let end = *t + secs;
        while *t < end {
            *t += 0.25;
            if let Some(sw) = c.update(*t, &s) {
                return Some((*t, sw));
            }
        }
        None
    }

    fn snap(cpu: f32, a: AcousticLevel) -> Snapshot {
        Snapshot { sys_cpu: cpu, ..Snapshot::calm(a) }
    }

    #[test]
    fn auto_starts_on_dpdfnet2_or_deepfilter_when_the_cpu_is_pinned() {
        assert_eq!(auto(0.3).current(), Engine::Dpdfnet2);
        assert_eq!(auto(0.85).current(), Engine::DeepFilter3);
        assert_eq!(auto(0.99).current(), Engine::DeepFilter3);
        // Missing models: nearest installed tier.
        assert_eq!(Controller::new(Mode::Auto, true, [true, false, true], 0.2).current(), Engine::DeepFilter3);
        assert_eq!(Controller::new(Mode::Auto, true, [false, false, true], 0.2).current(), Engine::Dpdfnet8);
    }

    #[test]
    fn rnnoise_is_never_chosen_while_a_neural_model_exists() {
        for avail in [[true, false, false], [false, true, false], [false, false, true], ALL] {
            for cpu in [0.0, 0.5, 0.95] {
                let c = Controller::new(Mode::Auto, true, avail, cpu);
                assert_ne!(c.current(), Engine::Rnnoise, "{avail:?} @ {cpu}");
            }
        }
        let c = Controller::new(Mode::Auto, true, [false; 3], 0.2);
        assert_eq!(c.current(), Engine::Rnnoise);
        let mut c = c;
        assert_eq!(c.update(1.0, &Snapshot { dsp_ema_us: 50_000.0, ..Snapshot::calm(Heavy) }), None);
    }

    #[test]
    fn overload_steps_down_immediately_and_flags_an_emergency() {
        let mut c = Controller::new(Mode::Pinned(Engine::Dpdfnet8), true, ALL, 0.3);
        assert_eq!(c.current(), Engine::Dpdfnet8);
        let sw = c.update(10.0, &Snapshot { dsp_ema_us: 7_000.0, ..Snapshot::calm(Heavy) }).unwrap();
        assert_eq!((sw.to, sw.emergency, sw.why), (Engine::Dpdfnet2, true, Why::Overload));
        assert!(c.cpu_limited());
        // Slow frames alone are enough, and a second overload keeps stepping down (after settling).
        let sw = c.update(11.0, &Snapshot { slow_frames_2s: 5, ..Snapshot::calm(Heavy) }).unwrap();
        assert_eq!((sw.to, sw.emergency), (Engine::DeepFilter3, true));
        // Nothing below DeepFilterNet3.
        assert_eq!(c.update(12.0, &Snapshot { overruns_3s: 9, dsp_ema_us: 90_000.0, ..Snapshot::calm(Heavy) }), None);
        assert_eq!(c.current(), Engine::DeepFilter3);
    }

    #[test]
    fn overruns_trigger_a_step_down() {
        let mut c = Controller::new(Mode::Pinned(Engine::Dpdfnet2), true, ALL, 0.3);
        assert_eq!(c.update(5.0, &Snapshot { overruns_3s: 1, ..Snapshot::calm(Heavy) }), None);
        let sw = c.update(5.5, &Snapshot { overruns_3s: 2, ..Snapshot::calm(Heavy) }).unwrap();
        assert_eq!(sw.to, Engine::DeepFilter3);
    }

    #[test]
    fn a_fresh_switch_ignores_the_smoothed_frame_time_of_the_old_engine() {
        let mut c = Controller::new(Mode::Pinned(Engine::Dpdfnet8), true, ALL, 0.3);
        let hot = Snapshot { dsp_ema_us: 8_000.0, ..Snapshot::calm(Heavy) };
        assert!(c.update(10.0, &hot).is_some());
        assert_eq!(c.update(10.2, &hot), None, "cascaded on stale EMA");
        assert!(c.update(10.7, &hot).is_some(), "still overloaded after settling");
    }

    #[test]
    fn proactive_stepdown_needs_sustained_cpu_and_depends_on_the_room() {
        // DPDFNet-8 in a heavy room tolerates up to 80 %.
        let mut c = Controller::new(Mode::Pinned(Engine::Dpdfnet8), true, ALL, 0.3);
        let mut t = 0.0;
        assert_eq!(run(&mut c, &mut t, 10.0, snap(0.70, Heavy)), None);
        // 80 %, but only for 1 s: no switch; the CPU dipping resets the dwell.
        assert_eq!(run(&mut c, &mut t, 1.0, snap(0.82, Heavy)), None);
        assert_eq!(run(&mut c, &mut t, 0.5, snap(0.5, Heavy)), None);
        assert_eq!(run(&mut c, &mut t, 2.0, snap(0.82, Heavy)), None, "dwell must restart");
        let (_, sw) = run(&mut c, &mut t, 2.0, snap(0.82, Heavy)).expect("sustained high CPU");
        assert_eq!((sw.to, sw.emergency, sw.why), (Engine::Dpdfnet2, false, Why::HighCpu));

        // Auto in a moderate room: 65 % is already too much for DPDFNet-8.
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        c.current = Engine::Dpdfnet8;
        let mut t = 0.0;
        let (at, sw) = run(&mut c, &mut t, 10.0, snap(0.66, Moderate)).expect("moderate room at 66 %");
        assert!(at >= 2.5 && at <= 3.5, "dwell {at}");
        assert_eq!(sw.to, Engine::Dpdfnet2);
    }

    #[test]
    fn dpdfnet2_steps_to_deepfilter_only_when_starved() {
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        assert_eq!(c.current(), Engine::Dpdfnet2);
        let mut t = 0.0;
        // Heavy room at 91 % with a healthy DSP: keep DPDFNet-2.
        assert_eq!(run(&mut c, &mut t, 6.0, snap(0.91, Heavy)), None);
        // ... unless the frame time shows pressure.
        let pressed = Snapshot { dsp_ema_us: 5_200.0, ..snap(0.91, Heavy) };
        let (_, sw) = run(&mut c, &mut t, 6.0, pressed).expect("pressure at 91 %");
        assert_eq!((sw.to, sw.why), (Engine::DeepFilter3, Why::HighCpu));
        // Moderate room: 91 % is enough by itself.
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        let mut t = 0.0;
        let (_, sw) = run(&mut c, &mut t, 6.0, snap(0.91, Moderate)).expect("moderate room at 91 %");
        assert_eq!(sw.to, Engine::DeepFilter3);
    }

    #[test]
    fn a_quiet_room_settles_on_deepfilter_after_ten_seconds() {
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        let mut t = 0.0;
        assert_eq!(run(&mut c, &mut t, 20.0, snap(0.30, Quiet)), None, "low CPU: nothing to save");
        let (_, sw) = run(&mut c, &mut t, 5.0, snap(0.46, Quiet)).expect("quiet room at 46 % CPU");
        assert_eq!((sw.to, sw.why, sw.emergency), (Engine::DeepFilter3, Why::QuietRoom, false));
        assert!(!c.cpu_limited(), "a quiet-room downshift is not CPU throttling");
        // A quiet spell that keeps getting interrupted never counts.
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        let mut t = 0.0;
        for _ in 0..10 {
            assert_eq!(run(&mut c, &mut t, 6.0, snap(0.5, Quiet)), None);
            assert_eq!(run(&mut c, &mut t, 1.0, snap(0.5, Moderate)), None);
        }
        assert_eq!(c.current(), Engine::Dpdfnet2);
    }

    #[test]
    fn step_up_waits_for_cooldown_dwell_headroom_and_a_noisy_room() {
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        let mut t = 100.0;
        // Overload at t=100: Dpdfnet2 -> DeepFilter3.
        let sw = c.update(t, &Snapshot { slow_frames_2s: 6, ..Snapshot::calm(Moderate) }).unwrap();
        assert_eq!(sw.to, Engine::DeepFilter3);
        // Calm again, moderate room: must wait 25 s after an overload downshift.
        assert_eq!(run(&mut c, &mut t, 24.0, snap(0.40, Moderate)), None);
        let (at, sw) = run(&mut c, &mut t, 10.0, snap(0.40, Moderate)).expect("recovery");
        assert!(at - 100.0 >= 25.0, "stepped up after only {} s", at - 100.0);
        assert_eq!((sw.to, sw.why), (Engine::Dpdfnet2, Why::Recovered));
        assert!(!c.cpu_limited());
        // DPDFNet-2 -> DPDFNet-8 needs a heavy room, <48 % CPU for 8 s and 10 s since the last upshift.
        let t0 = t;
        assert_eq!(run(&mut c, &mut t, 30.0, snap(0.40, Moderate)), None, "moderate room must stay on DPDFNet-2");
        assert_eq!(run(&mut c, &mut t, 30.0, snap(0.60, Heavy)), None, "60 % CPU is too busy for DPDFNet-8");
        let t1 = t;
        let (at, sw) = run(&mut c, &mut t, 20.0, snap(0.40, Heavy)).expect("heavy room at 40 % CPU");
        assert!(at - t1 >= 8.0 && at - t0 >= 10.0);
        assert_eq!(sw.to, Engine::Dpdfnet8);
    }

    #[test]
    fn proactive_downshift_cools_down_for_fifteen_seconds() {
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        c.current = Engine::Dpdfnet8;
        let mut t = 0.0;
        let (at, sw) = run(&mut c, &mut t, 10.0, snap(0.85, Heavy)).expect("downshift");
        assert_eq!(sw.to, Engine::Dpdfnet2);
        // Even a perfectly calm heavy room cannot bring DPDFNet-8 back within 15 s.
        let mut t = at;
        assert_eq!(run(&mut c, &mut t, 14.0, snap(0.20, Heavy)), None);
        assert!(run(&mut c, &mut t, 10.0, snap(0.20, Heavy)).is_some());
    }

    #[test]
    fn a_flapping_cpu_never_makes_the_engine_flap() {
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        let mut switches = 0;
        let mut t = 0.0;
        // Ten minutes of a CPU load oscillating between 40 % and 85 % every 3 s, heavy room.
        for i in 0..2400 {
            t += 0.25;
            let cpu = if (i / 12) % 2 == 0 { 0.40 } else { 0.85 };
            if c.update(t, &snap(cpu, Heavy)).is_some() {
                switches += 1;
            }
        }
        assert!(switches <= 40, "{switches} switches in 10 minutes");
    }

    #[test]
    fn pinned_engine_is_left_alone_without_protection_and_protected_with_it() {
        let mut c = Controller::new(Mode::Pinned(Engine::Dpdfnet8), false, ALL, 0.3);
        let bad = Snapshot { dsp_ema_us: 50_000.0, slow_frames_2s: 99, overruns_3s: 99, sys_cpu: 1.0, ..Snapshot::calm(Quiet) };
        for i in 0..100 {
            assert_eq!(c.update(i as f64, &bad), None);
        }
        assert_eq!(c.current(), Engine::Dpdfnet8);

        // With protection: steps down under starvation, and climbs back to the pinned engine only.
        let mut c = Controller::new(Mode::Pinned(Engine::Dpdfnet8), true, ALL, 0.3);
        let mut t = 10.0;
        assert!(c.update(t, &Snapshot { slow_frames_2s: 9, ..Snapshot::calm(Quiet) }).is_some());
        assert_eq!(c.current(), Engine::Dpdfnet2);
        // The room doesn't matter for a pinned engine: it returns as soon as the CPU allows.
        let (_, sw) = run(&mut c, &mut t, 60.0, snap(0.30, Quiet)).expect("return to the pinned engine");
        assert_eq!(sw.to, Engine::Dpdfnet8);
        assert_eq!(run(&mut c, &mut t, 120.0, snap(0.10, Heavy)), None, "never above the pinned engine");
        // A pinned DeepFilterNet3 / RNNoise never moves.
        for e in [Engine::DeepFilter3, Engine::Rnnoise] {
            let mut c = Controller::new(Mode::Pinned(e), true, ALL, 0.3);
            assert_eq!(c.update(5.0, &Snapshot { dsp_ema_us: 90_000.0, slow_frames_2s: 50, ..bad }), None);
            let mut t = 0.0;
            assert_eq!(run(&mut c, &mut t, 120.0, snap(0.10, Heavy)), None);
            assert_eq!(c.current(), e);
        }
    }

    #[test]
    fn mode_changes_retarget_without_an_emergency() {
        let mut c = auto(0.3);
        let sw = c.set_mode(1.0, Mode::Pinned(Engine::Dpdfnet8), true).unwrap();
        assert_eq!((sw.to, sw.emergency, sw.why), (Engine::Dpdfnet8, false, Why::ModeChange));
        assert_eq!(c.set_mode(2.0, Mode::Pinned(Engine::Dpdfnet8), true), None);
        let sw = c.set_mode(3.0, Mode::Pinned(Engine::Rnnoise), true).unwrap();
        assert_eq!(sw.to, Engine::Rnnoise);
        // Back to auto from RNNoise: re-enters the ladder.
        let sw = c.set_mode(4.0, Mode::Auto, true).unwrap();
        assert_eq!(sw.to, Engine::Dpdfnet2);
        // Toggling protection alone keeps the engine.
        assert_eq!(c.set_mode(5.0, Mode::Auto, false), None);
        assert_eq!(c.current(), Engine::Dpdfnet2);
    }

    #[test]
    fn a_model_that_fails_at_startup_is_replaced_by_the_next_installed_tier() {
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        assert_eq!(c.current(), Engine::Dpdfnet2);
        c.switch_failed(Engine::Dpdfnet2, Engine::Rnnoise);
        assert_eq!(c.replan(), Engine::DeepFilter3);
        c.switch_failed(Engine::DeepFilter3, Engine::Rnnoise);
        assert_eq!(c.replan(), Engine::Dpdfnet8);
        c.switch_failed(Engine::Dpdfnet8, Engine::Rnnoise);
        assert_eq!(c.replan(), Engine::Rnnoise, "nothing neural left");
        // A pinned engine that cannot load falls back to a lighter installed one.
        let mut c = Controller::new(Mode::Pinned(Engine::Dpdfnet8), true, ALL, 0.3);
        c.switch_failed(Engine::Dpdfnet8, Engine::Rnnoise);
        assert_eq!(c.replan(), Engine::Dpdfnet2);
    }

    #[test]
    fn a_model_that_fails_to_load_is_dropped_from_the_ladder() {
        let mut c = Controller::new(Mode::Auto, true, ALL, 0.3);
        c.current = Engine::Dpdfnet2;
        c.switch_failed(Engine::Dpdfnet8, Engine::Dpdfnet2);
        let mut t = 0.0;
        assert_eq!(run(&mut c, &mut t, 200.0, snap(0.1, Heavy)), None, "kept retrying a model that cannot load");
        assert_eq!(c.current(), Engine::Dpdfnet2);
    }

    // ---- noise meter

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    /// Feeds `secs` of white noise at `db` dBFS RMS.
    fn feed_noise(m: &mut NoiseMeter, rng: &mut Rng, secs: f32, db: f32) {
        let amp = 10f32.powf(db / 20.0) * 3f32.sqrt(); // uniform noise has rms = amp / sqrt(3)
        for _ in 0..(secs * 100.0) as usize {
            let f: [f32; 480] = std::array::from_fn(|_| rng.next() * amp);
            m.push_frame(&f);
        }
    }

    #[test]
    fn noise_meter_classifies_quiet_moderate_and_heavy_rooms() {
        for (db, want) in [(-65.0, Quiet), (-55.0, Quiet), (-47.0, Moderate), (-42.0, Moderate), (-30.0, Heavy), (-25.0, Heavy)] {
            let mut m = NoiseMeter::new();
            feed_noise(&mut m, &mut Rng(0x1234_5678), 12.0, db);
            assert_eq!(m.level(), want, "{db} dBFS measured {:.1} dBFS", m.ambient_db());
            assert!((m.ambient_db() - db).abs() < 4.0, "{db} dBFS measured {:.1} dBFS", m.ambient_db());
        }
        // Digital silence (muted mic) is quiet, not an error.
        let mut m = NoiseMeter::new();
        for _ in 0..1500 {
            m.push_frame(&[0.0; 480]);
        }
        assert_eq!(m.level(), Quiet);
    }

    #[test]
    fn speech_over_a_quiet_room_does_not_look_like_a_loud_room() {
        let mut rng = Rng(99);
        let mut m = NoiseMeter::new();
        // 60 s of "talking": 300 ms of -22 dBFS speech-like noise, 150 ms gaps of room noise at -58 dBFS.
        for _ in 0..80 {
            feed_noise(&mut m, &mut rng, 0.30, -22.0);
            feed_noise(&mut m, &mut rng, 0.15, -58.0);
        }
        assert_eq!(m.level(), Quiet, "ambient {:.1} dBFS", m.ambient_db());
    }

    #[test]
    fn the_class_has_hysteresis_and_dwell() {
        let mut rng = Rng(5);
        let mut m = NoiseMeter::new();
        feed_noise(&mut m, &mut rng, 10.0, -42.0);
        assert_eq!(m.level(), Moderate);
        // Right at the boundary (-47) stays Moderate; a brief 1.5 s dip into quiet is ignored.
        feed_noise(&mut m, &mut rng, 10.0, -47.0);
        assert_eq!(m.level(), Moderate);
        feed_noise(&mut m, &mut rng, 1.0, -70.0);
        assert_eq!(m.level(), Moderate);
        // A fan switches on: Heavy after a few seconds.
        feed_noise(&mut m, &mut rng, 10.0, -28.0);
        assert_eq!(m.level(), Heavy);
        // Slightly under the boundary does not drop it back.
        feed_noise(&mut m, &mut rng, 10.0, -37.0);
        assert_eq!(m.level(), Heavy);
    }

    // ---- pressure windows

    #[test]
    fn pressure_windows_slide() {
        let mut p = PressureTracker::new();
        assert_eq!(p.update(0.0, 0, 0), (0, 0));
        assert_eq!(p.update(1.0, 3, 1), (3, 1));
        assert_eq!(p.update(2.0, 3, 1), (3, 1));
        // The slow-frame window is 2 s, the overrun window 3 s.
        assert_eq!(p.update(3.1, 3, 1), (0, 1));
        assert_eq!(p.update(4.2, 3, 1), (0, 0));
        p.reset(5.0, 3, 1);
        assert_eq!(p.update(5.5, 4, 1), (1, 0));
    }
}
