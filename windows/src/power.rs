//! Windows power management: opting the process out of EcoQoS / timer throttling, keeping the
//! neural weights resident, sleep / wake notifications, and a zero-allocation system CPU meter.

use std::ffi::c_void;
use std::time::Instant;
use windows::Win32::Foundation::{FILETIME, HANDLE};
use windows::Win32::System::Power::{
    RegisterSuspendResumeNotification, UnregisterSuspendResumeNotification, DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS, HPOWERNOTIFY,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetSystemTimes, ProcessMemoryPriority, ProcessPowerThrottling, SetPriorityClass, SetProcessInformation,
    ABOVE_NORMAL_PRIORITY_CLASS, MEMORY_PRIORITY, MEMORY_PRIORITY_INFORMATION, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
};
use windows::Win32::UI::WindowsAndMessaging::DEVICE_NOTIFY_CALLBACK;

/// A windowless tray app is a prime EcoQoS candidate on Windows 11: while a fullscreen game has the
/// foreground the system lowers its CPU frequency class and coarsens its timers, which starves the
/// audio threads. Opt out (best effort; older Windows simply lacks the API) and run slightly above
/// normal priority.
pub fn disable_power_throttling() {
    unsafe {
        let process = GetCurrentProcess();
        let mut state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            StateMask: 0,
        };
        let size = std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32;
        let set = |state: &PROCESS_POWER_THROTTLING_STATE| {
            SetProcessInformation(process, ProcessPowerThrottling, state as *const _ as *const c_void, size)
        };
        if set(&state).is_err() {
            // Windows 10 knows execution-speed throttling but not the timer-resolution control.
            state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
            let _ = set(&state);
        }
        let _ = SetPriorityClass(process, ABOVE_NORMAL_PRIORITY_CLASS);
        // Windows 11 trims the working set of background-looking processes while a fullscreen game
        // has the foreground, which pages out the neural weights; the first frame after a page-in
        // then misses its deadline. Ask for normal (5) page priority instead of the lowered one.
        // Best effort: older Windows lacks the information class.
        let mem = MEMORY_PRIORITY_INFORMATION { MemoryPriority: MEMORY_PRIORITY(MEMORY_PRIORITY_NORMAL) };
        let _ = SetProcessInformation(
            process,
            ProcessMemoryPriority,
            &mem as *const _ as *const c_void,
            std::mem::size_of::<MEMORY_PRIORITY_INFORMATION>() as u32,
        );
    }
}

/// `MEMORY_PRIORITY_NORMAL`: the default page priority (the system lowers it for background apps).
const MEMORY_PRIORITY_NORMAL: u32 = 5;

/// Cumulative `(idle, kernel, user)` CPU times of the whole machine, in 100 ns units. Kernel time
/// includes idle time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuTimes {
    pub idle: u64,
    pub kernel: u64,
    pub user: u64,
}

impl CpuTimes {
    /// Reads the current totals with `GetSystemTimes` (no allocation).
    pub fn now() -> Option<CpuTimes> {
        let (mut idle, mut kernel, mut user) = (FILETIME::default(), FILETIME::default(), FILETIME::default());
        unsafe { GetSystemTimes(Some(&mut idle), Some(&mut kernel), Some(&mut user)) }.ok()?;
        let ft = |f: FILETIME| (f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64;
        Some(CpuTimes { idle: ft(idle), kernel: ft(kernel), user: ft(user) })
    }

    /// Fraction of the time between `prev` and `self` that the CPUs were busy (0..=1), over all cores.
    pub fn busy_since(&self, prev: &CpuTimes) -> f32 {
        let total = (self.kernel.saturating_sub(prev.kernel) + self.user.saturating_sub(prev.user)) as f64;
        if total <= 0.0 {
            return 0.0;
        }
        let idle = self.idle.saturating_sub(prev.idle) as f64;
        ((total - idle) / total).clamp(0.0, 1.0) as f32
    }
}

/// Time constant of the smoothed CPU reading.
const CPU_SMOOTH_S: f32 = 1.5;

/// System-wide CPU utilisation, polled every ~500 ms and smoothed over ~1.5 s. Allocation-free.
pub struct CpuMonitor {
    prev: Option<CpuTimes>,
    last_poll: Instant,
    raw: f32,
    smooth: f32,
    primed: bool,
}

impl Default for CpuMonitor {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuMonitor {
    pub fn new() -> Self {
        Self { prev: CpuTimes::now(), last_poll: Instant::now(), raw: 0.0, smooth: 0.0, primed: false }
    }

    /// Samples the CPU now and returns the smoothed utilisation (0..=1). Call it about twice a
    /// second; the smoothing adapts to the real interval.
    pub fn poll(&mut self) -> f32 {
        let now = Instant::now();
        let dt = now.duration_since(self.last_poll).as_secs_f32();
        self.last_poll = now;
        match CpuTimes::now() {
            Some(cur) => {
                if let Some(prev) = self.prev {
                    self.feed(cur.busy_since(&prev), dt);
                }
                self.prev = Some(cur);
            }
            None => {} // keep the last reading
        }
        self.smooth
    }

    /// Folds one raw reading taken `dt` seconds after the previous one into the smoothed value.
    pub fn feed(&mut self, raw: f32, dt: f32) -> f32 {
        self.raw = raw;
        if self.primed {
            let alpha = 1.0 - (-dt.max(0.0) / CPU_SMOOTH_S).exp();
            self.smooth += (raw - self.smooth) * alpha;
        } else {
            self.smooth = raw;
            self.primed = true;
        }
        self.smooth
    }

    /// The last raw (unsmoothed) reading.
    pub fn raw(&self) -> f32 {
        self.raw
    }

    /// The smoothed reading from the last poll.
    pub fn smoothed(&self) -> f32 {
        self.smooth
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerEvent {
    /// The system is about to sleep (or enter Modern Standby).
    Suspend,
    /// The system woke up.
    Resume,
}

const PBT_APMSUSPEND: u32 = 0x0004;
const PBT_APMRESUMESUSPEND: u32 = 0x0007;
const PBT_APMRESUMEAUTOMATIC: u32 = 0x0012;

type Callback = Box<dyn Fn(PowerEvent) + Send + Sync>;

/// Keeps a sleep / wake registration alive; dropping it unregisters.
pub struct PowerNotifications {
    handle: HPOWERNOTIFY,
    _callback: Box<Callback>,
}

impl Drop for PowerNotifications {
    fn drop(&mut self) {
        unsafe {
            let _ = UnregisterSuspendResumeNotification(self.handle);
        }
    }
}

unsafe extern "system" fn on_power_event(context: *const c_void, kind: u32, _setting: *const c_void) -> u32 {
    let event = match kind {
        PBT_APMSUSPEND => PowerEvent::Suspend,
        // "Automatic" fires on every wake; "suspend" only after a user-initiated one. Both are
        // sent for a user wake, so the receiver must treat repeated resumes as one.
        PBT_APMRESUMEAUTOMATIC | PBT_APMRESUMESUSPEND => PowerEvent::Resume,
        _ => return 0,
    };
    // SAFETY: `context` is the `Box<Callback>` owned by the live `PowerNotifications`, which
    // unregisters (and so waits out in-flight callbacks) before dropping it.
    let callback = unsafe { &*(context as *const Callback) };
    callback(event);
    0
}

/// Calls `callback` (on a Windows thread-pool thread) when the system suspends and resumes.
pub fn register(callback: impl Fn(PowerEvent) + Send + Sync + 'static) -> Option<PowerNotifications> {
    let callback: Box<Callback> = Box::new(Box::new(callback));
    let mut params = DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS {
        Callback: Some(on_power_event),
        Context: &*callback as *const Callback as *mut c_void,
    };
    let handle = unsafe { RegisterSuspendResumeNotification(HANDLE(&mut params as *mut _ as *mut c_void), DEVICE_NOTIFY_CALLBACK) }.ok()?;
    Some(PowerNotifications { handle, _callback: callback })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_fraction_from_cpu_times() {
        let a = CpuTimes { idle: 1_000, kernel: 2_000, user: 1_000 };
        // Over the next interval: 4000 units of CPU time of which 3000 idle -> 25 % busy.
        let b = CpuTimes { idle: 4_000, kernel: 5_000, user: 2_000 };
        assert!((b.busy_since(&a) - 0.25).abs() < 1e-6);
        assert_eq!(a.busy_since(&a), 0.0, "no elapsed time must not divide by zero");
        let c = CpuTimes { idle: 4_000, kernel: 9_000, user: 2_000 };
        assert!((c.busy_since(&b) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn smoothing_follows_a_step_in_about_a_second_and_a_half() {
        let mut m = CpuMonitor::new();
        assert_eq!(m.feed(0.1, 0.5), 0.1, "first reading seeds the average");
        let mut v = 0.0;
        for _ in 0..3 {
            v = m.feed(0.9, 0.5);
        }
        // After 1.5 s one time constant: ~63 % of the way there.
        assert!(v > 0.5 && v < 0.75, "smoothed {v}");
        for _ in 0..20 {
            v = m.feed(0.9, 0.5);
        }
        assert!((v - 0.9).abs() < 0.01);
    }

    #[test]
    fn the_real_system_clock_reads_a_sane_value() {
        let mut m = CpuMonitor::new();
        std::thread::sleep(std::time::Duration::from_millis(60));
        let v = m.poll();
        assert!((0.0..=1.0).contains(&v), "{v}");
    }
}
