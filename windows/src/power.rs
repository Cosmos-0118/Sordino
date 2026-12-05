//! Windows power management: opting the process out of EcoQoS / timer throttling, and
//! sleep / wake notifications.

use std::ffi::c_void;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Power::{
    RegisterSuspendResumeNotification, UnregisterSuspendResumeNotification, DEVICE_NOTIFY_SUBSCRIBE_PARAMETERS, HPOWERNOTIFY,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, ProcessPowerThrottling, SetPriorityClass, SetProcessInformation, ABOVE_NORMAL_PRIORITY_CLASS,
    PROCESS_POWER_THROTTLING_CURRENT_VERSION, PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
    PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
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
