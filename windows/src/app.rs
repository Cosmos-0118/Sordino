//! The tray application: menu, settings, device supervision and default-mic management.

use crate::devices::{self, AudioDevice};
use crate::dsp::{self, Params};
use crate::pipeline::{Config, Pipeline};
use crate::power::{self, PowerEvent};
use crate::{defaultmic, icon, settings};
use settings::Settings;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::{AcqRel, Relaxed, Release}};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tao::event::{Event, StartCause};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem, Submenu};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
use wasapi::DeviceEventCallbacks;

const CABLE_URL: &str = "https://vb-audio.com/Cable/";

#[derive(Debug)]
enum UserEvent {
    Menu(String),
    Tick,
    DevicesChanged,
    DefaultChanged,
    PowerSuspend,
    PowerResume,
}

/// The nine tray icons, rendered once: `Shell_NotifyIconW` is then the only per-update cost.
struct Icons {
    off: Icon,
    error: Icon,
    /// Mic capsule fill levels 0..=6.
    active: [Icon; 7],
}

impl Icons {
    fn new() -> Self {
        Self {
            off: icon::render(false, false, 0.0),
            error: icon::render(true, true, 0.0),
            active: std::array::from_fn(|l| icon::render(true, false, l as f32 / 6.0)),
        }
    }

    fn get(&self, (on, err, lvl): (bool, bool, u8)) -> Icon {
        if err {
            self.error.clone()
        } else if on {
            self.active[(lvl as usize).min(6)].clone()
        } else {
            self.off.clone()
        }
    }
}

// ---------------------------------------------------------------- pipeline watchdog

/// How long after a pipeline starts delivering audio before the watchdog judges it.
const WD_SETTLE: Duration = Duration::from_secs(4);
/// No progress from the microphone, DSP or virtual mic for this long means a stalled stream.
const WD_STALL: Duration = Duration::from_millis(2500);
/// Glitch bursts are counted over this sliding window...
const WD_WINDOW: Duration = Duration::from_secs(10);
/// ...and this many real hardware / driver glitches (WASAPI capture discontinuities) trigger a
/// rebuild. CPU-induced glitches (ring underruns, dropped raw audio, slow DSP frames) never do: the
/// adaptive governor and the ring's jitter cushion handle those, and tearing down the VB-CABLE
/// streams under CPU pressure only makes them worse...
const WD_GLITCHES: u64 = 6;
/// ...at most this often, so a persistently bad system doesn't thrash its devices.
const WD_COOLDOWN: Duration = Duration::from_secs(60);
/// A pipeline this old that has also been silent for [`HYGIENE_SILENCE`] is rebuilt once, flushing
/// VB-CABLE's internal buffer slip and the audio service's session state while nobody is talking.
const HYGIENE_UPTIME: Duration = Duration::from_secs(2 * 60 * 60);
const HYGIENE_SILENCE: Duration = Duration::from_secs(20);
/// The refresh is put off while the machine is this busy (a game is running) or the governor is
/// holding the engine down to save CPU: re-opening devices then is exactly the wrong moment.
const HYGIENE_MAX_CPU: f32 = 0.70;
/// Minimum spacing of level-only tray icon updates (state changes are immediate).
const METER_MIN_INTERVAL: Duration = Duration::from_millis(250);
/// After wake from sleep, USB mics and VB-CABLE need a moment before streams can be reopened.
const RESUME_GRACE: Duration = Duration::from_millis(2000);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reason {
    /// A stream stopped making progress: the named part.
    Stalled(&'static str),
    Glitches,
    /// Silent preventive refresh; must not touch the Windows default device.
    Hygiene,
}

/// Point-in-time health of the running pipeline.
struct Snapshot {
    uptime: Duration,
    flowing: bool,
    capture_age: Duration,
    render_age: Duration,
    dsp_age: Duration,
    /// Hardware / driver glitches (capture discontinuities): the only kind the watchdog acts on.
    glitches: u64,
    /// CPU / DSP glitches (underruns, dropped audio, slow frames): informational, handled by the
    /// governor and the jitter cushion, never a reason to rebuild.
    #[allow(dead_code)]
    dsp_glitches: u64,
    silent_for: Duration,
    /// System CPU utilisation, 0..=1.
    sys_cpu: f32,
    /// The governor is holding the engine down because the CPU is busy.
    cpu_limited: bool,
}

impl Snapshot {
    fn of(p: &Pipeline) -> Self {
        Self {
            uptime: p.uptime(),
            flowing: p.is_flowing(),
            capture_age: p.last_capture_age(),
            render_age: p.last_render_age(),
            dsp_age: p.last_dsp_age(),
            glitches: p.hardware_glitches(),
            dsp_glitches: p.dsp_glitches(),
            silent_for: p.silent_for(),
            sys_cpu: p.sys_cpu(),
            cpu_limited: p.cpu_limited(),
        }
    }
}

#[derive(Default)]
struct Watchdog {
    window: VecDeque<(Instant, u64)>,
    last_rebuild: Option<Instant>,
}

impl Watchdog {
    /// Forgets history; called whenever a new pipeline starts.
    fn reset(&mut self) {
        self.window.clear();
    }

    fn rebuilt(&mut self, now: Instant) {
        self.last_rebuild = Some(now);
        self.reset();
    }

    fn check(&mut self, now: Instant, s: &Snapshot) -> Option<Reason> {
        if !s.flowing || s.uptime < WD_SETTLE {
            return None;
        }
        for (age, what) in [(s.capture_age, "microphone"), (s.render_age, "virtual mic"), (s.dsp_age, "voice engine")] {
            if age > WD_STALL {
                return Some(Reason::Stalled(what));
            }
        }
        self.window.push_back((now, s.glitches));
        while self.window.front().is_some_and(|&(t, _)| now.duration_since(t) > WD_WINDOW) {
            self.window.pop_front();
        }
        let oldest = self.window.front().map_or(s.glitches, |&(_, g)| g);
        let cooled = self.last_rebuild.is_none_or(|t| now.duration_since(t) >= WD_COOLDOWN);
        if s.glitches.saturating_sub(oldest) >= WD_GLITCHES && cooled {
            return Some(Reason::Glitches);
        }
        if s.uptime >= HYGIENE_UPTIME && s.silent_for >= HYGIENE_SILENCE && s.sys_cpu < HYGIENE_MAX_CPU && !s.cpu_limited {
            return Some(Reason::Hygiene);
        }
        None
    }
}

struct App {
    st: Settings,
    params: Arc<Params>,
    pipe: Option<Pipeline>,
    mics: Vec<AudioDevice>,
    outs: Vec<AudioDevice>,
    tray: TrayIcon,
    status: Option<String>,
    level: f32,
    icons: Icons,
    shown_icon: (bool, bool, u8),
    shown_tip: String,
    last_icon_at: Instant,
    /// The selected denoiser isn't what is running (model missing / failing).
    degraded: bool,
    /// The engine processing audio right now (differs from the selection under Auto / CPU protection).
    active: dsp::Engine,
    /// The governor is holding the engine down because the CPU is busy.
    cpu_limited: bool,
    /// Windows is asleep (or about to be): don't run or rebuild streams.
    suspended: bool,
    /// Restarts after wake-up are held back until this moment.
    resume_until: Instant,
    wd: Watchdog,
    login: bool,
    restart_at: Option<Instant>,
    fails: u32,
    own_default_change: Instant,
    menu_dirty: bool,
    started: Instant,
    /// Virtual mic should become the default once the pipeline is actually delivering audio.
    default_pending: bool,
    /// A leftover virtual-mic default from a killed/shut-down run still has to be undone.
    stale_pending: bool,
    last_stale_check: Instant,
}

/// After launch, devices (USB mics, the VB-CABLE driver) may not be enumerated yet; during this
/// window a missing saved device is waited for instead of being replaced and overwritten.
const BOOT_GRACE: Duration = Duration::from_secs(60);

/// The GUI thread owns the tray icon and menus, which need a single-threaded COM apartment (and
/// `tao` initialises OLE on it). The audio threads create their own MTA.
fn init_sta() {
    use windows::Win32::System::Com::{CoInitializeEx, COINIT_APARTMENTTHREADED};
    // Fails harmlessly with RPC_E_CHANGED_MODE if something already chose another model.
    let _ = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
}

pub fn run() -> anyhow::Result<()> {
    init_sta();
    // A windowless tray app is an EcoQoS candidate; opt out so audio isn't throttled while a game
    // has the foreground.
    power::disable_power_throttling();
    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    {
        let p = Mutex::new(proxy.clone());
        MenuEvent::set_event_handler(Some(move |e: MenuEvent| {
            let _ = p.lock().unwrap().send_event(UserEvent::Menu(e.id.0));
        }));
    }
    let tick_pending = Arc::new(AtomicBool::new(false));
    spawn_ticker(proxy.clone(), tick_pending.clone());
    let _notify = register_device_notifications(proxy.clone());
    let _power = {
        let p = Mutex::new(proxy.clone());
        power::register(move |ev| {
            let ev = match ev {
                PowerEvent::Suspend => UserEvent::PowerSuspend,
                PowerEvent::Resume => UserEvent::PowerResume,
            };
            let _ = p.lock().unwrap_or_else(|e| e.into_inner()).send_event(ev);
        })
    };

    let st = Settings::load();
    let params = Params::new(st.denoise, st.highpass, st.limiter, st.agc);
    params.gate.store(st.gate, Relaxed);
    let icons = Icons::new();
    let tray = TrayIconBuilder::new().with_icon(icons.off.clone()).with_tooltip("Sordino").build()?;
    let mut app = App {
        st,
        params,
        pipe: None,
        mics: vec![],
        outs: vec![],
        tray,
        status: None,
        level: 0.0,
        icons,
        shown_icon: (false, false, 255),
        shown_tip: "Sordino".to_string(),
        last_icon_at: Instant::now() - Duration::from_secs(60),
        degraded: false,
        active: dsp::Engine::Rnnoise,
        cpu_limited: false,
        suspended: false,
        resume_until: Instant::now(),
        wd: Watchdog::default(),
        login: settings::launch_at_login(),
        restart_at: None,
        fails: 0,
        own_default_change: Instant::now() - Duration::from_secs(60),
        menu_dirty: true,
        started: Instant::now(),
        default_pending: false,
        stale_pending: true,
        last_stale_check: Instant::now() - Duration::from_secs(60),
    };

    event_loop.run(move |event, _, flow| {
        *flow = ControlFlow::Wait;
        match event {
            Event::NewEvents(StartCause::Init) => {
                app.refresh_devices();
                app.stale_pending = !app.cleanup_stale_default();
                if app.st.enabled {
                    app.start();
                }
                app.sync_ui();
            }
            Event::UserEvent(UserEvent::Menu(id)) => {
                if app.handle_menu(&id) {
                    app.shutdown();
                    *flow = ControlFlow::Exit;
                    return;
                }
                app.sync_ui();
            }
            Event::UserEvent(UserEvent::Tick) => {
                tick_pending.store(false, Release);
                app.tick();
                app.sync_ui();
            }
            Event::UserEvent(UserEvent::DevicesChanged) => {
                app.refresh_devices();
                // Boot / hot-plug produces bursts of events: debounce into one (re)start attempt
                // instead of opening and closing streams for each, which makes games lose audio.
                if app.st.enabled && app.pipe.is_none() && !app.suspended {
                    app.restart_at = Some((Instant::now() + Duration::from_millis(1500)).max(app.resume_until));
                }
                app.sync_ui();
            }
            Event::UserEvent(UserEvent::DefaultChanged) => {
                app.default_changed();
            }
            Event::UserEvent(UserEvent::PowerSuspend) => {
                app.suspend();
                app.sync_ui();
            }
            Event::UserEvent(UserEvent::PowerResume) => {
                app.resume();
                app.sync_ui();
            }
            _ => {}
        }
    })
}

/// Posts a `Tick` every 100 ms, but never while the previous one is still unhandled: if the UI
/// thread is blocked (Explorer stalling `Shell_NotifyIconW`) ticks must not pile up in the queue.
fn spawn_ticker(proxy: EventLoopProxy<UserEvent>, pending: Arc<AtomicBool>) {
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(100));
        if !pending.swap(true, AcqRel) && proxy.send_event(UserEvent::Tick).is_err() {
            break;
        }
    });
}

/// Keeps the registration alive for the whole run; callbacks run on a Windows audio thread.
fn register_device_notifications(proxy: EventLoopProxy<UserEvent>) -> Option<wasapi::DeviceEventRegistration> {
    let en = wasapi::DeviceEnumerator::new().ok()?;
    let mut cb = DeviceEventCallbacks::new();
    let p = Arc::new(Mutex::new(proxy));
    let send = move |ev: fn() -> UserEvent| {
        let p = p.clone();
        move || {
            let _ = p.lock().unwrap().send_event(ev());
        }
    };
    let (a, b, c, d) = (send(|| UserEvent::DevicesChanged), send(|| UserEvent::DevicesChanged), send(|| UserEvent::DevicesChanged), send(|| UserEvent::DefaultChanged));
    cb.set_device_added_callback(move |_| a());
    cb.set_device_removed_callback(move |_| b());
    cb.set_device_state_callback(move |_, _| c());
    cb.set_default_device_callback(move |_, _, _| d());
    en.register_notification_callback(cb).ok()
}

impl App {
    fn save(&self) {
        self.st.save();
    }

    // ---------------------------------------------------------------- devices

    fn refresh_devices(&mut self) {
        let mics = devices::microphones();
        let outs = devices::virtual_outputs();
        if mics != self.mics || outs != self.outs {
            self.mics = mics;
            self.outs = outs;
            self.menu_dirty = true;
        }
        let mut changed = false;
        let grace = self.started.elapsed() < BOOT_GRACE;
        // Never replace (and persist) a saved device because the list is empty or still filling
        // up right after boot: that silently loses the user's choice.
        let settle = |list_empty: bool, saved: &str| list_empty || (grace && !saved.is_empty());
        if !self.mics.iter().any(|d| d.id == self.st.input_id) && !settle(self.mics.is_empty(), &self.st.input_id) {
            // Prefer what the user was using before Sordino moved the default, then the current
            // default if it is physical, then the first microphone.
            let prev = &self.st.previous_default_input_id;
            let cur = devices::default_capture_id().unwrap_or_default();
            let pick = [prev.as_str(), cur.as_str()]
                .iter()
                .find_map(|id| self.mics.iter().find(|d| d.id == *id))
                .or_else(|| self.mics.first())
                .map(|d| d.id.clone())
                .unwrap_or_default();
            if pick != self.st.input_id {
                self.st.input_id = pick;
                changed = true;
            }
        }
        if !self.outs.iter().any(|d| d.id == self.st.output_id) && !settle(self.outs.is_empty(), &self.st.output_id) {
            let pick = self
                .outs
                .iter()
                .find(|d| d.name.contains("CABLE Input"))
                .or_else(|| self.outs.first())
                .map(|d| d.id.clone())
                .unwrap_or_default();
            if pick != self.st.output_id {
                self.st.output_id = pick;
                changed = true;
            }
        }
        if changed {
            self.save();
            self.menu_dirty = true;
        }
    }

    /// The saved engine selection: Auto, or a pinned engine (the best installed one if the saved
    /// model isn't installed).
    fn engine_mode(&self) -> dsp::EngineMode {
        match dsp::EngineMode::from_name(&self.st.engine) {
            Some(dsp::EngineMode::Fixed(e)) => dsp::EngineMode::Fixed(e.or_best_available()),
            Some(auto) => auto,
            None => dsp::EngineMode::Auto,
        }
    }

    /// What the tray shows for the voice engine, e.g. `Auto → DPDFNet-2`,
    /// `Auto → DeepFilterNet3 (high CPU)` or `DPDFNet-8 → DPDFNet-2 (high CPU)`.
    fn engine_text(&self) -> String {
        engine_text(self.engine_mode(), self.active, self.cpu_limited)
    }

    fn selected_output(&self) -> Option<&AudioDevice> {
        self.outs.iter().find(|d| d.id == self.st.output_id)
    }

    // ---------------------------------------------------------------- pipeline

    fn start(&mut self) {
        self.stop_pipeline();
        self.restart_at = None;
        let cfg = Config {
            input_id: if self.st.input_id.is_empty() { None } else { Some(self.st.input_id.clone()) },
            output_id: self.st.output_id.clone(),
            params: self.params.clone(),
            engine: self.engine_mode(),
            adaptive_cpu: self.st.adaptive_cpu,
            source_samples: None,
        };
        match Pipeline::start(cfg) {
            Ok(p) => {
                self.pipe = Some(p);
                self.status = None;
                self.fails = 0;
                self.wd.reset();
                // Switch the Windows default only once audio really flows (see `tick`).
                self.default_pending = true;
            }
            Err(e) => {
                self.status = Some(e);
                // Retry with backoff: device busy, Bluetooth mic reconnecting, or (right after boot)
                // the audio service / VB-CABLE driver not ready yet.
                self.schedule_restart();
                // Don't leave games on a dead virtual mic while we keep failing.
                if self.fails >= 2 {
                    self.restore_default();
                }
            }
        }
        self.menu_dirty = true;
    }

    fn schedule_restart(&mut self) {
        self.fails += 1;
        let secs = (1u64 << self.fails.min(4)).min(15);
        self.restart_at = Some(Instant::now() + Duration::from_secs(secs));
    }

    fn stop_pipeline(&mut self) {
        if let Some(p) = self.pipe.take() {
            p.stop();
        }
        self.level = 0.0;
        self.degraded = false;
        self.cpu_limited = false;
    }

    /// Windows is going to sleep: release the audio streams. Settings and the default device are
    /// left alone; everything is rebuilt on wake.
    fn suspend(&mut self) {
        self.suspended = true;
        self.restart_at = None;
        self.stop_pipeline();
        self.menu_dirty = true;
    }

    fn resume(&mut self) {
        self.suspended = false;
        self.resume_until = Instant::now() + RESUME_GRACE;
        self.fails = 0;
        self.status = None;
        if self.st.enabled {
            self.restart_at = Some(self.resume_until);
        }
        self.menu_dirty = true;
    }

    /// Restarts the pipeline for a health problem. A silent refresh must never churn the Windows
    /// default device, or Discord / games would see the default microphone change.
    fn rebuild(&mut self, why: Reason) {
        log::warn!("rebuilding the audio pipeline: {why:?}");
        self.wd.rebuilt(Instant::now());
        self.start();
        if why == Reason::Hygiene && self.pipe.is_some() {
            self.default_pending = false;
        }
    }

    fn stop(&mut self) {
        self.restart_at = None;
        self.status = None;
        self.stop_pipeline();
        self.restore_default();
        self.menu_dirty = true;
    }

    fn shutdown(&mut self) {
        self.stop_pipeline();
        self.restore_default();
    }

    fn restart_if_running(&mut self) {
        if self.st.enabled {
            self.start();
        }
    }

    fn tick(&mut self) {
        if self.suspended {
            return;
        }
        let mut apply = false;
        let mut rebuild = None;
        if let Some(p) = &self.pipe {
            let peak = p.take_peak();
            self.level = peak.max(self.level * 0.85);
            if let Some(err) = p.error() {
                // Device vanished / stream failed: stop, then rebuild after a short pause.
                self.stop_pipeline();
                self.status = Some(err);
                self.schedule_restart();
                self.menu_dirty = true;
            } else {
                let degraded = p.engine_degraded();
                if degraded != self.degraded {
                    self.degraded = degraded;
                    self.menu_dirty = true;
                }
                // The governor may have switched engines: keep the tray in step.
                let (active, limited) = (p.active_engine(), p.cpu_limited());
                if active != self.active || limited != self.cpu_limited {
                    self.active = active;
                    self.cpu_limited = limited;
                    self.menu_dirty = true;
                }
                if self.default_pending && p.is_flowing() {
                    apply = true;
                }
                rebuild = self.wd.check(Instant::now(), &Snapshot::of(p));
            }
        } else {
            self.level = 0.0;
        }
        if apply {
            self.default_pending = false;
            self.apply_default();
        }
        if let Some(why) = rebuild {
            self.rebuild(why);
        }
        if self.stale_pending && self.last_stale_check.elapsed() >= Duration::from_secs(2) {
            self.last_stale_check = Instant::now();
            self.refresh_devices();
            self.stale_pending = !self.cleanup_stale_default() && self.started.elapsed() < BOOT_GRACE;
        }
        if let Some(at) = self.restart_at {
            if Instant::now() >= at && self.st.enabled {
                self.refresh_devices();
                self.start();
            }
        }
    }

    // ---------------------------------------------------------------- default mic

    fn cable_capture(&self) -> Option<AudioDevice> {
        devices::virtual_capture_for(self.selected_output()?)
    }

    /// Makes the virtual mic the Windows default recording device so apps pick it automatically.
    fn apply_default(&mut self) {
        if !self.st.use_as_default || !self.pipe.as_ref().is_some_and(|p| p.is_flowing()) {
            return;
        }
        let Some(cable) = self.cable_capture() else { return };
        // Take over every role that isn't already on the virtual mic (Windows can move just one).
        let not_cable = devices::capture_roles_where(|d| d.id != cable.id);
        if not_cable.is_empty() {
            return;
        }
        // Remember the real mic to give back later, from whichever role still points at one.
        let prev = not_cable
            .iter()
            .filter_map(|&r| devices::default_capture_id_for_role(r))
            .find(|id| self.mics.iter().any(|d| d.id == *id));
        if let Some(prev) = prev {
            self.st.previous_default_input_id = prev;
            self.save();
        }
        self.own_default_change = Instant::now();
        let _ = defaultmic::set_default_capture_roles(&cable.id, &not_cable);
    }

    /// Puts the user's real default mic back (only if the virtual mic is still the default).
    fn restore_default(&mut self) {
        let Some(cable) = self.cable_capture() else { return };
        let stuck = devices::capture_roles_where(|d| d.id == cable.id);
        if stuck.is_empty() {
            return;
        }
        self.set_real_default(&stuck);
    }

    /// Sets the user's previous mic (or the first real one) as the Windows default for `roles`.
    fn set_real_default(&mut self, roles: &[i32]) -> bool {
        let prev = &self.st.previous_default_input_id;
        let Some(d) = self.mics.iter().find(|d| d.id == *prev).or_else(|| self.mics.first()) else { return false };
        self.own_default_change = Instant::now();
        defaultmic::set_default_capture_roles(&d.id, roles).is_ok()
    }

    /// If a previous run was killed or Windows shut down while the virtual mic was the default,
    /// no pipeline feeds it after the next boot: every app (games!) would get a dead microphone
    /// until we are up. Undo that. Returns true when nothing is left to do.
    fn cleanup_stale_default(&mut self) -> bool {
        if self.pipe.is_some() {
            return true;
        }
        // Any role left on a virtual mic counts, not just Console (Discord follows Communications).
        let stuck = devices::capture_roles_where(|d| d.is_virtual);
        if stuck.is_empty() {
            return true;
        }
        self.set_real_default(&stuck)
    }

    /// Windows switches the default recording device by itself when a headset connects.
    fn default_changed(&mut self) {
        if self.pipe.is_some() && self.st.use_as_default && self.own_default_change.elapsed() > Duration::from_millis(1500) {
            self.apply_default();
        }
    }

    // ---------------------------------------------------------------- menu

    /// Returns true when the app should quit.
    fn handle_menu(&mut self, id: &str) -> bool {
        match id {
            "quit" => return true,
            "toggle" => {
                self.st.enabled = !self.st.enabled;
                self.save();
                if self.st.enabled {
                    self.refresh_devices();
                    self.start();
                } else {
                    self.stop();
                }
            }
            "opt:denoise" => {
                self.st.denoise = !self.st.denoise;
                self.params.denoise.store(self.st.denoise, Relaxed);
                self.save();
            }
            "opt:gate" => {
                self.st.gate = !self.st.gate;
                self.params.gate.store(self.st.gate, Relaxed);
                self.save();
            }
            id if id.starts_with("engine:") => {
                // Switching engines is live (the governor swaps at a quiet moment): no stream restart.
                if self.st.engine != id["engine:".len()..] {
                    self.st.engine = id["engine:".len()..].to_string();
                    self.save();
                    if let Some(p) = &self.pipe {
                        p.set_engine_mode(self.engine_mode());
                    }
                }
            }
            "opt:adaptive" => {
                self.st.adaptive_cpu = !self.st.adaptive_cpu;
                self.save();
                if let Some(p) = &self.pipe {
                    p.set_adaptive_cpu(self.st.adaptive_cpu);
                }
            }
            "opt:highpass" => {
                self.st.highpass = !self.st.highpass;
                self.params.highpass.store(self.st.highpass, Relaxed);
                self.save();
            }
            "opt:limiter" => {
                self.st.limiter = !self.st.limiter;
                self.params.limiter.store(self.st.limiter, Relaxed);
                self.save();
            }
            "opt:agc" => {
                self.st.agc = !self.st.agc;
                self.params.agc.store(self.st.agc, Relaxed);
                self.save();
            }
            "opt:default" => {
                self.st.use_as_default = !self.st.use_as_default;
                self.save();
                if self.st.use_as_default {
                    // During warm-up the pipeline isn't flowing yet; `tick` applies it once it is.
                    self.default_pending = self.pipe.is_some();
                    self.apply_default();
                } else {
                    self.default_pending = false;
                    self.restore_default();
                }
            }
            "opt:login" => {
                let want = !self.login;
                match settings::set_launch_at_login(want) {
                    Ok(()) => self.login = want,
                    Err(e) => self.status = Some(format!("Launch at login failed: {e}")),
                }
            }
            "install-cable" => {
                let _ = std::process::Command::new("explorer").arg(CABLE_URL).spawn();
            }
            _ => {
                if let Some(dev) = id.strip_prefix("mic:") {
                    if dev != self.st.input_id {
                        self.st.input_id = dev.to_string();
                        self.save();
                        self.restart_if_running();
                    }
                } else if let Some(dev) = id.strip_prefix("out:") {
                    if dev != self.st.output_id {
                        self.restore_default(); // while the old virtual mic is still known
                        self.st.output_id = dev.to_string();
                        self.save();
                        self.restart_if_running();
                    }
                }
            }
        }
        self.menu_dirty = true;
        false
    }

    fn build_menu(&self) -> Menu {
        let menu = Menu::new();
        let running = self.pipe.is_some();
        let _ = menu.append(&CheckMenuItem::with_id("toggle", "Sordino On", true, self.st.enabled, None));
        if let Some(s) = &self.status {
            let _ = menu.append(&MenuItem::with_id("status", truncate(s, 90), false, None));
        } else if running {
            let text = if self.degraded { "Reduced quality: voice engine unavailable".to_string() } else { format!("Cleaning your voice · {}", self.engine_text()) };
            let _ = menu.append(&MenuItem::with_id("status", text, false, None));
        }
        let _ = menu.append(&PredefinedMenuItem::separator());

        let mic = Submenu::new("Microphone", true);
        if self.mics.is_empty() {
            let _ = mic.append(&MenuItem::with_id("none-mic", "No microphone found", false, None));
        }
        for d in &self.mics {
            let _ = mic.append(&CheckMenuItem::with_id(format!("mic:{}", d.id), &d.name, true, d.id == self.st.input_id, None));
        }
        let _ = menu.append(&mic);

        let out = Submenu::new("Virtual Mic", true);
        if self.outs.is_empty() {
            let _ = out.append(&MenuItem::with_id("none-out", "VB-CABLE isn't installed", false, None));
            let _ = out.append(&MenuItem::with_id("install-cable", "Get VB-CABLE…", true, None));
        }
        for d in &self.outs {
            let _ = out.append(&CheckMenuItem::with_id(format!("out:{}", d.id), &d.name, true, d.id == self.st.output_id, None));
        }
        let _ = menu.append(&out);
        let _ = menu.append(&PredefinedMenuItem::separator());

        let opt = |id: &str, text: &str, on: bool| CheckMenuItem::with_id(id, text, true, on, None);
        let _ = menu.append(&opt("opt:denoise", "Noise Suppression", self.st.denoise));
        let eng = Submenu::new("Voice Engine", true);
        let cur = self.engine_mode();
        let _ = eng.append(&CheckMenuItem::with_id("engine:auto", "Auto — Smart CPU & Quality", true, cur == dsp::EngineMode::Auto, None));
        // Only models that are installed are listed; the installer adds more (re-run it to change them).
        for (id, label, e) in [
            ("dpdfnet8", "Maximum (DPDFNet-8)", dsp::Engine::Dpdfnet8),
            ("dpdfnet2", "Balanced (DPDFNet-2)", dsp::Engine::Dpdfnet2),
            ("deepfilter3", "Ultra-Light (DeepFilterNet3)", dsp::Engine::DeepFilter3),
            ("rnnoise", "Minimal (RNNoise)", dsp::Engine::Rnnoise),
        ] {
            if e.is_available() {
                let _ = eng.append(&CheckMenuItem::with_id(format!("engine:{id}"), label, true, cur == dsp::EngineMode::Fixed(e), None));
            }
        }
        let _ = eng.append(&PredefinedMenuItem::separator());
        let _ = eng.append(&CheckMenuItem::with_id("opt:adaptive", "Auto-adapt under high CPU", true, self.st.adaptive_cpu, None));
        let _ = menu.append(&eng);
        let _ = menu.append(&opt("opt:highpass", "Reduce Air Thumps", self.st.highpass));
        let _ = menu.append(&opt("opt:gate", "Silence Gate", self.st.gate));
        let _ = menu.append(&opt("opt:limiter", "Peak Limiter", self.st.limiter));
        let _ = menu.append(&opt("opt:agc", "Auto Gain", self.st.agc));
        let _ = menu.append(&opt("opt:default", "Use as Default Mic", self.st.use_as_default));
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&opt("opt:login", "Open at Login", self.login));
        let _ = menu.append(&MenuItem::with_id("quit", "Quit Sordino", true, None));
        menu
    }

    fn tooltip(&self) -> String {
        match (&self.status, self.pipe.is_some()) {
            (Some(s), _) if self.st.enabled => format!("Sordino: {}", truncate(s, 100)),
            (_, true) if self.degraded => "Sordino: on (reduced quality)".to_string(),
            (_, true) => format!("Sordino: on · {}", self.engine_text()),
            _ => "Sordino: off".to_string(),
        }
    }

    /// Brings the tray in line with the app state. Every icon / tooltip change is a synchronous
    /// `Shell_NotifyIconW` round trip to Explorer, so each is only issued when it really changed,
    /// and the speech meter is limited to a few updates per second.
    fn sync_ui(&mut self) {
        if self.menu_dirty {
            self.menu_dirty = false;
            self.tray.set_menu(Some(Box::new(self.build_menu())));
        }
        let on = self.pipe.is_some();
        let err = self.status.is_some() && self.st.enabled;
        let lvl = (self.level.sqrt() * 6.0).round().min(6.0) as u8;
        let want = (on, err, if on && !err { lvl } else { 0 });
        if want != self.shown_icon {
            let state_change = (want.0, want.1) != (self.shown_icon.0, self.shown_icon.1);
            if state_change || self.last_icon_at.elapsed() >= METER_MIN_INTERVAL {
                self.shown_icon = want;
                self.last_icon_at = Instant::now();
                let _ = self.tray.set_icon(Some(self.icons.get(want)));
            }
        }
        let tip = self.tooltip();
        if tip != self.shown_tip {
            let _ = self.tray.set_tooltip(Some(tip.clone()));
            self.shown_tip = tip;
        }
    }
}

/// `Auto → DPDFNet-2`, `Auto → DeepFilterNet3 (high CPU)`, `DPDFNet-8`, `DPDFNet-8 → DPDFNet-2 (high CPU)`.
fn engine_text(mode: dsp::EngineMode, active: dsp::Engine, cpu_limited: bool) -> String {
    let suffix = if cpu_limited { " (high CPU)" } else { "" };
    match mode {
        dsp::EngineMode::Auto => format!("Auto → {}{suffix}", active.label()),
        dsp::EngineMode::Fixed(e) if e == active => e.label().to_string(),
        dsp::EngineMode::Fixed(e) => format!("{} → {}{suffix}", e.label(), active.label()),
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn healthy() -> Snapshot {
        Snapshot {
            uptime: Duration::from_secs(60),
            flowing: true,
            capture_age: Duration::from_millis(5),
            render_age: Duration::from_millis(5),
            dsp_age: Duration::from_millis(5),
            glitches: 0,
            dsp_glitches: 0,
            silent_for: Duration::ZERO,
            sys_cpu: 0.2,
            cpu_limited: false,
        }
    }

    #[test]
    fn healthy_pipeline_is_left_alone() {
        let mut wd = Watchdog::default();
        assert_eq!(wd.check(Instant::now(), &healthy()), None);
    }

    #[test]
    fn nothing_is_judged_during_the_startup_grace() {
        let mut wd = Watchdog::default();
        let s = Snapshot { uptime: Duration::from_secs(1), capture_age: Duration::from_secs(9), glitches: 50, ..healthy() };
        assert_eq!(wd.check(Instant::now(), &s), None);
        let s = Snapshot { flowing: false, capture_age: Duration::from_secs(9), ..healthy() };
        assert_eq!(wd.check(Instant::now(), &s), None);
    }

    #[test]
    fn a_silent_stream_stall_triggers_a_rebuild() {
        let mut wd = Watchdog::default();
        let now = Instant::now();
        let s = Snapshot { render_age: Duration::from_millis(2600), ..healthy() };
        assert_eq!(wd.check(now, &s), Some(Reason::Stalled("virtual mic")));
        let s = Snapshot { capture_age: Duration::from_secs(3), ..healthy() };
        assert_eq!(wd.check(now, &s), Some(Reason::Stalled("microphone")));
        let s = Snapshot { dsp_age: Duration::from_secs(3), ..healthy() };
        assert_eq!(wd.check(now, &s), Some(Reason::Stalled("voice engine")));
    }

    #[test]
    fn glitch_storms_rebuild_but_a_slow_trickle_does_not() {
        let mut wd = Watchdog::default();
        let t0 = Instant::now();
        // One glitch every 3 s never reaches 6 inside any 10 s window.
        for i in 0..40u64 {
            let s = Snapshot { glitches: i / 3, ..healthy() };
            assert_eq!(wd.check(t0 + Duration::from_secs(i), &s), None, "trickle at t={i}");
        }
        // A burst of 6 inside a few seconds does.
        let mut wd = Watchdog::default();
        assert_eq!(wd.check(t0, &Snapshot { glitches: 3, ..healthy() }), None);
        assert_eq!(wd.check(t0 + Duration::from_secs(2), &Snapshot { glitches: 9, ..healthy() }), Some(Reason::Glitches));
    }

    #[test]
    fn glitch_rebuilds_are_rate_limited() {
        let mut wd = Watchdog::default();
        let t0 = Instant::now();
        wd.rebuilt(t0);
        let burst = Snapshot { glitches: 0, ..healthy() };
        assert_eq!(wd.check(t0 + Duration::from_secs(5), &burst), None);
        let burst = Snapshot { glitches: 10, ..healthy() };
        assert_eq!(wd.check(t0 + Duration::from_secs(6), &burst), None, "inside the cooldown");
        let mut wd = Watchdog::default();
        wd.rebuilt(t0);
        assert_eq!(wd.check(t0 + Duration::from_secs(70), &Snapshot { glitches: 0, ..healthy() }), None);
        assert_eq!(wd.check(t0 + Duration::from_secs(71), &Snapshot { glitches: 10, ..healthy() }), Some(Reason::Glitches));
    }

    #[test]
    fn preventive_refresh_needs_two_hours_and_twenty_quiet_seconds() {
        let mut wd = Watchdog::default();
        let now = Instant::now();
        let old = Snapshot { uptime: Duration::from_secs(2 * 3600 + 1), ..healthy() };
        assert_eq!(wd.check(now, &Snapshot { silent_for: Duration::from_secs(19), ..old }), None, "mid-callout");
        let old = Snapshot { uptime: Duration::from_secs(2 * 3600 + 1), silent_for: Duration::from_secs(21), ..healthy() };
        assert_eq!(wd.check(now, &old), Some(Reason::Hygiene));
        let young = Snapshot { uptime: Duration::from_secs(3600), silent_for: Duration::from_secs(600), ..healthy() };
        assert_eq!(wd.check(now, &young), None);
    }

    #[test]
    fn cpu_and_dsp_glitches_never_rebuild_the_pipeline() {
        // Thousands of underruns / dropped frames / slow frames under a game's CPU load: the
        // governor and the jitter cushion deal with it; tearing down VB-CABLE would only hurt.
        let mut wd = Watchdog::default();
        let t0 = Instant::now();
        for i in 0..120u64 {
            let s = Snapshot { dsp_glitches: i * 500, sys_cpu: 0.97, ..healthy() };
            assert_eq!(wd.check(t0 + Duration::from_millis(i * 500), &s), None, "rebuilt on DSP glitches at step {i}");
        }
    }

    #[test]
    fn hardware_discontinuities_still_rebuild_even_on_a_busy_cpu() {
        let mut wd = Watchdog::default();
        let t0 = Instant::now();
        assert_eq!(wd.check(t0, &Snapshot { glitches: 0, sys_cpu: 0.95, ..healthy() }), None);
        assert_eq!(wd.check(t0 + Duration::from_secs(2), &Snapshot { glitches: 8, sys_cpu: 0.95, ..healthy() }), Some(Reason::Glitches));
    }

    #[test]
    fn a_stalled_stream_is_still_caught_while_dsp_glitches_pile_up() {
        let mut wd = Watchdog::default();
        let s = Snapshot { dsp_glitches: 10_000, dsp_age: Duration::from_secs(3), ..healthy() };
        assert_eq!(wd.check(Instant::now(), &s), Some(Reason::Stalled("voice engine")));
    }

    #[test]
    fn preventive_refresh_is_deferred_while_the_cpu_is_busy_or_saving() {
        let mut wd = Watchdog::default();
        let now = Instant::now();
        let due = Snapshot { uptime: Duration::from_secs(2 * 3600 + 1), silent_for: Duration::from_secs(60), ..healthy() };
        assert_eq!(wd.check(now, &Snapshot { sys_cpu: 0.71, ..due }), None, "game running");
        assert_eq!(wd.check(now, &Snapshot { cpu_limited: true, ..due }), None, "governor holding the engine down");
        assert_eq!(wd.check(now, &Snapshot { sys_cpu: 0.40, ..due }), Some(Reason::Hygiene));
    }

    #[test]
    fn tray_text_names_the_adapted_engine_without_claiming_degradation() {
        use dsp::{Engine, EngineMode};
        assert_eq!(engine_text(EngineMode::Auto, Engine::Dpdfnet2, false), "Auto → DPDFNet-2");
        assert_eq!(engine_text(EngineMode::Auto, Engine::DeepFilter3, true), "Auto → DeepFilterNet3 (high CPU)");
        assert_eq!(engine_text(EngineMode::Fixed(Engine::Dpdfnet8), Engine::Dpdfnet8, false), "DPDFNet-8");
        assert_eq!(engine_text(EngineMode::Fixed(Engine::Dpdfnet8), Engine::Dpdfnet2, true), "DPDFNet-8 → DPDFNet-2 (high CPU)");
    }

    #[test]
    fn nine_distinct_icons_cover_every_state() {
        let icons = Icons::new();
        for lvl in 0..=6u8 {
            let _ = icons.get((true, false, lvl));
        }
        let _ = icons.get((false, false, 0));
        let _ = icons.get((true, true, 3));
        let _ = icons.get((true, false, 200)); // out-of-range levels clamp
    }
}
