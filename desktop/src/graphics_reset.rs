//! AQW build: what Mugetsu does when the graphics driver stops working while it runs.
//!
//! Windows resets a driver that crashed, hung for two seconds or was updated, and everything a
//! program had on the graphics card is gone. Mugetsu said so in a message box and closed. Now
//! it starts again by itself, and says why in the game window. If it happens again within an
//! hour it does so with the other graphics API (DirectX 12 or Vulkan: often only one of a
//! driver's two halves has the fault), and the time after that it gives up with the message
//! box, so it can't go round in circles. The player has to log in again: the game is a new one.
//!
//! What happened travels to the new process in environment variables. A `no-graphics-restart`
//! file next to Mugetsu.exe turns all of this off.

use crate::mugetsu::{self, Graphics};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The resets of the last hour (see `History`).
const HISTORY: &str = "MUGETSU_GRAPHICS_RESETS";
/// The graphics card in use then: PCI vendor and device id.
const CARD: &str = "MUGETSU_GRAPHICS_RESET_CARD";
/// Set if the new process is to use another graphics API than the one before.
const SWITCHED: &str = "MUGETSU_GRAPHICS_RESET_SWITCHED";

/// Resets further apart than this have nothing to do with each other.
const WITHIN: u64 = 60 * 60;
/// The installer of a graphics driver resets it more than once: a second reset this soon says
/// nothing about the graphics API.
const SAME_CAUSE: u64 = 2 * 60;

/// When the driver was reset, and when Mugetsu changed to the other graphics API because of it
/// (seconds since 1970).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct History {
    resets: Vec<u64>,
    switched: Option<u64>,
}

impl History {
    /// Written as `100,200;150`: the resets, and the change if there was one.
    fn parse(text: &str) -> Self {
        let (resets, switched) = text.split_once(';').unwrap_or((text, ""));
        Self {
            resets: resets
                .split(',')
                .filter_map(|at| at.trim().parse().ok())
                .collect(),
            switched: switched.trim().parse().ok(),
        }
    }

    fn to_text(&self) -> String {
        let resets: Vec<String> = self.resets.iter().map(u64::to_string).collect();
        let switched = self.switched.map(|at| at.to_string()).unwrap_or_default();
        format!("{};{switched}", resets.join(","))
    }

    /// Without what is too long ago to matter.
    fn recent(mut self, now: u64) -> Self {
        self.resets.retain(|at| now.saturating_sub(*at) < WITHIN);
        self.switched = self.switched.filter(|at| now.saturating_sub(*at) < WITHIN);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Answer {
    StartAgain,
    /// The same, with this graphics API.
    Switch(Graphics),
    GiveUp,
}

/// What to do about a reset at `now` after the earlier ones in `before` (the recent ones).
/// `other`: the graphics API to change to, if there is one.
fn answer(before: &History, now: u64, other: Option<Graphics>) -> Answer {
    let last = before.resets.iter().max();
    match before.resets.len() {
        0 => Answer::StartAgain,
        _ if before.switched.is_some() => Answer::GiveUp,
        1 if last.is_some_and(|last| now.saturating_sub(*last) < SAME_CAUSE) => Answer::StartAgain,
        count => match other {
            Some(other) => Answer::Switch(other),
            None if count == 1 => Answer::StartAgain,
            None => Answer::GiveUp,
        },
    }
}

/// How this process was started, if because of a reset.
struct StartedAfter {
    history: History,
    switched: bool,
    waited: Duration,
}

static STARTED_AFTER: OnceLock<StartedAfter> = OnceLock::new();

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// Called first thing in `main`, once the Mugetsu before has ended. After a reset: gives the
/// driver a moment, and waits until Windows lists the same graphics card again (during a
/// driver update it is gone for a while, and Mugetsu would start on another one or on none).
pub fn wait_for_card() {
    let Ok(history) = std::env::var(HISTORY) else {
        return;
    };
    let card = std::env::var(CARD).ok().and_then(|card| {
        let (vendor, device) = card.split_once(':')?;
        Some((vendor.parse::<u32>().ok()?, device.parse::<u32>().ok()?))
    });
    let switched = std::env::var_os(SWITCHED).is_some();
    // SAFETY: called at the start of `main`, before any other thread exists. Removed so that
    // a Mugetsu started from this one for another reason doesn't think it was a reset.
    unsafe {
        for name in [HISTORY, CARD, SWITCHED] {
            std::env::remove_var(name);
        }
    }
    let started = Instant::now();
    std::thread::sleep(Duration::from_secs(2));
    if let Some(card) = card {
        while !mugetsu::has_graphics_card(card) && started.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_millis(500));
        }
    }
    let _ = STARTED_AFTER.set(StartedAfter {
        history: History::parse(&history),
        switched,
        waited: started.elapsed(),
    });
}

/// Keeps the log of the Mugetsu that had the reset: the new one is about to overwrite it.
pub fn keep_log(log: &std::path::Path) {
    if STARTED_AFTER.get().is_some() {
        let _ = std::fs::rename(log, log.with_file_name("ruffle-before-reset.log"));
    }
}

/// The driver may list the card and still not be ready: whether to wait a little and try the
/// graphics device again (only after a reset, a few times).
pub fn try_device_again() -> bool {
    static TRIED: AtomicU8 = AtomicU8::new(0);
    if STARTED_AFTER.get().is_none() || TRIED.load(Ordering::Relaxed) >= 4 {
        return false;
    }
    TRIED.fetch_add(1, Ordering::Relaxed);
    std::thread::sleep(Duration::from_secs(2));
    true
}

/// The graphics API and card in use.
static RUNNING_ON: OnceLock<(wgpu::Backend, u32, u32, String)> = OnceLock::new();

/// Called with the graphics device once it is made: hears about it when the driver is reset.
/// (wgpu tells nobody else: its errors after that are dropped, and Mugetsu went on without a
/// picture until something failed in a way that was noticed.) Also tells the player about the
/// reset this process was started after.
pub fn watch(
    device: &wgpu::Device,
    adapter: &wgpu::AdapterInfo,
    events: &winit::event_loop::EventLoopProxy<crate::custom_event::RuffleEvent>,
) {
    let _ = RUNNING_ON.set((
        adapter.backend,
        adapter.vendor,
        adapter.device,
        adapter.name.clone(),
    ));
    device.set_device_lost_callback(|reason, message| {
        // (Destroyed: Mugetsu is closing.)
        if reason != wgpu::DeviceLostReason::Destroyed && !mugetsu::exiting() {
            tracing::error!("The graphics device was lost: {message}");
            recover(&format!("the graphics device was lost: {message}"));
        }
    });
    if let Some(after) = STARTED_AFTER.get() {
        tracing::warn!(
            "Started again after the graphics driver was reset ({} in the last hour{}); waited {} ms for it",
            after.history.resets.len(),
            if after.switched {
                ", now with the other graphics API"
            } else {
                ""
            },
            after.waited.as_millis()
        );
        let _ = events.send_event(crate::custom_event::RuffleEvent::MugetsuNotice(
            mugetsu::Notice::GraphicsReset {
                now_with: after.switched.then(|| api_name(adapter.backend)),
            },
        ));
    }
}

/// Whether this process was started because the graphics driver was reset.
#[cfg(windows)]
pub fn started_after_one() -> bool {
    STARTED_AFTER.get().is_some()
}

fn api_name(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Dx12 => "DirectX 12",
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Gl => "OpenGL",
        other => other.to_str(),
    }
}

/// The graphics API to change to: only between DirectX 12 and Vulkan on Windows, not if the
/// player's command line names one, and not to one that crashed at start on this PC.
fn other_api() -> Option<Graphics> {
    #[cfg(windows)]
    {
        if crate::EXPLICIT_GRAPHICS.get().is_some() {
            return None;
        }
        match RUNNING_ON.get()?.0 {
            wgpu::Backend::Dx12 if mugetsu::vulkan_crashed_before().is_none() => {
                Some(Graphics::Vulkan)
            }
            wgpu::Backend::Vulkan if mugetsu::dx12_crashed_before().is_none() => {
                Some(Graphics::Dx12)
            }
            _ => None,
        }
    }
    #[cfg(not(windows))]
    None
}

/// Whether resets are handled here (AQW, or a test).
pub fn enabled() -> bool {
    (mugetsu::plays_aqw() || test_reset().is_some()) && !mugetsu::exe_flag("no-graphics-restart")
}

/// The graphics driver stopped working (`what`: how that showed). Starts Mugetsu again and
/// ends this process, or says that it gives up and ends it. Only returns if resets aren't
/// handled here (see `enabled`), or while closing.
pub fn recover(what: &str) {
    static HANDLING: AtomicBool = AtomicBool::new(false);
    if !enabled() || mugetsu::exiting() {
        return;
    }
    if HANDLING.swap(true, Ordering::SeqCst) {
        // Another thread noticed it first, and is about to end the process.
        loop {
            std::thread::sleep(Duration::from_secs(3600));
        }
    }

    let now = unix_now();
    let mut history = STARTED_AFTER
        .get()
        .map(|after| after.history.clone())
        .unwrap_or_default()
        .recent(now);
    let mut answer = answer(&history, now, other_api());
    history.resets.push(now);
    if matches!(answer, Answer::Switch(_)) {
        history.switched = Some(now);
    }
    tracing::error!("The graphics driver was reset ({what}): {answer:?}");
    report(what, answer, &history);

    if answer != Answer::GiveUp && !start_again(answer, &history) {
        answer = Answer::GiveUp;
    }
    if answer == Answer::GiveUp {
        let folder = mugetsu::log_folder().map_or_else(String::new, |folder| {
            format!("\n\nDetails were saved in {}.", folder.display())
        });
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Mugetsu")
            .set_description(format!(
                "Your graphics driver keeps failing, so Mugetsu has to close.\n\n\
                Updating the graphics driver often fixes this. If it happens in crowded rooms, \
                set Quality to LOW in AQW's options.{folder}"
            ))
            .set_buttons(rfd::MessageButtons::Ok)
            .show();
    }
    // (The log is written by another thread.)
    std::thread::sleep(Duration::from_millis(200));
    end_process();
}

fn start_again(answer: Answer, history: &History) -> bool {
    let mut args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let mut vars = vec![(HISTORY, history.to_text())];
    if let Some((_, vendor, device, _)) = RUNNING_ON.get()
        && *vendor != 0
    {
        vars.push((CARD, format!("{vendor}:{device}")));
    }
    if let Answer::Switch(other) = answer {
        vars.push((SWITCHED, "1".to_string()));
        if mugetsu::plays_aqw() {
            #[cfg(any(windows, target_os = "linux"))]
            mugetsu::save_graphics(Some(other));
        } else if let Some(at) = args.iter().position(|arg| arg == "--graphics")
            && let Some(value) = args.get_mut(at + 1)
        {
            // (A test's movie has its graphics API on the command line.)
            *value = other.arg().into();
        }
    }
    mugetsu::start_again_with(args, &vars)
}

/// Adds what happened to graphics-reset.txt in the log folder, for a report about it.
fn report(what: &str, answer: Answer, history: &History) {
    use std::io::Write as _;
    let Some(path) = mugetsu::log_folder().map(|folder| folder.join("graphics-reset.txt")) else {
        return;
    };
    let long = std::fs::metadata(&path).is_ok_and(|file| file.len() > 256 * 1024);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(!long)
        .truncate(long)
        .open(path);
    if let Ok(mut file) = file {
        let running_on = RUNNING_ON
            .get()
            .map_or_else(String::new, |(backend, _, _, name)| {
                format!("{} on {name}", api_name(*backend))
            });
        let text = format!(
            "Mugetsu {}, {running_on}, at {} (seconds since 1970): {what}\n{answer:?}, resets \
            in the last hour: {}\n{}\n\n",
            mugetsu::VERSION,
            history.resets.last().copied().unwrap_or_default(),
            history.resets.len(),
            std::backtrace::Backtrace::force_capture()
        );
        let _ = file.write_all(text.replace('\n', "\r\n").as_bytes());
        let _ = file.sync_all();
    }
}

/// Ends the process right here: a normal exit runs the shutdown code of the graphics driver,
/// which can hang after a reset.
fn end_process() -> ! {
    #[cfg(windows)]
    // SAFETY: terminating the current process (pseudo-handle, never closed).
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        TerminateProcess(GetCurrentProcess(), 1);
    }
    std::process::exit(1)
}

/// `RUFFLE_TEST_GRAPHICS_RESET=SECONDS:HOW[:TIMES]` (testing): that long after the start the
/// graphics device is lost: HOW is `device` (DirectX 12 is asked to drop it, as a reset does)
/// or `panic` (the error a reset ended in before). TIMES: not again after that many resets.
fn test_reset() -> Option<&'static (Duration, String, usize)> {
    static TEST: OnceLock<Option<(Duration, String, usize)>> = OnceLock::new();
    TEST.get_or_init(|| {
        let value = std::env::var("RUFFLE_TEST_GRAPHICS_RESET").ok()?;
        let mut parts = value.split(':');
        let after = Duration::from_secs_f64(parts.next()?.trim().parse().ok()?);
        let how = parts.next()?.to_string();
        let times = parts
            .next()
            .map_or(Some(usize::MAX), |times| times.parse().ok())?;
        Some((after, how, times))
    })
    .as_ref()
}

/// Does what `RUFFLE_TEST_GRAPHICS_RESET` asks for, when it's time.
pub fn test_tick(device: &wgpu::Device) {
    static STARTED: OnceLock<Instant> = OnceLock::new();
    let Some((after, how, times)) = test_reset() else {
        return;
    };
    let so_far = STARTED_AFTER
        .get()
        .map_or(0, |after| after.history.resets.len());
    if STARTED.get_or_init(Instant::now).elapsed() < *after || so_far >= *times {
        return;
    }
    tracing::warn!("Testing a graphics driver reset ({how})");
    #[cfg(windows)]
    if how == "device" {
        use windows::Win32::Graphics::Direct3D12::ID3D12Device5;
        use windows::core::Interface as _;
        // SAFETY: the device stays valid (as an object that answers "removed" to everything),
        // and nothing else is done with it here.
        unsafe {
            if let Some(device) = device.as_hal::<wgpu::hal::api::Dx12>()
                && let Ok(device) = device.raw_device().cast::<ID3D12Device5>()
            {
                device.RemoveDevice();
                return;
            }
        }
    }
    let _ = device;
    panic!("wgpu error: Parent device is lost (test)");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_os = "macos"))]
    const OTHER: Graphics = Graphics::Vulkan;
    #[cfg(target_os = "macos")]
    const OTHER: Graphics = Graphics::Metal;

    /// Resets at these times, each answered with what was decided at the one before.
    fn play(times: &[u64], other: Option<Graphics>) -> Vec<Answer> {
        let mut history = History::default();
        times
            .iter()
            .map(|now| {
                history = History::parse(&history.to_text()).recent(*now);
                let answer = answer(&history, *now, other);
                history.resets.push(*now);
                if matches!(answer, Answer::Switch(_)) {
                    history.switched = Some(*now);
                }
                answer
            })
            .collect()
    }

    #[test]
    fn starts_again_then_switches_then_gives_up() {
        use Answer::*;
        assert_eq!(
            play(&[10_000, 11_000, 12_000], Some(OTHER)),
            [StartAgain, Switch(OTHER), GiveUp]
        );
        // Without another graphics API to try.
        assert_eq!(
            play(&[10_000, 11_000, 12_000], None),
            [StartAgain, StartAgain, GiveUp]
        );
    }

    /// A driver's installer resets it a few times in a row: no reason to change anything yet.
    #[test]
    fn a_driver_update_does_not_switch_at_once() {
        use Answer::*;
        assert_eq!(
            play(&[10_000, 10_030, 10_060, 10_090], Some(OTHER)),
            [StartAgain, StartAgain, Switch(OTHER), GiveUp]
        );
    }

    /// One now and then is always answered with a plain restart.
    #[test]
    fn old_resets_are_forgotten() {
        assert_eq!(
            play(&[10_000, 14_000, 18_000, 22_000], Some(OTHER)),
            [Answer::StartAgain; 4]
        );
        // Also a change to the other API (at 11_000).
        assert_eq!(
            play(&[10_000, 11_000, 16_000], Some(OTHER))[2],
            Answer::StartAgain
        );
    }

    #[test]
    fn history_survives_the_trip() {
        for history in [
            History::default(),
            History {
                resets: vec![5],
                switched: None,
            },
            History {
                resets: vec![5, 60],
                switched: Some(60),
            },
        ] {
            assert_eq!(History::parse(&history.to_text()), history);
        }
        assert_eq!(History::parse("nonsense;;"), History::default());
    }
}
