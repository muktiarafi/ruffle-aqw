use cpal::SampleFormat;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use ruffle_core::backend::audio::{
    AudioBackend, AudioConverter, AudioMixer, AudioMixerProxy, DecodeError, RegisterError,
    SoundHandle, SoundInstanceHandle, SoundStreamInfo, SoundTransform, swf,
};
use ruffle_core::impl_audio_mixer_backend;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

#[derive(Debug, thiserror::Error)]
pub enum CpalError {
    #[error("No audio devices available")]
    NoDevices,

    #[error("Failed to get default output config")]
    DefaultStream(#[from] cpal::DefaultStreamConfigError),

    #[error("Unsupported sample format {0:?}")]
    UnsupportedSampleFormat(SampleFormat),

    #[error("Couldn't play the audio stream")]
    Play(#[from] cpal::PlayStreamError),

    #[error("Failed to construct audio stream")]
    Build(#[from] cpal::BuildStreamError),

    #[error("Couldn't start the sound output's thread")]
    Thread(std::io::Error),
}

/// AQW build: the sound follows the output device. Upstream opens the default device once, when
/// the movie starts: whoever then puts headphones on (or takes them off) goes on hearing the
/// game where it was, or not at all. Here a thread of its own holds the stream, and looks twice
/// a second whether the device it should be on is still that one. It opens the stream again on
/// another device, after an error, and when the device stopped asking for sound. A PC without
/// any device gets its sound when one is there.
///
/// The mixer keeps the format of the first device (sounds that are playing were converted to
/// it), so on another one its output is converted (see `AudioConverter`).
pub struct CpalAudioBackend {
    commands: mpsc::Sender<Command>,
    thread: Option<std::thread::JoinHandle<()>>,
    mixer: AudioMixer,
}

enum Command {
    Play,
    Pause,
    Quit,
}

/// How often the output is looked after.
const CHECK: Duration = Duration::from_millis(500);
/// The same with a device picked by name, which takes a list of all of them.
const CHECK_BY_NAME: Duration = Duration::from_secs(2);
/// The format of the mixer when there is no device yet: channels and sample rate.
const NO_DEVICE: (u16, u32) = (2, 48000);

impl CpalAudioBackend {
    pub fn new(preferred_device_name: Option<&str>) -> Result<Self, CpalError> {
        let host = cpal::default_host();
        let format = match get_suitable_output_device(preferred_device_name, &host) {
            Some(device) => {
                let config = device
                    .default_output_config()
                    .map_err(CpalError::DefaultStream)?;
                (config.channels(), config.sample_rate().0)
            }
            // (Elsewhere the default device is a name for whatever the system plays on.)
            None if cfg!(windows) => NO_DEVICE,
            None => return Err(CpalError::NoDevices),
        };
        let mixer = AudioMixer::new(format.0 as u8, format.1);

        let (commands, received) = mpsc::channel();
        let (opened, first) = mpsc::channel();
        let keeper = Keeper {
            mixer: Arc::new(mixer.proxy()),
            format,
            every: if preferred_device_name.is_some() {
                CHECK_BY_NAME
            } else {
                CHECK
            },
        };
        let name = preferred_device_name.map(str::to_owned);
        let thread = std::thread::Builder::new()
            .name("sound output".to_owned())
            .spawn(move || {
                let host = cpal::default_host();
                let pick = || get_suitable_output_device(name.as_deref(), &host);
                keeper.run(pick, &received, Some(opened));
            })
            .map_err(CpalError::Thread)?;
        // As before, a device that can't be used at all is an error for the caller to report.
        // (On Windows it is tried again: another program may have it to itself.)
        if let Ok(Err(error)) = first.recv() {
            if !cfg!(windows) {
                return Err(error);
            }
            tracing::error!("Unable to start the sound output yet: {error}");
        }
        Ok(Self {
            commands,
            thread: Some(thread),
            mixer,
        })
    }
}

impl Drop for CpalAudioBackend {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Quit);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl AudioBackend for CpalAudioBackend {
    impl_audio_mixer_backend!(mixer);

    fn play(&mut self) {
        let _ = self.commands.send(Command::Play);
    }

    fn pause(&mut self) {
        let _ = self.commands.send(Command::Pause);
    }
}

/// A stream that plays the mixer on a device.
struct Output {
    device: cpal::Device,
    stream: cpal::Stream,
    /// How often the device asked for sound, and that number at the last look.
    asked: Arc<AtomicU64>,
    asked_before: u64,
    /// Looks in a row it hasn't asked since.
    quiet: u32,
    /// The stream ended with an error.
    failed: Arc<AtomicBool>,
}

/// What the sound output's thread works with.
struct Keeper {
    mixer: Arc<AudioMixerProxy>,
    format: (u16, u32),
    every: Duration,
}

impl Keeper {
    /// Keeps the mixer playing on the device `pick` names, until it's told to quit. `first`
    /// gets the result of the first try.
    fn run(
        &self,
        mut pick: impl FnMut() -> Option<cpal::Device>,
        commands: &mpsc::Receiver<Command>,
        mut first: Option<mpsc::Sender<Result<(), CpalError>>>,
    ) {
        let mut output: Option<Output> = None;
        let mut playing = true;
        // (A device that takes the stream and never asks for sound isn't opened again and
        // again at the same pace.)
        let mut patience = 4;
        let mut silent_since = Instant::now();
        loop {
            if playing {
                let device = pick();
                if let Some(old) = &mut output {
                    let asked = old.asked.load(Ordering::Relaxed);
                    if asked != old.asked_before {
                        (old.asked_before, old.quiet, patience) = (asked, 0, 4);
                    } else {
                        old.quiet += 1;
                    }
                    let why = if old.failed.load(Ordering::Relaxed) {
                        Some("the last one failed")
                    } else if device
                        .as_ref()
                        .is_some_and(|new| !same_device(new, &old.device))
                    {
                        Some("another device is the one to use")
                    } else if old.quiet >= patience {
                        patience = (patience * 2).min(120);
                        Some("the device stopped asking for sound")
                    } else {
                        None
                    };
                    if let Some(why) = why {
                        tracing::info!(target: "ruffle_desktop::sound", "Opening the sound output again: {why}");
                        output = None;
                        silent_since = Instant::now();
                    }
                }
                if output.is_none() {
                    let opened = match device {
                        Some(device) => self.open(device).map(|new| output = Some(new)),
                        None => Err(CpalError::NoDevices),
                    };
                    if let Some(first) = first.take() {
                        let failed = opened.is_err();
                        let _ = first.send(opened);
                        if failed && !cfg!(windows) {
                            return;
                        }
                    } else if let Err(error) = opened {
                        tracing::debug!("No sound output: {error}");
                    }
                }
                if output.is_none() {
                    // Sounds go on (and end) without anyone hearing them.
                    self.pass_time(silent_since.elapsed());
                }
                silent_since = Instant::now();
            }
            match commands.recv_timeout(self.every) {
                Ok(Command::Play) => {
                    playing = true;
                    silent_since = Instant::now();
                    if let Some(output) = &mut output {
                        output.quiet = 0;
                        if output.stream.play().is_err() {
                            output.failed.store(true, Ordering::Relaxed);
                        }
                    }
                }
                Ok(Command::Pause) => {
                    playing = false;
                    if let Some(output) = &output
                        && output.stream.pause().is_err()
                    {
                        output.failed.store(true, Ordering::Relaxed);
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Ok(Command::Quit) | Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
    }

    fn pass_time(&self, time: Duration) {
        let frames = (time.as_secs_f64().min(5.0) * f64::from(self.format.1)) as usize;
        let mut nowhere = vec![0f32; frames * usize::from(self.format.0)];
        self.mixer.mix::<f32>(&mut nowhere);
    }

    /// Starts playing the mixer on `device`, in the device's own format.
    fn open(&self, device: cpal::Device) -> Result<Output, CpalError> {
        let config = device
            .default_output_config()
            .map_err(CpalError::DefaultStream)?;
        let sample_format = config.sample_format();
        let config = cpal::StreamConfig::from(config);
        let format = (config.channels, config.sample_rate.0);
        let mut converter =
            (format != self.format).then(|| AudioConverter::new(self.format, format));
        tracing::info!(
            target: "ruffle_desktop::sound",
            "Sound output: {} channels at {} Hz{}",
            format.0,
            format.1,
            if converter.is_some() { ", converted" } else { "" }
        );

        let asked = Arc::new(AtomicU64::new(0));
        let failed = Arc::new(AtomicBool::new(false));
        let mixer = Arc::clone(&self.mixer);
        let asks = Arc::clone(&asked);
        let fails = Arc::clone(&failed);
        let error_handler = move |err| {
            tracing::error!("Audio stream error: {}", err);
            fails.store(true, Ordering::Relaxed);
        };
        let stream = match sample_format {
            SampleFormat::F32 => device.build_output_stream(
                &config,
                move |buffer: &mut [f32], _| {
                    asks.fetch_add(1, Ordering::Relaxed);
                    match &mut converter {
                        Some(converter) => converter.fill(buffer, |b| mixer.mix::<f32>(b)),
                        None => mixer.mix::<f32>(buffer),
                    }
                },
                error_handler,
                None,
            ),
            SampleFormat::I16 => device.build_output_stream(
                &config,
                move |buffer: &mut [i16], _| {
                    asks.fetch_add(1, Ordering::Relaxed);
                    match &mut converter {
                        Some(converter) => converter.fill(buffer, |b| mixer.mix::<f32>(b)),
                        None => mixer.mix::<i16>(buffer),
                    }
                },
                error_handler,
                None,
            ),
            SampleFormat::U16 => device.build_output_stream(
                &config,
                move |buffer: &mut [u16], _| {
                    asks.fetch_add(1, Ordering::Relaxed);
                    if let Some(converter) = &mut converter {
                        converter.fill(buffer, |b| mixer.mix::<f32>(b));
                        return;
                    }
                    // Since I couldn't easily make `mixer` work with `u16` samples,
                    // we fill the buffer as if it was `&[i16]`, and then rotate
                    // the sample values to make 32768 the equilibrium.
                    mixer.mix::<i16>(bytemuck::cast_slice_mut(buffer));
                    for s in buffer.iter_mut() {
                        *s = (*s).wrapping_add(32768);
                    }
                },
                error_handler,
                None,
            ),
            _ => return Err(CpalError::UnsupportedSampleFormat(sample_format)),
        }?;
        stream.play().map_err(CpalError::Play)?;
        Ok(Output {
            device,
            stream,
            asked,
            asked_before: 0,
            quiet: 0,
            failed,
        })
    }
}

/// Whether two devices are the same one. (Only known on Windows. The default device of the
/// others follows the system's choice by itself, or has no other name for it.)
#[cfg(windows)]
fn same_device(a: &cpal::Device, b: &cpal::Device) -> bool {
    #[expect(irrefutable_let_patterns)]
    if let (cpal::platform::DeviceInner::Wasapi(a), cpal::platform::DeviceInner::Wasapi(b)) =
        (a.as_inner(), b.as_inner())
    {
        a == b
    } else {
        true
    }
}

#[cfg(not(windows))]
fn same_device(_: &cpal::Device, _: &cpal::Device) -> bool {
    true
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    /// Moves a silent mixer over every output device of this PC, as if each became the default
    /// one in turn, with a while without any: each must ask for sound. (Not on CI: it needs
    /// devices. No sound is made, and no setting is changed.)
    #[test]
    #[ignore]
    fn the_output_moves_from_device_to_device() {
        let host = cpal::default_host();
        let devices: Vec<_> = host.output_devices().expect("devices").collect();
        println!("{} output devices", devices.len());
        // Another format than most devices have, so that it's converted too.
        for format in [(2, 48000), (2, 44100)] {
            let mixer = AudioMixer::new(format.0 as u8, format.1);
            let keeper = Keeper {
                mixer: Arc::new(mixer.proxy()),
                format,
                every: Duration::from_millis(400),
            };
            let (commands, received) = mpsc::channel();
            let looks = devices.len() * 2 + 2;
            let mut look = 0;
            let mut moved = Vec::new();
            let pick = || {
                look += 1;
                if look > looks {
                    let _ = commands.send(Command::Quit);
                }
                // (Two looks each, and none at all before the last.)
                let device = devices.get((look - 1) / 2).cloned();
                moved.push(device.is_some());
                device
            };
            keeper.run(pick, &received, None);
            assert_eq!(
                moved.iter().filter(|there| **there).count(),
                devices.len() * 2
            );
        }
        for device in devices {
            let keeper = Keeper {
                mixer: Arc::new(AudioMixer::new(2, 44100).proxy()),
                format: (2, 44100),
                every: CHECK,
            };
            match keeper.open(device) {
                Ok(output) => {
                    std::thread::sleep(Duration::from_millis(300));
                    let asked = output.asked.load(Ordering::Relaxed);
                    println!("asked {asked} times in 0.3 s");
                    assert!(asked > 2 && !output.failed.load(Ordering::Relaxed));
                    // It can be told apart from the default one, and is itself.
                    assert!(same_device(&output.device, &output.device.clone()));
                }
                Err(error) => println!("can't be opened: {error}"),
            }
        }
    }
}

fn get_suitable_output_device(
    preferred_device_name: Option<&str>,
    host: &cpal::Host,
) -> Option<cpal::Device> {
    // First let's check for any user preference...
    if let Some(preferred_device_name) = preferred_device_name
        && let Ok(mut devices) = host.output_devices()
        && let Some(device) =
            devices.find(|device| device.name().ok().as_deref() == Some(preferred_device_name))
    {
        return Some(device);
    }

    // Then let's fall back to the device default
    host.default_output_device()
}
