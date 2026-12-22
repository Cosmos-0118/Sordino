<div align="center">

<img src="assets/logo-256.png" alt="Sordino" width="128" />

# Sordino

**Studio-clean voice for Discord, WhatsApp, Zoom and games.**
Sordino cleans up your microphone in real time and gives every app a virtual mic with no fans,
keyboard clatter or hiss.

[![Build](https://img.shields.io/github/actions/workflow/status/Cosmos-0118/Sordino/build.yml?branch=main&label=build&style=flat-square)](https://github.com/Cosmos-0118/Sordino/actions/workflows/build.yml)
[![Release](https://img.shields.io/github/v/release/Cosmos-0118/Sordino?include_prereleases&style=flat-square)](https://github.com/Cosmos-0118/Sordino/releases)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-555?style=flat-square)

[Install](#install) ·
[Hear it](#hear-it) ·
[Set up your apps](#set-up-your-apps) ·
[Troubleshooting](#troubleshooting) ·
[Build from source](#build-from-source)

</div>

---

## Why Sordino

Chat apps have their own noise suppression, but it is often weak, inconsistent, or stacks badly with
other filters. Sordino does the cleaning once, before your voice reaches any app.

- **Works everywhere.** Any app that lets you choose a microphone can use it.
- **Strong noise removal.** A neural denoiser built for voice.
- **Lives in the tray.** One switch to turn it on, and a few options if you want them.
- **Local and private.** Everything runs on your machine. No account, no cloud, no telemetry.
- **Light by design.** The best-quality engine uses about half of one CPU core.

| | |
| --- | --- |
| Noise removal | Neural denoisers (DeepFilterNet3 / DPDFNet-2 / DPDFNet-8) that Auto mode swaps by CPU load and room noise (RNNoise as a manual light option) |
| Echo cancellation | No, use headphones |
| Extras | High-pass filter, auto gain, peak limiter |
| Virtual mic driver | [VB-CABLE](https://vb-audio.com/Cable/) |
| Requires | Windows 10 / 11, 64-bit |

## Hear it

Each pair below is the same recording before and after Sordino. Click a file to play it. The
spectrograms show frequency over time: speech is the bright bands, noise is the background haze.
Speech is synthetic (Windows text-to-speech) and the noise is simulated, so the tests are repeatable.

### A busy room

A fan and a keyboard at once, speech-to-noise ratio of about 3 dB. Cleaned with the default Windows
engine (DPDFNet-8, auto gain on).

| Before | After |
| --- | --- |
| [▶ room-noisy.mp3](docs/samples/room-noisy.mp3) | [▶ room-cleaned.mp3](docs/samples/room-cleaned.mp3) |

<img src="docs/images/spec-room.png" alt="Spectrogram of a noisy room recording: before (top) and after (bottom)" width="100%" />

<sub>Top: original. Bottom: cleaned. The fan haze is gone and the voice stays. The first second or so
of keystrokes, before any speech, still slips through; the model has less context at the start of a
stream, and later keystrokes are removed.</sub>

### Common noises, controlled

One noise at a time, mixed in at a speech-to-noise ratio of 0 to 3 dB, which is very noisy. The
numbers are the level of the noise-only stretch before the speech starts.

| Noise | Before | After | Noise level when nobody speaks |
| --- | --- | --- | --- |
| Fan / air conditioner | [▶ noisy](docs/samples/fan-noisy.mp3) | [▶ cleaned](docs/samples/fan-cleaned.mp3) | −20 dBFS → silence |
| Keyboard clicks | [▶ noisy](docs/samples/keyboard-noisy.mp3) | [▶ cleaned](docs/samples/keyboard-cleaned.mp3) | −18 dBFS → −93 dBFS |
| Hiss (pink noise) | [▶ noisy](docs/samples/hiss-noisy.mp3) | [▶ cleaned](docs/samples/hiss-cleaned.mp3) | −20 dBFS → −121 dBFS |
| Mains hum (50 Hz) | [▶ noisy](docs/samples/hum-noisy.mp3) | [▶ cleaned](docs/samples/hum-cleaned.mp3) | −20 dBFS → −99 dBFS |

<details>
<summary>Spectrograms for each noise (top: before, bottom: after)</summary>

<br />

<img src="docs/images/spec-fan.png" alt="Fan noise before and after" width="100%" />
<img src="docs/images/spec-keyboard.png" alt="Keyboard noise before and after" width="100%" />
<img src="docs/images/spec-hiss.png" alt="Hiss before and after" width="100%" />
<img src="docs/images/spec-hum.png" alt="Hum before and after" width="100%" />

</details>

<sub>Samples were produced with the Windows build: `sordino.exe --process-file in.wav out.wav --engine dpdfnet8 --agc`.
You can run the same command on your own recordings. Results on real rooms vary with the mic and the noise.</sub>

---

## Install

Open **PowerShell** and run:

```powershell
irm https://raw.githubusercontent.com/Cosmos-0118/Sordino/main/install.ps1 | iex
```

The installer:

1. Installs the **VB-CABLE** virtual audio driver. Windows asks for administrator approval once, and
   the download is checked against a pinned SHA-256. If Windows asks you to restart, restart and run
   the installer again.
2. Asks which voice models to download (DPDFNet-8 ~14 MB, DPDFNet-2 ~10 MB, DeepFilterNet3 ~8 MB, or none
   for RNNoise only; Enter installs all). Each is checked against a SHA-256. For scripts, set
   `SORDINO_MODELS` to `dpdfnet8,dpdfnet2,deepfilter3`, `all` or `none` to skip the question. Run the
   installer again to add more.
3. Installs Sordino to `%LOCALAPPDATA%\Sordino`, adds a Start Menu shortcut and starts it.

Sordino is not code-signed. If you download `sordino.exe` by hand, SmartScreen may warn you: click
**More info → Run anyway**. The installer avoids this.

---

## Set up your apps

In each app, choose the virtual mic as the **microphone**. Leave the speaker as your real
speakers or headphones.

| App | Microphone | Speaker |
| --- | --- | --- |
| Discord, WhatsApp, Zoom, Teams, Meet | **CABLE Output** | your speakers or headphones |
| Games | the same, or "Default" with *Use as Default Mic* on | your speakers or headphones |

> [!WARNING]
> Never set an app's **speaker** to *CABLE Input*. That sends the other person's voice
> back into your mic and causes feedback.

In **Discord**, also turn off *Noise Suppression* and *Automatic Input Sensitivity* under
*Voice & Video*. Sordino already does that work, and stacking both sounds robotic.

---

## Using Sordino

Click the Sordino icon in the system tray (it may be under the ^ arrow). The icon is green when on,
grey when off, amber on an error, and its mic fills as you speak.

| Setting | What it does |
| --- | --- |
| **On / Off** | Starts or stops processing. |
| **Microphone** | The real mic to clean up. |
| **Virtual Mic** | Where cleaned audio goes. Leave it on the cable device. |
| **Noise Suppression** | The neural denoiser. Turn it off to hear the difference. |
| **Voice Engine** | *Auto — Smart CPU & Quality* (default: picks DeepFilterNet3, DPDFNet-2 or DPDFNet-8 live from CPU load and room noise), or pin *Maximum* (DPDFNet-8), *Balanced* (DPDFNet-2), *Ultra-Light* (DeepFilterNet3) or *Minimal* (RNNoise, tiny but can garble speech under loud close noise like a fan). *Auto-adapt under high CPU* also protects a pinned engine. |
| **Reduce Air Thumps** | 90 Hz high-pass: rumble, desk bumps, breath pops. |
| **Silence Gate** | Mutes residual mic noise cleanly to true digital silence when you stop speaking so game voice indicators (e.g. Valorant) don't flash. |
| **Peak Limiter** | Stops sudden loud sounds from clipping. |
| **Auto Gain** | Evens out your level while you talk and boosts whispers and soft voices cleanly. |
| **Use as Default Mic** | Makes the virtual mic the system default while Sordino runs, so apps pick it up automatically. Your real default is restored when you quit. |
| **Open at Login** | Starts Sordino when you sign in. |

Settings are stored in `%APPDATA%\Sordino\settings.json`.

## How it works

```
Mic ─► high-pass ─► neural denoiser (auto-selected) ─► auto gain ─► limiter ─► CABLE Input ─► apps use "CABLE Output"
```

Sordino captures your real mic, cleans it, and plays the result into a virtual audio cable. Apps
record from the other end of that cable. Sordino refuses to play into anything that is not a
virtual cable, so it can never send your voice to your real speakers by itself.

---

## Troubleshooting

<details>
<summary><b>The other person hears a whine or echo</b></summary>

That is acoustic feedback. Check that no app has its *speaker* set to the virtual cable, and wear
headphones. Sordino has no echo cancellation, so headphones matter.
</details>

<details>
<summary><b>Nobody can hear me</b></summary>

Sordino must be **On**, and the level meter should move when you speak. The app must use the
virtual mic (*CABLE Output*) as its microphone. Check that microphone access is allowed under
*Settings → Privacy & security → Microphone*.
</details>

<details>
<summary><b>"VB-CABLE" isn't installed</b></summary>

Run the installer again. Restart your computer if the driver still does not appear.
</details>

<details>
<summary><b>I connected AirPods or a headset</b></summary>

Sordino keeps using the mic chosen in its menu, and restores its virtual mic as the default if the
system switches. To use the headset's own mic, pick it under **Microphone**. Bluetooth headset mics
lower sound quality while in use, so the built-in mic often sounds better.
</details>

<details>
<summary><b>My default microphone is still the virtual mic after quitting</b></summary>

Sordino restores your default on a normal quit, but not after a crash or force-quit.
Run `%LOCALAPPDATA%\Sordino\sordino.exe --restore-default`.
</details>

## Uninstall

In PowerShell:

```powershell
irm https://raw.githubusercontent.com/Cosmos-0118/Sordino/main/uninstall.ps1 | iex
```

This removes the app, its settings and login entry, and restores your default mic. The virtual
driver is kept because other apps may use it. Remove VB-CABLE under *Settings → Apps*.

**Used the old macOS version?** It is no longer developed, but you can still remove it from Terminal
(add `-s -- --blackhole` after `bash` to remove the BlackHole driver too):

```bash
curl -fsSL https://raw.githubusercontent.com/Cosmos-0118/Sordino/main/uninstall.sh | bash
```

---

## Build from source

Requires stable Rust with the MSVC toolchain (Visual Studio Build Tools, "Desktop development with
C++"). Run from PowerShell, not Git Bash.

```powershell
cd windows
cargo build --release          # small exe; models load from windows/models or %LOCALAPPDATA%\Sordino\models
# cargo build --release --features embed-models   # single ~45 MB exe with the models compiled in
cargo test --release --lib     # unit tests
```

Noise-suppression regression test (needs `ffmpeg` on PATH):

```powershell
./tests/make_fixtures.ps1
cargo test --release --test denoise -- --nocapture
```

Command-line options:

```powershell
sordino.exe --list-devices
sordino.exe --selftest [--mic TEXT] [--file in.wav] [--seconds 8] [--engine auto|deepfilter3|dpdfnet2|dpdfnet8|rnnoise]
sordino.exe --process-file in.wav out.wav [--engine auto|deepfilter3|dpdfnet2|dpdfnet8|rnnoise] [--agc]
sordino.exe --restore-default
```

More in [`windows/README.md`](windows/README.md).
### Repository layout

| Path | Contents |
| --- | --- |
| [`windows/`](windows) | Rust app: WASAPI capture and render, adaptive DeepFilterNet3 / DPDFNet / RNNoise denoising, tray UI. |
| [`assets/`](assets) | Logo and icon sources. |
| [`docs/`](docs) | Audio samples and spectrograms used in this README. |
| `install.ps1`, `uninstall.ps1` | One-click installer and uninstaller. |

### Releasing

Push a version tag. GitHub Actions builds the release artifacts and attaches them to a release, which
the installer then downloads.

```bash
git tag v1.0.0 && git push origin v1.0.0
```

---

## Credits

- [DPDFNet](https://github.com/ceva-ip/DPDFNet) by Ceva (Apache-2.0), a DeepFilterNet2-based speech enhancer, run with [tract](https://github.com/sonos/tract).
- [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) by Hendrik Schröter et al. (MIT or Apache-2.0), also run with tract.
- [RNNoise](https://github.com/xiph/rnnoise) via [nnnoiseless](https://github.com/jneem/nnnoiseless) (BSD-3-Clause), the light fallback engine.
- [VB-CABLE](https://vb-audio.com/Cable/) by VB-Audio, the Windows virtual audio cable (donationware, installed separately, not bundled).
