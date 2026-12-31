# KORSHMER

![Version](https://img.shields.io/badge/Version-3.0.0-red?style=flat-square)

KORSHMER is an audio workstation (DAW) that combines a multi-lane MIDI editor, audio clips, AI audio-to-MIDI conversion, stem separation and a song generator in one window.

- [Installation options](#installation-options)
- [Run from source (no compiling)](#run-from-source-no-compiling)
- [Build korshmer.exe yourself](#build-korshmerexe-yourself)
- [Use korshmer.exe](#use-korshmerexe)
- [Quick start](#quick-start)
- [Features](#features)
- [Settings](#settings)
- [File formats](#file-formats)
- [Where files are stored](#where-files-are-stored)
- [Troubleshooting](#troubleshooting)
- [Testing and development](#testing-and-development)
- [License and Third-Party Licenses](#license-and-third-party-licenses)

# Installation options

| You want to | Do this | You need |
|-------------|---------|----------|
| Run KORSHMER on Windows without compiling | [`scripts\install.bat`, then `scripts\run.bat`](#windows) | Internet for the first install |
| Run KORSHMER on Linux or macOS | [Install with pip](#linux-and-macos) | Python 3.10+ and a few system libraries |
| Make a `korshmer.exe` that runs without Python | [`scripts\compile.bat`](#build-korshmerexe-yourself) | Everything above, plus Visual Studio Build Tools |
| Run a `korshmer.exe` you already have | [Use korshmer.exe](#use-korshmerexe) | Nothing else |

Requirements for every option: a 64-bit system and 8 GB of RAM or more for the AI tools. FFmpeg is optional and adds AAC/M4A import, MP3/AAC export and audio from video files.

# Run from source (no compiling)

## Windows

```cmd
git clone https://github.com/YaronKoresh/korshmer.git
cd korshmer
scripts\install.bat
scripts\run.bat
```

`install.bat`:

1. Uses Python 3.10 or newer if it finds one, and otherwise installs Python 3.11.
2. Installs whatever else is missing: the Windows SDK signing tools, FFmpeg and Clang. It asks for administrator rights for these, and after each install it asks you to run it again.
3. Runs a downloaded Python, Windows SDK or LLVM installer only when its digital signature is valid and names the expected publisher. FFmpeg comes from winget, and only when winget fails is it downloaded unsigned from gyan.dev, so install FFmpeg yourself first if you want to check it by hand.
4. Creates `.venv` and installs KORSHMER with its development tools into it.

`run.bat` starts KORSHMER from `.venv`. Any arguments you pass go on to `python -m korshmer`.

FluidSynth and a General MIDI SoundFont (MuseScore General) are already in the `fluidsynth/` folder, so MIDI plays without any further setup.

## Linux and macOS

Install the system libraries first:

```bash
sudo apt install libsndfile1 libportaudio2 fluidsynth ffmpeg
```

On macOS:

```bash
brew install libsndfile portaudio fluid-synth ffmpeg
```

Then install and run KORSHMER:

```bash
git clone https://github.com/YaronKoresh/korshmer.git
cd korshmer
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
korshmer
```

`python -m korshmer` also starts it. `korshmer --version` and `korshmer --help` print the version or the options and exit without opening the studio, and an option that does not exist is named instead of being ignored. The SoundFont in `fluidsynth/` is used on every system.

Optional extras, installed with `pip install -e ".[name]"`:

| Extra | Adds |
|-------|------|
| `link` | Ableton Link tempo sync |
| `ndi` | NDI video output |
| `test`, `lint`, `build` | Test tools, lint tools, Nuitka/PyInstaller/Briefcase |
| `dev` | `test`, `lint` and `build` together |

The graphics card is used without any extra. On Windows, `scripts\install.bat` or the first start of KORSHMER downloads what the card of this computer needs, checks that it works, and keeps it in `%LOCALAPPDATA%\korshmer\gpu`; the status line tells when it is ready. The next stem separation uses it, without a restart, and the progress line then says "on the graphics card". An NVIDIA card then runs both the stem separation and the vocal model, and an AMD or Intel card runs the vocal model. Macs use Metal for the stem separation, and Linux uses CUDA for it. From the next start on, an NVIDIA card also finds the beats, the tempo and the hits, tells held notes from drums, and matches songs and voices to the grid; the result is the same as on the processor. When a card fails or runs out of memory, the same work continues on the processor. A built `korshmer.exe` does the same on every computer that runs it, so one build fits all cards. Keep the `pylib/` folder that the build puts beside `korshmer.exe`: the downloaded parts need it.

# Build korshmer.exe yourself

Before you build:

1. Run `scripts\install.bat` once, as described in [Windows](#windows).
2. Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the **Desktop development with C++** workload. Without MSVC, Nuitka builds with the zig compiler, which cannot link the build's link-time optimization (`--lto=yes`) and fails with `lld-link: error: undefined symbol`. MSVC also lets Nuitka bundle the Visual C++ runtime DLLs, so people who run the program do not need to install them.

Then build:

```cmd
scripts\compile.bat
```

The script installs Nuitka if it is missing, downloads the AI models into `models/`, and compiles KORSHMER with the models, `fluidsynth/` and the icon included. The build takes a long time and needs several GB of free disk space. The result is the folder `build\korshmer.dist\`, with `korshmer.exe` inside it.

Alternative: `poe build-exe` makes a PyInstaller build in the folder `dist/korshmer/`, with `korshmer.exe` inside it and `fluidsynth/` and `models/` (when the models were downloaded) copied beside it, and `poe build-exe-signed` also signs it. `python scripts/build_all.py --pyinstaller --onefile` makes the single file `dist/korshmer.exe` instead, which unpacks itself on every start and so starts more slowly, and copies `fluidsynth/`, `models/` and `pylib/` into `dist/`.

| Signing on | Set these environment variables |
|------------|---------------------------------|
| Windows | `KORSHMER_WIN_CERT_FILE`, `KORSHMER_WIN_CERT_PASSWORD`, optionally `KORSHMER_TIMESTAMP_URL` |
| macOS | `KORSHMER_MACOS_IDENTITY` (a Developer ID Application identity) |

If signing or its verification fails, the build fails.

# Use korshmer.exe

1. Keep the whole `korshmer.dist` folder together, because `korshmer.exe` does not run on its own. To share the program, zip the whole folder.
2. Put the folder somewhere you can write to, such as Documents or your Desktop, and not in `Program Files`. KORSHMER creates its `saved_data\` and `temp\` folders next to `korshmer.exe`.
3. Double-click `korshmer.exe`. You do not need Python, and FluidSynth, the SoundFont and the AI models are inside the folder.
4. For FFmpeg formats, install FFmpeg (for example `winget install Gyan.FFmpeg.Essentials`).
5. If Windows SmartScreen warns about a build that is not signed, choose **More info**, then **Run anyway**.

# Quick start

| To | Do |
|----|----|
| Convert audio to MIDI | Add the file with **✚ File** (or drop it on the window), select it and press **Start Processing**. It is also under **EFFECTS → Audio Tools → Audio to MIDI**. |
| Import or merge MIDI | Use **✚ File** or drop the file on the window. **EDITOR → ✚ Import/Merge MIDI** adds it to the open song. |
| Separate stems | **EFFECTS → Audio Tools → Stem Separation**. The **STEMS** tab chooses which stems a conversion uses. Answer **Yes** when asked to load them into the editor to get the vocals as an audio clip and the instruments as MIDI lanes. |
| Put an audio file on the timeline | Press 🎤 next to it in **My music**, or drag it onto the editor. |
| Fix a clip | Right-click it: align to the beat, remove noise, improve the level, fix automatically, tune the voice, or move it one beat earlier or later. |
| Generate a song | **MIDI Generator**: choose a style, a mood and roles, then **Generate → Editor**. A chosen mood holds at any tempo: it picks the fitting style, a major or minor home, instruments and drum pace, so a fast song can still be sad. The same seed always gives the same song, and an empty seed gives a new one. |
| Add tracks to a song you have | **MIDI Generator → Layer over editor**. **Continue editor** extends the song past its end. |
| Make a version of a clip | Right-click it. **Make a Glitch Version** adds tempo-locked stutter builds, reverse swells, rhythm gates and short breaths before drops, tape stops, stutter dives and half-time drops into breaks, stutter edits, reverse chops and rhythm gates at phrase ends and halfway through phrases, and delay throws in pauses. Every repeat starts on a sixteenth note, stutter edits follow a changing dance rhythm with pitch jumps, half-time drops keep the pitch and move the backbeat, and rhythm gates, stutter edits and reverse chops often keep the bass and kick playing underneath. Glitches replace the music they cover instead of doubling it, and they only finish on bar lines. **Make a Scratch Version** scratches the song itself like a DJ on the playing record: the hand catches the record, pulls the music back and pushes it forward in baby, chirp, forward, transformer, tear and flare strokes at natural hand speed, then lets go so the song carries on right on the beat. Run it again for another take; one undo brings the original back. |
| Make music in one click | Record yourself or add songs as audio clips, then press **Make Music** above the editor. Two or more songs become a mashup; they are the selected clips, or every clip that is not muted when fewer than two are selected. The notes in the editor count as one more song: they are played by the built-in synth and mixed into the mashup, so one clip and notes also become a mashup. Songs and notes that an earlier mashup muted join the next one, unless you mute them yourself. One clip alone becomes a remix in a style picked for it, and its voice is then fixed automatically; to remix one song while others are in the editor, mute the others. A recording shorter than 30 seconds, or several recordings without music, get a whole new song written around them. Everything moves to the start of the editor, the editor takes the best BPM for the result (a mashup keeps the tempo it was made at), and the result is rendered and mastered to a file in the song's Exports folder (a mashup, made of songs that were already mastered, is mastered gently, so its tone and width are kept, while its peaks stay clearly louder than its calm parts). When a clip has no voice to put over the notes, the notes move into its key, follow its tempo and repeat or stop to match its length instead. Nothing is asked on the way. |
| Remix a song | Press **Make Music** with one song that is not muted and no notes in the editor. The vocal and the old music are placed on the beat of the editor, and new drums, bass, chords, pad, arpeggio and plucks play the chords of the song from its first bar to its last as editable MIDI tracks. The old music stays under them without its drums and bass, and it comes up where the new band is thin. Drums, bass and the other instruments are mixed to balance, tone and width targets for the closest genre, the voice sits 5 to 6.5 dB over them in the speech band, and the music is a little calmer where the singing is calmer, while the level of the whole song stays steady. A breath or a broken bit left by the separation is turned down or covered with a scratch or a glitch. Spoken words recorded without music get a full song in the picked style, with its lead instrument, from intro to outro. |
| Mash up songs | Add two or more songs as audio clips, select all the ones you want (Ctrl-click in the editor or the track list) and press **Make Music**. KORSHMER splits each song into vocal and music at the best separation quality and keeps the split, so the next mashup of the same songs starts at once. It finds every beat, the first beat of every bar (also when a song changes its tempo in the middle), each song's intro, verses, choruses and breaks, and one tempo and key that needs the least change. The songs are written into one new song, not played one after the other. Every line that is sung is found from its first word to its last, and a singer is only cut where the singer really rests, so a line is never stopped in the middle; its first words may come in before the bar and its last ones may end after it. The energy of every sung bar and of every played bar is measured, and strong singing gets strong music while calm singing gets calm music. Each song is read as whole verses and choruses: a verse ends where its own song climbs to a chorus, falls back or stops singing. A singer sings a verse to its end and is never replaced in the middle of it. Where the song itself climbs after a verse, a whole chorus follows at once, its own or that of another singer, and one as strong as the song promised is always picked first. The mashup is built in whole scenes: one singer sings the verses and the chorus, mostly over the music of another song, and that music plays on from the verse into the chorus. The singer and the music change together only after a chorus and its release, and the music is moved as rarely as the energy and the harmony allow. The first beat of the singer's bar always falls on the first beat of the music's bar. In a chorus, short lines of another singer answer in the rests of the lead, a little quieter. No song carries the whole mashup: every song with music plays and every song with a voice sings, and singers come back through the whole of it. New verses and music that was not heard yet are picked first, until every sung section was used, up to 384 bars in all. A song that still was not heard is named in the status line. Parts are joined with every beat warped onto one grid in a single high-quality stretch. A song too far in tempo for its music still sings. A song close to the tempo is only played a touch faster or slower, without a time stretch, so it keeps its clean sound. A dynamic EQ then holds every frequency band of the voice and of the music inside one fixed range, pushing down what sticks out and lifting what is lost, so mastering only has to finish the whole. The voice always stays in one narrow range over the music, 5 to 6.5 dB in the speech band, and the music makes room for it there. The tone, the stereo width and the level of the parts are brought to targets for acoustic, dance, electronic, phonk, rock and rap rock music; the closest genre leads. What leaks between the words of a separated voice goes back into its music. A singer keeps the natural timing they have over their own beat; a voice that was recorded without music has every syllable moved onto the grid of the music, measured again and corrected until none is left off it. Where the music is weak or nearly empty, drums, bass and chords in the key of the mashup are added; the added notes are saved as a MIDI file next to the mashup. A voice never just stops: it fades out, or a scratch or a glitch closes it, and one of those also replaces spots where the stem separation left only broken bits. Scratches and glitches also close every phrase of eight bars, and every four bars where the singer rests. Every vocal part has music under it, and the mashup is as long as the songs need. It is added as a new clip, the originals are muted, and a report of what was measured is saved next to it. To try songs without the editor, run `python -m korshmer.mashup_lab song1.mp3 song2.mp3`; `--bar-beats` sets the beats in one bar of the songs (4 by default, 3 for 3/4). Every part is brought to one level (a verse just under a chorus) and each song's tone is nudged toward the others, so the mashup sounds like one record. When the music for a singer is chosen, the notes that are really sung are compared bar by bar with the notes that are really played in every key, and the voice is moved to the key where they agree, by two semitones at most, and the music by two more where that helps; one scene keeps one key. Where no key agrees, the part is sung over the singer's own music, and where that is not possible the chords step back and the drums and the bass carry the voice. The strongest chorus is the hook: a line of it is heard in the intro, and at the end it is sung whole twice, first as a calm bridge and then at full strength. Each cycle builds tension and releases it: a calm part with softer music, a rising part, and a peak where everything is open and loud. A calm part gives up a little of its bass and its brightness together, so the tone stays the same from part to part. In up to eight bars before every peak the tension is built in one of eight ways that take turns: a rising sweep, a stutter that gets shorter, climbing notes, scratches, a snare roll, the coming chorus played backwards, a tape that slows down, or pulsing noise. The bass leaves in the last bars, then the music holds its breath for a moment with only the room still ringing, and the peak lands with a crash and a deep hit. After such a build a strong chorus always follows, never a plain verse. After a peak the energy falls step by step, and drums that would stop at once play on and fade over four bars. The music comes up a little while a singer rests. One steady level is held from the first singer to the last, and only the plan of calm and peak moves it, by a few decibels and never by a jump; tension comes from the open and closed sound and from the builds, not from a weak volume. When the music changes from one song to another, the drums and the bright part of the next song grow under the last four bars of the old one, its chords join where both songs agree, the bass changes hands in the middle, and the old song rings out over the next four bars. On top of that, a voice that ends rings out into the music, a soft rise of two bars leads to a new singer in a chorus, a falling sweep leads to a calm verse. A mashup ends in one of seven ways: a drum fill and a last chord that rings, an echo, a record that slows to a stop, a stutter or a scratch into a last hit, layers that leave before a last big hit, or a fade. Short recordings, such as voice messages, join the songs too: each is placed on the bars of the mashup and repeated to fill eight bars. A short recording comes back through the whole song, each time over music that was not heard yet, and when there is only one song its own singer sings too, so the mashup is as long as the song. When no clip has music of its own, the notes in the editor are the music, or a new song that **Make Music** writes. The mashup is made from the original recordings, not from copies that were stretched to the tempo of the editor. A mashup is mastered gently, also when you master its file yourself, because its songs are finished records; the bass steps back for a moment after each kick, and the calm parts stay calm next to the peaks. The mashup is made at a whole-number BPM, and Make Music sets the editor to it at the end. A song whose singing would need more than 18% of speeding up is left out and named. |
| Change the tempo | Use the BPM box or **Tap tempo** in the **THEORY** tab. Decimals are allowed. |
| Save, open, export | Ctrl+S saves, Ctrl+O opens, Ctrl+E exports the mix, or only the notes, tracks and clips that are selected in the editor and in the list on its left. A mix of one track or clip gets its name. Each song gets its own folder. |
| Select many tracks | Click the ⋮ handle at the start of a track row to select it, then Ctrl-click, Shift-click or Ctrl+A in the track list. Mute, solo, delete, colour, instrument, level and pan then apply to all of them as one undo step. |
| Act on one clip or track from the list | Right-click a clip in the track list for the same actions as right-clicking it in the editor, even when clips overlap. Right-click a track for **Notes of** its name: quantize, humanize, transpose, change octave, remove slides, duplicate or copy all its notes. |

# Features

- **Editor**: a lane per instrument with mute, solo and visibility (the instrument list of a track is in ABC order, under a heading for each letter), plus velocity, quantize, humanize, transpose and full undo. You get time signatures from 2/4 to 12/8, a grid that starts at the real first bar line (hold Alt to place off the grid), and pitch slides that stay with their notes.
- **Audio clips**: you can add several files at once, from the dialog or by dropping them on the editor, and one undo removes them all. You can trim a clip by dragging its edges. Fixes work on new files, so the original recording is never changed.
- **Fix Clip Automatically**: splits a clip into vocals and music, splits each part at its pauses, cleans each part its own way, tunes the vocals to the key of the song, sets its level, and places it on the beat. Background noise or voice that the separation leaves behind is dropped. Each separated part is also rated from 0 to 100 for background noise, leftovers of the other part and watery separation sounds; a part that is not clean has its pauses turned down a little, which leaves its tone alone, and the status line names it. One undo brings back the original clip.
- **Tempo**: changing the tempo keeps notes and clips on their beats and stretches clips from their original recording. An added audio clip has its own BPM measured: alone in the editor it sets the BPM, otherwise it is stretched to the song's BPM. Tempo detection gives a decimal BPM, and the bar lines follow the real downbeat, including a pickup. Right-click a clip and pick **Find the Best BPM**: it listens to the clips for the slowest and fastest tempos they still sound natural at (how busy and how sparse the playing gets, the beat staying between 60 and 200 BPM, and at most about 26% of stretching), and weighs five whole-number tempos: the balanced one in the middle of that range (or the tempo that stretches all the clips the least when they share no range), the slowest and fastest of that range, and the tempos halfway between (without a shared range, one and two semitone steps either way). It then sets the editor, without asking, to the one that bends the recordings least, and between equal ones to the one nearest a natural pulse. Half-time and double-time count as the same beat, and you can still type any decimal BPM by hand.
- **Conversion**: audio-to-MIDI uses basic-pitch, and stem separation uses Demucs in stereo plus an MDX vocal model and the bass model of htdemucs_ft. Drums are detected hit by hit into a General MIDI drum track.
- **Song generator**: rule-based and needs no download. It builds sections, key and mode, chord movement, mood and instrument changes from a seed, and can layer new tracks over an existing song.
- **Key detection**: names modes and other scales, such as Dorian or Maqam Hijaz, from where the music rests.
- **Mixing and export**: pan per track and per clip, new audio clips that start balanced against the notes (vocals a little above), BS.1770 loudness, a true-peak ceiling (-1 dBTP by default for loudness and RMS targets), TPDF dither for 16-bit files, and Smart Mastering that brings the tone toward the target of the closest genre, heals damaged sound (clicks, stem-separation warble, steady hiss, harsh bursts, phasey stereo, hollow or thin spots) and that you can cancel.
- **Converted levels**: each converted part plays as loud as its stem was in the song, and no note drops below hearing.
- **Songs**: each song has a folder with its clips, MIDI, versions, backups, recordings and exports. Paths inside it are relative, so you can move the folder. A damaged song opens from its backups.

The changes in each version are listed in [CHANGELOG.md](CHANGELOG.md).

# Settings

Set these as environment variables before starting KORSHMER.

| Variable | Effect |
|----------|--------|
| `KORSHMER_SOUNDFONT` | Path to a different SoundFont. When the file is not there, the SoundFont in `fluidsynth/` plays and the log names the missing file. |
| `KORSHMER_ENABLE_USER_PLUGINS=1` | Loads every plugin in `saved_data/plugins/` (see [Plugins](#plugins)) |
| `KORSHMER_HEALTH_PORT` | Starts the local [health server](#health-server) on this port |
| `KORSHMER_LOG_FORMAT=json` | One JSON object per log line (`time`, `level`, `logger`, `file`, `line`, `thread`, `message`, plus `exception`, `stack`, `correlation_id` and any `extra` fields when they apply) |
| `KORSHMER_LOG_CONSOLE_LEVEL` / `KORSHMER_LOG_FILE_LEVEL` | Lowest level for the console and for `korshmer.log`: `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. The defaults are `INFO` and `DEBUG`. |
| `KORSHMER_LOG_INCLUDE` / `KORSHMER_LOG_EXCLUDE` | Comma-separated components to keep or drop, for example `korshmer.audio,korshmer.network` |
| `KORSHMER_OBS_PASSWORD`, `KORSHMER_TWITCH_TOKEN`, `KORSHMER_COPILOT_API_KEY` | Secrets. These are read before the system keychain. |

To keep a secret in the system keychain instead, run this and type the value at the hidden prompt:

```bash
python -m korshmer.utils.credential_store set OBS_PASSWORD
```

The same command works with `TWITCH_TOKEN` and `COPILOT_API_KEY`. Use `delete` instead of `set` to remove a secret.

## Health server

With `KORSHMER_HEALTH_PORT` set, KORSHMER answers HTTP requests on `127.0.0.1` only. A request whose `Host` header is not `127.0.0.1`, `localhost` or `[::1]` with that port gets HTTP 403.

| Endpoint | Returns |
|----------|---------|
| `GET /health` | `ok` and the uptime |
| `GET /health/state` | JSON with the status, heartbeat, playback, processing, CPU and memory. It returns HTTP 503 when the window has not updated for 5 seconds. |
| `GET /health/metrics` | Counts, errors and mean/p95/max milliseconds for file, separation, tempo and transcription work |
| `GET /health/traces` | Recent operations as trees of spans |
| `GET /health/logs` | The last 1000 log lines at INFO or above. It accepts `since`, `level`, `component` and `limit`. |
| `GET /health/logs/stream` | The same lines as Server-Sent Events, with up to 8 connections. A keepalive comment is sent every 15 seconds while no line arrives. |

## Plugins

A plugin is Python code and runs with KORSHMER's own rights. Built-in plugins and plugins installed as packages always load. A file in `saved_data/plugins/` runs only in one of two cases:

1. It is listed in `saved_data/approved_plugins.json` with its SHA-256 checksum, for example `{"my_effect.py": "9f86d0..."}`. A file that changes after you approve it is skipped, and the log shows its new checksum.
2. KORSHMER was started with `KORSHMER_ENABLE_USER_PLUGINS=1`.

# File formats

| Import | Extensions | Needs |
|--------|------------|-------|
| WAV, FLAC, MP3, AIFF, AU | `.wav` `.flac` `.mp3` `.aif` `.aiff` `.au` | Nothing extra |
| OGG Vorbis / Opus | `.ogg` `.oga` `.opus` | Nothing extra. FFmpeg is needed for files that libsndfile cannot read. |
| AAC / M4A | `.m4a` `.aac` | FFmpeg |
| MIDI | `.mid` `.midi` | Nothing extra |

| Export | Options | Tags | Needs |
|--------|---------|------|-------|
| WAV | 16/24-bit PCM, 32-bit float | RIFF INFO | Nothing extra |
| FLAC | 16/24-bit, compression 0-8 | Vorbis comments | Nothing extra |
| OGG | Quality -1 to 10 | Vorbis comments | Nothing extra |
| MP3 | CBR 64-320 kbps, VBR quality 0-9 | ID3v2 | FFmpeg |
| AAC | 64-320 kbps (`.m4a`) | iTunes atoms | FFmpeg |

Audio with more than two channels is imported but exported as stereo, with the extra channels folded into left and right. DSD is not supported. When FFmpeg or a resample is missing, the export stops with an error and does not write a wrong file.

# Where files are stored

Everything is stored next to `src/`, or next to `korshmer.exe` in a compiled build.

| Path | Contents |
|------|----------|
| `saved_data/<song>/<song>.kproj` | A song, with `Clips`, `MIDI`, `Versions`, `Backups`, `Recordings` and `Exports` beside it |
| `saved_data/logs/` | `korshmer.log`, `audit.log` and `crash_reports/`. Full logs are rotated to `.gz` files. |
| `saved_data/plugins/`, `saved_data/approved_plugins.json` | Your plugins and the ones you approved |
| `saved_data/audio_host.json` | Output device and buffer size |
| `saved_data/window_layout.json`, `saved_data/shortcuts_user.json` | Window layout and your shortcuts |
| `temp/` | Working files. You can delete them while KORSHMER is closed. |
| `fluidsynth/` | FluidSynth for Windows and `soundfont.sf3` |
| `models/` | AI models. `compile.bat` downloads them, and when you run from source the vocal model is downloaded the first time a clip is split. |

Secrets are kept in the system keychain or in environment variables, never in these folders.

# Troubleshooting

| Problem | Fix |
|---------|-----|
| `install.bat` or `pip install` fails | Check that `python --version` is 3.10 or newer, run `python -m pip install --upgrade pip`, and check the internet connection (some packages come from GitHub). |
| The build fails with `lld-link: error: undefined symbol` | Install Visual Studio Build Tools with **Desktop development with C++** (see [Build korshmer.exe yourself](#build-korshmerexe-yourself)). |
| DLL errors when starting from source on Windows | Install the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist). |
| KORSHMER does not start | Run `pip install -e .` again in the active `.venv`, then read `saved_data/logs/korshmer.log`. |
| KORSHMER closed unexpectedly | Attach the newest file in `saved_data/logs/crash_reports/` to an issue. Native crashes are in `fatal-errors.log` in the same folder. |
| No sound, crackling or dropouts | Choose the right device and a larger buffer (4096 or 8192) in the **Audio** card on the **EXPORT** tab, and stop running conversions. |
| MIDI is silent | Check that `fluidsynth/soundfont.sf3` exists (or set `KORSHMER_SOUNDFONT`), and on Linux/macOS that the `fluidsynth` package is installed. |
| A drumless song gets a drum track | Untick **Drums** in the conversion options. |
| A file does not import | Install FFmpeg for AAC/M4A, or convert the file to WAV/FLAC/MP3. Move it to a path without special characters. |
| Out of memory | Close other programs, process shorter audio, and keep 8 GB or more free for the AI tools. |
| Songs do not save | Make sure `saved_data/` is writable and has free space. The folder must not be under `Program Files`. |
| macOS blocks the app | Allow it in **System Settings → Privacy & Security**. |
| Linux has no audio device access | Add yourself to the audio group with `sudo usermod -a -G audio $USER`, then log in again. |

# Testing and development

Setup, tests and style rules are in [CONTRIBUTING.md](CONTRIBUTING.md). In short:

```bash
pip install -e ".[dev]"
QT_QPA_PLATFORM=offscreen pytest -q tests/unit
ruff format --check .
ruff check .
poe check
```

`poe check` runs the full gate: compile, dead code, comment stripping, the pre-commit hooks, mypy, ruff lint and format, and the JS and Python tests. Comment stripping and formatting rewrite files, so commit first. On Windows, `scripts\check.bat` runs the same gate.

`python -m korshmer.mashup_lab song1.mp3 song2.mp3` makes a mashup without the editor and prints its report. Add `--out folder` to choose where the mashup and its report are saved (the current folder otherwise), `--stems folder` to choose where the separated vocals and music are kept, and `--bar-beats 3` for songs that are not in four.

Report vulnerabilities as described in [SECURITY.md](SECURITY.md).

# License and Third-Party Licenses

KORSHMER is released under the [MIT License](LICENSE). The bundled files in `fluidsynth/` keep their own licences. Include those licences when you share a build:

| File | Project | License |
|------|---------|---------|
| `fluidsynth.exe`, `libfluidsynth-3.dll` | [FluidSynth](https://github.com/FluidSynth/fluidsynth) | LGPL-2.1-or-later |
| `SDL3.dll` | [SDL](https://www.libsdl.org/) | zlib |
| `sndfile.dll` | [libsndfile](https://github.com/libsndfile/libsndfile) | LGPL-2.1-or-later |
| `soundfont.sf3` | MuseScore General | See `fluidsynth/MuseScore_General_License.md` |

FFmpeg runs as a separate program under its own LGPL or GPL licence. The Python dependencies keep their own licences.
