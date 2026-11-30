# Changelog

All notable changes to KORSHMER are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Audio clips have a **Tune the Voice** fix, and **Fix Clip Automatically** now tunes the vocals after it removes their noise. The voice is followed note by note, and each note that is sharp or flat is moved onto the nearest note of the key of the song, or of the key the voice itself sings in when the song has fewer than eight notes, by up to a semitone and a half. The vibrato, the slides between notes and the sound of the voice are kept, because only the centre of each note is moved, the correction glides in over about 80 ms, and the voice is shifted period by period without changing its length or its formants. A whole sung phrase is shifted together and comes back in step with the recording wherever no correction is needed, so the voice does not flutter, dip or click where a correction ends. A voice that is already within three cents of its notes, and every music part, are left as they were. The message after the fix names the key and the average and largest correction in cents.

### Changed

- The MIDI Generator keeps the hook of a melody on the same notes when the chord under it changes, instead of moving the whole hook to start from each new chord: only the notes on the strong beats move, to the nearest note of the new chord, and the hook is placed where most of its strong notes already belong to every chord it repeats over. A chorus that plays its hook twice now repeats more than half of its notes exactly, where before it repeated under a quarter of them, so the tune can be recognised and sung back.
- A vocal clip is set 2 dB above the level the notes are rendered at, instead of 1.5 dB below it, by **Improve Level and Quality**, **Fix Clip Automatically** and when separated vocals are loaded into the editor, so the voice sits on top of the song: before, it had to be turned up by about 3.5 dB, to about 150 %, to be heard over a generated song.

### Fixed

- The pull request bot no longer labels a dependency update `vulnerability` because the release notes, changelog or commits of the updated package, which Dependabot quotes in the description, mention a vulnerability; only the pull request's own words and changes count, so a description that names its own advisory, such as `CVE-2026-12345`, is still labelled.
- The pull request bot no longer asks for a release when a pull request changes only tooling, such as Python or TypeScript scripts in `scripts/` or `tools/`, together with tests, documentation or `.github` files; before, code patterns in a Python script, such as a `subprocess.run` call, gave it a release-relevant label and a patch release. Files in `tools/` count as tooling, like those in `scripts/`.
- Converting a recording whose notes follow no steady beat, such as a voice sung on its own, keeps the timing it was performed with instead of pulling every note onto the grid of a beat the recording does not have, which moved notes by up to a quarter of a second and changed the rhythm of the melody. When at least 16 notes start and they line up with the best grid less than a quarter of the way, no grid is used; fewer notes, or notes that follow a loose beat, are still snapped as before.
- The program no longer stops with a segmentation fault when the MIDI device watcher lists the connected controllers while another part of it opens or lists MIDI ports at the same time, for example while recording from a controller: every call into the MIDI ports now waits for the one before it, because the MIDI library under them cannot be used from two threads at once.
- Placing the sounds of a clip on the beat (in **Fix Clip Automatically**, or **Align Clip to the Beat** when the song has one steady tempo) leans each sung syllable to the stronger of the two grid lines around it instead of always to the nearer one: the first beat of the bar pulls harder than the middle of the bar, the middle harder than the other beats, a beat harder than the half beat between beats, and that harder than the finest steps, by the time signature of the editor. A syllable sung a little late after a beat is moved back onto the beat instead of forward onto the next sixteenth, which made the voice sound out of time. A sound that is already on a grid line stays where it is, and no sound is moved more than 0.1 s past its nearest grid line to reach a stronger one.
- Converting a recording no longer makes drum, bass, piano, guitar or other tracks out of the faint sound that stem separation leaves in a stem that has no instrument: a stem whose loud parts are more than 40 dB below the loudest stem is skipped, and the progress says so. A voice sung on its own, which gave about 40 drum hits and a few piano and keyboard notes from the bleed of the voice, now gives only its vocal track.

## [1.2.0] - 2026-11-29

### Added

- Rendering notes to audio makes them sound played and recorded instead of programmed. Each pitched note lands up to about 20 ms early or late, the lead, pads and band sit a few milliseconds behind the beat, and every note, drums included, is played stronger on the beat and softer between beats, always the same way for the same song; drums and notes with pitch bends keep their exact time. Held strings, brass, winds, voices, synth leads and pads swell in at each note instead of starting at full level, and strings, winds, voices and leads gain a vibrato that grows in after the start of a held note. Strings, ensembles, brass, reeds and pads are doubled by a second player a few cents out of tune, a little late and spread to the sides, as a section is. The song is rendered in buses that are each finished like a recording: the drums get parallel compression and saturation for punch, the bass is cleaned of rumble, saturated so it is heard on small speakers, kept in the middle below 120 Hz and turned down briefly under each kick, pads, strings and organs are cleared of mud, double-tracked and ducked under the kick, keys and guitars are double-tracked, the lead gets presence and a dotted-eighth echo in time with the song, centred parts sit in a small room of early reflections, and every bus but the bass is sent to a hall reverb made for it, long and wide for pads and short for drums, in place of most of the synth's own reverb. The whole mix then passes a glue compressor and a tape stage of saturation, a slight flutter and a gentle top roll-off. A part panned to one side keeps the other side silent. One synth, with the SoundFont loaded once, plays every bus: a 45-second song takes four to five seconds longer to render than before, and a Phonk song, which was already rendered in several passes, about as long.
- Phonk songs come in three flavours, chosen by the seed: Drift, with the cowbell riffs; Memphis, with a dark lead on piano, church organ or tubular bells playing held riffs, chord progressions of its own, the cowbell of the drum kit and fewer hi-hat rolls; and House, with a kick on every beat, claps on two and four, an off-beat bass and off-beat cowbell riffs. Drift Phonk also has six more drum grooves and six more riffs, so two Phonk songs no longer share one beat and one riff.
- In Phonk songs with the Counter-melody part chosen, the counter part of each Drop and Break plays short repeated voice chops in the style of Memphis rap instead of a counter-melody: two to five sixteenth or eighth notes in every second bar, on the root or the fifth of the chord, in the gaps of the cowbell lead, played loud on the Voice Lead or Synth Voice sound, which speak at once. Choosing Phonk in the MIDI Generator also ticks the Counter-melody part, so the chops are heard without changing the parts. Without a melody the counter part still plays its own tune.

### Changed

- The PyInstaller build makes a folder, `dist/korshmer/`, instead of one file, so the program starts at once instead of unpacking itself on every start; `--onefile` still makes the single file. Like the Nuitka build, it leaves out the parts of PyTorch, Numba, ONNX Runtime and Basic Pitch that the program never loads (the PyTorch compiler and Triton, the GPU compiler it uses, ONNX export and benchmarks, CUDA for Numba, the ONNX Runtime tools, training code and the test frameworks), while keeping `numba._devicearray`, which Numba loads from its compiled code.
- The Auto style of the MIDI Generator mixes the styles that fit the tempo and the scale instead of choosing one: the closest style leads the form and the feel of the song, and up to two more styles that fit add their grooves, chord progressions, bass and melody rhythms and instruments. When the generator layers over the editor, the leading style still follows the instruments in the song, and an acoustic song gets no EDM or Phonk in its mix. The song reports the mix it used, for example `Hip-Hop + Lo-Fi + Jazz`. The Auto mood follows the tempo as well: a song in a minor key is mostly melancholic and sometimes dreamy, and from 124 BPM it can also be energetic; a song in a major key is mostly uplifting, under 124 BPM sometimes dreamy, and from 90 BPM it can also be energetic.
- Each act of a song that goes through more than one act tells the hook in its own way: the head of the hook and its rhythm stay as they are, and the tail is turned upside down or moved up or down a step or two, while a returning act brings back the hook as it was first heard.
- The melody moves on from one bar into the next instead of starting each bar again from the root of its chord: a bar may be placed a third higher or lower so that it begins near where the bar before it ended, without undoing the chord change. Between bars, leaps of a fourth or more fall from about half of the moves to a fifth to two fifths, depending on the style.
- Jazz melodies leap wider and repeat notes less, and Jazz and Hip-Hop hooks can take new rhythms with anticipations and off-beat flows.
- Phonk has six more cowbell riffs, several of them on steps the others leave out, and a riff can have seven notes, so two Phonk songs share far fewer riff steps than before. A Phonk song is planned as Build & Drop or as Verse, Build & Drop equally often.
- An Auto song that Phonk leads, made with the default parts, also plays the Counter-melody part, so its voice chops are heard.
- Dreamy melodies move by step more and leap less: about a quarter of their moves are steps instead of an eighth, and about a quarter are leaps of a fourth or more instead of nearly two fifths. Long, high notes still give the mood its sound.
- Every style offers many more instruments for each part (five to sixteen sounds for each part instead of two to nine, apart from the Phonk lead and bass), and together the styles use every General MIDI sound; the sound effects come in as textures, such as the gunshot in Phonk, the seashore and bird song in Lo-Fi or the helicopter in EDM. Each song draws its own palette of up to three sounds for each part, so two songs in a style rarely share their sounds while one song keeps a clear band. Inside an act each kind of section (verse, chorus, drop, break and so on) may play its chords, pad, arpeggio, plucks and counter-melody on another sound from that palette, and a section that comes back keeps its sounds; the melody and the bass keep theirs for the whole act. The lead of Drift and House Phonk stays the cowbell sound and the bass of every Phonk song the driven sub-bass. The sounds are chosen apart from the notes, so a seed plays the same notes whatever sounds it draws.

### Fixed

- `korshmer.exe` built with `poe build-exe` no longer stops at start with `ModuleNotFoundError: No module named 'korshmer.audio_processing.effects'`: the build again takes in every module of the program and of Demucs and the data files of Basic Pitch, Demucs, librosa and scikit-learn, which were dropped when the build became a folder, and it copies `fluidsynth/` and `models/` beside the program, into `dist/korshmer/`, or into `dist/` with `--onefile`.
- The PyInstaller build (`poe build-exe`) starts instead of stopping with `ModuleNotFoundError: No module named 'korshmer.audio_processing.effects'`: it takes in every module of the program and of Demucs, the transcription model of Basic Pitch, the Demucs model descriptions and the style sheets scikit-learn reads when imported, and it copies `fluidsynth/` and `models/` beside the program, where the program looks for them.
- `korshmer.exe` no longer stops at start with `FileNotFoundError` for `librosa\util\example_data\registry.txt`: the build bundles the data files of librosa again, which librosa reads as soon as it is imported.
- `korshmer.exe` no longer stops with `FileNotFoundError` for `estimator.css` the first time it uses scikit-learn (when it groups sounds with KMeans): the build bundles the style sheets that scikit-learn reads as soon as it is imported, whichever of them the installed version has.
- `korshmer.exe` no longer stops at start with `ImportError: numba._devicearray failed to import`: the build leaves out the CUDA part of Numba but keeps the one module of it that Numba's dispatcher loads from its own compiled code.
- Closing a window while the spectrogram of a file is still being drawn no longer stops the program with `QThread: Destroyed while thread is still running`: the drawing runs to its end on its own, and the program waits for it when it quits.
- `korshmer.exe` no longer stops at start with `ModuleNotFoundError: No module named 'korshmer.audio_processing.effects'`: the build takes in every module of the program, also the ones it loads by name only when they are first needed, such as the effects, equalizers, dynamics and audio saving behind `korshmer.audio_processing`.
- `korshmer.exe` built with `scripts\compile.bat` starts again: the build tells Nuitka to leave out the step in which PyTorch renames its functions, which stopped the program at start with `RuntimeError: __code__ is not writable in Nuitka`, and it always installs Nuitka 4.3.5, so an older Nuitka no longer leaves Python 3.14 builds printing `'import warnings' failed` at start.

## [1.1.1] - 2026-11-27

### Changed

- The README test that checks the script names it mentions accepts Windows paths such as `scripts\install.bat` as well as `scripts/install.bat`.

### Fixed

- The pull request bot asks for a major release when the title marks a breaking change with `!` (for example `feat(api)!:`) or the description has a `BREAKING CHANGE:` line, and labels the pull request `breaking-change`; before, such a pull request got a minor release or none.
- The pull request bot labels a `perf` pull request that changes source files `performance` and includes it in the next release as a patch; before, it got no labels and was left out of the release.
- Fixing a single audio clip that has silence at its ends keeps 0.5 s of the room sound around its sound, as the parts of a split clip do, instead of trimming it to 0.05 s from the sound; an end is trimmed only when that removes at least 0.1 s.
- The pull request bot decides whether a pull request goes into a release, and as which version step, in one place from all of its evidence: the change type and `!` mark in the title and in every commit, `BREAKING CHANGE:` lines in the description and in the commits, the section of each new changelog entry (Added and Deprecated are a minor release, Removed a major one, Fixed, Changed and Security a patch), and, only when none of these say anything, the branch type, the title wording and changed tests. A declared `refactor`, `docs`, `test`, `style`, `build`, `ci` or `chore` type keeps a pull request out of the release unless a commit or a changelog entry records a change, and the summary lists the evidence for the decision and any conflict. Before, a source change whose title had no change type or fix wording was left out of the release.
- The pull request bot names the kind of change in its label (`bug`, `enhancement`, `performance`, `security` or `breaking-change`) instead of the generic `runtime` label, and its label explanations no longer show a confidence level.
- The pull request bot labels `security` when the source adds a protective check, such as `hmac.compare_digest`, a checksum or signature comparison, `secure_filename`, `shlex.quote` or input escaping, even when the title does not say security and the file is not in a security folder.
- The pull request bot labels `leak risk` from released references it adds (`.clear()`, `del`, `weakref`, `gc.collect`) and the new `thread safety` label from locks and other thread-safe constructs, instead of only `runtime`.
- The pull request bot no longer labels `request tracing` or `monitoring` from ordinary names such as `span` or `counter`, no longer offers `prod deploy` for production wording in documentation, and no longer treats a source file that loses more lines than it gains, or a deleted line with the word remove, as an `import path` or `breaking-change` change; only a removed module-level function or class counts.
- The pull request bot states the kind of change on its own line and gives its reasons in plain words on the next line, naming each piece of evidence once: for example `Change kind: fix.` followed by `Why: the commit "fix(app): keep empty values" is typed fix; CHANGELOG.md gains 4 new entries under "Fixed".` Changelog entries in the same section are counted, only the first two commits of a long list are quoted, and the label explanation points to the decision instead of repeating its evidence.
- The pull request bot applies the change kind labels (`bug`, `enhancement`, `breaking-change`, `security`, `performance`) to the pull request instead of dropping them with the other non-technical labels, so a pull request whose release rests on its change kind is no longer shown as "Semver: n/a" and left out of the release.
- The issue bot labels feature requests written in plain words ("Please add …", "It would be great …", "I'd like to be able to …"), security reports that name an attack such as remote code execution or path traversal (`vulnerability`), and defects described without the word bug ("does not work", "freezes", "wrong"); it no longer reads `api` inside other words or the word request as an API route.
- The pull request bot reads the whole diff of each file instead of only its first 700 characters, every commit of a pull request with more than 250 commits, and changelogs larger than 1 MB, so evidence late in a large change is no longer missed. The local preview takes the message of a commit that is not made yet from `AUTOBOT_LOCAL_COMMIT_MESSAGE` or `AUTOBOT_LOCAL_COMMIT_MESSAGE_FILE`.
- The pull request bot treats new functions or classes in interface files as a feature when nothing else describes the change, labels `cache hit` only for code that uses a cache rather than code that drops cache entries, and matches its label words as whole words, so names such as `navigate`, `prevent`, `product` or `run_smoke_suite` no longer add deploy, rollout or webhook labels. The issue bot no longer labels `oauth scope` or `integration test` for the words scope and regression.
- Improve level and quality no longer cuts the noise or balances the tone a second time on a clip that Remove background noise already cleaned (in Fix clip automatically, or a file the noise removal made), so the room sound that the parts of a clip keep is no longer erased and a cleaned vocal no longer gets up to 15 dB more brightness, which made its level jump by about 3 dB.
- The phrase and word level rides of Improve level and quality are one gain with one limit of 6 dB per pass instead of two rides one after the other, and on a cleaned vocal they only turn loud stretches down, because the noise removal already lifted the quiet phrases. Each pass measures only what it needs instead of the whole clip.
- After a clip is split into vocals and music, a weak music part (more than 20 dB under the vocals) that sounds only while the voice sings and falls silent in its pauses is treated as voice left behind by the separation and is not kept.
- When the parts of a split clip are moved onto the beat, each part moves by the same number of beats from its own place, so under a tempo map with tempo changes every part lands on the beat instead of moving by the seconds measured at the start of the clip.

## [1.1.0] - 2026-11-21

### Added

- Remove background noise, Improve level and quality and Fix clip automatically first split a clip whose content is not known yet into a vocals clip and a music clip (with the vocal separation model), and then fix each with the chain made for it. A part that is essentially silent is dropped, so a clip of only singing or only instruments stays one clip and is marked as vocals or music. Both parts keep the clip's place, trim, level, pan, colour, mute and solo; splitting and fixing run as one job with one progress bar and are one undo step. When a take is split, both parts are moved onto the beat together by the same amount, measured on the original take. Clips already marked as vocals or music (for example the vocals from stem separation) are not split again. The vocal model (66 MB) is downloaded the first time it is needed; if it cannot run, the clip is simply fixed whole as before.
- Music clips have their own clean-up: rumble under 25 Hz and steady noise are removed and stretches holding only noise are lowered, while the bass, the tone, noisy sounds that belong to the music and the level are kept; their level is set to the level of the instruments rather than above the song's notes.
- Vocal clean-up turns breaths down by 12 dB (only noise-like sounds of at least 0.15 s, mostly under 4 kHz and 12 dB or more under the singing around them, so an h inside a word and s-sounds are kept), takes out pops of air on the microphone (lows that jump at least 12 dB more than the middle range and are louder than it), lifts phrases that are much quieter than the rest (80 % of the gap beyond 1.5 dB, at most 9 dB, never lowering the loud parts), and balances the tone in sections of 2 seconds so a duller phrase gets the same brightness as the rest.
- Several tracks and audio clips can be selected together in the track list: Ctrl-click (Cmd-click on macOS) adds or removes a row, Shift-click selects every row in between, Ctrl+A selects all, Escape clears. Mute, solo, show/hide, delete, colour, instrument, level and pan set on any selected row apply to the whole selection, as one undo step and one update of the editor, so changing 30 tracks takes one action instead of 30. With the track list focused, Delete removes the selection, M and S switch mute and solo, and a right-click menu offers the same actions.
- Editor: time signatures 2/4, 3/4, 4/4, 5/4, 6/8, 7/8 and 12/8, drawn in the grid and saved with the song (in the x/8 signatures the tempo beat is the eighth note); a Follow playhead toggle; Zoom to fit.
- Transport and window: Ctrl+S saves the song; the time display cycles through mm:ss, milliseconds, h:mm:ss and bars|beats on click; shortcuts Escape, Home, Ctrl+N, Ctrl+O and Ctrl+E; a Keyboard Shortcuts window generated from the real bindings; custom shortcuts loaded from `saved_data/shortcuts_user.json`; the window layout is remembered in `saved_data/window_layout.json`; files can be dropped anywhere on the window.
- Audio preferences card: output device and buffer size, saved in `saved_data/audio_host.json`.
- Mixer: pan per track and per audio clip (equal-power), written to and read from MIDI as CC 10; level and pan gestures can be undone.
- Export: true-peak ceiling (default -1 dBTP, export preset key `true_peak_ceiling`); TPDF dither for 16-bit files (preset keys `dither` and `dither_seed`).
- Songs: project files carry `format_version` 2 with migration of older files, validation, and a clear error for files written by a newer version; a damaged song opens from the backups beside it.
- Collaboration: starting a session starts a real local session server and reports its address, link and participants; edits are sent to the musicians who joined; the client and the manager accept a shared secret token. Features the server does not have (joining a remote session, chat, resource locks, edit callbacks) report themselves as unavailable.
- Activity reports can be exported as CSV as well as JSON.
- `.m4a`, `.aac` and `.au` files are accepted by the file list; AAC and M4A are converted with FFmpeg when added.
- Cloud sync status carries the last configuration error.
- `CONTRIBUTING.md`, `SECURITY.md`, this changelog, and a GitHub Actions workflow: ruff, mypy and the unit, integration and regression tests on Python 3.10 to 3.13, with the wall-clock benchmarks in a separate job that cannot block a change.
- Package metadata: keywords, classifiers, documentation and changelog links, SPDX licence expression with the `LICENSE` file shipped in the wheel; optional dependency groups `test`, `lint` and `build`.

### Changed

- Vocal clean-up (after stem separation and for Remove background noise) is one steady chain: steady noise is turned down under the singing as well as in pauses, measured between the voice's harmonics so held notes are kept; pauses are lowered by a smooth expander that opens slightly before each phrase and closes after it, instead of a gate that switched on and off every 12 ms; and the tone is balanced against a typical vocal, cutting muddy low middles and giving a dull or muffled voice its presence and air back (at most 9 dB, never on bright s-sounds). The loudness of the phrases is kept.
- Splitting a clip into separate sounds measures the background noise as it really is in that clip and compares each stretch with the sound around it (within 1.5 seconds) instead of with the loudest moment of the whole clip, so the same soft phrase is kept or cut alike in every clip, and noise is still cut.
- Changes made from the track list (mute, solo, show/hide, colour, rename, instrument, delete) and clip edits (move by a beat, align, tempo follow, split, fixes) update only the notes and clips they affect instead of redrawing the whole song. Deleting selected notes does the same. On a song with 9,000 notes one mute now takes about 0.1 s instead of 1.3 s, and showing or hiding a track about 0.05 s.
- Startup: the transcription library is loaded the first time a conversion needs it, so the application opens even when that library cannot load; the model download script no longer loads it on import.
- Separated vocals start 1.5 dB under the notes (was 2.5 dB).
- Editor drawing: a moving playhead repaints only the strips that changed and no longer sends note-change notifications; fonts, colours and waveform shapes are cached; clearing or loading the editor no longer waits for waveform analysis.
- Window: a tempo change is handled once; the beat light, meters and visualizer rest when nothing plays; the CPU reading is measured; reveal-in-folder works on Windows, macOS and Linux; background jobs are stopped when the window closes.
- Audio engine: no logging or allocation in the audio callback; large streamed files are no longer read from disk inside the callback; the looper saves layers off the audio thread; the preferred buffer size and output device are honoured.
- Export: loudness is measured as BS.1770 LUFS; peaks are held under the true-peak ceiling instead of being clipped; a failed resample or a missing FFmpeg fails the export job and sets `job["error"]`.
- `save_audio` writes the format of the requested extension, returns the path it wrote, and writes plain WAV below 4 GB.
- Compressor ratio is applied in dB with linked stereo; multiband crossovers sum flat (Linkwitz-Riley).
- Mixer: track rows are updated in place; renders are no longer peak-boosted when saved.
- Backups contain the current unsaved work; audio that is already compressed is stored uncompressed in the song archive.
- The AI assistant picks a default model per provider (`llama3` for Ollama, `gpt-4o-mini` for OpenAI, `claude-opus-5-5` for Anthropic) instead of sending `llama3` to every provider; a model chosen explicitly is kept.
- Heavy conversions (stem separation and transcription) run on a pool sized by processor cores and installed memory (about 6 GB per job) instead of one job per core.
- An unknown activity report format raises an error that names the supported formats.
- `scripts/build_all.py` exits with a non-zero code whenever a wheel or PyInstaller build fails, not only with `--sign`.
- README: corrected the licence answer (MIT, commercial use allowed), the clone command, menu and control names, format tables, FluidSynth and SoundFont instructions and the Linux and macOS steps; added sections on what is new, plugin safety, data locations and the licence.
- Removed the unused `PyWavelets` dependency, the unused `pydantic` development dependency, and the Briefcase `icon` setting that pointed at a missing file.

### Fixed

- Separated vocals no longer pump in level when a phrase swells or fades, and no longer sound muffled.
- A clip with one loud part no longer loses soft phrases that a clip without it keeps.
- Smart mastering now keeps to the memory it asks for on any computer: it no longer starts one band per processor core, so a song accepted as fitting in free memory can no longer use several times more on a machine with many cores. The result is unchanged.
- Notes that use exactly the notes of a major scale with no clear home note are now named by their relative minor in every key and at any loudness, not only in some keys.
- Playback position is clamped at the end of the song.
- Recorder failures are reported instead of being lost.
- Exporting a folder can no longer delete its own source.
- The Anthropic provider of the AI assistant sends the required `anthropic-version` header and reads the answer when the reply starts with a thinking block.
- Two songs with the same file name from different folders no longer share, and delete, each other's working folder during conversion; a conversion stopped at the very start leaves no working folder, and folders left by a crash are removed after a day.
- Silence trimming before stem separation keeps stereo songs in stereo (through every name the function is reachable by), reports problems in the log instead of printing them, and no longer copies a file it cannot decode under a `.wav` name.
- Cloud sync "sync all" finds songs saved as `saved_data/<name>/<name>.kproj` (songs in the old `saved_data/projects` folder are still included), and connecting to an unsupported provider says which providers are supported.

### Security

- Third-party plugin files in `saved_data/plugins/` no longer run automatically. They load only when listed with their SHA-256 checksum in `saved_data/approved_plugins.json` (kept beside the plugin folder, not inside it), or when `KORSHMER_ENABLE_USER_PLUGINS=1` is set. Skipped files are named in the log together with their checksum.
- The health server answers only requests whose `Host` header names this computer with its own port (HTTP 403 otherwise), which stops DNS-rebinding web pages from reading logs and traces. The live log stream serves at most 8 clients at once (HTTP 503 above that) and silent connections are dropped after 30 seconds.
- The collaboration server listens on `127.0.0.1` by default, refuses any other address without a shared secret token, compares the token in constant time, and refuses connections whose browser `Origin` is not this computer.
- A relative clip path in a song file is opened only when it stays inside the song folder (also after following links). A refused path stays in the song file and a status message names it. Absolute paths work as before.
- The processing cache stores entries as NumPy `.npz` data without `pickle`.
- Audio extraction from video runs FFmpeg with `-nostdin`, a 10-minute time limit and the file passed as `file:<absolute path>`.
- YouTube and Twitch streams use encrypted `rtmps://` endpoints (Facebook already did), and stream keys are masked in logged commands. The key is still on the FFmpeg command line and visible to local processes.
- `scripts/install.bat` runs the downloaded Python, LLVM and Windows SDK installers only when their Authenticode signature is valid and names the expected publisher.

### Migration notes

- `clip_polish.remove_noise_file`, `improve_quality_file`, `fix_clip` and `fix_clip_parts` take a `kind` (`"vocals"` or `"music"`; anything else is treated as vocals, as before). `clip_level.improve` takes `kind` too. Cleaned files are named with `_cleanvocals_` or `_cleanmusic_`.
- `vocal_cleanup` makes its noise tools public: `highpass`, `noise_floor_power`, `noise_gains`, `pause_gains`, `loudness_gain`, `istft`.
- New `separation_engine.read_stereo` and `separation_engine.vocals_of`.
- Cleaned vocals sound different from 1.0.0: noise under the singing is reduced and the tone may be corrected by up to 9 dB per band. Clips that were already cleaned are not changed until they are cleaned again.
- A sound standing on its own well above the noise is now kept as its own part even when another part of the clip is much louder; before, anything 15 dB under the loudest part was cut.
- Smart mastering estimates its peak memory as 15 copies of the song instead of 12, and works on at most two bands at once, so a song slightly shorter than before may be refused when free memory is low.
Plugins and servers

- Plugins in `saved_data/plugins/` are off until you set `KORSHMER_ENABLE_USER_PLUGINS=1` or list each file as `{"file.py": "<sha256>"}` in `saved_data/approved_plugins.json`.
- Health server clients must send a `Host` header of `127.0.0.1`, `localhost`, `[::1]` or the bound address, with the port (the port may be left out only on port 80). At most 8 clients of `/health/logs/stream`; idle sockets close after 30 seconds.
- `CollaborationServer`: the default `host` changed from `0.0.0.0` to `127.0.0.1`; any other host needs the new `token` argument, and clients pass it as `?token=` in the address or as `Authorization: Bearer` (`CollaborationClient(..., token=...)`). Browser clients must be served from this computer. `server.port` holds the real port after `start()`.
- `CollaborationManager(base_dir, host, port, token)`: `start_session` now returns a session link and opens a port; `get_session_status()` has the new keys `name`, `address`, `url`, `token_required` and `unavailable`.
- Streaming: `youtube_live.INGEST_URL` is `rtmps://a.rtmps.youtube.com:443/live2` and Twitch uses `rtmps://live.twitch.tv:443/app`; the endpoint table `PLATFORM_INGEST` now lives in `korshmer.network.youtube_live` (still importable from `multi_streamer`).
- The README example for `KORSHMER_HEALTH_PORT` is now 8787, so it no longer collides with the collaboration server's default port 8765.

Files and formats

- Song files are written with `format_version` 2. Older files are migrated when opened; a file from a newer version is refused with a clear error.
- New song keys: time signature, pan per track and per audio clip. MIDI export writes pan as CC 10 and import reads it.
- New settings files: `saved_data/audio_host.json`, `saved_data/window_layout.json`, `saved_data/shortcuts_user.json`, `saved_data/approved_plugins.json`.
- Export preset keys: `true_peak_ceiling` (default -1 dBTP), `dither`, `dither_seed`. Loudness targets now mean BS.1770 LUFS, so the same target gives a different level than before.
- A failed resample or missing FFmpeg now fails the export job (`job["error"]`) instead of producing a file.
- Relative clip paths that leave the song folder are no longer opened.
- The processing cache format changed from `.pkl` to `.npz`; old entries are deleted at start, and only plain data and NumPy arrays can be cached.
- The file list accepts `.m4a`, `.aac` and `.au`.

Defaults

- Separated vocals start at -1.5 dB relative to the notes (was -2.5 dB).
- Saved renders are no longer peak-boosted.
- Compressor ratio is in dB with linked stereo, and multiband crossovers are Linkwitz-Riley, so presets sound different.
- In 6/8, 7/8 and 12/8 the tempo counts eighth notes.

Functions and commands

- `save_audio` returns the written path and follows the requested extension.
- `trim_audio_silence` keeps the channel layout and may return a path that does not end in `.wav` for a file it cannot decode.
- `MusicCopilot(model=...)` defaults to `None`, meaning the provider's default; the Anthropic request uses API version `2026-10-21` and `max_tokens` 16000.
- `AnalyticsManager.export_report` raises `ValueError` for an unknown format (it used to return `False`) and accepts `"csv"`.
- `CloudSyncManager.get_sync_status()` has the new key `last_error`.
- `ImportManager.extract_audio_from_video` gives up after 10 minutes.
- Conversion working folders are named `saved_data/_temp_work/<file name>_<random>`.
- Extras: `pip install -e ".[dev]"` still installs everything; `test`, `lint` and `build` can be installed on their own. Building needs hatchling 1.27 or newer.
- `scripts/build_all.py` exits 1 on any failed build; `scripts/install.bat` stops when an installer's signature is invalid or from an unexpected publisher.

## [1.0.0]

- First stable release.
