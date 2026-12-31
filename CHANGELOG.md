# Changelog

All notable changes to KORSHMER are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Volume stays steady, songs blend gradually, and mashups end in seven ways.
- Mashups keep one tone and level, and move gently between voices.
- Mashups are written as one new song: whole lines, matching energy.
- Mixes and masters follow tone, balance and contrast targets for their genre.
- Beats near the end of a song are found with every librosa version.
- Mashup singers finish their verse, and a rising verse lands on a chorus.
- Mashup music stays longer, and singer and music change after a chorus.
- Voice and music in a mashup share the first beat of the bar.
- Mashups build tension in eight ways, with more scratches and glitches.
- Remixes play full music from first bar to last, under every word.
- The mashup command explains in words why no mashup was made.
- A wrong SoundFont path no longer silences every MIDI track.
- An option that does not exist is named instead of ignored.

## [3.0.0] - 2026-12-29

### Added

- Mashups use all sung sections and keep the voice over the music.
- Make Music turns a recording or songs into mastered music in one click.
- KORSHMER sets up graphics card acceleration by itself, also in built programs.
- Make Music fits notes in the editor to the key, tempo and length of the audio.
- Vocal stops in mashups fade or end in a scratch or glitch.
- Separated vocals and music are rated, and a part that is not clean has its pauses turned down.
- Export Mix uses the selection; single items name the file.
- korshmer --help and --version print and exit without opening the studio.
- Stem separation uses the graphics card without a restart.
- Each track row starts with a handle that selects the track.
- Editor playback has a room, glue compression and warmth, like an export.
- The instrument list of a track is grouped by first letter.
- Mashups add drums, bass, chords and scratches where the music is weak.
- Mashups build to choruses in key, master gently; GPU finds beats.
- Mashups build tension, keep voices clean and steady, and accept short recordings.
- Make Music mashes clips with notes; several audio files import at once.

### Changed

- Find the Best BPM picks a whole-number tempo by itself, without asking.
- Mashups use more of each song, in phrases of 8 or 16 bars, up to three rounds.
- Mashup music makes room for the voice and hands the bass over between songs.
- Mashup parts meet at one level and one tone, and the chords of singer and music are matched bar by bar.
- Mashups carry a voice over with an echo, swell softly into a chorus and end on a smooth fade.
- A mashup leaves out a singer who would need more than 18% of speeding up, and follows a wandering beat.
- The exported editor mix makes room for vocal clips, and Pitch Shift keeps the formants of a voice.
- The mashup_lab help explains the --bar-beats option.
- Make Music is only the button above the editor.

### Removed

- The `cuda` and `opencl` install extras; graphics card support now sets itself up.

### Fixed

- Captions, disabled buttons and the record button are easier to read.
- Chord and scale reports are written for songs named in any language.
- Mashups keep one loudness, every syllable on the grid; menu remixes removed.
- Mashups keep one loudness and groove; Make Music replaces menu remixes.
- korshmer --version prints no log lines before the version.
- A damaged audio settings file is kept, not overwritten.
- Mashups build from verse to chorus on one song's music.
- A mashup splits a song again when its saved split is damaged.
- Mashups keep the music of one song under all the other singers.
- Smart Loop keeps notes on the beat and moves bends with them.
- Mashups build tension, change singer and music apart and use every song.
- Advanced Quantize no longer cuts short notes down to clicks.
- Mashups of two or three songs give every singer a second round.
- A damaged file list or window layout is kept, not overwritten.
- Make Music mashes up every song when fewer than two are selected.
- Extract Rhythm makes one hit per chord instead of stacked copies.
- Remixes of spoken words play a full song in the chosen style.
- A click in a track name lets the keys edit the name.
- Clip names start at the left, and long names end with dots.
- A chosen generator mood now holds at any tempo.
- The Fit zoom button fits its label in any font.
- Mashups read half-time and double-time songs as the same tempo and slow songs rather than rush them.
- Mashups tell how much faster or slower each song plays.
- Mashups play a song already at the tempo as recorded and no longer bend audio to small beat errors.
- Mashups hand over between songs across two bars at a steady level, and a voice comes in after a rest.
- Smart Mastering no longer stops on a clip shorter than one beat.
- A busy unused clip file is removed once it is free.
- Unused clip files are removed even while their waveform is read.
- mashup_lab refuses a --bar-beats value below 1.
- The Loaded audio log line names its source and length in seconds.
- mashup_lab names a missing song file instead of printing a traceback.
- mashup_lab refuses an --out path that is a file.
- mashup_lab refuses a --stems path that is a file.
- The CPU spike warning measures the load against all processor cores.
- scripts/check.bat runs from a folder on another drive.
- scripts/autobot_preview.bat runs from a folder on another drive.
- Make Music finishes when clips are stretched to the new tempo.
- Closing the window waits for audio analysis instead of crashing.
- mashup_lab shows percent progress, left-out songs and short file errors.
- scripts/export_requirements.py runs on Python 3.10.
- Saving con.backup.mid on Windows makes file_con.backup.mid.
- Error output comes back after overlapping silences end.
- A failed audio extraction from video leaves no partial file.
- Leaving a collaboration session stops listening for its messages.
- Humanize keeps chords together and accents on the beat.
- Scratches make several quick strokes in each beat, like a DJ.
- Every stderr silence shares one implementation, so output always returns.
- Joining a collaboration session again closes the previous connection.
- A crash report that fails to save leaves no temporary file behind.
- A controller mapping save that fails leaves no temporary file behind.
- A stem session save that fails leaves no temporary file behind.
- A failed asset copy or cloud sync save leaves no partial file.
- Different assets of the same size no longer count as duplicates.
- Search in the asset library works when an entry is damaged.
- A damaged library, preset or mapping file is kept, not overwritten.
- A damaged conversion preset or shortcut file is kept, not overwritten.
- Two song versions saved within one second are both kept.
- Cleaning up old backups no longer removes those of another song.
- Mastering works for any song length; mashup parts keep in key.

## [2.0.0] - 2026-12-14

### Added

- `python -m korshmer.mashup_lab` makes a mashup from song files outside the editor.

### Changed

- Make a Mashup is rebuilt: every song stays on the beat, in verses and choruses, at full sound quality.
- Make a Mashup keeps separated songs, so the next mashup of them starts at once.
- Best BPM balances between each clip's slowest and fastest natural tempos.
- Best BPM offers five speeds, from the slowest to the fastest natural tempo.

### Fixed

- Remix teasers end where the singer pauses, not mid-word.
- Remixes and layers in a chosen style use that style's instruments.
- New-tune vocals change notes with the singer's own timing, without wobbles.
- Remixes can build new chords around the vocal as sung, tuning only the lead voice gently, so voices never creak or sound off key.
- Track and clip level boxes show their percent numbers on Windows.
- Mashups name a selected song whose file was moved.

## [1.7.0] - 2026-12-12

### Added

- Audio clips suggest a balanced BPM, plus semitone-faster and semitone-slower options.
- Make a Mashup weaves the selected songs' vocals and music together.
- A studio LED peak meter holds peaks and latches clipping.
- Track list right-click offers clip actions and track note actions.
- A dark studio look, with readable hovered right-click menu items.

### Changed

- Remix new tunes use the MIDI Generator's hook and answer melodies.
- The transport clock reads like an LCD with steady-width digits.
- Mastering healing repairs clicks, warble, hiss, harshness, phasiness and deeper spectral holes.
- Glitch and scratch versions vary their effects and target song transitions.
- Glitch versions use tempo-locked builds, reverse swells and delay throws.
- Glitch versions keep the groove with on-grid, varied, dance-rhythm edits.
- Scratch versions scratch the playing song back and forth like a record.

### Fixed

- New-tune vocals change notes cleanly, without wavy swoops.

## [1.6.0] - 2026-12-10

### Added

- Audio clips get one-click stutter glitch and DJ scratch versions.
- Audio clips get a one-click remix: new backing in a chosen style.
- Remix can sing a new tune, add a lead and restructure.
- Remix structure teases the hook, breaks after it, repeats it.

### Changed

- Dependencies allow newer releases, need librosa 0.10+, and install on Python 3.14.
- Audio to MIDI keeps every part, separates at Best and saves 32-bit stems by default.
- Audio to MIDI separates in stereo with a dedicated bass model.
- Audio to MIDI ignores stem bleed, giving cleaner bass and instrument notes.
- Audio to MIDI quantizes to sixteenth notes by default.
- Generated melodies answer their hook, and verses get their own tune.
- Generated chords and pads use genre colours like sevenths, ninths and suspensions.
- The MIDI Generator's Auto style picks a different fitting style per seed.
- Every generator style now comes in four or more sub-styles.
- Generated hooks sometimes echo their first half, and Phonk answers its hook.

### Fixed

- New-tune vocals hold steady notes instead of trembling and jumping.
- New-tune vocals no longer crack between sung notes.
- Remixed vocals sit clearly above the new backing.
- New-tune vocals keep breaths and consonants clean.
- New tunes change main notes; quick syllables follow them.
- New-tune notes glide smoothly and stay within three semitones.
- Vocal pitch shifts keep the voice clear, without chipmunk tone.
- Layer over editor follows sung vocal clips again.
- Converted notes and drums stay audible in quiet sections.
- Editor playback levels notes like exports, so vocals stay balanced.
- Skipping non-music parts leaves no silent gaps and keeps notes in time.
- Imported audio clips keep their own tempo when the BPM changes.
- Audio to MIDI snaps to the key found in its notes, not a guess.
- Audio to MIDI hears more guitar notes and keeps parts two stems share.
- Audio to MIDI joins split held notes and drops leaked stem notes.
- Converted parts keep their song balance, so quiet guitars stay heard.
- Audio to MIDI keeps octave doublings in chords, so parts sound fuller.
- Converted notes stay in time with the audio through long songs.
- Smart Mastering keeps quiet and loud sections instead of flattening them.
- Smart Mastering eases loudness when limiting would squash a dynamic song.
- Smart Mastering leaves true-peak headroom so encoded copies avoid clipping.
- Exports fold surround files to stereo; Windows scripts report failures.

## [1.5.0] - 2026-12-05

### Added

- Smart Mastering heals hollow or thin sound left by stem separation.
- Smart Mastering adds gentle beat pumping, a harder kick and closer presence.
- Music clips list many more instruments and show dynamics analysis.

### Changed

- Smart Mastering sounds fuller and louder, with more bass and no breathing.
- Smart Mastering gives punchier bass, cleaner low mids and brighter, closer sound.
- Smart Mastering finishes much faster.
- Smart Mastering keeps the tone of songs that already sound right.

### Fixed

- Music clips show the same correct song length everywhere on screen.
- Smart Mastering no longer over-boosts deep bass in songs with punchy kicks.
- Smart Mastering reaches its loudness target after the true-peak guard.
- Smart Mastering no longer makes loud songs quieter or harshly bright.

## [1.4.0] - 2026-12-04

### Added

- The MIDI Generator follows the melody sung in vocal audio clips.
- Audio analysis reports loudness range, stereo width, clipping and spectral tilt.
- New audio clips play balanced against the notes, with vocals slightly above.

### Changed

- Playing the editor starts at once, before the whole song is rendered.
- Editor playback skips the studio finish, which exports and renders still apply.

### Fixed

- Mastering keeps bright inter-sample peaks under the ceiling without clipping samples.
- Tuning keeps the intended notes when a singer drifts sharp or flat.
- Generated notes stay on keys each instrument's sounds can play.
- Mastering widens the stereo image only while it stays mono safe.

## [1.3.0] - 2026-11-30

### Added

- **Tune the Voice** fixes off-key singing, also run by **Fix Clip Automatically**.

### Changed

- The MIDI Generator keeps melody hooks on the same notes across chords.
- Vocal clips sit above the level of the rendered notes, not below.

### Fixed

- The pull request bot ignores vulnerabilities mentioned only in quoted release notes.
- The pull request bot no longer requests releases for tooling-only changes.
- Recordings without a steady beat keep their performed timing when converted.
- Listing and opening MIDI ports at once no longer crashes the program.
- Aligning clips to the beat moves sung syllables onto the stronger beats.
- Converting a recording no longer makes tracks from stems holding only bleed.

## [1.2.0] - 2026-11-29

### Added

- Rendered notes sound played and recorded, with humanized timing and mixed buses.
- Phonk songs come in Drift, Memphis and House flavours, chosen by seed.
- Phonk counter parts play Memphis-style voice chops instead of a counter-melody.

### Changed

- The PyInstaller build makes a folder, so the program starts at once.
- The Auto style mixes the styles that fit the tempo and scale.
- Each act of a multi-act song tells the hook its own way.
- The melody continues from bar to bar instead of restarting each chord.
- Jazz melodies leap wider, and Jazz and Hip-Hop hooks take new rhythms.
- Phonk has more cowbell riffs, so songs share fewer riff steps.
- An Auto song led by Phonk also plays the Counter-melody part.
- Dreamy melodies move by step more and leap less.
- Styles offer many more instruments, and each song draws its own palette.

### Fixed

- The `poe build-exe` build starts again, bundling every module and data file.
- The PyInstaller build starts instead of stopping with a missing module error.
- `korshmer.exe` bundles the data files of librosa again, so it starts.
- `korshmer.exe` bundles the style sheets of scikit-learn, so grouping sounds works.
- `korshmer.exe` keeps the Numba module its dispatcher needs, so it starts.
- Closing a window while a spectrogram draws no longer crashes the program.
- `korshmer.exe` bundles the modules it loads by name, such as the effects.
- `korshmer.exe` built with `scripts\compile.bat` starts again under Nuitka.

## [1.1.1] - 2026-11-27

### Changed

- The README script-name test accepts Windows paths too.

### Fixed

- The pull request bot asks for a major release on breaking changes.
- The pull request bot includes `perf` source changes in releases as patches.
- Fixing a clip with silent ends keeps some room sound around it.
- The pull request bot decides release impact from all evidence at once.
- The pull request bot labels the kind of change instead of `runtime`.
- The pull request bot labels `security` when source code adds protective checks.
- The pull request bot labels leak risks and thread safety from code.
- The pull request bot no longer adds labels from ordinary names.
- The pull request bot explains its change kind in plain words.
- The pull request bot keeps change kind labels on the pull request.
- The issue bot recognises plain-word feature requests, attack reports and defects.
- The pull request bot reads whole diffs, all commits and large changelogs.
- The pull request bot matches label words as whole words only.
- Improve level and quality no longer cleans an already cleaned clip twice.
- Improve level and quality rides phrases and words as one limited gain.
- Splitting a clip drops weak music that only sounds with the voice.
- Split clip parts land on the beat under tempo changes too.

## [1.1.0] - 2026-11-21

### Added

- Clip fixes first split an unknown clip into vocals and music.
- Music clips get their own clean-up that keeps bass and tone.
- Vocal clean-up softens breaths and pops and lifts quiet phrases.
- Several tracks and clips can be selected and edited together.
- The editor supports more time signatures, playhead following and zoom to fit.
- Transport and window gain shortcuts, time display formats and a remembered layout.
- An audio preferences card sets the output device and buffer size.
- The mixer pans tracks and clips, and level changes can be undone.
- Export adds a true-peak ceiling and dither for 16-bit files.
- Song files are versioned and migrated, and damaged songs open from backups.
- Collaboration sessions start a real local server and share edits.
- Activity reports can be exported as CSV.
- The file list accepts `.m4a`, `.aac` and `.au` files.
- Cloud sync status shows the last configuration error.
- Contribution and security guides, this changelog and a CI workflow were added.
- Package metadata gains keywords, classifiers, links and optional dependency groups.

### Changed

- Vocal clean-up is one steady chain that keeps held notes and loudness.
- Splitting a clip judges soft phrases against nearby sound, not the loudest.
- Track list and clip edits redraw only the notes they affect.
- The transcription library loads only when a conversion first needs it.
- Separated vocals start a little louder relative to the notes.
- Editor drawing repaints less and no longer waits for waveform analysis.
- The window rests idle indicators and stops background jobs on close.
- The audio engine no longer logs, allocates or reads disk in callbacks.
- Export measures loudness in LUFS and holds peaks under the ceiling.
- `save_audio` writes the format of the requested extension.
- The compressor links stereo, and multiband crossovers sum flat.
- The mixer updates track rows in place and stops boosting renders.
- Backups hold unsaved work, and compressed audio is stored as is.
- The AI assistant picks a default model for each provider.
- Heavy conversions run on a pool sized by cores and memory.
- An unknown activity report format raises an error naming supported formats.
- `scripts/build_all.py` exits with an error whenever any build fails.
- The README was corrected and gained new sections.
- Unused dependencies and a broken Briefcase icon setting were removed.

### Fixed

- Separated vocals no longer pump in level or sound muffled.
- A clip with one loud part no longer loses soft phrases.
- Smart mastering keeps to its memory budget on many-core computers.
- Ambiguous major-scale notes are named by their relative minor in every key.
- Playback position stops at the end of the song.
- Recorder failures are reported instead of being lost.
- Exporting a folder can no longer delete its own source.
- The Anthropic provider sends the required version header and reads thinking replies.
- Songs with the same file name no longer share working folders.
- Silence trimming before stem separation keeps stereo songs in stereo.
- Cloud sync finds songs in their own folders and names supported providers.

### Security

- Third-party plugins load only when approved by checksum or enabled explicitly.
- The health server rejects foreign hosts and limits live log clients.
- The collaboration server listens locally by default and checks tokens and origins.
- Relative clip paths open only when they stay inside the song folder.
- The processing cache stores entries without `pickle`.
- Audio extraction from video runs FFmpeg safely with a time limit.
- YouTube and Twitch streams use encrypted endpoints, and stream keys are masked.
- `scripts/install.bat` runs only installers with a valid, expected signature.

### Migration notes

- Clip polish functions and `clip_level.improve` take a `kind` argument.
- `vocal_cleanup` makes its noise tools public.
- `separation_engine` gains `read_stereo` and `vocals_of`.
- Cleaned vocals sound different; existing clips change only when cleaned again.
- Sounds well above the noise are kept beside much louder parts.
- Smart mastering estimates more memory, so some songs may be refused.
Plugins and servers

- User plugins stay off until enabled or listed in `saved_data/approved_plugins.json`.
- Health server clients must send a local `Host` header with the port.
- `CollaborationServer` listens locally by default, and other hosts need a token.
- `CollaborationManager.start_session` returns a session link and opens a port.
- YouTube and Twitch ingest addresses use RTMPS, and their table moved.
- The README health port example no longer collides with the collaboration port.

Files and formats

- Song files use a new format version, and older files are migrated.
- Songs save the time signature and pan, which MIDI files carry too.
- New settings files hold audio, layout, shortcut and plugin approval settings.
- Export presets gain ceiling and dither keys, and loudness targets mean LUFS.
- A failed resample or missing FFmpeg fails the export job.
- Relative clip paths that leave the song folder are no longer opened.
- The processing cache uses NumPy files, and old entries are deleted.
- The file list accepts `.m4a`, `.aac` and `.au` files.

Defaults

- Separated vocals start louder relative to the notes than before.
- Saved renders are no longer peak-boosted.
- Compressor and multiband presets sound different after the dynamics changes.
- In meters counted in eighths, the tempo counts eighth notes.

Functions and commands

- `save_audio` returns the written path and follows the requested extension.
- `trim_audio_silence` keeps channels and may return a non-WAV path.
- `MusicCopilot` uses each provider's default model unless one is chosen.
- `AnalyticsManager.export_report` raises `ValueError` for unknown formats and accepts CSV.
- `CloudSyncManager.get_sync_status()` reports the last error.
- `ImportManager.extract_audio_from_video` gives up after a time limit.
- Conversion working folders get a random suffix after the file name.
- Optional dependency groups can be installed alone, and building needs newer hatchling.
- Build and install scripts stop on failed builds or bad signatures.

## [1.0.0]

- First stable release.
