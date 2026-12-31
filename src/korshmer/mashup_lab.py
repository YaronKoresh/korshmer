import argparse
import json
import os
import sys

from korshmer.audio_processing import clip_stems, mashup
from korshmer.audio_processing.mashup_problems import MASHUP_PROBLEMS


def _separate(path, folder):
    return clip_stems.separate_clip_file(
        path, folder=folder, quality=mashup.STEM_QUALITY
    )


def is_audio(path):
    import warnings

    import librosa

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return librosa.get_duration(path=path) > 0
    except Exception:
        return False


def takes_of(paths, stems_folder=None):
    takes = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"listening to {name}", file=sys.stderr)
        song = mashup.song_of(path)
        parts = mashup.cached_stems(path, _separate, stems_folder)
        takes.append(
            mashup.Take(
                name,
                song,
                parts.get(clip_stems.VOCALS),
                parts.get(clip_stems.MUSIC),
            )
        )
    return takes


def progress_printer():
    shown = [-1]

    def step(done, total):
        percent = int(100 * done / max(1, total))
        if percent > shown[0]:
            shown[0] = percent
            print(f"working: {percent}%", file=sys.stderr)

    return step


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m korshmer.mashup_lab",
        description=(
            "Make a mashup from song files without the editor. Separated "
            "stems are kept, so a second run on the same songs starts at "
            "once."
        ),
    )
    parser.add_argument("songs", nargs="+", help="two or more song files")
    parser.add_argument("--out", default=".", help="folder for the mashup")
    parser.add_argument("--stems", default=None, help="folder for the stems")
    parser.add_argument(
        "--bar-beats",
        type=int,
        default=mashup.BAR_BEATS,
        help=(
            "beats in one bar of the songs, 4 for 4/4 and 3 for 3/4 "
            "(default: %(default)s)"
        ),
    )
    args = parser.parse_args(argv)
    if len(args.songs) < 2:
        parser.error("a mashup needs two or more songs")
    if args.bar_beats < 1:
        parser.error("--bar-beats must be 1 or more")
    for song in args.songs:
        if not os.path.isfile(song):
            parser.error(f"song file not found: {song}")
    if os.path.exists(args.out) and not os.path.isdir(args.out):
        parser.error(f"--out is a file, not a folder: {args.out}")
    if (
        args.stems
        and os.path.exists(args.stems)
        and not os.path.isdir(args.stems)
    ):
        parser.error(f"--stems is a file, not a folder: {args.stems}")
    os.makedirs(args.out, exist_ok=True)
    for song in args.songs:
        if not is_audio(song):
            parser.error(f"not an audio file: {song}")
    takes = takes_of(args.songs, args.stems)
    step = progress_printer()
    result = mashup.build_mashup(
        takes,
        args.bar_beats,
        folder=args.out,
        step=step,
    )
    step(1, 1)
    files = {
        os.path.splitext(os.path.basename(p))[0]: os.path.basename(p)
        for p in args.songs
    }
    for name in result.left_out:
        print(
            f"left out, too far in tempo: {files.get(name, name)}",
            file=sys.stderr,
        )
    if result.path is None:
        problem = MASHUP_PROBLEMS[result.why]
        print(f"no mashup: {problem}", file=sys.stderr)
        return 1
    print(json.dumps(result.report, indent=2, ensure_ascii=False))
    print(result.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
