"""Benchmark different models against the same audio file.

Reports, per model: processing speed (real-time factor), how many segments
the repetition-loop detector flagged, and average confidence. If you supply
a reference transcript (--reference), it also reports Word Error Rate.

Important honesty note: WER requires a human-verified reference transcript
to compare against - there is no way to measure "accuracy" in an absolute
sense without one. Without --reference, this script can only compare speed
and hallucination frequency, not correctness. It also cannot split out
"Arabic accuracy" vs "Urdu accuracy" separately unless you provide two
separate reference transcripts for audio clips that are purely one or the
other - a single mixed-language reference just gives one overall WER.

Usage:
    python tools/benchmark.py "path\\to\\bayan.mp3"
    python tools/benchmark.py "path\\to\\clip.mp3" --models large-v3 large-v3-urdu
    python tools/benchmark.py "path\\to\\clip.mp3" --reference "path\\to\\reference.txt"

Use a short clip (a few minutes), not an 8-hour file - this runs full
transcription once per model.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.bootstrap import ensure_bundled_ffmpeg_on_path, ensure_cuda_dll_directories  # noqa: E402

ensure_bundled_ffmpeg_on_path()
ensure_cuda_dll_directories()

from app.core.config import Settings  # noqa: E402
from app.core.control import JobControl  # noqa: E402
from app.core.model_manager import ModelManager  # noqa: E402
from app.core.models import TranscriptResult  # noqa: E402
from app.core.transcription_engine import TranscriptionEngine  # noqa: E402

DEFAULT_MODELS = ["large-v3", "large-v3-urdu"]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Standard word-level WER via Levenshtein edit distance, normalized by
    reference word count. 0.0 = perfect match, 1.0 = totally different
    length-for-length, can exceed 1.0 if the hypothesis is much longer.
    """
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    n, m = len(ref_words), len(hyp_words)
    if n == 0:
        return 0.0 if m == 0 else 1.0

    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            dp[j] = prev if ref_words[i - 1] == hyp_words[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[m] / n


def run_one(model_name: str, audio_path: Path, base_settings: Settings) -> tuple[TranscriptResult, float]:
    settings = replace(base_settings, model_name=model_name)
    engine = TranscriptionEngine(ModelManager())  # fresh manager per model - no cache cross-talk
    control = JobControl()

    started = time.monotonic()
    result = engine.transcribe_file(str(audio_path), settings, control)
    elapsed = time.monotonic() - started
    return result, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio_file", type=Path)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help=f"default: {DEFAULT_MODELS}")
    parser.add_argument("--reference", type=Path, default=None, help="path to a plain-text reference transcript")
    args = parser.parse_args()

    if not args.audio_file.exists():
        print(f"Audio file not found: {args.audio_file}")
        return 1

    reference_text = None
    if args.reference:
        if not args.reference.exists():
            print(f"Reference file not found: {args.reference}")
            return 1
        reference_text = args.reference.read_text(encoding="utf-8").strip()

    base_settings = Settings.load()
    rows = []

    for model_name in args.models:
        print(f"\n=== {model_name} ===")
        try:
            result, elapsed = run_one(model_name, args.audio_file, base_settings)
        except Exception as exc:  # noqa: BLE001 - report and continue to the next model
            print(f"FAILED: {exc}")
            continue

        hallucinated = [s for s in result.segments if s.hallucination_pattern]
        avg_logprob = (
            sum(s.avg_logprob for s in result.segments) / len(result.segments) if result.segments else 0.0
        )
        speed = result.duration_seconds / elapsed if elapsed > 0 else 0.0

        row = {
            "model": model_name,
            "elapsed_s": elapsed,
            "audio_duration_s": result.duration_seconds,
            "realtime_factor": speed,
            "segments": len(result.segments),
            "hallucination_flags": len(hallucinated),
            "avg_logprob": avg_logprob,
        }

        if reference_text is not None:
            row["wer"] = word_error_rate(reference_text, result.raw_full_text)

        rows.append(row)

        print(f"Processing time:     {elapsed:.1f}s for {result.duration_seconds:.1f}s of audio "
              f"({speed:.2f}x real-time)")
        print(f"Segments:            {len(result.segments)}")
        print(f"Hallucination flags: {len(hallucinated)}")
        for h in hallucinated[:5]:
            print(f"    [{h.start:.1f}s] {h.hallucination_pattern!r} -> {h.text}")
        print(f"Average avg_logprob: {avg_logprob:.3f} (closer to 0 = more confident)")
        if reference_text is not None:
            print(f"Word Error Rate:      {row['wer']:.1%}")

    if not rows:
        print("\nNo model produced a result.")
        return 1

    print("\n=== Summary ===")
    header = f"{'model':<20}{'x realtime':<12}{'segments':<10}{'hallucinations':<16}{'avg_logprob':<13}"
    if reference_text is not None:
        header += "WER"
    print(header)
    for row in rows:
        line = (
            f"{row['model']:<20}{row['realtime_factor']:<12.2f}{row['segments']:<10}"
            f"{row['hallucination_flags']:<16}{row['avg_logprob']:<13.3f}"
        )
        if reference_text is not None:
            line += f"{row['wer']:.1%}"
        print(line)

    if reference_text is None:
        print("\nNote: no --reference given, so this is speed/hallucination comparison only - not accuracy (WER).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
