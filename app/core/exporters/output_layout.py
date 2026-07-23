"""Per-file output folder layout.

<output_root>/<folder_name>/<stem>.{txt, formatted.txt, timestamps.txt, docx,
srt, vtt, tsv, json} - the .txt is the raw, exact Whisper output; .formatted.txt
and .timestamps.txt are the same words with layout added (paragraph
spacing/line breaks, or timestamp prefixes) per the spec's Raw / Formatted /
Timestamped requirement. The subtitle/data formats (srt, vtt, tsv) are
inherently timestamped already. .json is the full structured record
(segments, words, confidence, params) and .docx is a timestamped Word
document for reading/printing.

`folder_name` is *not* always just the filename stem - see
`_output_folder_name` for why that alone isn't safe.
"""

from __future__ import annotations

from pathlib import Path

import orjson

from app.core.exporters.docx_exporter import export_docx
from app.core.exporters.json_exporter import export_json
from app.core.exporters.raw_txt_exporter import export_raw_txt
from app.core.exporters.srt_exporter import export_srt
from app.core.exporters.timestamped_txt_exporter import export_timestamped_txt
from app.core.exporters.tsv_exporter import export_tsv
from app.core.exporters.txt_exporter import export_formatted_txt
from app.core.exporters.vtt_exporter import export_vtt
from app.core.models import TranscriptResult


def _output_folder_name(source_path: Path) -> str:
    """A human-readable, collision-resistant base name for this file's outputs.

    Bayan audio is very often named generically - literally "Bayan.mp3" is
    reused across many different date folders in real archives (e.g.
    "21st Shab/Bayan.mp3", "22nd Shab/Bayan.mp3", ...). Using only the
    filename stem would put every one of those in the *same* output folder,
    each successive one silently overwriting the last. Prefixing with the
    parent folder name (typically the date/night) disambiguates in the
    common case and is more useful to read besides.
    """
    parent_name = source_path.parent.name
    stem = source_path.stem
    if parent_name and parent_name.lower() != stem.lower():
        return f"{parent_name} - {stem}"
    return stem


def _resolve_output_folder(output_root: Path, folder_name: str, source_path: Path) -> Path:
    """Find (creating if needed) the right output folder for `source_path`.

    Belt-and-suspenders on top of `_output_folder_name`: if the computed
    folder name is *still* already in use by a different source file (an
    edge case `_output_folder_name` can't rule out - e.g. two different
    years' recordings both organized under a folder literally named "21st
    Shab"), this appends " (2)", " (3)", ... rather than silently
    overwriting someone else's transcript. Re-running the *same* file
    (matching source path) is treated as an intentional overwrite, not a
    collision.
    """
    stem = source_path.stem
    candidate_name = folder_name
    suffix = 2
    while True:
        candidate = output_root / candidate_name
        existing_json = candidate / f"{stem}.json"
        if not existing_json.exists():
            return candidate
        try:
            existing_source = orjson.loads(existing_json.read_bytes()).get("source_path")
        except (orjson.JSONDecodeError, OSError):
            existing_source = None
        if existing_source is None or Path(existing_source).resolve() == source_path.resolve():
            return candidate
        candidate_name = f"{folder_name} ({suffix})"
        suffix += 1


def write_all_outputs(result: TranscriptResult, output_root: Path) -> Path:
    """Write every export format for `result` into a per-file folder; return that folder."""
    source_path = Path(result.source_path)
    stem = source_path.stem
    folder = _resolve_output_folder(output_root, _output_folder_name(source_path), source_path)
    folder.mkdir(parents=True, exist_ok=True)

    export_raw_txt(result, folder / f"{stem}.txt")
    export_formatted_txt(result, folder / f"{stem}.formatted.txt")
    export_timestamped_txt(result, folder / f"{stem}.timestamps.txt")
    export_srt(result, folder / f"{stem}.srt")
    export_vtt(result, folder / f"{stem}.vtt")
    export_tsv(result, folder / f"{stem}.tsv")
    export_json(result, folder / f"{stem}.json")
    export_docx(result, folder / f"{stem}.docx")

    return folder
