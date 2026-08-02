"""Per-file output folder layout.

<output_root>/<folder_name>/<stem>.{txt, formatted.txt, timestamps.txt, docx,
srt, vtt, tsv, json} - the .txt is the raw, exact Whisper output; .formatted.txt
and .timestamps.txt are the same words with layout added (paragraph
spacing/line breaks, or timestamp prefixes) per the spec's Raw / Formatted /
Timestamped requirement. The subtitle/data formats (srt, vtt, tsv) are
inherently timestamped already. .json is the full structured record
(segments, words, confidence, params) and .docx is a timestamped Word
document for reading/printing.

The per-file folder is *not* always just the filename stem, and may be
nested under a year-level folder too - see `_output_subpath` for why.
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


def _output_subpath(source_path: Path, name_override: str | None = None) -> Path:
    """A human-readable, collision-resistant, possibly-nested path (relative
    to the output root) for this file's outputs.

    Bayan audio is very often named generically - literally "Bayan.mp3" is
    reused across many different date folders in real archives (e.g.
    "21st Shab/Bayan.mp3", "22nd Shab/Bayan.mp3", ...). Using only the
    filename stem would put every one of those in the *same* output folder,
    each successive one silently overwriting the last. Prefixing with the
    parent folder name (typically the date/night) disambiguates in the
    common case and is more useful to read besides.

    Real archives usually go one level deeper still - a year folder above
    the date/night folder (e.g. "Itikaf 2023/21st Shab/Bayan.mp3") - so the
    grandparent folder becomes its own nesting level too, whenever it adds
    real information (non-empty, and not just repeating the parent/stem).
    This mirrors the source archive's own organization in the output, so
    output never needs manual folder-juggling to keep years from mixing.

    `name_override`, if given (a user-chosen rename - see MainWindow's
    queue panel), replaces only the leaf folder name; the year-level prefix
    still comes from the source path so a rename doesn't lose that nesting.
    """
    parent = source_path.parent
    parent_name = parent.name
    stem = source_path.stem
    leaf = name_override or (
        f"{parent_name} - {stem}" if parent_name and parent_name.lower() != stem.lower() else stem
    )

    grandparent_name = parent.parent.name  # "" for a drive root - no false nesting there
    if grandparent_name and grandparent_name.lower() not in (parent_name.lower(), stem.lower()):
        return Path(grandparent_name) / leaf
    return Path(leaf)


def _resolve_output_folder(output_root: Path, subpath: Path, source_path: Path, stem: str) -> Path:
    """Find (creating if needed) the right output folder for `source_path`.

    Belt-and-suspenders on top of `_output_subpath`: if the computed leaf
    folder is *still* already in use by a different source file (an edge
    case `_output_subpath` can't rule out - e.g. two different top-level
    archives both organized under a folder literally named "21st Shab" with
    no distinguishing year above it either), this appends " (2)", " (3)",
    ... rather than silently overwriting someone else's transcript.
    Re-running the *same* file (matching source path) is treated as an
    intentional overwrite, not a collision. Only the leaf component gets
    the numbered suffix - any year-level prefix passes through unchanged.

    `stem` is the filename stem actually used for this file's exports -
    normally `source_path.stem`, but a user-chosen rename overrides it (see
    `write_all_outputs`) - passed in explicitly rather than re-derived from
    `source_path` so the collision check looks for the right `{stem}.json`.
    """
    *prefix_parts, leaf_name = subpath.parts
    candidate_leaf = leaf_name
    suffix = 2
    while True:
        candidate = output_root.joinpath(*prefix_parts, candidate_leaf)
        existing_json = candidate / f"{stem}.json"
        if not existing_json.exists():
            return candidate
        try:
            existing_source = orjson.loads(existing_json.read_bytes()).get("source_path")
        except (orjson.JSONDecodeError, OSError):
            existing_source = None
        if existing_source is None or Path(existing_source).resolve() == source_path.resolve():
            return candidate
        candidate_leaf = f"{leaf_name} ({suffix})"
        suffix += 1


def write_all_outputs(result: TranscriptResult, output_root: Path, name_override: str | None = None) -> Path:
    """Write every export format for `result` into a per-file folder; return
    that folder. `name_override`, if given, is a user-chosen name (set via
    the queue panel's Rename action, before or after the run) used for both
    the folder and every filename instead of the source file's own name -
    passing the *same* override on a later re-save (e.g. after a
    correction) lands back in the same renamed folder rather than
    recreating one under the original auto-generated name.
    """
    source_path = Path(result.source_path)
    stem = name_override or source_path.stem
    folder = _resolve_output_folder(output_root, _output_subpath(source_path, name_override), source_path, stem)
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


_OUTPUT_SUFFIXES = (".formatted.txt", ".timestamps.txt", ".txt", ".docx", ".srt", ".vtt", ".tsv", ".json")


def find_json_for_dropped_file(dropped: Path) -> Path | None:
    """Given any one of write_all_outputs' sibling files (.txt, .docx, .srt,
    ...) - or the .json itself - find the matching .json in the same
    folder. Used when a user drags a finished transcript's output file
    into the app to reopen it for review, instead of using File -> Open
    Transcript. Checks the longest suffix first so "X.formatted.txt"
    resolves to "X.json", not the wrong "X.formatted.json".
    """
    name = dropped.name
    for suffix in _OUTPUT_SUFFIXES:
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            candidate = dropped.parent / f"{base}.json"
            return candidate if candidate.exists() else None
    return None


def rename_output_folder(folder: Path, old_stem: str, new_name: str) -> Path:
    """Rename an already-written output folder - and every file in it whose
    name starts with `old_stem` - to `new_name`. Used when a user renames a
    *finished* job's output from the queue panel (as opposed to renaming
    before the run, which just changes what write_all_outputs uses in the
    first place via name_override). Returns the new folder path.
    """
    if not new_name or any(ch in new_name for ch in '<>:"/\\|?*'):
        raise ValueError(f'"{new_name}" is not a valid folder name.')

    new_folder = folder if new_name == folder.name else folder.parent / new_name
    if new_folder != folder:
        if new_folder.exists():
            raise FileExistsError(f'"{new_name}" already exists in {folder.parent}.')
        folder.rename(new_folder)

    prefix = f"{old_stem}."
    for path in list(new_folder.iterdir()):
        if path.is_file() and path.name.startswith(prefix):
            path.rename(new_folder / f"{new_name}{path.name[len(old_stem):]}")

    return new_folder
