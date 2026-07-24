import dataclasses
from pathlib import Path

import orjson

from app.core.exporters.json_exporter import export_json, load_json
from app.core.exporters.output_layout import _output_folder_name, write_all_outputs
from app.core.exporters.raw_txt_exporter import export_raw_txt
from app.core.exporters.txt_exporter import export_formatted_txt
from tests.conftest import make_result, make_segment


def test_raw_export_is_verbatim(tmp_path, sample_params):
    seg = make_segment(text="یہ ٹیسٹ ہے")
    result = make_result((seg,), sample_params)
    out = tmp_path / "raw.txt"
    export_raw_txt(result, out)
    assert out.read_text(encoding="utf-8") == "یہ ٹیسٹ ہے"


def test_correction_never_touches_raw_export(tmp_path, sample_params):
    """The one guarantee the whole app is built around: raw.txt is
    permanently the original model output, even after a manual correction."""
    seg = make_segment(text="غلط لفظ", corrected_text="صحیح لفظ")
    result = make_result((seg,), sample_params)

    raw_path = tmp_path / "raw.txt"
    formatted_path = tmp_path / "formatted.txt"
    export_raw_txt(result, raw_path)
    export_formatted_txt(result, formatted_path)

    assert raw_path.read_text(encoding="utf-8") == "غلط لفظ"
    assert formatted_path.read_text(encoding="utf-8") == "صحیح لفظ"


def test_json_round_trip_preserves_original_and_corrected_text(tmp_path, sample_params):
    seg = make_segment(text="غلط لفظ", corrected_text="صحیح لفظ")
    result = make_result((seg,), sample_params)

    json_path = tmp_path / "r.json"
    export_json(result, json_path)
    loaded = load_json(json_path)

    assert loaded.segments[0].text == "غلط لفظ"
    assert loaded.segments[0].corrected_text == "صحیح لفظ"


def test_json_round_trip_preserves_hallucination_flag(tmp_path, sample_params):
    seg = make_segment(text="گلگے گلگے گلگے", hallucination_pattern="گلگے")
    result = make_result((seg,), sample_params)

    json_path = tmp_path / "r.json"
    export_json(result, json_path)
    loaded = load_json(json_path)

    assert loaded.segments[0].hallucination_pattern == "گلگے"


def test_load_json_backfills_device_for_pre_existing_real_transcripts(tmp_path, sample_params):
    """Every transcript JSON already on disk from real batches run before
    this feature existed has no "device" key in its params object at all -
    load_json must still open them (as "cpu", which is factually what
    produced them), not raise. See app.core.models.TranscriptionParams.
    """
    seg = make_segment(text="پرانی فائل")
    result = make_result((seg,), sample_params)
    json_path = tmp_path / "old.json"
    export_json(result, json_path)

    # Simulate a pre-feature export by stripping "device" out of the params
    # object, exactly as every real file on disk predates it.
    raw = orjson.loads(json_path.read_bytes())
    del raw["params"]["device"]
    json_path.write_bytes(orjson.dumps(raw))

    loaded = load_json(json_path)
    assert loaded.params.device == "cpu"
    assert loaded.segments[0].text == "پرانی فائل"


def test_load_json_backfills_hotwords_for_pre_existing_real_transcripts(tmp_path, sample_params):
    """Same regression as the device backfill test above, for the newer
    `hotwords` field - every real transcript on disk predates it too."""
    seg = make_segment(text="پرانی فائل")
    result = make_result((seg,), sample_params)
    json_path = tmp_path / "old2.json"
    export_json(result, json_path)

    raw = orjson.loads(json_path.read_bytes())
    del raw["params"]["hotwords"]
    json_path.write_bytes(orjson.dumps(raw))

    loaded = load_json(json_path)
    assert loaded.params.hotwords is None


def test_all_eight_formats_are_written(tmp_path, sample_params):
    seg = make_segment()
    result = make_result((seg,), sample_params, source_path=str(tmp_path / "Bayan Test.mp3"))
    folder = write_all_outputs(result, tmp_path / "out")

    expected = {
        "Bayan Test.txt", "Bayan Test.formatted.txt", "Bayan Test.timestamps.txt",
        "Bayan Test.srt", "Bayan Test.vtt", "Bayan Test.tsv", "Bayan Test.json", "Bayan Test.docx",
    }
    actual = {p.name for p in folder.iterdir()}
    assert expected == actual


# --- output folder naming collision (the real bug found auditing the
# real Itikaf 2023 batch: every night's bayan was literally named
# "Bayan.mp3", and the old naming silently overwrote each previous
# transcript with the next one's) ---

def test_output_folder_name_disambiguates_by_parent_folder():
    p1 = Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\21st Shab\Bayan.mp3")
    p2 = Path(r"E:\KHANQAH\AITIKAAF BAYANAT\Itikaf 2023\22nd Shab\Bayan.mp3")
    assert _output_folder_name(p1) == "21st Shab - Bayan"
    assert _output_folder_name(p2) == "22nd Shab - Bayan"
    assert _output_folder_name(p1) != _output_folder_name(p2)


def test_two_same_named_files_never_collide_on_disk(tmp_path, sample_params):
    p1 = tmp_path / "21st Shab" / "Bayan.mp3"
    p2 = tmp_path / "22nd Shab" / "Bayan.mp3"
    p1.parent.mkdir(parents=True)
    p2.parent.mkdir(parents=True)
    p1.touch()
    p2.touch()

    result1 = make_result((make_segment(text="pehli file"),), sample_params, source_path=str(p1))
    result2 = make_result((make_segment(text="doosri file"),), sample_params, source_path=str(p2))

    out_root = tmp_path / "output"
    folder1 = write_all_outputs(result1, out_root)
    folder2 = write_all_outputs(result2, out_root)

    assert folder1 != folder2
    assert (folder1 / "Bayan.txt").read_text(encoding="utf-8") == "pehli file"
    assert (folder2 / "Bayan.txt").read_text(encoding="utf-8") == "doosri file"


def test_rerunning_the_same_file_reuses_its_own_folder(tmp_path, sample_params):
    """A second pass on the *same* source file (e.g. after a correction/
    re-transcribe) should overwrite its own folder, not get shunted into
    a "(2)" folder as if it were a different file."""
    p = tmp_path / "21st Shab" / "Bayan.mp3"
    p.parent.mkdir(parents=True)
    p.touch()

    result_v1 = make_result((make_segment(text="version one"),), sample_params, source_path=str(p))
    result_v2 = make_result((make_segment(text="version two"),), sample_params, source_path=str(p))

    out_root = tmp_path / "output"
    folder1 = write_all_outputs(result_v1, out_root)
    folder2 = write_all_outputs(result_v2, out_root)

    assert folder1 == folder2
    assert (folder2 / "Bayan.txt").read_text(encoding="utf-8") == "version two"
