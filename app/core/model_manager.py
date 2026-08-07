"""Resolves a model name/settings into a loaded, cached faster_whisper.WhisperModel.

Loading a large-v3 class model can take a while, so the manager keeps the
most recently loaded model in memory and only reloads when the requested
model name or compute settings actually change (e.g. switching files in a
batch never triggers a reload).

For most models this app ships with, `resolve_model_id` returns an id
that's already in CTranslate2 format, so the direct load path is all that's
normally exercised. The conversion fallback handles the rest: "large-v3-urdu-full"
(see model_registry.py) deliberately resolves to an unconverted transformers
checkpoint so it always gets freshly converted at the caller's own
compute_type, and a user can also point Settings at any arbitrary,
unconverted Hugging Face transformers repo. Either way this path only
imports `ctranslate2`'s converter (and, transitively, `transformers`/`torch`)
when actually needed.
"""

from __future__ import annotations

import logging
import threading

from faster_whisper import WhisperModel

from app.core.model_registry import resolve_model_id
from app.core.paths import model_cache_dir

_LOGGER = logging.getLogger("urdu_bayan_transcriber.model_manager")


class ModelLoadError(RuntimeError):
    """Raised when a model cannot be loaded or converted."""


class ModelManager:
    """Thread-safe cache of a single loaded WhisperModel."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cached_key: tuple[str, str, int, str] | None = None
        self._cached_model: WhisperModel | None = None

    def get_model(self, model_name: str, compute_type: str, threads: int, device: str = "cpu") -> WhisperModel:
        key = (model_name, compute_type, threads, device)
        with self._lock:
            if self._cached_model is not None and self._cached_key == key:
                return self._cached_model

            model = self._load(model_name, compute_type, threads, device)
            self._cached_model = model
            self._cached_key = key
            return model

    def _load(self, model_name: str, compute_type: str, threads: int, device: str) -> WhisperModel:
        repo_id = resolve_model_id(model_name)
        try:
            _LOGGER.info(
                "Loading model %r (device=%s, compute_type=%s, threads=%d)", repo_id, device, compute_type, threads
            )
            return WhisperModel(
                repo_id,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
                download_root=str(model_cache_dir()),
            )
        except Exception as direct_load_error:  # noqa: BLE001 - broad: many failure modes mean "not CT2"
            _LOGGER.warning(
                "Direct load of %r failed (%s); attempting on-the-fly CTranslate2 conversion",
                repo_id,
                direct_load_error,
            )
            try:
                converted_dir = self._convert_transformers_model(repo_id, compute_type)
            except Exception as conversion_error:  # noqa: BLE001
                # Both error messages matter here: the fallback failing (e.g.
                # a missing optional dependency) is often a completely
                # different problem than why the direct load failed (e.g. no
                # network, out of memory, a bad repo id) - showing only one
                # would send the user chasing the wrong cause.
                raise ModelLoadError(
                    f"Could not load model '{repo_id}'.\n"
                    f"Direct load failed: {direct_load_error}\n"
                    f"Fallback CTranslate2 conversion also failed: {conversion_error}"
                ) from conversion_error

            return WhisperModel(
                str(converted_dir),
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
            )

    @staticmethod
    def _convert_transformers_model(repo_id: str, compute_type: str):
        """Convert a HF transformers Whisper checkpoint to a local CTranslate2 model.

        Converts at `compute_type` (CTranslate2's quantization vocabulary -
        "int8"/"float16"/"float32" - matches Settings.compute_type exactly),
        so a GPU run with the Best preset gets a real float16 model rather
        than float16 compute layered on top of someone else's int8 weights.
        Cached per (repo, quantization) since the same repo may be loaded at
        different precisions across devices/presets.
        """
        from ctranslate2.converters import TransformersConverter  # lazy: optional heavy deps

        safe_name = repo_id.replace("/", "__")
        output_dir = model_cache_dir() / f"{safe_name}-ct2-{compute_type}"
        if output_dir.exists() and any(output_dir.iterdir()):
            return output_dir

        _LOGGER.info(
            "Converting %r to CTranslate2 (%s) at %s (one-time, may take a while)", repo_id, compute_type, output_dir
        )
        # preprocessor_config.json carries the feature extractor's mel-bin count
        # (128 for large-v3 architectures, 80 for older ones) - without it,
        # faster_whisper silently defaults to 80, which mismatches a real
        # large-v3 model's encoder and fails every transcription with a
        # "Invalid input features shape" error. tokenizer.json is deliberately
        # NOT requested here: fine-tuned Whisper checkpoints on the Hub often
        # ship only the slow (vocab.json/merges.txt) tokenizer, not a fast
        # tokenizer.json, and copy_files errors out entirely if a requested
        # file doesn't exist in the source repo.
        converter = TransformersConverter(repo_id, copy_files=["preprocessor_config.json", "tokenizer_config.json"])
        converter.convert(str(output_dir), quantization=compute_type)

        tokenizer_path = output_dir / "tokenizer.json"
        if not tokenizer_path.exists():
            # Confirmed by direct reproduction: faster_whisper's own fallback
            # here (openai/whisper-tiny's tokenizer, hardcoded in its
            # WhisperModel.__init__) is NOT safe for a large-v3 architecture -
            # v3 changed the multilingual vocabulary from earlier Whisper
            # sizes, so the wrong tokenizer maps the <|ur|>/<|transcribe|>
            # prompt tokens to the wrong ids and the model decodes complete
            # garbage (observed: fluent English or romanized-Latin output
            # instead of Urdu script, despite task="transcribe"/language="ur"
            # being passed correctly). Every model this app supports is a
            # large-v3-family checkpoint, so openai/whisper-large-v3's own
            # tokenizer is the correct fallback, not whisper-tiny's.
            import shutil

            from huggingface_hub import hf_hub_download

            output_dir.mkdir(parents=True, exist_ok=True)
            fallback_tokenizer = hf_hub_download("openai/whisper-large-v3", "tokenizer.json")
            shutil.copy(fallback_tokenizer, tokenizer_path)

        return output_dir
