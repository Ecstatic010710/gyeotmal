"""Standalone Korean->English translation on Jetson Nano and Orin Nano."""

import json
from pathlib import Path
import time
from types import SimpleNamespace

OPUS = "Helsinki-NLP/opus-mt-tc-big-ko-en"


def create_translator(config):
    device = config.get("device", "cuda" if config.get("precision") == "fp16" else "cpu")
    precision = config.get("precision", "fp16" if device.startswith("cuda") else "int8")
    if config.get("model", "opus") != "opus":
        raise ValueError("Standalone translation requires OPUS-MT")
    if device not in ("cpu", "cuda", "cuda:0"):
        raise ValueError("Expected device cpu, cuda or cuda:0")
    if precision == "int8":
        if device != "cpu":
            raise ValueError("The INT8 bundle requires OPUS-MT on CPU")
        return LocalTranslator(config["translation_model_dir"], threads=config.get("threads", 4),
                               beam_size=config.get("beam_size", 2),
                               repetition_penalty=config.get("repetition_penalty", 1.0))
    return TorchTranslator(device, precision,
                           config.get("beam_size", 2), config.get("repetition_penalty", 1.0))


class TorchTranslator:
    def __init__(self, device, precision, beam_size, repetition_penalty):
        from server.translation import TranslationEngine
        self.engine = TranslationEngine(SimpleNamespace(
            translator=OPUS, translation_device=device, translation_precision=precision,
            local_files_only=True, beam_size=beam_size, repetition_penalty=repetition_penalty,
        ))

    def translate(self, source_text):
        text = (source_text or "").strip()
        if not text or len(text) > 2000:
            raise ValueError("Recognized text must be non-empty and at most 2000 characters")
        result = self.engine.translate(text)
        result.update(backend="pytorch", model=OPUS, device=self.engine.device,
                      precision=self.engine.precision, beam_size=self.engine.beam_size,
                      repetition_penalty=self.engine.repetition_penalty, source_language="ko",
                      target_language="en", cached=False, mock=False)
        result["timings_ms"]["total"] = result["timings_ms"]["translation"]
        return result


class LocalTranslator:
    def __init__(self, model_dir, threads=2, beam_size=2, max_input_tokens=512, max_decoding_length=128,
                 repetition_penalty=1.0):
        import ctranslate2
        import sentencepiece as spm

        self.repetition_penalty = repetition_penalty
        model_dir = Path(model_dir)
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                "Missing Nano translation manifest at {}. Run scripts/prepare_nano_translation.py first.".format(
                    manifest_path
                )
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_info = manifest.get("model", {})
        self.model_name = model_info.get("name", "Helsinki-NLP/opus-mt-tc-big-ko-en")
        self.eos_token_id = int(model_info.get("eos_token_id", 2))
        self.threads = max(1, min(int(threads), 4))
        self.beam_size = max(1, min(int(beam_size), 4))
        self.max_input_tokens = max(16, min(int(max_input_tokens), 512))
        self.max_decoding_length = max(16, min(int(max_decoding_length), 256))

        self.vocab = json.loads((model_dir / "shared_vocabulary.json").read_text(encoding="utf-8"))
        self.source_spm = spm.SentencePieceProcessor(model_file=str(model_dir / "source.spm"))
        self.target_spm = spm.SentencePieceProcessor(model_file=str(model_dir / "target.spm"))
        if self.source_spm.GetPieceSize() > len(self.vocab):
            raise ValueError("Source SentencePiece vocabulary exceeds CTranslate2 shared vocabulary size")

        self.translator = ctranslate2.Translator(
            str(model_dir),
            device="cpu",
            compute_type="auto",
            intra_threads=self.threads,
            inter_threads=1,
        )
        self._last_source = None
        self._last_translated = None

    def translate(self, source_text, use_cache=True):
        text = (source_text or "").strip()
        if not text or len(text) > 2000:
            raise ValueError("Recognized text must be non-empty and at most 2000 characters")

        if use_cache and text == self._last_source and self._last_translated:
            return {
                "source_text": text,
                "translated_text": self._last_translated,
                "source_language": "ko",
                "target_language": "en",
                "backend": "nano_ctranslate2_int8",
                "model": self.model_name,
                "beam_size": self.beam_size,
                "cached": True,
                "mock": False,
                "timings_ms": {"translation": 0.0, "total": 0.0},
            }

        started = time.perf_counter()
        source_ids = self.source_spm.EncodeAsIds(text)[: self.max_input_tokens - 1]
        source_ids.append(self.eos_token_id)
        input_tokens = [self.vocab[idx] for idx in source_ids]

        results = self.translator.translate_batch(
            [input_tokens],
            beam_size=self.beam_size,
            max_decoding_length=self.max_decoding_length,
            disable_unk=True,
            repetition_penalty=self.repetition_penalty,
        )
        if not results or not results[0].hypotheses:
            raise RuntimeError("Local translation returned no hypotheses")

        target_pieces = [
            piece for piece in results[0].hypotheses[0] if piece not in ("</s>", "<pad>", "<unk>")
        ]
        translated = self.target_spm.DecodePieces(target_pieces).strip()
        if not translated:
            raise RuntimeError("Local translation returned empty text for non-empty input")

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        self._last_source = text
        self._last_translated = translated
        return {
            "source_text": text,
            "translated_text": translated,
            "source_language": "ko",
            "target_language": "en",
            "backend": "nano_ctranslate2_int8",
            "model": self.model_name,
            "beam_size": self.beam_size,
            "cached": False,
            "mock": False,
            "timings_ms": {"translation": elapsed_ms, "total": elapsed_ms},
        }
