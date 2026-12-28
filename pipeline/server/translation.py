"""Laptop-side translation. Importing this module never imports PaddleOCR."""

import math
import os
from pathlib import Path
import time


class TranslationEngine:
    def __init__(self, settings):
        model_root = Path(__file__).resolve().parents[1] / "models"
        os.environ.setdefault("HF_HOME", str(model_root / "huggingface"))
        if os.name == "nt":
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, __version__

        self.torch = torch
        self.device = settings.translation_device
        self.precision = settings.translation_precision or ("fp16" if self.device.startswith("cuda") else "fp32")
        if self.precision not in ("fp16", "fp32") or (self.precision == "fp16" and not self.device.startswith("cuda")):
            raise ValueError("Use CUDA for fp16, or select fp32 for CPU inference")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable. Check the NVIDIA runtime and CUDA PyTorch build.")
        self.beam_size = settings.beam_size
        self.repetition_penalty = settings.repetition_penalty
        if self.beam_size < 1 or not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise ValueError("beam_size and repetition_penalty must be positive")
        self.nllb = "nllb" in settings.translator.lower()
        options = {"src_lang": "kor_Hang", "tgt_lang": "eng_Latn"} if self.nllb else {}
        self.tokenizer = AutoTokenizer.from_pretrained(settings.translator, local_files_only=settings.local_files_only, **options)
        if settings.translator == "Helsinki-NLP/opus-mt-tc-big-ko-en":
            # Preserve the existing Colab source-SPM repair. decoder remains English.
            pad_id = self.tokenizer.pad_token_id
            self.tokenizer.encoder = {
                self.tokenizer.spm_source.IdToPiece(i): i
                for i in range(self.tokenizer.spm_source.GetPieceSize())
            }
            self.tokenizer.encoder["<pad>"] = pad_id
            self.tokenizer.current_encoder = self.tokenizer.encoder
        dtype = torch.float16 if self.precision == "fp16" else torch.float32
        dtype_key = "torch_dtype" if int(__version__.split(".")[0]) < 5 else "dtype"
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            settings.translator, local_files_only=settings.local_files_only, **{dtype_key: dtype}
        ).to(self.device).eval()

    def translate(self, source):
        self._sync()
        started = time.perf_counter()
        translated = ""
        if source.strip():
            inputs = self.tokenizer(
                source, return_tensors="pt", truncation=True, max_length=512,
            ).to(self.device)
            options = {"max_new_tokens": 128, "do_sample": False, "num_beams": self.beam_size,
                       "repetition_penalty": self.repetition_penalty}
            if self.nllb:
                options["forced_bos_token_id"] = self.tokenizer.convert_tokens_to_ids("eng_Latn")
            with self.torch.inference_mode():
                tokens = self.model.generate(**inputs, **options)
            translated = self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
            if not translated:
                raise RuntimeError("Translation returned empty text for non-empty input")
        self._sync()
        return {
            "source_text": source, "translated_text": translated,
            "timings_ms": {"translation": round((time.perf_counter() - started) * 1000, 2)},
        }

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)


class TranslationOnlyPipeline:
    def __init__(self, settings):
        self.engine = TranslationEngine(settings)

    def run_text(self, source):
        return self.engine.translate(source)
