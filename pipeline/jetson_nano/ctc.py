"""Greedy CTC collapse and the F5 decoding filter, in pure Python.

``ocr.ctc_decode`` takes the recognizer's Softmax output, picks the arg-max class and its
probability for every time step, and hands those to ``decode_tokens``. Keeping this step
free of NumPy/ONNX lets the F5 rules be unit-tested on any Python 3.8+ interpreter.

F5 = (1) drop Latin letters after decoding, (2) keep a character only when its *original*
(non-renormalized) Softmax probability is at least 0.65. Above 0.5 a class is necessarily
the unique arg-max, so English classes act as a reject buffer: a pure-English crop leaves
almost no probability on Hangul classes and is discarded instead of being hallucinated
into Korean.
"""

import struct
import unicodedata

# The recognizer emits float32 probabilities, so compare against 0.65 rounded to float32.
F5_THRESHOLD = struct.unpack("<f", struct.pack("<f", 0.65))[0]


def decode_tokens(indices, scores, characters, ocr_filter="baseline"):
    """Collapse per-time-step arg-max ``indices`` (blank = 0) into text.

    Returns ``(text, confidence)`` where confidence is the mean probability of the kept
    non-space characters. With ``ocr_filter="f5"`` a result without any Hangul is ``("", 0.0)``.
    """
    if ocr_filter not in ("baseline", "f5"):
        raise ValueError("ocr_filter must be baseline or f5")
    text, kept, previous = [], [], -1
    for index, score in zip(indices, scores):
        if index != 0 and index != previous:
            char = characters[int(index)]
            # A Softmax class above 0.65 is already the unique top class.
            # Retain its original probability without renormalizing after exclusion.
            if ocr_filter == "baseline":
                text.append(char)
                kept.append(float(score))
            elif score >= F5_THRESHOLD:
                if char == " ":
                    text.append(char)
                elif not (char.isascii() and char.isalpha()):
                    text.append(char)
                    kept.append(float(score))
        previous = index
    decoded = unicodedata.normalize("NFC", "".join(text))
    if ocr_filter == "f5":
        decoded = " ".join(decoded.split())
        if not any(unicodedata.name(c, "").startswith("HANGUL") for c in decoded):
            return "", 0.0
    return decoded, (sum(kept) / len(kept) if kept else 0.0)
