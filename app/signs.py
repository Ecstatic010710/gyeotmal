"""Decide whether two OCR results show the same sign. Standard library only."""

from difflib import SequenceMatcher


def same_sign(old, new):
    """Compare (source, english) pairs, tolerating small OCR differences between frames."""
    if old[1] == new[1]:
        return True
    a, b = ("".join(filter(str.isalnum, source)) for source, _ in (old, new))
    if [c for c in a if c.isdigit()] != [c for c in b if c.isdigit()]:
        return False  # "1번 출구" and "2번 출구" differ by one character but not in importance.
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.9
