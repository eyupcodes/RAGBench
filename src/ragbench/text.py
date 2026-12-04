"""Text helpers shared by tokenizers, rerankers and answer evaluators."""

import unicodedata


def fold_case(text: str) -> str:
    """NFKC-normalize and case-fold ``text``.

    ``casefold()`` turns the Turkish dotted capital ``İ`` into ``i`` followed by
    U+0307 (combining dot above). That dot is not a word character, so it would
    split ``İstanbul`` into ``i`` and ``stanbul``; it is dropped here so that
    ``İSTANBUL`` equals ``istanbul``.
    """
    return unicodedata.normalize("NFKC", text).casefold().replace("i̇", "i")
