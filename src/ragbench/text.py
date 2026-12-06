"""Text helpers shared by tokenizers, rerankers and answer evaluators."""

import unicodedata


def fold_case(text: str) -> str:
    """NFKC-normalize and case-fold ``text``.

    ``casefold()`` turns the Turkish dotted capital ``İ`` into ``i`` followed by
    U+0307 (combining dot above). That dot is not a word character, so it would
    split ``İstanbul`` into ``i`` and ``stanbul``; it is dropped here so that
    ``İSTANBUL`` equals ``istanbul``.

    The dotless ``ı`` (what Turkish lowercasing makes of ``I``) is folded to
    ``i`` as well, so ``ısparta`` equals ``ISPARTA``. The price is that words
    differing only in ``ı``/``i`` are no longer told apart.
    """
    folded = unicodedata.normalize("NFKC", text).casefold().replace("i̇", "i")
    return folded.replace("ı", "i")
