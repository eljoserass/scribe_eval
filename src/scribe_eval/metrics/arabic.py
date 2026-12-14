"""Normalization of Egyptian Arabic transcripts with English code-switching.

The rules are those Future University in Egypt (FUE) proposes for WER and CER in its
feasibility test with IRYCIS, item 3 of `docs/08_decisions_to_agree_with_madrid.md`,
as `scripts/arabic_normalize.py` applies them at commit `3a33208`:
https://github.com/Mohamed19590/spanish-project/blob/3a332086751038ce3e7ede88014e98a08e966f0b/scripts/arabic_normalize.py

That repository states no licence, so this is a separate implementation of the same
rules, applied in this order:

1. Transcription tags `<UNSURE>`, `</UNSURE>`, `<UNIN/>`, and `<PII/>` become spaces.
2. Unicode NFKC, which maps Arabic presentation forms to their base letters.
3. Harakat, Quranic marks, superscript alef, and tatweel are removed.
4. Alef with hamza or madda, and alef wasla, become a bare alef; alef maqsura becomes
   yeh, and teh marbuta becomes heh.
5. Arabic-Indic and Extended Arabic-Indic digits become Western digits.
6. Text is lowercased, which affects the English words in Latin script.
7. Every other character that is neither a letter, a digit, nor whitespace becomes a
   space, except a decimal point between digits; whitespace is collapsed.

Numbers stay as digits, unlike other languages, where `num2words` spells them out.
"""

import re
import unicodedata

_TAGS = re.compile(r"</?UNSURE>|<UNIN\s*/>|<PII\s*/>", re.IGNORECASE)

# U+0610-U+061A: signs above or below letters, such as honorifics and Quranic marks.
# U+064B-U+065F: tanween, harakat, shadda, sukun, and other combining marks.
# U+0670: superscript alef. U+06D6-U+06ED: Quranic annotation signs. U+0640: tatweel.
_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")

_LETTERS_AND_DIGITS = str.maketrans(
    {
        "آ": "ا",  # alef with madda above
        "أ": "ا",  # alef with hamza above
        "إ": "ا",  # alef with hamza below
        "ٱ": "ا",  # alef wasla
        "ى": "ي",  # alef maqsura, to yeh
        "ة": "ه",  # teh marbuta, to heh
        **{chr(0x0660 + digit): str(digit) for digit in range(10)},
        **{chr(0x06F0 + digit): str(digit) for digit in range(10)},
    }
)

# A full stop or an Arabic decimal separator (U+066B) between digits.
_DECIMAL_POINT = re.compile(r"(?<=\d)[.٫](?=\d)")
# Anything but a letter, digit, or whitespace, and `_`; a decimal point stays.
_SEPARATOR = re.compile(r"(?!(?<=\d)\.(?=\d))[^\w\s]|_")


def normalize_arabic(text: str) -> str:
    """Prepare Arabic text, with English words in it, for WER and CER.

    Args:
        text: Transcript, reference or predicted.

    Returns:
        Words separated by single spaces.
    """
    text = _TAGS.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = _MARKS.sub("", text)
    text = text.translate(_LETTERS_AND_DIGITS).lower()
    text = _DECIMAL_POINT.sub(".", text)
    text = _SEPARATOR.sub(" ", text)
    return " ".join(text.split())
