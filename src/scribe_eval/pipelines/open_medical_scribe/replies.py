"""Read Open Medical Scribe's answers, and reject those no model wrote.

Open Medical Scribe falls back quietly when a provider gives it nothing usable: it
returns a placeholder transcript, passes non-JSON model output through raw, or
builds a SOAP note from transcript sentences that contain keywords. A scored
fallback would look like the scribe's work, so the pipeline fails the sample
instead and keeps the answer in the sample's output directory.
"""

import re

# The providers the pipeline configures; anything else, `mock` included, fails.
TRANSCRIPTION_PROVIDER = "whisper.cpp"
NOTE_PROVIDER = "openai"

# Written by its whisper.cpp provider when the command prints nothing.
_EMPTY_TRANSCRIPTION = "[local transcription command produced empty output]"
# Added by its OpenAI provider when the model's answer isn't JSON.
_NON_JSON_WARNING = "OpenAI returned non-JSON content; passed through raw text."

# Its keyword SOAP formatter, `src/services/soapFormatter.js`: each section holds the
# transcript's sentences that contain one of its keywords, or a fixed sentence.
_SOAP_KEYWORDS = {
    "S": ("reports", "complains", "states", "history"),
    "O": ("exam", "vitals", "notable", "positive", "negative"),
    "A": ("assessment", "diagnosis", "consistent with", "likely"),
    "P": ("start", "prescribe", "return", "follow", "plan"),
}
_SOAP_PLACEHOLDERS = {
    "S": "Patient-reported history documented in transcript.",
    "O": "Objective findings to be confirmed by clinician.",
    "A": "Assessment pending clinician review.",
    "P": "Plan pending clinician confirmation.",
}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class RejectedOutput(ValueError):
    """An answer that holds a placeholder or a fallback instead of model output."""


def keyword_soap_note(transcript: str) -> str:
    """Rebuild the note Open Medical Scribe's keyword formatter makes.

    It replaces a SOAP note when the model returns no `noteText`.

    Args:
        transcript: The transcript the server used, whitespace already collapsed.

    Returns:
        The formatter's note, four lines prefixed `S:`, `O:`, `A:`, and `P:`.
    """
    sentences = [part.strip() for part in _SENTENCE_END.split(transcript)]
    sentences = [sentence for sentence in sentences if sentence]
    lines = []
    for label, keywords in _SOAP_KEYWORDS.items():
        matches = [
            sentence
            for sentence in sentences
            if any(keyword in sentence.lower() for keyword in keywords)
        ]
        lines.append(f"{label}: {' '.join(matches) or _SOAP_PLACEHOLDERS[label]}")
    return "\n".join(lines)


def transcript_from(reply: dict) -> str:
    """Take the transcript from a `/v1/transcribe` answer.

    Raises:
        RejectedOutput: If another provider answered, or whisper.cpp printed
            nothing.
    """
    provider = reply.get("provider")
    if provider != TRANSCRIPTION_PROVIDER:
        raise RejectedOutput(
            f"Transcribed by {provider!r}, not {TRANSCRIPTION_PROVIDER!r}."
        )
    transcript = str(reply.get("transcript") or "").strip()
    if not transcript or transcript == _EMPTY_TRANSCRIPTION:
        raise RejectedOutput("whisper.cpp produced no transcript.")
    return transcript


def note_from(reply: dict, *, note_style: str) -> str:
    """Take the note from a `/v1/encounters/scribe` answer.

    Args:
        reply: The answer, with `noteDraft`, `providers`, `warnings`, and the
            `transcript` the server used.
        note_style: The note style requested; only `soap` has a keyword fallback.

    Raises:
        RejectedOutput: If another provider answered, the note is empty, the
            model's answer wasn't JSON, or the note is the keyword fallback.
    """
    provider = reply.get("providers", {}).get("note")
    if provider != NOTE_PROVIDER:
        raise RejectedOutput(f"Note written by {provider!r}, not {NOTE_PROVIDER!r}.")
    note = str(reply.get("noteDraft") or "")
    if not note.strip():
        raise RejectedOutput("The note is empty.")
    if _NON_JSON_WARNING in reply.get("warnings", []):
        raise RejectedOutput(
            "The note model's answer wasn't JSON, so Open Medical Scribe passed it "
            "through raw; it was probably cut off."
        )
    transcript = str(reply.get("transcript") or "")
    if note_style == "soap" and note == keyword_soap_note(transcript):
        raise RejectedOutput(
            "The note model returned no noteText, so Open Medical Scribe built its "
            "keyword SOAP note from the transcript."
        )
    return note
