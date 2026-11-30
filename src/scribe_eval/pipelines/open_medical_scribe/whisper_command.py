"""Transcribe audio from stdin with whisper.cpp's command-line tool.

Open Medical Scribe's `whisper.cpp` provider runs one shell command per request,
writes the audio to its stdin, and reads the transcript from its stdout. The
pipeline sets this script as that command: `python whisper_command.py WHISPER_CLI
[OPTIONS...]` runs `WHISPER_CLI OPTIONS... -f FILE` and passes its output and exit
code through.

whisper-cli can read stdin itself (`-f -`), but in a check that dropped the start
of the recording, and it printed nothing when run by the Node server. So the audio
goes to a temporary file first, as Open Medical Scribe's `scripts/whisper-local.sh`
does. The file is deleted when whisper-cli ends.

The server runs this script with scribe_eval's interpreter, so it imports only the
standard library.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Open Medical Scribe passes the upload's MIME type in this variable.
MIME_TYPE_VARIABLE = "AUDIO_MIME_TYPE"

# Formats whisper-cli decodes without ffmpeg; anything else is tried as WAV.
_SUFFIXES = {"mpeg": ".mp3", "mp3": ".mp3", "flac": ".flac", "ogg": ".ogg"}


def audio_suffix(mime_type: str) -> str:
    """Choose a file extension for whisper-cli from a MIME type, `.wav` by default."""
    lowered = mime_type.lower()
    for marker, suffix in _SUFFIXES.items():
        if marker in lowered:
            return suffix
    return ".wav"


def transcribe(command: list[str], audio: bytes, *, suffix: str) -> int:
    """Write the audio to a temporary file and run whisper-cli on it.

    whisper-cli inherits stdout and stderr, so its transcript reaches the caller
    unchanged.

    Args:
        command: whisper-cli and its options, without `-f`.
        audio: The recording's bytes.
        suffix: The temporary file's extension, which tells whisper-cli the format.

    Returns:
        whisper-cli's exit code.
    """
    with tempfile.TemporaryDirectory(prefix="whisper-") as directory:
        path = Path(directory) / f"audio{suffix}"
        path.write_bytes(audio)
        return subprocess.run([*command, "-f", str(path)], check=False).returncode


def main() -> int:
    """Read the audio from stdin and transcribe it with the command in argv.

    Returns:
        whisper-cli's exit code, or 2 for a missing command or empty input.
    """
    if len(sys.argv) < 2:
        print("Usage: whisper_command.py WHISPER_CLI [OPTIONS...]", file=sys.stderr)
        return 2
    audio = sys.stdin.buffer.read()
    if not audio:
        print("No audio on stdin.", file=sys.stderr)
        return 2
    suffix = audio_suffix(os.environ.get(MIME_TYPE_VARIABLE, "audio/wav"))
    return transcribe(sys.argv[1:], audio, suffix=suffix)


if __name__ == "__main__":
    sys.exit(main())
