"""מוריד את קטעי הדיבור מ-Azure Speech (Hila Dragon) ל-audio/raw/. קובץ שכבר קיים לא יורד שוב."""
import sys
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

from song import SUNG, VERSE_LINES

RAW = Path(__file__).resolve().parent.parent / "audio" / "raw"
VOICE = "he-IL-Hila:DragonLatestNeural"


def env(var):
    for line in (Path.home() / ".config/ai/azure.env").read_text().splitlines():
        if line.startswith(var + "="):
            return line.split("=", 1)[1].strip()


def fetch(text, path):
    if path.exists():
        return
    ssml = (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="he-IL">'
            f'<voice name="{VOICE}">{escape(text)}</voice></speak>')
    req = urllib.request.Request(
        f"https://{env('AZURE_AI_REGION')}.tts.speech.microsoft.com/cognitiveservices/v1",
        data=ssml.encode(),
        headers={"Ocp-Apim-Subscription-Key": env("AZURE_OPENAI_API_KEY"),
                 "Content-Type": "application/ssml+xml",
                 "X-Microsoft-OutputFormat": "riff-48khz-16bit-mono-pcm",
                 "User-Agent": "tts-client"})
    path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    print("ירד:", path.name)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for i, (_, _, spoken) in enumerate(VERSE_LINES):
        if not only or f"verse{i}" in only:
            fetch(spoken, RAW / f"verse{i}.wav")
    for key, word in SUNG.items():
        if not only or key in only:
            fetch(word + ".", RAW / f"w_{key}.wav")
