"""Speak a list of sentences with Kokoro-82M, one WAV file per sentence.

Runs inside an environment that has `kokoro` installed (by default the
existing ../duplex/.venv-tts); it is called by common.py as a subprocess, so
this repo's own environments need no TTS packages.

    python tts_worker.py jobs.json
jobs.json: {"voice": "af_heart", "speed": 0.9,
            "items": [{"text": "...", "out": "/abs/path.wav"}, ...]}
"""
import json
import sys

import numpy as np
import soundfile as sf
from kokoro import KPipeline

SR = 24000


def main() -> None:
    job = json.load(open(sys.argv[1]))
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    for it in job["items"]:
        parts = [r.audio.numpy() for r in pipe(it["text"], voice=job["voice"], speed=job["speed"])]
        audio = np.concatenate(parts) if parts else np.zeros(SR // 4, dtype=np.float32)
        sf.write(it["out"], audio, SR)
        print(json.dumps({"out": it["out"], "seconds": len(audio) / SR}), flush=True)


if __name__ == "__main__":
    main()
