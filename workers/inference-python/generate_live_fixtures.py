"""Generate local synthetic speech fixtures for real-time audio route tests."""
import json
from pathlib import Path
import sys
import wave

from catalog import ARTIFACTS, ROOT, require_verified
from engine import enable_offline


def main():
    enable_offline()
    from piper_tts import PiperVoice
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "benchmarks" / "local" / "live-fixtures"
    target.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads((ROOT / "tests" / "inference" / "live-fixtures.json").read_text(encoding="utf-8"))
    for fixture in fixtures:
        path = target / f"{fixture['id']}.wav"
        if not path.exists():
            voice_model = next(require_verified(ARTIFACTS, f"tts-{fixture['language']}").glob("*.onnx"))
            voice = PiperVoice.load(voice_model)
            with wave.open(str(path), "wb") as wav:
                voice.synthesize_wav(fixture["text"], wav)
        with wave.open(str(path), "rb") as wav:
            print(f"{path}: {wav.getnframes() / wav.getframerate():.2f} seconds")


if __name__ == "__main__":
    main()
