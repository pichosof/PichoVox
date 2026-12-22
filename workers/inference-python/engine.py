"""Offline, persistent file inference; no implicit model downloads."""
import io
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
import wave

from catalog import require_verified

SAMPLE_RATE = 16000
MAX_SECONDS = 300
MAX_FILE_BYTES = 128 * 1024 * 1024
DLL_HANDLES = []


def startup_status(message):
    # stdout is reserved for JSON/binary protocol, including during warmup.
    print(f"PICHO_STATUS {message}", file=sys.stderr, flush=True)


def enable_offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

    def reject_network(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
            raise RuntimeError("Network access is disabled in the inference worker.")

    sys.addaudithook(reject_network)


def configure_cuda_libraries():
    if os.name != "nt":
        return
    nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for directory in nvidia.glob("*/bin"):
        DLL_HANDLES.append(os.add_dll_directory(str(directory)))
        os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")


def local_wav(value):
    if not isinstance(value, str) or not value or value.startswith(("\\\\", "//")):
        raise ValueError("A local WAV path is required.")
    path = Path(value).resolve()
    if path.suffix.lower() != ".wav":
        raise ValueError("Only WAV files are accepted.")
    return path


def validate_input(path):
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError("Input WAV is missing or exceeds 128 MiB.")
    with wave.open(str(path), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
        if not 0 < duration <= MAX_SECONDS or wav.getnchannels() not in (1, 2):
            raise ValueError("Input must be mono/stereo PCM WAV, 0–300 seconds.")
        if wav.getsampwidth() not in (1, 2, 3, 4) or not 8000 <= wav.getframerate() <= 192000:
            raise ValueError("Unsupported WAV PCM format.")
    return duration


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 3)


def translation_units(segments):
    # Marian is trained primarily on sentence pairs; feeding several sentences at
    # once can cause premature end-of-sequence and omit subsequent instructions.
    text = " ".join(segments).strip()
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]


class LocalInference:
    def __init__(self, root, model="small", device="auto", compute_type="auto", *, profile="balanced"):
        if model not in ("tiny", "base", "small", "nemotron") or device not in ("auto", "cpu", "cuda"):
            raise ValueError("Unsupported model or device configuration.")
        if profile == "speculative" and model != "nemotron":
            raise ValueError("The speculative profile requires Nemotron.")
        if compute_type not in ("auto", "int8", "int8_float16", "float16", "float32"):
            raise ValueError("Unsupported compute type.")

        # Verify before loading any model. VAD is the bundled Silero ONNX in Faster Whisper.
        paths = {}
        native = model == "nemotron"
        model_ids = (() if native else (f"asr-{model}",)) + ("mt-pt-en", "mt-en-pt", "tts-pt", "tts-en")
        for index, model_id in enumerate(model_ids, 1):
            startup_status(f"Verificando modelo {index}/{len(model_ids)}: {model_id}...")
            paths[model_id] = require_verified(root, model_id)
        startup_status("Carregando bibliotecas de inferência...")
        configure_cuda_libraries()
        import ctranslate2
        from faster_whisper import WhisperModel
        import numpy as np
        from piper_tts import PiperVoice
        from transformers import MarianTokenizer

        self.model = model
        self.requested_device = device
        self.fallback_reason = None
        self.reviewer = None
        self.review_lock = threading.Lock()
        if native:
            from nemo import Nemo
            startup_status(f"Verificando e aquecendo Nemotron 3.5 via Rust e NeMo-Speech.cpp ({device})...")
            start = time.perf_counter()
            self.asr = Nemo(root, device)
            self.device, self.compute_type = self.asr.device, "q8_0"
            self.fallback_reason = self.asr.fallback
            if profile != "turbo" and self.device == "cuda" and (root / "asr-small/verified.json").is_file():
                startup_status("Preparando Whisper Small para conferir trechos sensíveis...")
                path = require_verified(root, "asr-small")
                try:
                    self.reviewer, *_ = self._load_asr(WhisperModel, ctranslate2, np, path, "cuda", "auto")
                except (RuntimeError, ValueError, OSError) as error:
                    startup_status("Conferência opcional indisponível. Seguindo com Nemotron.")
                    self.fallback_reason = str(error)
            self.asr_load_ms = elapsed(start)
        else:
            startup_status(f"Carregando e aquecendo Whisper {model} ({device})...")
            self.asr, self.device, self.compute_type, self.asr_load_ms = self._load_asr(
                WhisperModel, ctranslate2, np, paths[f"asr-{model}"], device, compute_type)
        startup_status(f"Reconhecimento pronto em {self.device.upper()} ({self.compute_type}). Carregando tradução...")
        start = time.perf_counter()
        self.translators = {}
        self.tokenizers = {}
        for direction in ("pt-en", "en-pt"):
            folder = paths[f"mt-{direction}"]
            self.translators[direction] = ctranslate2.Translator(str(folder / "ct2"), device="cpu",
                                                                compute_type="int8", intra_threads=2 if native else 4)
            self.tokenizers[direction] = MarianTokenizer.from_pretrained(str(folder / "source"),
                                                                         local_files_only=True)
        self.mt_load_ms = elapsed(start)
        startup_status("Carregando as vozes Piper...")
        start = time.perf_counter()
        self.voices = {lang: PiperVoice.load(next(paths[f"tts-{lang}"].glob("*.onnx")), use_cuda=False)
                       for lang in ("en", "pt")}
        self.tts_load_ms = elapsed(start)
        startup_status("Aquecendo tradução e síntese...")
        start = time.perf_counter()
        self._translate("Good morning.", "en-pt")
        self._translate("Bom dia.", "pt-en")
        for lang, text in (("pt", "Bom dia."), ("en", "Good morning.")):
            with wave.open(io.BytesIO(), "wb") as wav:
                self.voices[lang].synthesize_wav(text, wav)
        self.warmup_ms = elapsed(start)
        startup_status("Modelos prontos.")

    def _load_asr(self, model_type, ct2, np, path, requested, compute):
        def load(device, precision):
            if precision not in ct2.get_supported_compute_types(device):
                raise ValueError(f"{precision} is not supported on {device}.")
            start = time.perf_counter()
            model = model_type(str(path), device=device, compute_type=precision, cpu_threads=4,
                               num_workers=1, local_files_only=True)
            segments, _ = model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en",
                                          beam_size=1, vad_filter=False, condition_on_previous_text=False)
            list(segments)  # Force execution; CUDA errors may appear only at first inference.
            return model, device, precision, elapsed(start)

        if requested in ("auto", "cuda"):
            try:
                if ct2.get_cuda_device_count() < 1:
                    raise RuntimeError("No CUDA device detected.")
                return load("cuda", "int8_float16" if compute == "auto" else compute)
            except (RuntimeError, ValueError, OSError) as error:
                if requested == "cuda":
                    raise
                self.fallback_reason = str(error)
        cpu_compute = "int8" if compute == "auto" or requested == "auto" else compute
        return load("cpu", cpu_compute)

    def configuration(self):
        return {"model": self.model, "requestedDevice": self.requested_device, "device": self.device,
                **({"core": "rust", "sdk": "NeMo-Speech.cpp 0.3.1", "asrStepMs": 160,
                    "reviewer": "whisper-small" if self.reviewer is not None else None} if self.model == "nemotron" else {}),
                "computeType": self.compute_type, "fallbackReason": self.fallback_reason,
                "asrLoadAndWarmupMs": self.asr_load_ms, "mtLoadMs": self.mt_load_ms,
                "ttsLoadMs": self.tts_load_ms, "mtTtsWarmupMs": self.warmup_ms,
                "ttsSampleRates": {lang: voice.config.sample_rate for lang, voice in self.voices.items()}}

    def review(self, pcm, language):
        import numpy as np
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.
        with self.review_lock:
            segments, _ = self.reviewer.transcribe(samples, language=language, beam_size=2,
                vad_filter=False, condition_on_previous_text=False, without_timestamps=True,
                temperature=(0., 0.2), best_of=2)
            return translation_units([s.text for s in segments if s.text.strip()])

    def translate_tokens(self, text, direction, prefix=()):
        tokenizer = self.tokenizers[direction]
        if direction == "en-pt":
            text = ">>pob<< " + text
        tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
        if len(tokens) > 512:
            raise ValueError("Translation segment exceeds model input limit.")
        result = self.translators[direction].translate_batch([tokens], target_prefix=[list(prefix)] if prefix else None,
                                                             beam_size=2,
                                                             max_input_length=512, max_decoding_length=512)[0]
        translated = tuple(result.hypotheses[0])
        if prefix and translated[:len(prefix)] != prefix:
            raise RuntimeError("Marian changed a spoken translation prefix.")
        return translated

    def decode_tokens(self, tokens, direction):
        tokenizer = self.tokenizers[direction]
        return tokenizer.decode(tokenizer.convert_tokens_to_ids(list(tokens)), skip_special_tokens=True).strip()

    def _translate(self, text, direction):
        return self.decode_tokens(self.translate_tokens(text, direction), direction)

    def recognize_translate(self, audio, direction, mode="cascade", *, beam_size=2, fast_decoder=False):
        source, _ = direction.split("-")
        start = time.perf_counter()
        decoding = {"without_timestamps": True, "temperature": (0.0, 0.2), "best_of": 2} if fast_decoder else {}
        segments, _ = self.asr.transcribe(audio, language=source,
            task="translate" if mode == "whisper-translate" else "transcribe", beam_size=beam_size,
            vad_filter=False, condition_on_previous_text=False, **decoding)
        recognized = [segment.text.strip() for segment in segments if segment.text.strip()]
        asr_ms = elapsed(start)
        if not recognized:
            return None, "", asr_ms, 0.0
        start = time.perf_counter()
        translated = (" ".join(recognized) if mode == "whisper-translate" else
                      " ".join(self._translate(text, direction) for text in translation_units(recognized))).strip()
        if not translated:
            raise RuntimeError("No translation was produced.")
        return " ".join(recognized) if mode == "cascade" else None, translated, asr_ms, elapsed(start)

    def synthesize_pcm(self, text, target, length_scale=None):
        import numpy as np
        from piper_tts import SynthesisConfig

        storage = io.BytesIO()
        with wave.open(storage, "wb") as wav:
            config = None if length_scale is None else SynthesisConfig(length_scale=length_scale)
            self.voices[target].synthesize_wav(text, wav, syn_config=config)
        storage.seek(0)
        with wave.open(storage, "rb") as wav:
            if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                raise ValueError("Synthesizer did not produce mono PCM16.")
            pcm = wav.readframes(wav.getnframes())
            sample_rate = wav.getframerate()
        if not pcm:
            raise RuntimeError("Synthesizer produced no audio.")
        peak = float(np.max(np.abs(np.frombuffer(pcm, dtype="<i2").astype(np.float32))) / 32768)
        if peak == 0:
            raise RuntimeError("Synthesizer produced silence.")
        return pcm, sample_rate, peak

    def translate_segment(self, audio, direction, length_scale=0.85, *, beam_size=2, fast_decoder=False):
        start = time.perf_counter()
        transcript, translation, asr_ms, mt_ms = self.recognize_translate(
            audio, direction, beam_size=beam_size, fast_decoder=fast_decoder)
        if not translation:
            return {"status": "no_speech", "asrMs": asr_ms, "totalMs": elapsed(start)}, b""
        tts_start = time.perf_counter()
        pcm, sample_rate, peak = self.synthesize_pcm(translation, direction.split("-")[1], length_scale)
        return {"status": "ok", "transcript": transcript, "translation": translation,
                "sampleRate": sample_rate, "outputSeconds": len(pcm) / (2 * sample_rate),
                "outputPeak": peak, "asrMs": asr_ms, "mtMs": mt_ms,
                "ttsMs": elapsed(tts_start), "totalMs": elapsed(start), "lengthScale": length_scale}, pcm

    def translate_file(self, input_path, output_path, direction, mode="cascade"):
        if self.model == "nemotron":
            raise ValueError("Use live, call or call-test for the streaming Nemotron model.")
        import numpy as np
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        if direction not in ("pt-en", "en-pt") or mode not in ("cascade", "whisper-translate"):
            raise ValueError("Invalid direction or translation mode.")
        if mode == "whisper-translate" and direction != "pt-en":
            raise ValueError("Whisper speech translation is only supported toward English.")
        _, target = direction.split("-")
        input_path, output_path = local_wav(input_path), local_wav(output_path)
        if input_path == output_path or output_path.exists():
            raise FileExistsError("Choose a new output WAV; existing files are preserved.")
        input_duration = validate_input(input_path)
        start_all = time.perf_counter()
        cpu_start = time.process_time()
        start = time.perf_counter()
        audio = decode_audio(str(input_path), sampling_rate=SAMPLE_RATE)
        decode_ms = elapsed(start)
        start = time.perf_counter()
        speech = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=500, speech_pad_ms=200))
        vad_ms = elapsed(start)
        if not speech:
            return {"status": "no_speech", "direction": direction, "mode": mode, "inputSeconds": input_duration,
                    "vadMs": vad_ms, "decodeMs": decode_ms, "totalMs": elapsed(start_all)}
        compact = np.concatenate([audio[part["start"]:part["end"]] for part in speech])
        transcript, translated, asr_ms, mt_ms = self.recognize_translate(compact, direction, mode)
        if not translated:
            return {"status": "no_speech", "direction": direction, "mode": mode, "inputSeconds": input_duration,
                    "vadMs": vad_ms, "decodeMs": decode_ms, "asrMs": asr_ms, "totalMs": elapsed(start_all)}

        start = time.perf_counter()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".wav", delete=False) as temp:
            temporary = Path(temp.name)
        try:
            pcm, sample_rate, output_peak = self.synthesize_pcm(translated, target)
            with wave.open(str(temporary), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(pcm)
            output_duration = validate_input(temporary)
            # Windows rename preserves any existing destination, including on FAT/exFAT.
            if os.name == "nt":
                os.rename(temporary, output_path)
            else:
                os.link(temporary, output_path)
        finally:
            temporary.unlink(missing_ok=True)
        tts_ms = elapsed(start)
        total_ms = elapsed(start_all)
        return {"status": "ok", "direction": direction, "mode": mode, "model": self.model,
                "device": self.device, "computeType": self.compute_type,
                "transcript": transcript, "translation": translated,
                "inputSeconds": input_duration, "speechSeconds": len(compact) / SAMPLE_RATE,
                "outputSeconds": output_duration, "outputPeak": round(output_peak, 6), "outputPath": str(output_path), "decodeMs": decode_ms,
                "vadMs": vad_ms, "asrMs": asr_ms, "mtMs": mt_ms, "ttsMs": tts_ms, "totalMs": total_ms,
                "cpuMs": round((time.process_time() - cpu_start) * 1000, 3),
                "realTimeFactor": round(total_ms / (input_duration * 1000), 4)}
