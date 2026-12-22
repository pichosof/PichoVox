"""Local JSON-lines v1 worker; stdout is reserved for protocol responses."""
import argparse
import json
import os
from pathlib import Path
import struct
import sys

from catalog import ARTIFACTS
from engine import LocalInference, enable_offline

VERSION = 1
MAX_REQUEST_BYTES = 65536
MAX_PAYLOAD_BYTES = 2097152


class Worker:
    def __init__(self, root, engine_factory=LocalInference):
        self.root = root
        self.engine_factory = engine_factory
        self.engine = None
        self.closed = False
        self.handshaken = False
        self.streams = {}

    def handle(self, request):
        request_id = request.get("id") if isinstance(request, dict) else None
        try:
            if not isinstance(request, dict) or not isinstance(request_id, str) or not request_id:
                raise ValueError("A nonempty request id is required.")
            if request.get("version") != VERSION:
                raise ValueError("Unsupported protocol version.")
            op = request.get("op")
            if op == "hello":
                self.handshaken = True
                result = {"protocol": VERSION, "workerPid": os.getpid(),
                          "capabilities": ["file-translation", "offline", "vad", "cpu-fallback", "binary-stream-v1"]}
            elif not self.handshaken:
                raise ValueError("Protocol handshake is required first.")
            elif op == "initialize":
                if self.engine is not None:
                    raise ValueError("Worker already initialized; start a new worker for another profile.")
                kwargs = {"profile": request["profile"]} if "profile" in request else {}
                self.engine = self.engine_factory(self.root, request.get("model", "small"), request.get("device", "auto"),
                                                  request.get("computeType", "auto"), **kwargs)
                result = self.engine.configuration()
            elif op == "translate":
                if self.engine is None:
                    raise ValueError("Worker must be initialized before translation.")
                result = self.engine.translate_file(request.get("input"), request.get("output"),
                                                    request.get("direction"), request.get("mode", "cascade"))
            elif op == "shutdown":
                self.closed = True
                result = {"closed": True}
            else:
                raise ValueError("Unknown worker operation.")
            return {"id": request_id, "version": VERSION, "ok": True, "result": result}
        except Exception as error:
            return {"id": request_id, "version": VERSION, "ok": False,
                    "error": {"type": type(error).__name__, "message": str(error)}}

    def handle_binary(self, request, payload):
        from streaming import StreamSession

        request_id = request.get("id") if isinstance(request, dict) else None
        try:
            if not isinstance(request, dict) or not isinstance(request_id, str) or not request_id:
                raise ValueError("A nonempty request id is required.")
            if request.get("version") != VERSION:
                raise ValueError("Unsupported protocol version.")
            operation = request.get("op")
            if not isinstance(operation, str) or not operation.startswith("stream-"):
                if payload:
                    raise ValueError("Unexpected binary payload.")
                return self.handle(request), b""
            if not self.handshaken or self.engine is None:
                raise ValueError("Initialize the worker before opening streams.")
            session = request.get("session")
            if not isinstance(session, str) or not session or len(session) > 64:
                raise ValueError("Invalid session identifier.")
            if operation != "stream-push" and payload:
                raise ValueError("Unexpected payload for stream operation.")
            result, response_pcm = {}, b""
            if operation == "stream-open":
                if session in self.streams or len(self.streams) >= 2:
                    raise ValueError("Session already exists or worker stream limit reached.")
                session_type = StreamSession
                if getattr(self.engine, "model", None) == "nemotron":
                    from nemo_session import NemoSession
                    session_type = NemoSession
                kwargs = {"names": request["names"]} if request.get("names") else {}
                if kwargs and session_type is StreamSession:
                    raise ValueError("Recognition names require Nemotron.")
                self.streams[session] = session_type(self.engine, request.get("direction"), request.get("profile"), **kwargs)
            elif session not in self.streams:
                raise ValueError("Unknown stream session.")
            elif operation == "stream-warmup" and hasattr(self.streams[session], "warmup"):
                result = self.streams[session].warmup()
            elif operation == "stream-push":
                result, response_pcm = self.streams[session].push(request.get("sequence"), payload,
                    request.get("captureStartMs"), request.get("queuedMs", 0))
            elif operation == "stream-flush":
                result, response_pcm = self.streams[session].flush(request.get("commitMs"), request.get("queuedMs", 0))
            elif operation == "stream-reset":
                self.streams[session].reset()
            elif operation == "stream-poll" and hasattr(self.streams[session], "poll"):
                result, response_pcm = self.streams[session].poll()
            elif operation == "stream-close":
                stream = self.streams.pop(session)
                if hasattr(stream, "close"):
                    stream.close()
            else:
                raise ValueError("Unknown stream operation.")
            if len(response_pcm) > MAX_PAYLOAD_BYTES:
                raise ValueError("Synthesized audio exceeds the bounded response size.")
            return {"id": request_id, "version": VERSION, "ok": True, "result": result}, response_pcm
        except Exception as error:
            return {"id": request_id, "version": VERSION, "ok": False,
                    "error": {"type": type(error).__name__, "message": str(error)}}, b""

    def close(self):
        for stream in self.streams.values():
            if hasattr(stream, "close"):
                stream.close()
        self.streams.clear()
        if getattr(self.engine, "model", None) == "nemotron":
            self.engine.asr.close()


def read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise EOFError("Truncated binary frame.")
        data.extend(chunk)
    return bytes(data)


def binary_loop(worker, input_stream, output_stream):
    while not worker.closed:
        prefix = input_stream.read(8)
        if not prefix:
            break
        if len(prefix) != 8:
            prefix += read_exact(input_stream, 8 - len(prefix))
        header_size, payload_size = struct.unpack("<II", prefix)
        if not 0 < header_size <= MAX_REQUEST_BYTES or payload_size > MAX_PAYLOAD_BYTES:
            raise ValueError("Binary frame exceeds protocol limits.")
        header = json.loads(read_exact(input_stream, header_size))
        payload = read_exact(input_stream, payload_size)
        response, result_pcm = worker.handle_binary(header, payload)
        encoded = json.dumps(response, ensure_ascii=True).encode("utf-8")
        if len(encoded) > MAX_REQUEST_BYTES:
            raise ValueError("Binary response header exceeds protocol limits.")
        output_stream.write(struct.pack("<II", len(encoded), len(result_pcm)))
        output_stream.write(encoded)
        output_stream.write(result_pcm)
        output_stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, default=ARTIFACTS)
    parser.add_argument("--binary", action="store_true", help="Use length-prefixed JSON metadata and raw PCM frames over stdio.")
    args = parser.parse_args()
    enable_offline()
    worker = Worker(args.models_root)
    if args.binary:
        try:
            binary_loop(worker, sys.stdin.buffer, sys.stdout.buffer)
        finally:
            worker.close()
        return
    while line := sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1):
        if len(line) > MAX_REQUEST_BYTES:
            while line and not line.endswith(b"\n"):
                line = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
            response = {"id": None, "version": VERSION, "ok": False,
                        "error": {"type": "ValueError", "message": "Request exceeds 64 KiB."}}
        else:
            try:
                request = json.loads(line)
                response = worker.handle(request)
            except (ValueError, UnicodeError) as error:
                response = {"id": None, "version": VERSION, "ok": False,
                            "error": {"type": type(error).__name__, "message": "Invalid JSON request."}}
        print(json.dumps(response, ensure_ascii=True), flush=True)
        if worker.closed:
            break


if __name__ == "__main__":
    main()
