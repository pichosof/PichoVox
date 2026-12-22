"""Explicit download of pinned models, file verification, and CPU INT8 conversion."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from catalog import ARTIFACTS, catalog_entries, require_verified, sha256


def verify_upstream(path, metadata):
    if path.stat().st_size != metadata.size:
        raise ValueError(f"Size mismatch: {path.name}")
    if metadata.lfs:
        digest = sha256(path)
        if digest != metadata.lfs.sha256:
            raise ValueError(f"LFS SHA-256 mismatch: {path.name}")
        return digest
    else:
        digest = hashlib.sha1(f"blob {metadata.size}\0".encode())
        checksum = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                checksum.update(block)
        if digest.hexdigest() != metadata.blob_id:
            raise ValueError(f"Git blob hash mismatch: {path.name}")
        return checksum.hexdigest()


def download(entry, root):
    from huggingface_hub import HfApi, hf_hub_download

    directory = root / entry["id"]
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "source" if entry["role"] == "mt" else directory
    source.mkdir(exist_ok=True)
    info = HfApi().model_info(entry["repository"], revision=entry["revision"], files_metadata=True)
    if info.sha != entry["revision"]:
        raise ValueError(f"Upstream revision mismatch for {entry['id']}")
    metadata = {file.rfilename: file for file in info.siblings}
    hashes = {}
    for name in entry["files"]:
        target = source / Path(name).name
        file = metadata[name]
        if target.is_file():
            try:
                hashes[target.relative_to(directory).as_posix()] = verify_upstream(target, file)
                continue
            except ValueError:
                pass
        cached = Path(hf_hub_download(entry["repository"], name, revision=entry["revision"],
                                      cache_dir=str(root / ".cache")))
        expected = verify_upstream(cached, file)
        temporary = target.with_suffix(target.suffix + ".partial")
        shutil.copyfile(cached, temporary)
        os.replace(temporary, target)
        actual = sha256(target)
        if actual != expected:
            raise ValueError(f"Copied model file failed verification: {target.name}")
        hashes[target.relative_to(directory).as_posix()] = actual
    print(f"Verified upstream: {entry['id']}", flush=True)
    return entry, directory, hashes


def finish(item):
    entry, directory, hashes = item
    if entry["role"] == "mt":
        try:
            require_verified(directory.parent, entry["id"])
        except (FileNotFoundError, ValueError):
            from ctranslate2.converters import TransformersConverter
            converter = TransformersConverter(str(directory / "source"), load_as_float16=False,
                                                trust_remote_code=False)
            converter.convert(str(directory / "ct2"), quantization="int8", force=True)
        for file in (directory / "ct2").rglob("*"):
            if file.is_file():
                hashes[file.relative_to(directory).as_posix()] = sha256(file)
    lock = {"id": entry["id"], "repository": entry["repository"], "revision": entry["revision"],
            "files": hashes, "sizeBytes": {name: (directory / name).stat().st_size for name in hashes}}
    temporary = directory / "verified.json.partial"
    temporary.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    os.replace(temporary, directory / "verified.json")
    print(f"Ready: {entry['id']}", flush=True)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["all"])
    parser.add_argument("--root", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    entries = catalog_entries()
    if args.models != ["all"]:
        if set(args.models) - {entry["id"] for entry in entries}:
            parser.error("Unknown model ID")
        entries = [entry for entry in entries if entry["id"] in args.models]
    args.root.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        downloads = list(executor.map(lambda entry: download(entry, args.root), entries))
    for item in downloads:
        finish(item)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Provisioning failed: {error}", file=sys.stderr)
        raise
