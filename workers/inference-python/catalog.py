"""Pinned upstream files. Provisioning is the only operation that downloads models."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "models" / "manifest.json"
ARTIFACTS = ROOT / "models" / "artifacts"


def catalog_entries():
    return json.loads(CATALOG.read_text(encoding="utf-8-sig"))["models"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_directory(model_id, root=ARTIFACTS):
    return root / model_id


def require_verified(root, model_id):
    """Reject missing or modified files. Verification is done once when loading."""
    directory = model_directory(model_id, root)
    lock = directory / "verified.json"
    if not lock.is_file():
        raise FileNotFoundError(f"Model '{model_id}' is not provisioned. Run scripts/provision-models.ps1.")
    data = json.loads(lock.read_text(encoding="utf-8"))
    entry = next((model for model in catalog_entries() if model["id"] == model_id), None)
    if entry is None or data.get("revision") != entry["revision"]:
        raise ValueError(f"Model '{model_id}' revision differs from the pinned catalog.")
    files = data.get("files", {})
    if not files:
        raise ValueError(f"Model '{model_id}' has an empty verification manifest.")
    # The converted Marian runtime does not open the original training weights.
    # Those are verified during explicit provisioning; skip them at worker startup.
    for relative, expected in files.items():
        if entry["role"] == "mt" and relative in ("source/model.safetensors", "source/pytorch_model.bin"):
            continue
        path = (directory / relative).resolve()
        if (not path.is_relative_to(directory.resolve()) or not path.is_file() or
                path.stat().st_size != data.get("sizeBytes", {}).get(relative, path.stat().st_size) or
                sha256(path) != expected):
            raise ValueError(f"Model '{model_id}' failed integrity verification: {relative}")
    required = entry["requiredRuntimeFiles"]
    if not all(name in files for name in required):
        raise ValueError(f"Model '{model_id}' verification is missing runtime files.")
    return directory
