"""Verify or update SHA-256 checksums in deploy/models.lock."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from swarm_common.config import REPO_ROOT

LOCK_PATH = REPO_ROOT / "deploy" / "models.lock"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_lock(*, update: bool = False) -> list[str]:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    failures: list[str] = []
    for key, entry in lock.get("models", {}).items():
        for field in ("onnx_path", "index_path", "gguf_path"):
            rel = entry.get(field)
            if not rel:
                continue
            target = REPO_ROOT / rel
            if not target.exists():
                continue
            actual = sha256_file(target)
            if update and field in {"onnx_path", "gguf_path"}:
                entry["sha256"] = actual
            elif field in {"onnx_path", "gguf_path"}:
                expected = entry.get("sha256", "")
                if expected and expected != actual and not expected.startswith("pending-"):
                    failures.append(f"{key} ({rel}): expected {expected}, got {actual}")
    if update:
        LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or update deploy/models.lock SHA-256 sums")
    parser.add_argument("--update", action="store_true", help="Write computed hashes into models.lock")
    args = parser.parse_args()
    errors = verify_lock(update=args.update)
    if errors:
        for err in errors:
            print(f"HASH MISMATCH: {err}")
        raise SystemExit(1)
    print("models.lock check passed")


if __name__ == "__main__":
    main()
