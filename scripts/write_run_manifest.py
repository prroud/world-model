"""Record reproducibility and checksums for an existing inference run."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", type=Path, default=Path("artifacts/vae/vae.pt"))
    parser.add_argument("--dynamics", type=Path, default=Path("artifacts/mdn_rnn/mdn_rnn.pt"))
    parser.add_argument("--seed-dir", type=Path, default=Path("data/latents"))
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--vae-epochs", type=int, required=True)
    parser.add_argument("--rnn-epochs", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=Path("artifacts/run-manifest.json"))
    args = parser.parse_args()
    files = [args.vae, args.dynamics, *sorted(args.seed_dir.glob("episode_*.npz"))]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Cannot create run manifest; missing: " + ", ".join(missing))
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    payload = {
        "format_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_revision": revision,
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
        "training": {
            "environment_id": "CarRacing-v3",
            "episodes": args.episodes,
            "vae_epochs": args.vae_epochs,
            "mdn_rnn_epochs": args.rnn_epochs,
            "requested_device": args.device,
            "latent_dim": 32,
        },
        "files": [
            {"path": path.as_posix(), "size_bytes": path.stat().st_size, "sha256": checksum(path)}
            for path in files
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved run manifest to {args.output}")


if __name__ == "__main__":
    main()
