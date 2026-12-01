"""Package and download inference assets for the pre-trained browser demo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


REQUIRED = ("artifacts/vae/vae.pt", "artifacts/mdn_rnn/mdn_rnn.pt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package(output: Path, root: Path) -> None:
    files = [root / item for item in REQUIRED]
    seeds = sorted((root / "data/latents").glob("episode_*.npz"))
    if not seeds:
        raise FileNotFoundError("No encoded seed episodes found in data/latents")
    files.extend(seeds)
    missing = [str(path.relative_to(root)) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing demo assets: " + ", ".join(missing))
    manifest = {
        "format_version": 1,
        "files": [
            {"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "size_bytes": path.stat().st_size}
            for path in files
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("demo-assets.json", json.dumps(manifest, indent=2) + "\n")
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
    print(f"Packaged {len(files)} inference files in {output}")


def download(url: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp_dir:
        archive_path = Path(temp_dir) / "demo-assets.zip"
        urllib.request.urlretrieve(url, archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            try:
                manifest = json.loads(archive.read("demo-assets.json"))
            except (KeyError, json.JSONDecodeError) as exc:
                raise ValueError("Asset archive has no valid demo-assets.json") from exc
            if manifest.get("format_version") != 1 or not isinstance(manifest.get("files"), list):
                raise ValueError("Unsupported demo asset manifest")
            entries = {}
            for item in manifest["files"]:
                name = item.get("path", "")
                relative = PurePosixPath(name)
                if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                    raise ValueError(f"Unsafe asset path: {name}")
                if name in entries:
                    raise ValueError(f"Duplicate asset path: {name}")
                entries[name] = item
            if not all(name in entries for name in REQUIRED):
                raise ValueError("Asset manifest is missing one or more model checkpoints")
            if not any(name.startswith("data/latents/episode_") and name.endswith(".npz") for name in entries):
                raise ValueError("Asset manifest is missing encoded seed episodes")
            for name, item in entries.items():
                try:
                    data = archive.read(name)
                except KeyError as exc:
                    raise ValueError(f"Asset archive is missing {name}") from exc
                if hashlib.sha256(data).hexdigest() != item.get("sha256"):
                    raise ValueError(f"Checksum mismatch for {name}")
                if len(data) != item.get("size_bytes"):
                    raise ValueError(f"Size mismatch for {name}")
                destination = output_dir.joinpath(*PurePosixPath(name).parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(data)
    print(f"Installed pre-trained demo assets into {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("package", help="Build an upload-ready ZIP from existing trained assets")
    pack.add_argument("--root", type=Path, default=Path("."))
    pack.add_argument("--output", type=Path, default=Path("dist/world-model-demo-assets.zip"))
    fetch = commands.add_parser("download", help="Download and verify a published demo asset ZIP")
    fetch.add_argument("--url", default=os.environ.get("WORLD_MODEL_ASSETS_URL"))
    fetch.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.command == "package":
        package(args.output, args.root.resolve())
    else:
        if not args.url:
            parser.error("--url or WORLD_MODEL_ASSETS_URL is required")
        download(args.url, args.output_dir.resolve())


if __name__ == "__main__":
    main()
