from __future__ import annotations

import json
import zipfile

import pytest

from scripts.demo_assets import download, package


def make_release_tree(root):
    paths = [
        root / "artifacts/vae/vae.pt",
        root / "artifacts/mdn_rnn/mdn_rnn.pt",
        root / "data/latents/episode_00000.npz",
    ]
    for index, path in enumerate(paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"fixture-{index}".encode())
    return paths


def test_asset_package_download_round_trip(tmp_path) -> None:
    root = tmp_path / "source"
    original = make_release_tree(root)
    bundle = tmp_path / "demo.zip"
    destination = tmp_path / "downloaded"
    package(bundle, root)

    download(bundle.as_uri(), destination)

    assert [
        (destination / path.relative_to(root)).read_bytes() for path in original
    ] == [path.read_bytes() for path in original]


def test_asset_downloader_rejects_modified_file(tmp_path) -> None:
    root = tmp_path / "source"
    make_release_tree(root)
    bundle = tmp_path / "demo.zip"
    package(bundle, root)
    damaged = tmp_path / "damaged.zip"
    with zipfile.ZipFile(bundle) as source, zipfile.ZipFile(damaged, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "artifacts/vae/vae.pt":
                data = b"tampered"
            target.writestr(item.filename, data)

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download(damaged.as_uri(), tmp_path / "destination")


def test_asset_downloader_rejects_path_traversal(tmp_path) -> None:
    bundle = tmp_path / "unsafe.zip"
    manifest = {
        "format_version": 1,
        "files": [
            {"path": "../outside", "sha256": "0" * 64, "size_bytes": 0},
            {"path": "artifacts/vae/vae.pt", "sha256": "0" * 64, "size_bytes": 0},
            {"path": "artifacts/mdn_rnn/mdn_rnn.pt", "sha256": "0" * 64, "size_bytes": 0},
            {"path": "data/latents/episode_0.npz", "sha256": "0" * 64, "size_bytes": 0},
        ],
    }
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("demo-assets.json", json.dumps(manifest))
        for item in manifest["files"]:
            archive.writestr(item["path"], b"")

    with pytest.raises(ValueError, match="Unsafe asset path"):
        download(bundle.as_uri(), tmp_path / "destination")
