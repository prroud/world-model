from __future__ import annotations

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from world_model.api import create_app
from world_model.engine import WorldEngine
from world_model.mdn_rnn import MDNRNN
from world_model.vae import VAE


def make_engine_assets(tmp_path):
    vae = VAE(latent_dim=4)
    dynamics = MDNRNN(latent_dim=4, hidden_size=8, num_mixtures=2)
    vae_path = tmp_path / "vae.pt"
    dynamics_path = tmp_path / "dynamics.pt"
    torch.save({"latent_dim": 4, "state_dict": vae.state_dict()}, vae_path)
    torch.save(
        {
            "latent_dim": 4,
            "action_dim": 3,
            "hidden_size": 8,
            "num_layers": 1,
            "num_mixtures": 2,
            "state_dict": dynamics.state_dict(),
        },
        dynamics_path,
    )
    seed_dir = tmp_path / "seeds"
    seed_dir.mkdir()
    np.savez_compressed(seed_dir / "episode_00000.npz", latents=np.zeros((3, 4), dtype=np.float32))
    return vae_path, dynamics_path, seed_dir


def test_engine_reset_and_step_without_training(tmp_path) -> None:
    vae_path, dynamics_path, seed_dir = make_engine_assets(tmp_path)
    engine = WorldEngine(vae_path, dynamics_path, seed_dir, device="cpu", temperature=0)

    frame = engine.reset(seed=7, episode_index=0, frame_index=1)
    next_frame, uncertainty = engine.step_with_uncertainty([0.0, 0.8, 0.0])

    assert frame.shape == next_frame.shape == (64, 64, 3)
    assert frame.dtype == next_frame.dtype == np.uint8
    assert engine.latent.shape == (4,)
    assert all(np.isfinite(value) for value in uncertainty.values())


def test_engine_rejects_bad_action(tmp_path) -> None:
    vae_path, dynamics_path, seed_dir = make_engine_assets(tmp_path)
    engine = WorldEngine(vae_path, dynamics_path, seed_dir, device="cpu")
    engine.reset(seed=0, episode_index=0, frame_index=0)

    with pytest.raises(ValueError, match="three finite values"):
        engine.step([float("nan"), 0.0, 0.0])


class StubEngine:
    def __init__(self):
        self.temperature = 1.0
        self.latent = np.zeros(2, dtype=np.float32)

    def reset(self, **_kwargs):
        return np.zeros((64, 64, 3), dtype=np.uint8)

    def seed_options(self):
        return [{"episode_index": 0, "frame_count": 4, "label": "episode_00000"}]

    def step_with_uncertainty(self, _action):
        return np.full((64, 64, 3), 127, dtype=np.uint8), {"mixture_entropy": 0.2}

    def set_temperature(self, value):
        self.temperature = value

    def set_latent(self, values):
        self.latent = np.asarray(values, dtype=np.float32)
        return np.zeros((64, 64, 3), dtype=np.uint8)


def test_websocket_supports_reset_action_and_validation() -> None:
    with TestClient(create_app(engine_factory=StubEngine)) as client:
        with client.websocket_connect("/ws/dream") as socket:
            socket.send_json({"type": "reset", "seed": 2})
            reset = socket.receive_json()
            assert reset["type"] == "frame"
            assert len(reset["latent"]) == 2

            socket.send_json({"type": "action", "action": [0, 0.8, 0]})
            action = socket.receive_json()
            assert action["type"] == "frame"
            assert action["uncertainty"] == {"mixture_entropy": 0.2}

            socket.send_json({"type": "action", "action": [1, 2]})
            error = socket.receive_json()
            assert error["type"] == "error"
            assert "three finite values" in error["message"]


def test_live_endpoint_reports_process_status() -> None:
    with TestClient(create_app(engine_factory=StubEngine)) as client:
        response = client.get("/live")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
