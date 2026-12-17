"""Unit tests for CameraService motion scoring and frame publishing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from camera.capture import CameraService, compute_motion_score
from swarm_common.mqtt_client import InMemorySwarmBus


def test_camera_motion_and_publish(tmp_path: Path) -> None:
    bus = InMemorySwarmBus()
    frames = []
    bus.subscribe("swarm/frames", lambda _t, m: frames.append(m), role="orchestrator")

    cam = CameraService(bus, frames_dir=tmp_path / "frames")
    img_a = np.full((120, 160, 3), 30, dtype=np.uint8)
    img_b = img_a.copy()
    img_b[20:60, 20:60] = 220

    assert compute_motion_score(img_a, img_a) == 0.0
    assert compute_motion_score(img_a, img_b) > 0.02

    cam.publish_frame(img_a, session_id="s1")
    cam.publish_frame(img_a, session_id="s1")
    cam.publish_frame(img_b, session_id="s1")

    assert len(frames) == 3
    assert frames[0]["payload"]["motion_score"] == 1.0
    assert frames[1]["payload"]["motion_score"] == 0.0
    assert frames[2]["payload"]["motion_score"] > 0.02
