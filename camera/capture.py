"""Camera capture and frame replay service reading source from rules.yaml."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from contracts import make_envelope, utc_now_iso
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.http_health import start_health_server
from swarm_common.mqtt_client import MqttConfig, PahoSwarmBus, SwarmBus


def compute_motion_score(prev_frame: np.ndarray | None, curr_frame: np.ndarray) -> float:
    """Return normalized mean absolute pixel difference in [0, 1]."""
    if prev_frame is None or prev_frame.shape != curr_frame.shape:
        return 1.0
    diff = cv2.absdiff(prev_frame, curr_frame)
    return round(float(diff.mean() / 255.0), 5)


class CameraService:
    """Captures frames from webcam/RTSP/files, checks motion, and publishes swarm/frames."""

    def __init__(
        self,
        bus: SwarmBus,
        *,
        frames_dir: Path | None = None,
        rules: dict[str, Any] | None = None,
        model_version: str = "camera-cv2-v1",
    ) -> None:
        self.bus = bus
        self.rules = rules or load_rules()
        self.camera_id = str(self.rules.get("camera_id", "bench-cam-01"))
        self.frames_dir = Path(
            frames_dir or os.environ.get("SWARM_FRAMES_DIR", REPO_ROOT / "runtime" / "frames")
        )
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.model_version = model_version
        self._prev_frame: np.ndarray | None = None

    def reset_motion_state(self) -> None:
        self._prev_frame = None

    def publish_image_path(
        self,
        image_path: Path,
        *,
        session_id: str,
        lighting: str = "normal",
    ) -> dict[str, Any]:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read frame: {image_path}")
        return self.publish_frame(
            frame,
            session_id=session_id,
            frame_ref=str(image_path),
            lighting=lighting,
        )

    def publish_frame(
        self,
        frame: np.ndarray,
        *,
        session_id: str,
        frame_ref: str | None = None,
        lighting: str = "normal",
    ) -> dict[str, Any]:
        frame_id = f"f-{uuid.uuid4().hex[:12]}"
        if frame_ref is None:
            dest = self.frames_dir / f"{frame_id}.jpg"
            cv2.imwrite(str(dest), frame)
            frame_ref = str(dest)

        motion = compute_motion_score(self._prev_frame, frame)
        self._prev_frame = frame.copy()
        h, w = frame.shape[:2]

        env = make_envelope(
            trace_id=str(uuid.uuid4()),
            producer="camera",
            model_version=self.model_version,
            payload={
                "frame_id": frame_id,
                "camera_id": self.camera_id,
                "session_id": session_id,
                "frame_ref": frame_ref,
                "width": int(w),
                "height": int(h),
                "motion_score": motion,
                "lighting": lighting,
            },
            payload_schema="frame_event",
        )
        self.bus.publish("swarm/frames", env, role="camera")
        return env

    def health_status(self) -> dict[str, Any]:
        return {
            "service": "camera",
            "status": "ok",
            "model_version": self.model_version,
            "ts": utc_now_iso(),
        }


def run_live_capture(source: int | str | None = None) -> None:  # pragma: no cover
    rules = load_rules()
    cam_src = rules.get("camera_source", 0) if source is None else source
    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera_source={cam_src!r}")

    bus = PahoSwarmBus(MqttConfig.from_env("camera-capture", "camera"))
    svc = CameraService(bus, rules=rules)
    port = int(os.environ.get("SWARM_HEALTH_PORT", "8085"))
    start_health_server(port, svc.health_status)

    session_id = f"live-{int(time.time())}"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.1)
                continue
            svc.publish_frame(frame, session_id=session_id)
            time.sleep(0.066)
    except KeyboardInterrupt:
        cap.release()
        bus.close()


if __name__ == "__main__":  # pragma: no cover
    run_live_capture()
