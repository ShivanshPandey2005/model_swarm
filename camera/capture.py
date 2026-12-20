"""Camera capture and frame replay service reading source from rules.yaml."""

from __future__ import annotations

import argparse
import os
import time
import uuid
from collections import deque
from collections.abc import Callable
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


def parse_camera_source(raw: int | str) -> int | str:
    """Convert numeric string sources like '0' into integer webcam indices."""
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if text.isdigit():
        return int(text)
    return text


class CameraService:
    """Captures frames from webcam/RTSP/files, checks motion, and publishes swarm/frames."""

    def __init__(
        self,
        bus: SwarmBus,
        *,
        frames_dir: Path | None = None,
        rules: dict[str, Any] | None = None,
        model_version: str = "camera-cv2-v1",
        max_stored_frames: int | None = None,
    ) -> None:
        self.bus = bus
        self.rules = rules or load_rules()
        self.camera_id = str(self.rules.get("camera_id", "bench-cam-01"))
        self.frames_dir = Path(
            frames_dir or os.environ.get("SWARM_FRAMES_DIR", REPO_ROOT / "runtime" / "frames")
        )
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.model_version = model_version
        env_limit = os.environ.get("SWARM_MAX_STORED_FRAMES")
        resolved_limit = (
            max_stored_frames
            if max_stored_frames is not None
            else int(env_limit)
            if env_limit is not None
            else 500
        )
        self.max_stored_frames = max(0, resolved_limit)
        self._prev_frame: np.ndarray | None = None
        existing = sorted(self.frames_dir.glob("f-*.jpg"), key=lambda p: p.stat().st_mtime)
        self._saved_frames: deque[Path] = deque(existing)
        self._prune_saved_frames()

    def reset_motion_state(self) -> None:
        self._prev_frame = None

    def _prune_saved_frames(self) -> None:
        if self.max_stored_frames <= 0:
            return
        while len(self._saved_frames) > self.max_stored_frames:
            oldest = self._saved_frames.popleft()
            oldest.unlink(missing_ok=True)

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
        drop_static: bool = False,
    ) -> dict[str, Any] | None:
        motion = compute_motion_score(self._prev_frame, frame)
        self._prev_frame = frame.copy()
        motion_min = float(self.rules.get("motion_min_score", 0.01))
        if drop_static and motion < motion_min:
            return None

        frame_id = f"f-{uuid.uuid4().hex[:12]}"
        if frame_ref is None:
            dest = self.frames_dir / f"{frame_id}.jpg"
            cv2.imwrite(str(dest), frame)
            self._saved_frames.append(dest)
            self._prune_saved_frames()
            frame_ref = str(dest)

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

    def health_status(self, *, status: str = "ok", detail: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "service": "camera",
            "status": status,
            "model_version": self.model_version,
            "ts": utc_now_iso(),
        }
        if detail:
            payload["detail"] = detail
        return payload

    def publish_health(self, *, status: str = "ok", detail: str | None = None) -> dict[str, Any]:
        payload = self.health_status(status=status, detail=detail)
        env = make_envelope(
            trace_id="00000000-0000-4000-8000-000000000005",
            producer="camera",
            model_version=self.model_version,
            payload=payload,
            payload_schema="health",
        )
        self.bus.publish("swarm/health", env, role="camera")
        return payload


def capture_video_stream(
    svc: CameraService,
    source: int | str,
    *,
    session_id: str,
    fps: float = 15.0,
    max_frames: int | None = None,
    loop: bool = False,
    drop_static: bool = False,
    heartbeat_interval_s: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Read frames from OpenCV VideoCapture (USB, RTSP, or video file) until stopped."""
    parsed = parse_camera_source(source)
    cap = cv2.VideoCapture(parsed)
    if not cap.isOpened():
        svc.publish_health(status="error", detail=f"Cannot open camera_source={parsed!r}")
        raise RuntimeError(f"Cannot open camera_source={parsed!r}")

    frame_delay = 1.0 / max(fps, 0.1)
    read_count = 0
    published_count = 0
    health_count = 0
    last_hb = -heartbeat_interval_s  # Emit initial heartbeat immediately.

    try:
        while max_frames is None or read_count < max_frames:
            ok, frame = cap.read()
            if not ok:
                if loop and isinstance(parsed, str) and not parsed.startswith(("rtsp://", "http://")):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok:
                    break

            read_count += 1
            if svc.publish_frame(frame, session_id=session_id, drop_static=drop_static) is not None:
                published_count += 1

            now = time.monotonic()
            if (now - last_hb) >= heartbeat_interval_s:
                svc.publish_health(status="ok")
                health_count += 1
                last_hb = now

            if max_frames is None or read_count < max_frames:
                sleep_fn(frame_delay)
    finally:
        cap.release()

    return {
        "frames_read": read_count,
        "frames_published": published_count,
        "heartbeats_published": health_count,
    }


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def replay_image_dir(
    svc: CameraService,
    image_dir: Path,
    *,
    session_prefix: str,
    repeat: int = 3,
    interval_s: float = 1.0,
    loop: bool = False,
    max_images: int | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, int]:
    """Stream still photos as if each part were placed on the bench for `repeat` frames.

    Used where no camera device exists (Docker on macOS, CI, demos). Each image gets its own
    session so the scene tracker treats it as a new placement, and is published `repeat` times so
    Child 1's persistence rule sees a part resting on the bench.
    """
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if max_images is not None:
        images = images[:max_images]
    if not images:
        svc.publish_health(status="error", detail=f"No images in {image_dir}")
        raise RuntimeError(f"No images in {image_dir}")
    published = 0
    while True:
        for path in images:
            frame = cv2.imread(str(path))
            if frame is None:
                continue
            svc.reset_motion_state()
            for _ in range(max(1, repeat)):
                svc.publish_frame(frame, session_id=f"{session_prefix}-{path.stem}")
                published += 1
                svc.publish_health(status="ok")
                sleep_fn(interval_s)
        if not loop:
            break
    return {"frames_read": published, "frames_published": published, "images": len(images)}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture camera frames and publish swarm/frames")
    parser.add_argument("--source", default=None, help="Webcam index, RTSP URL, or video path")
    parser.add_argument("--session-id", default=None, help="Session identifier for emitted frames")
    parser.add_argument("--fps", type=float, default=15.0, help="Target capture frame rate")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after reading N frames")
    parser.add_argument("--loop", action="store_true", help="Loop local video files on EOF")
    parser.add_argument("--drop-static", action="store_true", help="Skip emitting zero-motion frames")
    parser.add_argument("--repeat", type=int, default=3, help="Frames per still image (directory source)")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between frames (directory source)")
    parser.add_argument(
        "--max-stored-frames",
        type=int,
        default=None,
        help="Maximum auto-saved frame files retained on disk",
    )
    return parser


def run_live_capture(
    source: int | str | None = None,
    *,
    session_id: str | None = None,
    fps: float = 15.0,
    max_frames: int | None = None,
    loop: bool = False,
    drop_static: bool = False,
    max_stored_frames: int | None = None,
    repeat: int = 3,
    interval_s: float = 1.0,
) -> dict[str, int]:  # pragma: no cover
    rules = load_rules()
    cam_src = rules.get("camera_source", 0) if source is None else source
    cam_src = os.environ.get("SWARM_CAMERA_SOURCE", cam_src) if source is None else cam_src
    sid = session_id or f"live-{int(time.time())}"

    bus = PahoSwarmBus(MqttConfig.from_env("camera-capture", "camera"))
    svc = CameraService(bus, rules=rules, max_stored_frames=max_stored_frames)
    port = int(os.environ.get("SWARM_HEALTH_PORT", "8085"))
    start_health_server(port, svc.health_status)

    try:
        if isinstance(cam_src, str) and Path(cam_src).is_dir():
            stats = replay_image_dir(
                svc, Path(cam_src), session_prefix=sid, repeat=repeat, interval_s=interval_s, loop=loop
            )
            print(f"camera: replay finished {stats}", flush=True)
            while True:  # stay up (and healthy) so `restart: always` does not replay forever
                svc.publish_health(status="ok")
                time.sleep(1.0)
        return capture_video_stream(
            svc,
            cam_src,
            session_id=sid,
            fps=fps,
            max_frames=max_frames,
            loop=loop,
            drop_static=drop_static,
        )
    except KeyboardInterrupt:
        return {"frames_read": 0, "frames_published": 0, "heartbeats_published": 0}
    finally:
        bus.close()


def main() -> None:  # pragma: no cover
    args = build_arg_parser().parse_args()
    run_live_capture(
        source=args.source,
        session_id=args.session_id,
        fps=args.fps,
        max_frames=args.max_frames,
        loop=args.loop,
        drop_static=args.drop_static,
        max_stored_frames=args.max_stored_frames,
        repeat=args.repeat,
        interval_s=args.interval,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
