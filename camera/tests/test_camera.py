"""Unit tests for CameraService motion scoring, retention, CLI, and video capture."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from camera.capture import (
    CameraService,
    build_arg_parser,
    capture_video_stream,
    compute_motion_score,
    parse_camera_source,
)
from camera.capture_dataset import build_session_splits, capture_session_frames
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


def test_bounded_frame_retention(tmp_path: Path) -> None:
    bus = InMemorySwarmBus()
    frames_dir = tmp_path / "frames"
    cam = CameraService(bus, frames_dir=frames_dir, max_stored_frames=3)
    img = np.full((64, 64, 3), 40, dtype=np.uint8)

    for idx in range(6):
        frame = img.copy()
        frame[10:20, 10:20] = idx * 30
        cam.publish_frame(frame, session_id="ret-1")

    stored = list(frames_dir.glob("f-*.jpg"))
    assert len(stored) == 3


def test_video_file_capture_and_health_heartbeat(tmp_path: Path) -> None:
    video_path = tmp_path / "bench_clip.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (160, 120),
    )
    assert writer.isOpened()

    static_frame = np.full((120, 160, 3), 25, dtype=np.uint8)
    moved_frame = static_frame.copy()
    cv2.rectangle(moved_frame, (40, 30), (110, 90), (200, 140, 60), -1)

    for frame in (static_frame, static_frame, moved_frame, moved_frame):
        writer.write(frame)
    writer.release()

    bus = InMemorySwarmBus()
    frames: list[dict] = []
    health: list[dict] = []
    bus.subscribe("swarm/frames", lambda _t, m: frames.append(m), role="orchestrator")
    bus.subscribe("swarm/health", lambda _t, m: health.append(m), role="orchestrator")

    cam = CameraService(bus, frames_dir=tmp_path / "frames", max_stored_frames=10)
    stats = capture_video_stream(
        cam,
        str(video_path),
        session_id="vid-sess-01",
        fps=30.0,
        drop_static=False,
        heartbeat_interval_s=0.0,
        sleep_fn=lambda _s: None,
    )

    assert stats["frames_read"] == 4
    assert stats["frames_published"] == 4
    assert stats["heartbeats_published"] == 4
    assert len(frames) == 4
    assert len(health) == 4
    assert health[0]["payload"]["service"] == "camera"
    assert health[0]["payload"]["status"] == "ok"
    assert frames[0]["payload"]["session_id"] == "vid-sess-01"
    assert any(f["payload"]["motion_score"] > 0.01 for f in frames[1:])


def test_cli_source_parsing_and_drop_static(tmp_path: Path) -> None:
    assert parse_camera_source("0") == 0
    assert parse_camera_source(0) == 0
    assert parse_camera_source("rtsp://10.42.0.50/live") == "rtsp://10.42.0.50/live"

    args = build_arg_parser().parse_args(
        ["--source", "0", "--session-id", "cli-s1", "--fps", "10", "--max-frames", "5", "--drop-static"]
    )
    assert args.source == "0"
    assert args.session_id == "cli-s1"
    assert args.max_frames == 5
    assert args.drop_static is True

    bus = InMemorySwarmBus()
    frames: list[dict] = []
    bus.subscribe("swarm/frames", lambda _t, m: frames.append(m), role="orchestrator")
    cam = CameraService(bus, frames_dir=tmp_path / "frames")

    img = np.full((64, 64, 3), 50, dtype=np.uint8)
    assert cam.publish_frame(img, session_id="s", drop_static=True) is not None
    assert cam.publish_frame(img, session_id="s", drop_static=True) is None
    assert len(frames) == 1


def test_capture_session_frames_dedup_and_session_split(tmp_path: Path) -> None:
    vid_path = tmp_path / "sess.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (128, 96))
    assert writer.isOpened()

    # Frame 0 + duplicate Frame 1 (kept once), Frame 2 distinct pattern, Frame 3 distinct pattern.
    f0 = np.full((96, 128, 3), 25, dtype=np.uint8)
    cv2.rectangle(f0, (10, 10), (45, 45), (220, 80, 40), -1)
    f2 = np.full((96, 128, 3), 40, dtype=np.uint8)
    cv2.circle(f2, (90, 60), 25, (60, 220, 120), -1)
    f3 = np.full((96, 128, 3), 30, dtype=np.uint8)
    cv2.line(f3, (5, 80), (120, 10), (240, 220, 60), 6)

    for fr in (f0, f0, f2, f3):
        writer.write(fr)
    writer.release()

    all_recs = []
    for sid, cid in (("s-train-1", "PPE-HLM"), ("s-val-1", "CONT-BOX"), ("s-test-1", "unknown")):
        recs = capture_session_frames(
            source=str(vid_path),
            out_dir=tmp_path / "cap",
            catalog_id=cid,
            session_id=sid,
            max_frames=3,
            interval_s=0.0,
            sleep_fn=lambda _s: None,
        )
        assert len(recs) >= 2
        all_recs.extend(recs)

    manifest = build_session_splits(all_recs, tmp_path / "cap" / "splits")
    assert set(manifest["counts"]) == {"train", "val", "test"}
    assert sum(manifest["counts"].values()) == len(all_recs)


def test_replay_image_dir_streams_each_still_as_its_own_session(tmp_path: Path) -> None:
    from camera.capture import replay_image_dir

    img_dir = tmp_path / "replay"
    img_dir.mkdir()
    for i, val in enumerate((40, 200)):
        cv2.imwrite(str(img_dir / f"img{i}.jpg"), np.full((64, 64, 3), val, dtype=np.uint8))
    (img_dir / "notes.txt").write_text("not an image")

    bus = InMemorySwarmBus()
    frames = []
    bus.subscribe("swarm/frames", lambda _t, m: frames.append(m), role="orchestrator")
    cam = CameraService(bus, frames_dir=tmp_path / "frames")
    stats = replay_image_dir(cam, img_dir, session_prefix="r", repeat=3, sleep_fn=lambda _s: None)

    assert stats == {"frames_read": 6, "frames_published": 6, "images": 2}
    sessions = [f["payload"]["session_id"] for f in frames]
    assert sessions == ["r-img0"] * 3 + ["r-img1"] * 3
    # Motion state resets per still: the first frame of each placement registers as motion.
    assert [f["payload"]["motion_score"] for f in frames[::3]] == [1.0, 1.0]
    assert all(Path(f["payload"]["frame_ref"]).is_file() for f in frames)
