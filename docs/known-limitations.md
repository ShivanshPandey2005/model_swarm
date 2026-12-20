# Known limitations

Updated 2026-12-20. Each item is either measured (with the number) or explicitly marked as not run.

## Accuracy

| Area | Limitation | Evidence |
|---|---|---|
| Child 1 detector | mAP@0.5 is only 0.345 against Open Images boxes (0.371 against parent boxes). 44 of 65 predicted boxes on the test set are false positives. | [eval/reports/child1_eval.json](../eval/reports/child1_eval.json) |
| Child 1 retraining | A 640 px retrain (58 epochs, early-stopped) scored **worse** on held-out photos (0.236) and on validation (0.534 vs 0.551). With 102 training photos, more data is the lever, not more epochs or resolution. v1 stays deployed. | same file, row `v2_fp32_640px` |
| Child 2 matcher | 20/24 known crops correct (raw top-1 0.833); 0.708 after the unknown threshold. One of 6 unknown objects (a camera) is accepted as a catalogue part. Zero-shot DINOv2-small gets 21/24 raw (20/24 after threshold) but rejects only 4/6 unknowns; balanced accuracy is 0.771 (distilled) against 0.750, so neither is clearly better on 30 photos. | [eval/reports/2026-12-17.md](../eval/reports/2026-12-17.md) §3.2 |
| Small test set | 30 test photos (24 catalogue, 6 unknown). One photo moves a rate by 3-17 points; no result here has a tight confidence interval. | |
| Child 3 LoRA | Labels come from the deterministic policy, so the LoRA can match the policy but not exceed it. It is an optional backend; the policy stays the default. Actions agree with the policy in 600/600 synthetic and 16/16 real requests, but the free text is wrong in 10 of 16 real requests (dropped ID prefixes, typos, off-by-one counts), and `partial_received` vs `received` is wrong in 11% of synthetic rows. | [models/child3/child3-smollm2-135m-lora-v2/MODEL_CARD.md](../models/child3/child3-smollm2-135m-lora-v2/MODEL_CARD.md) |
| Full pipeline | On full frames (Child 1 crops, not reference crops), Child 2's match equals the true part for only half of the known photos (`known_c2_exact_rate` 0.50), so many known parts are escalated or ignored rather than logged. Escalation is safe but adds work for people. | [eval/reports/2026-12-17.md](../eval/reports/2026-12-17.md) §4 |

## Not run, or run only on this Mac

- **Jetson Orin NX / TensorRT:** never run. `deploy/docker/Dockerfile.child1` and `Dockerfile.child2` target JetPack 6 images and were not built. The INT8 result is from ONNX Runtime on an Apple CPU, not from TensorRT.
- **Docker Compose** was run live on macOS (OrbStack, Docker 29.8.2), with the camera replaying still photos: 90/90 frames traced, 0 child timeouts, p50 646 ms / p95 1,559 ms ([docker_smoke_test.md](../eval/reports/docker_smoke_test.md)). Before `SWARM_ORT_THREADS=2`, 5 of the 90 frames escalated on a Child 2 timeout from CPU oversubscription, so the margin on a weaker CPU is unknown. It was not run on Linux or with a real webcam.
- **Child 3 LoRA on Ollama inside Docker** (CPU only, `C3_LLM=1 make smoke`) has not been run yet: the Ollama image pull from Docker Hub did not finish. The same fused model was run by Ollama on the host (Metal): p50 844 ms. On a CPU it may exceed the orchestrator's 2 s Child 3 timeout, in which case frames escalate instead of acting.
- **Live webcam:** the dashboard's Model Demo tab can take a browser webcam snapshot (`st.camera_input`) and run it through the trained swarm; this is tested with a saved photo fed in as snapshot bytes, not yet with a physical camera. Snapshots have no ground truth, and the models never saw webcam images in training. Continuous streaming (`camera.capture --source 0`) exists but has not been run on hardware.
- **Parent escalation at run time** (the `mother` profile, which describes an escalated crop with the VLM) is optional and off by default. Escalations go to the human queue.

## Security and operations

- Development credentials: `change_me_local_only` in `deploy/postgres/init.sql` and the Compose defaults. Set `POSTGRES_ADMIN_PASSWORD` and `POSTGRES_CHILD3_PASSWORD` for anything beyond a laptop.
- The broker certificate covers `broker`, `mosquitto`, `localhost` and `127.0.0.1` only. A multi-host LAN deployment needs new SANs.
- The review dashboard sits on the same `internal` network, so its published port is not reachable from the host in the Compose stack (checked: Docker publishes no ports for a container that is only on an internal network). Run `review/app.py` on the host against the database instead.
- Prometheus/Grafana, FiftyOne/CVAT and RF-DETR are mentioned in older documents but are not implemented.
- `ultralytics` (YOLO26n, Child 1) is **AGPL-3.0** unless commercially licensed. A closed-source product needs a licence or an Apache-2.0 detector (RF-DETR).

## Process

- MLX training (Child 2, Child 3) runs only on Apple Silicon. Child 1 training and every inference path run on any CPU.
- The Open Images photos are general scenes, not a workbench. Results say little about a real bench camera until bench photos are collected (`camera/capture_dataset.py` exists but has not been used on hardware).
