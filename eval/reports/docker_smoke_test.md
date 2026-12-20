# Docker Compose live smoke test (2026-12-20T15:01Z)

Command: `./deploy/smoke_test.sh` on Darwin arm64, Docker 29.8.2.
Stack: Mosquitto 2.0 (mTLS, per-role ACL) + Postgres 16 + camera (replaying the 30 held-out photos, 3 still
frames each) + Child 1 `child1-yolo26n-oi-v1` + Child 2 `child2-student-dinov2s-mlx-v1`
+ Child 3 backend `policy` + orchestrator, on an `internal: true` network.

| Check | Result |
|---|---|
| Overall | **PASS** |
| Boot to healthy (images prebuilt) | 24 s |
| Frame traces recorded (expected 90) | 90 |
| Final actions | alert=5 escalate=12 ignore=63 log=10 |
| Orchestrator latency p50 / p95, non-ignored frames (ms) | 645.8 / 1558.8 |
| Events logged / escalations opened | 10 / 12 |
| Escalations caused by a child timeout | 0 |
| Orders updated | PO-DISTILL-AUT-1:1/2:open PO-DISTILL-BOT-1:2/2:complete PO-DISTILL-BOX-1:2/3:open PO-DISTILL-HLM-1:1/1:complete PO-DISTILL-KEY-1:1/1:complete PO-DISTILL-LMP-1:1/1:complete PO-DISTILL-PEN-1:2/5:open PO-DISTILL-TIR-1:1/4:open |
| No internet egress from containers | PASS (no route out of swarm_isolated) |
| Broker refuses clients without a certificate | PASS (certificate-less client refused) |
