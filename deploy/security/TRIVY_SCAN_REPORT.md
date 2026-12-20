# Trivy Container Image Scan Report

**Scanned:** 2026-12-19 · **Trivy:** `0.77.0` (Homebrew) · **Scope:** every image this repo can actually build locally (Mac/arm64 host)

## Images scanned

| Image | Base | Built from |
|---|---|---|
| `swarm-camera:scan` | `python:3.12-slim` | `deploy/docker/Dockerfile.python` (`SERVICE_DIR=camera`) |
| `swarm-orchestrator:scan` | `python:3.12-slim` | `deploy/docker/Dockerfile.python` (`SERVICE_DIR=orchestrator`) |
| `swarm-mother:scan` | `python:3.12-slim` | `deploy/docker/Dockerfile.python` (`SERVICE_DIR=mother`) |
| `swarm-review:scan` | `python:3.12-slim` | `deploy/docker/Dockerfile.python` (`SERVICE_DIR=review`) |

`deploy/docker/Dockerfile.child1` and `Dockerfile.child2` target `nvcr.io/nvidia/l4t-*:r36.3.0` (Jetson JetPack 6, linux/arm64 L4T) and cannot be built or pulled on this host — this is the same Jetson-hardware limitation already recorded in `docs/known-limitations.md` and is unchanged by this scan.

## Result summary

| Severity | Count (each image) |
|---|---|
| CRITICAL | **0** |
| HIGH | 51 |
| MEDIUM | 77 |

Full machine-readable results: `deploy/security/trivy-swarm-{camera,orchestrator,mother,review}.json`.

## What the findings actually are

All four images share the identical `python:3.12-slim` (Debian "trixie") base layer, so the vulnerability set is identical across all of them — **every single HIGH/MEDIUM finding is in Debian OS packages inherited from the base image (`util-linux`/`mount`/`login`/`libsqlite3-0`/`perl-base`/etc.), not in this project's own pinned Python dependencies** (`jsonschema`, `pydantic`, `paho-mqtt`, `psycopg`, `numpy`, `pyyaml`). None of the project's own `requirements.txt` pins introduced a flagged CVE.

Most HIGH findings (`util-linux`, `mount`, `login`, `libmount1`, `libblkid1`, `libuuid1`, `libsmartcols1` — `CVE-2026-76642`, `CVE-2026-78408/9/10`) are **mount-namespace / privileged-helper escape bugs** that require host-level mount capabilities or `nsenter`/`setuid` paths the swarm containers never use — the Compose definitions already run every service `read_only: true`, non-root (`USER swarm`, UID 10001), without `CAP_SYS_ADMIN`, so these specific CVEs are not reachable through this deployment's actual attack surface, but they are real unpatched issues in the base image and worth tracking.

## Recommendation

- No CRITICAL findings — nothing here blocks the current local-CPU deployment.
- Before a real production/Jetson rollout, repin the Debian base (`python:3.12-slim` tracks `trixie`'s rolling package set) to a date-pinned digest, or move to `python:3.12-slim-bookworm`/distroless to reduce the OS-package surface, and re-run this scan as part of the release checklist (`deploy/rollback.sh` / CI).
- Re-run `trivy image <tag>` after every base-image bump; this was not automated into CI as part of this pass (see `docs/next-90-days.md`).
