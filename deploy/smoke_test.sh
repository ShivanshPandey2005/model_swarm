#!/usr/bin/env bash
# Live Docker Compose smoke test (laptop profile): boots the full swarm, lets the camera container
# replay the 30 held-out photos over mTLS MQTT, then reads the results back from Postgres.
#
#   ./deploy/smoke_test.sh            # policy Child 3
#   C3_LLM=1 ./deploy/smoke_test.sh   # Child 3 = LoRA SmolLM2-135M served by Ollama (needs `make child3-gguf`)
#
# Writes eval/reports/docker_smoke_test.md. Exit code 0 only if every check passes.
set -euo pipefail
cd "$(dirname "$0")/.."

COMPOSE=(docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.laptop.yml)
PROFILE_ARGS=()
SUFFIX=""
LLM_SVC=""
if [[ "${C3_LLM:-0}" == "1" ]]; then
  PROFILE_ARGS=(--profile llm)
  SUFFIX="_llm"
  LLM_SVC="ollama-child3"
  export SWARM_C3_BACKEND=ollama
fi
REPORT=eval/reports/docker_smoke_test${SUFFIX}.md
EXPECTED_FRAMES=${EXPECTED_FRAMES:-90}   # 30 photos x 3 still frames
PSQL=("${COMPOSE[@]}" exec -T postgres psql -U swarm_admin -d swarm -At -c)

make replay-set >/dev/null
test -f deploy/certs/ca.crt || ./deploy/make_certs.sh deploy/certs

"${COMPOSE[@]}" ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} down -v --remove-orphans >/dev/null 2>&1 || true
t0=$(date +%s)
# Images are built once (`BUILD=1`, or the first time); later runs reuse them and need no registry access.
if [[ "${BUILD:-0}" == "1" ]] || ! docker image inspect deploy-orchestrator >/dev/null 2>&1; then
  "${COMPOSE[@]}" build camera child1 child2 child3 orchestrator
fi
"${COMPOSE[@]}" ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} up -d --no-build --wait --wait-timeout 600 \
  broker postgres child1 child2 child3 orchestrator ${LLM_SVC}
"${COMPOSE[@]}" up -d camera
boot_s=$(( $(date +%s) - t0 ))

echo "Waiting for the orchestrator to record ${EXPECTED_FRAMES} frame traces..."
for _ in $(seq 1 240); do
  n=$("${PSQL[@]}" "SELECT COUNT(*) FROM traces;" 2>/dev/null || echo 0)
  [[ "$n" -ge "$EXPECTED_FRAMES" ]] && break
  sleep 2
done
sleep 3

traces=$("${PSQL[@]}" "SELECT COUNT(*) FROM traces;")
actions=$("${PSQL[@]}" "SELECT final_action || '=' || COUNT(*) FROM traces GROUP BY final_action ORDER BY 1;" | paste -sd' ' -)
lat=$("${PSQL[@]}" "SELECT ROUND(percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)::numeric,1) || ' / ' || ROUND(percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::numeric,1) FROM traces WHERE final_action <> 'ignore';")
events=$("${PSQL[@]}" "SELECT COUNT(*) FROM events;")
escalations=$("${PSQL[@]}" "SELECT COUNT(*) FROM escalations;")
c1_timeouts=$("${PSQL[@]}" "SELECT COUNT(*) FROM escalations WHERE reason ILIKE '%timeout%';")
orders=$("${PSQL[@]}" "SELECT order_id || ':' || received_qty || '/' || expected_qty || ':' || status FROM orders WHERE order_id LIKE 'PO-DISTILL-%' AND received_qty > 0 ORDER BY 1;" | paste -sd' ' -)

# Offline check: the swarm network is `internal`, so a container must fail to reach the internet.
if "${COMPOSE[@]}" exec -T orchestrator python -c "import socket; socket.create_connection(('1.1.1.1', 443), timeout=3)" >/dev/null 2>&1; then
  egress="FAIL (orchestrator reached 1.1.1.1:443)"
else
  egress="PASS (no route out of swarm_isolated)"
fi
# mTLS check: a client without a certificate must be refused by the broker.
if "${COMPOSE[@]}" exec -T orchestrator python -c "
import ssl, socket
ctx = ssl.create_default_context(cafile='/certs/ca.crt'); ctx.check_hostname = False
with socket.create_connection(('broker', 8883), timeout=3) as s:
    with ctx.wrap_socket(s, server_hostname='broker') as t:
        t.send(b'\x10\x0c\x00\x04MQTT\x04\x02\x00\x3c\x00\x00'); assert t.recv(4)
" >/dev/null 2>&1; then
  mtls="FAIL (broker accepted a client without a certificate)"
else
  mtls="PASS (certificate-less client refused)"
fi
c3_backend=$("${COMPOSE[@]}" exec -T child3 printenv SWARM_C3_BACKEND | tr -d '\r')

status=PASS
[[ "$traces" -ge "$EXPECTED_FRAMES" ]] || status=FAIL
[[ "$c1_timeouts" -eq 0 ]] || status=FAIL
[[ "$egress" == PASS* && "$mtls" == PASS* ]] || status=FAIL

cat > "$REPORT" <<EOF
# Docker Compose live smoke test ($(date -u +%Y-%m-%dT%H:%MZ))

Command: \`$([[ -n "$SUFFIX" ]] && echo 'C3_LLM=1 ')./deploy/smoke_test.sh\` on $(uname -sm), $(docker version --format 'Docker {{.Server.Version}}' 2>/dev/null).
Stack: Mosquitto 2.0 (mTLS, per-role ACL) + Postgres 16 + camera (replaying the 30 held-out photos, 3 still
frames each) + Child 1 \`${CHILD1_VERSION:-child1-yolo26n-oi-v1}\` + Child 2 \`${CHILD2_VERSION:-child2-student-dinov2s-mlx-v1}\`
+ Child 3 backend \`${c3_backend}\` + orchestrator, on an \`internal: true\` network.

| Check | Result |
|---|---|
| Overall | **${status}** |
| Boot to healthy (images prebuilt) | ${boot_s} s |
| Frame traces recorded (expected ${EXPECTED_FRAMES}) | ${traces} |
| Final actions | ${actions} |
| Orchestrator latency p50 / p95, non-ignored frames (ms) | ${lat} |
| Events logged / escalations opened | ${events} / ${escalations} |
| Escalations caused by a child timeout | ${c1_timeouts} |
| Orders updated | ${orders:-none} |
| No internet egress from containers | ${egress} |
| Broker refuses clients without a certificate | ${mtls} |
EOF
cat "$REPORT"
[[ "${KEEP_UP:-0}" == "1" ]] || "${COMPOSE[@]}" ${PROFILE_ARGS[@]+"${PROFILE_ARGS[@]}"} down -v >/dev/null 2>&1
[[ "$status" == PASS ]]
