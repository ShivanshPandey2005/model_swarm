#!/usr/bin/env bash
set -euo pipefail

# Lock down edge device and GPU server on the isolated VLAN (run as root on Ubuntu/JetPack).
GPU_SERVER_IP="${GPU_SERVER_IP:-10.42.0.10}"
EDGE_DEVICE_IP="${EDGE_DEVICE_IP:-10.42.0.20}"
ROLE="${1:-edge}"

ufw --force reset
ufw default deny incoming
ufw default deny outgoing

# Allow loopback (Ollama listens on 127.0.0.1 only).
ufw allow in on lo
ufw allow out on lo

# Allow DNS/NTP disabled; isolated VLAN has no default route to the internet.
if [[ "$ROLE" == "edge" ]]; then
  ufw allow in proto tcp from "$GPU_SERVER_IP" to any port 8883 comment "MQTT mTLS from GPU server"
  ufw allow in proto tcp from "$GPU_SERVER_IP" to any port 22 comment "SSH updates from GPU server"
  ufw allow out proto tcp to "$GPU_SERVER_IP" port 8883,5432,11434 comment "Private LAN swarm/DB/mother"
elif [[ "$ROLE" == "gpu" ]]; then
  ufw allow in proto tcp from "$EDGE_DEVICE_IP" to any port 8883,5432,11434 comment "Private LAN from edge"
  ufw allow out proto tcp to "$EDGE_DEVICE_IP" port 8883,22 comment "MQTT and updates to edge"
else
  echo "Usage: $0 [edge|gpu]" >&2
  exit 1
fi

ufw --force enable
ufw status verbose
