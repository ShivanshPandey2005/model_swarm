#!/bin/sh
# One-shot `volume-init` service: runs as root before every other container.
#
# 1. mTLS keys. deploy/make_certs.sh leaves keys 0600 and owned by the host user, which the
#    non-root containers (swarm UID 10001, mosquitto UID 1883) cannot read through a bind mount.
#    Each role's CA cert, cert and key are copied into its own sub-directory of the `certs_vol`
#    volume, owned by the UID that role runs as, key mode 0400. Services mount only their own
#    sub-directory (volume subpath), so no container can read another role's key.
# 2. Shared data volumes (frames, crops, logs) are created root-owned by Docker; hand them to
#    the swarm user so the camera and Child 1 can write to them.
set -eu

SRC=/src-certs
DST=/certs

install_role() {
  role="$1"; uid="$2"
  mkdir -p "$DST/$role"
  cp "$SRC/ca.crt" "$DST/$role/ca.crt"
  cp "$SRC/$role.crt" "$DST/$role/$role.crt"
  cp "$SRC/$role.key" "$DST/$role/$role.key"
  chown -R "$uid:$uid" "$DST/$role"
  chmod 0500 "$DST/$role"
  chmod 0444 "$DST/$role/ca.crt" "$DST/$role/$role.crt"
  chmod 0400 "$DST/$role/$role.key"
}

for role in camera orchestrator child1 child2 child3 mother review; do
  install_role "$role" 10001
done
install_role broker 1883

for d in /var/swarm/frames /var/swarm/crops /var/log/swarm; do
  mkdir -p "$d"
  chown 10001:10001 "$d"
done
echo "volume-init: certs installed per role; data volumes owned by UID 10001"
