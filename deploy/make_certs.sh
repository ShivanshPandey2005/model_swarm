#!/usr/bin/env bash
set -euo pipefail

CERT_DIR="${1:-deploy/certs}"
mkdir -p "$CERT_DIR"
chmod 700 "$CERT_DIR"

CA_KEY="$CERT_DIR/ca.key"
CA_CRT="$CERT_DIR/ca.crt"

if [[ ! -f "$CA_CRT" || ! -f "$CA_KEY" ]]; then
  openssl genrsa -out "$CA_KEY" 4096
  openssl req -x509 -new -nodes -key "$CA_KEY" -sha256 -days 825 \
    -subj "/CN=swarm-internal-ca/O=ModelSwarm" \
    -out "$CA_CRT"
fi

# Broker server certificate with SANs for Docker service name and localhost.
BROKER_EXT="$CERT_DIR/broker.ext"
cat > "$BROKER_EXT" <<'EOF'
authorityKeyIdentifier=keyid,issuer
basicConstraints=CA:FALSE
keyUsage=digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:broker,DNS:mosquitto,DNS:localhost,IP:127.0.0.1
EOF

openssl genrsa -out "$CERT_DIR/broker.key" 2048
openssl req -new -key "$CERT_DIR/broker.key" \
  -subj "/CN=broker/O=ModelSwarm" \
  -out "$CERT_DIR/broker.csr"
openssl x509 -req -in "$CERT_DIR/broker.csr" \
  -CA "$CA_CRT" -CAkey "$CA_KEY" -CAcreateserial \
  -out "$CERT_DIR/broker.crt" -days 365 -sha256 -extfile "$BROKER_EXT"
rm -f "$CERT_DIR/broker.csr" "$BROKER_EXT"

# Client certificates: CN becomes the Mosquitto ACL identity.
CLIENT_EXT="$CERT_DIR/client.ext"
cat > "$CLIENT_EXT" <<'EOF'
authorityKeyIdentifier=keyid,issuer
basicConstraints=CA:FALSE
keyUsage=digitalSignature
extendedKeyUsage=clientAuth
EOF

for ROLE in camera orchestrator child1 child2 child3 mother review; do
  openssl genrsa -out "$CERT_DIR/${ROLE}.key" 2048
  openssl req -new -key "$CERT_DIR/${ROLE}.key" \
    -subj "/CN=${ROLE}/O=ModelSwarm" \
    -out "$CERT_DIR/${ROLE}.csr"
  openssl x509 -req -in "$CERT_DIR/${ROLE}.csr" \
    -CA "$CA_CRT" -CAkey "$CA_KEY" -CAcreateserial \
    -out "$CERT_DIR/${ROLE}.crt" -days 365 -sha256 -extfile "$CLIENT_EXT"
  rm -f "$CERT_DIR/${ROLE}.csr"
  chmod 600 "$CERT_DIR/${ROLE}.key"
  chmod 644 "$CERT_DIR/${ROLE}.crt"
done

rm -f "$CLIENT_EXT"
chmod 600 "$CA_KEY" "$CERT_DIR/broker.key"
chmod 644 "$CA_CRT" "$CERT_DIR/broker.crt"
echo "Generated CA, broker, and service certificates in $CERT_DIR"
