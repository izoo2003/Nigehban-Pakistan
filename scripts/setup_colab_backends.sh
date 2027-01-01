#!/usr/bin/env bash
# Start Kafka and TimescaleDB on a free Colab CPU runtime. No Docker.
set -euo pipefail

KAFKA_VERSION="${KAFKA_VERSION:-3.9.1}"
KAFKA_DIR="/opt/kafka"
# Kafka 3.9 default config/server.properties is ZooKeeper. KRaft uses this file.
KAFKA_CONFIG="${KAFKA_DIR}/config/kraft/server.properties"
PG_VERSION="${PG_VERSION:-16}"

if [[ "${COLAB_BACKENDS_ALLOW:-}" != "1" ]]; then
  echo "Refusing to install Kafka/TimescaleDB unless COLAB_BACKENDS_ALLOW=1" >&2
  exit 1
fi

log() { echo "[setup] $*"; }

export DEBIAN_FRONTEND=noninteractive
log "Ubuntu $(lsb_release -ds 2>/dev/null || true)"
log "Installing Java and download tools"
apt-get update -qq
apt-get install -y -qq openjdk-17-jre-headless curl ca-certificates gnupg lsb-release wget apt-transport-https

if [[ ! -x "${KAFKA_DIR}/bin/kafka-server-start.sh" ]]; then
  log "Downloading Kafka ${KAFKA_VERSION}"
  curl -fsSL "https://archive.apache.org/dist/kafka/${KAFKA_VERSION}/kafka_2.13-${KAFKA_VERSION}.tgz" \
    | tar -xz -C /opt
  ln -sfn "/opt/kafka_2.13-${KAFKA_VERSION}" "${KAFKA_DIR}"
fi

if [[ ! -f "${KAFKA_CONFIG}" ]]; then
  echo "Kafka KRaft config missing: ${KAFKA_CONFIG}" >&2
  exit 1
fi

if ! "${KAFKA_DIR}/bin/kafka-broker-api-versions.sh" --bootstrap-server 127.0.0.1:9092 >/dev/null 2>&1; then
  log "Formatting and starting Kafka in KRaft mode"
  rm -rf /tmp/kraft-combined-logs
  CLUSTER_ID="$("${KAFKA_DIR}/bin/kafka-storage.sh" random-uuid)"
  "${KAFKA_DIR}/bin/kafka-storage.sh" format --standalone -t "${CLUSTER_ID}" -c "${KAFKA_CONFIG}"
  "${KAFKA_DIR}/bin/kafka-server-start.sh" -daemon "${KAFKA_CONFIG}"
  ready=0
  for _ in $(seq 1 40); do
    if "${KAFKA_DIR}/bin/kafka-broker-api-versions.sh" --bootstrap-server 127.0.0.1:9092 >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 1
  done
  if [[ "${ready}" != "1" ]]; then
    echo "Kafka did not start on 127.0.0.1:9092" >&2
    tail -n 80 /opt/kafka/logs/server.log 2>/dev/null || true
    ls -l /opt/kafka/logs 2>/dev/null || true
    exit 1
  fi
fi
log "Kafka is up on 127.0.0.1:9092"

CODENAME="$(lsb_release -c -s)"
log "Installing PostgreSQL ${PG_VERSION} and TimescaleDB for ${CODENAME}"
apt-get install -y -qq postgresql-common
/usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y
echo "deb https://packagecloud.io/timescale/timescaledb/ubuntu/ ${CODENAME} main" \
  > /etc/apt/sources.list.d/timescaledb.list
# Colab has no tty. A second run must overwrite the key without asking.
rm -f /etc/apt/trusted.gpg.d/timescaledb.gpg
wget --quiet -O - https://packagecloud.io/timescale/timescaledb/gpgkey \
  | gpg --batch --yes --no-tty --dearmor -o /etc/apt/trusted.gpg.d/timescaledb.gpg
apt-get update -qq
apt-get install -y -qq "timescaledb-2-postgresql-${PG_VERSION}" "postgresql-client-${PG_VERSION}"

# Colab often has no systemd. Prefer pg_ctlcluster, then service.
if command -v pg_ctlcluster >/dev/null 2>&1; then
  pg_ctlcluster "${PG_VERSION}" main start || true
fi
service postgresql start || true

if ! sudo -u postgres psql -c "SELECT 1" >/dev/null; then
  echo "PostgreSQL did not start" >&2
  exit 1
fi

CONF="/etc/postgresql/${PG_VERSION}/main/postgresql.conf"
if [[ -f "${CONF}" ]]; then
  if grep -q "^shared_preload_libraries" "${CONF}"; then
    sed -i "s/^shared_preload_libraries.*/shared_preload_libraries = 'timescaledb'/" "${CONF}"
  else
    echo "shared_preload_libraries = 'timescaledb'" >> "${CONF}"
  fi
  if command -v pg_ctlcluster >/dev/null 2>&1; then
    pg_ctlcluster "${PG_VERSION}" main restart || true
  fi
  service postgresql restart || true
fi

sudo -u postgres psql -c "CREATE USER traffic WITH PASSWORD 'traffic' SUPERUSER;" || true
sudo -u postgres psql -c "CREATE DATABASE traffic OWNER traffic;" || true
sudo -u postgres psql -d traffic -c "CREATE EXTENSION IF NOT EXISTS timescaledb;"
log "Kafka and TimescaleDB are up"
