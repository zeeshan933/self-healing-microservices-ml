#!/bin/sh
# Auto-start for the guardrail container:
#   1. wait for Prometheus  2. optional test email  3. run guardrail forever
set -e

PROMETHEUS_URL="${PROMETHEUS_URL:-http://prometheus:9090}"
MODEL_DIR="${MODEL_DIR:-models}"
export PROMETHEUS_URL

echo "[entrypoint] Waiting for Prometheus at ${PROMETHEUS_URL} ..."
i=0
until curl -fsS "${PROMETHEUS_URL}/-/ready" >/dev/null 2>&1; do
  i=$((i + 1))
  if [ "$i" -ge 60 ]; then
    echo "[entrypoint] Prometheus not ready after 120s; starting guardrail anyway."
    break
  fi
  sleep 2
done

if ! docker info >/dev/null 2>&1; then
  echo "[entrypoint] WARNING: cannot reach Docker daemon. Mount /var/run/docker.sock so the guardrail can restart containers."
fi

if [ -n "${SMTP_HOST}" ] && [ -n "${SMTP_USER}" ] && [ -n "${SMTP_PASS}" ] && [ -n "${ALERT_EMAIL_TO}" ]; then
  echo "[entrypoint] SMTP configured -> alerts will be emailed to ${ALERT_EMAIL_TO}"
  case "$(echo "${SEND_TEST_EMAIL:-false}" | tr 'A-Z' 'a-z')" in
    1|true|yes) python scripts/guardrail.py --no_dotenv --test_email || true ;;
  esac
else
  echo "[entrypoint] SMTP not configured -> alerts only written to logs/guardrail_alerts.log"
fi

set -- --no_dotenv --model_dir "${MODEL_DIR}" "$@"
case "$(echo "${GUARDRAIL_DRY_RUN:-false}" | tr 'A-Z' 'a-z')" in
  1|true|yes) set -- "$@" --dry_run ;;
esac
if [ -n "${GUARDRAIL_STACKS}" ]; then
  # shellcheck disable=SC2086
  set -- "$@" --stacks ${GUARDRAIL_STACKS}
fi

echo "[entrypoint] Starting: python scripts/guardrail.py $*"
exec python scripts/guardrail.py "$@"
