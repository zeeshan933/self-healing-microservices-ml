#!/usr/bin/env bash
# One-command setup: creates .env (asks for email settings), then builds/pulls and starts everything.
#   ./setup.sh           -> build images locally and start
#   ./setup.sh --pull    -> pull pre-built images from Docker Hub and start
set -euo pipefail
cd "$(dirname "$0")"

command -v docker >/dev/null || { echo "Docker is not installed: https://docs.docker.com/engine/install/"; exit 1; }
docker compose version >/dev/null || { echo "Docker Compose v2 plugin is required."; exit 1; }

set_env() {  # set_env KEY VALUE  (replace or append in .env)
  local key="$1" val="$2"
  if grep -q "^${key}=" .env; then
    sed -i "s|^${key}=.*|${key}=${val//|/\\|}|" .env
  else
    echo "${key}=${val}" >> .env
  fi
}

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
  read -r -p "Configure email alerts now? [y/N] " ans
  if [[ "${ans,,}" == y* ]]; then
    read -r -p "SMTP host [smtp.gmail.com]: " h;   set_env SMTP_HOST "${h:-smtp.gmail.com}"
    read -r -p "SMTP port [587]: " p;              set_env SMTP_PORT "${p:-587}"
    read -r -p "SMTP user (email): " u;            set_env SMTP_USER "$u"
    read -r -s -p "SMTP password / app password: " pw; echo; set_env SMTP_PASS "$pw"
    read -r -p "Send alerts to [$u]: " to;         set_env ALERT_EMAIL_TO "${to:-$u}"
  else
    echo "Skipping email; alerts will be written to logs/guardrail_alerts.log"
  fi
fi

mkdir -p logs

if [ "${1:-}" = "--pull" ]; then
  docker compose pull
  docker compose up -d
else
  docker compose up -d --build
fi

echo
docker compose ps
echo
echo "Done. Useful commands:"
echo "  docker compose logs -f guardrail     # live guardrail output"
echo "  tail -f logs/guardrail_alerts.log    # alert log"
echo "  docker compose down                  # stop everything"
echo "  Prometheus: http://localhost:9090   cAdvisor: http://localhost:8080"
