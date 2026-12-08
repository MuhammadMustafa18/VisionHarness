#!/usr/bin/env bash
# One-command 24/7 VPS deployment for VisionHarness (Oracle Free Tier, Hetzner, Ubuntu, Debian).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v docker >/dev/null 2>&1; then
  echo "error: docker is not installed. Install it first: curl -fsSL https://get.docker.com | sh" >&2
  exit 1
fi

if [ ! -f .env ]; then
  if [ -f .env.example ]; then
    cp .env.example .env
  else
    touch .env
  fi
fi

# Ensure a strong API token is generated so remote endpoints are protected by default
if ! grep -q "^VISIONHARNESS_API_TOKEN=.\+" .env; then
  TOKEN="$(openssl rand -hex 24 2>/dev/null || python3 -c 'import secrets; print(secrets.token_hex(24))')"
  printf "\nVISIONHARNESS_API_TOKEN=%s\n" "$TOKEN" >> .env
  echo "==> Generated VISIONHARNESS_API_TOKEN in .env"
else
  TOKEN="$(grep '^VISIONHARNESS_API_TOKEN=' .env | head -n1 | cut -d= -f2-)"
fi

mkdir -p vps-data

echo "==> Building and starting VisionHarness 24/7 VPS stack..."
if [ -n "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]; then
  docker compose -f docker-compose.vps.yml --profile tunnel up -d --build
else
  docker compose -f docker-compose.vps.yml up -d --build
fi

TAILSCALE_IP=""
if command -v tailscale >/dev/null 2>&1; then
  TAILSCALE_IP="$(tailscale ip -4 2>/dev/null | head -n1 || true)"
fi

echo ""
echo "=================================================================="
echo " VisionHarness 24/7 VPS is running!"
echo "=================================================================="
if [ -n "$TAILSCALE_IP" ]; then
  echo " Tailscale URL : http://${TAILSCALE_IP}:8000"
else
  echo " Server URL    : http://<YOUR_VPS_IP>:8000"
fi
echo " Access Token  : ${TOKEN}"
echo ""
echo " Open the VisionHarness desktop app -> Settings -> Remote VPS,"
echo " paste the URL and Access Token, and click 'Test & Connect VPS'."
echo "=================================================================="
