#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${VISIONHARNESS_REPO_URL:-https://github.com/MuhammadMustafa18/VisionHarness.git}"
INSTALL_DIR="${VISIONHARNESS_DIR:-$HOME/visionharness}"
PORT="${VISIONHARNESS_PORT:-8000}"

echo "==> Installing VisionHarness VPS Server into $INSTALL_DIR"

if [ -d "$INSTALL_DIR/.git" ]; then
  git -C "$INSTALL_DIR" pull --ff-only
else
  git clone --depth 1 "$REPO_URL" "$INSTALL_DIR"
fi

cd "$INSTALL_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 is required. Install python3 and python3-venv first." >&2
  exit 1
fi

if [ ! -d "venv" ]; then
  python3 -m venv venv
fi

./venv/bin/pip install --upgrade pip -q
./venv/bin/pip install -r requirements.txt -q

if command -v npm >/dev/null 2>&1 && [ -d "web" ]; then
  echo "==> Building VisionHarness Web/Phone UI (web/out)..."
  (cd web && npm ci --silent && npm run build) || echo "Warning: web UI build skipped."
fi

if [ ! -f ".env" ]; then
  touch .env
fi

if ! grep -q "^VISIONHARNESS_API_TOKEN=" .env; then
  TOKEN=$(python3 -c "import secrets; print('vh_' + secrets.token_urlsafe(24))")
  echo "VISIONHARNESS_API_TOKEN=$TOKEN" >> .env
fi

# Install systemd user service if systemd is available
if command -v systemctl >/dev/null 2>&1 && systemctl --user status >/dev/null 2>&1; then
  mkdir -p "$HOME/.config/systemd/user"
  cat > "$HOME/.config/systemd/user/visionharness.service" <<EOF
[Unit]
Description=VisionHarness 24/7 CV Server
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
EnvironmentFile=$INSTALL_DIR/.env
ExecStart=$INSTALL_DIR/venv/bin/python -m uvicorn visionharness.server:app --host 0.0.0.0 --port $PORT
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable --now visionharness.service
  echo "==> systemd user service 'visionharness.service' enabled and started."
else
  echo "==> Start server manually with:"
  echo "    cd $INSTALL_DIR && ./venv/bin/python -m uvicorn visionharness.server:app --host 0.0.0.0 --port $PORT"
fi

echo ""
./venv/bin/python -m visionharness.pair --port "$PORT"
