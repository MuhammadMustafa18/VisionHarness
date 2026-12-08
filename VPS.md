# 24/7 Cloud VPS Deployment (Oracle Free Tier, Hetzner, DigitalOcean)

Run VisionHarness headless on any Linux VPS so your CCTV streams, YOLO/ByteTrack inference, dwell-time rules, and alerts keep running 24/7 even when your laptop is off. Connect from the VisionHarness desktop app (or browser) over **Tailscale** or **Cloudflare Tunnel**.

## Recommended Free / Low-Cost Hosts
- **Oracle Cloud Always Free ARM (4 OCPUs, 24 GB RAM, $0/mo):** Plenty of CPU and RAM for multiple live `yolo11n.pt` CCTV streams 24/7.
- **Hetzner / DigitalOcean / Vultr (4 GB+ RAM):** Great for 1–3 CPU streams or GPU instances for high-FPS multi-camera walls.

## 1. Deploy on Your VPS (One Command)

SSH into your Ubuntu/Debian/Oracle Linux VPS with Docker installed:

```bash
git clone https://github.com/MuhammadMustafa18/VisionHarness.git
cd VisionHarness
chmod +x scripts/deploy_vps.sh
./scripts/deploy_vps.sh
```

What `deploy_vps.sh` does:
1. Generates a secure `VISIONHARNESS_API_TOKEN` in `.env` (protecting `/api/*`, `/output/*`, and `/uploads/*` via Bearer / `?token=` auth).
2. Builds and launches both `visionharness-backend` (port `8000`) and `visionharness-bridge` (Pi + ACP) with `restart: unless-stopped`.
3. Persists sessions, alert screenshots, workflows, and Hugging Face models in `./vps-data` — and automatically resumes saved CCTV streams and alert rules after a VPS reboot.

## 2. Connect Privately (Choose One)

### Option A: Tailscale (Recommended — Zero Open Ports)
Install Tailscale on both your VPS and your laptop/phone:
```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
tailscale ip -4   # e.g. 100.64.0.12
```
In the VisionHarness desktop app:
1. Click **Settings** in the bottom-left sidebar.
2. Select **Remote VPS (24/7 Cloud)**.
3. Enter `http://<TAILSCALE_IP>:8000` and paste your `VISIONHARNESS_API_TOKEN`.
4. Click **Test & Connect VPS**.

### Option B: Cloudflare Tunnel (HTTPS URL)
Set `CLOUDFLARE_TUNNEL_TOKEN` in `.env` pointing to `http://visionharness-backend:8000`, then run:
```bash
docker compose -f docker-compose.vps.yml --profile tunnel up -d
```
Connect the desktop app to `https://cctv.yourdomain.com` + your `VISIONHARNESS_API_TOKEN`.

## 3. Reaching Home/Office RTSP Cameras from a Cloud VPS
Because private LAN cameras (`192.168.x.x`) aren't directly reachable from the public internet, use one of:
- **Tailscale Subnet Router (easiest):** Run `tailscale up --advertise-routes=192.168.1.0/24` on an always-on device at the camera site (e.g., Raspberry Pi, mini-PC, or router). Your VPS can then pull `rtsp://192.168.1.42:554/...` directly as if it were on the same LAN.
- **RTSP Push (MediaMTX):** Push the camera stream outbound from the local network to a MediaMTX instance on your VPS.
