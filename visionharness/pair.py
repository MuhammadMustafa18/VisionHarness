"""Generate a 1-click pairing link for VisionHarness Settings -> Server & VPS."""

import argparse
import os
import socket
import subprocess
import urllib.parse


def _detect_host_ip() -> str:
    # 1. Prefer Tailscale IPv4 if available (zero-port-forwarding private mesh)
    try:
        out = subprocess.check_output(["tailscale", "ip", "-4"], text=True, timeout=2).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass

    # 2. Fallback to primary outbound LAN/VPS IP
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def _read_env_token(env_path: str = ".env") -> str:
    token = os.getenv("VISIONHARNESS_API_TOKEN", "").strip()
    if token:
        return token
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("VISIONHARNESS_API_TOKEN="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Print VisionHarness remote pairing link")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--url", type=str, default="", help="Override server URL (e.g. https://cam.example.com)")
    args = parser.parse_args()

    url = args.url.strip() or f"http://{_detect_host_ip()}:{args.port}"
    token = _read_env_token()
    params = {"url": url}
    if token:
        params["token"] = token
    pair_uri = f"visionharness://pair?{urllib.parse.urlencode(params)}"

    print("============================================================")
    print("VisionHarness Remote Pairing Link (paste in Settings -> Server & VPS):")
    print(f"  {pair_uri}")
    print("============================================================")


if __name__ == "__main__":
    main()
