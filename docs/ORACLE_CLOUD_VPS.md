# 24/7 Oracle Cloud Free Tier Setup (VisionHarness)

Run VisionHarness 24/7 on an Oracle Cloud Always-Free VM and connect from your PC or phone with zero port forwarding.

---

## 1. Create the Oracle Cloud VM

1. Open [Oracle Cloud Console](https://cloud.oracle.com/) → **Build → Compute → Create a VM instance**.
2. **Image and shape:**
   - **Image:** Click **Change image** → select **Canonical Ubuntu** (22.04 or 24.04) *(or keep Oracle Linux 9, which uses SSH user `opc`)*.
   - **Shape:** Click **Change shape** → **Ampere** → **VM.Standard.A1.Flex** (Always Free, 1–4 OCPUs, 6–24 GB RAM; fallback: **Specialty and previous generation → `VM.Standard.E2.1.Micro`**, or **AMD → `VM.Standard.E3.Flex` / `E4.Flex`** if free-tier shapes are out of capacity in your region).
3. **Security:** Leave defaults → **Next**.
4. **Networking:**
   - Ensure **Automatically assign public IPv4 address** is selected.
   - Under **Add SSH keys**, click **Download private key** (saves `.key` to your `Downloads` folder).
5. **Storage → Review:** Leave defaults → **Next** → **Create**.

---

## 2. SSH into the VM

Once the instance status is **Running**, copy its **Public IP address** and connect from PowerShell:

```powershell
# For Ubuntu:
ssh -i "$env:USERPROFILE\Downloads\<your-key>.key" ubuntu@<PUBLIC_IP>

# For Oracle Linux 9:
ssh -i "$env:USERPROFILE\Downloads\<your-key>.key" opc@<PUBLIC_IP>
```

---

## 3. Install Tailscale + VisionHarness (1-Line)

Run these two commands inside the VM:

```bash
curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up
curl -fsSL https://raw.githubusercontent.com/MuhammadMustafa18/VisionHarness/main/scripts/install_vps.sh | bash
```

The installer sets up `venv`, generates `VISIONHARNESS_API_TOKEN` in `.env`, enables the `visionharness.service` background daemon, and prints a pairing link:

```text
visionharness://pair?url=http://100.x.y.z:8000&token=vh_...
```

*(Need to print it again later? Run `./venv/bin/python -m visionharness.pair` inside `~/visionharness`.)*

---

## 4. Pair Your Desktop App (or Phone)

- **Desktop App:** Open **Settings → Server & VPS → Remote VPS**, paste the `visionharness://pair?...` link into **Quick Pair Link**, and click **Test & connect**.
- **Phone (no PC needed):** Install **Tailscale** on your phone, then open `http://100.x.y.z:8000` in your phone's browser (or use `cloudflared tunnel --url http://localhost:8000` on the VM for a public HTTPS link without Tailscale).
