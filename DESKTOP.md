# VisionHarness Desktop

The desktop app is the same `web/` UI plus the same Python CV backend and Pi agent bridge, packaged by Tauri. There is no second frontend — every UI change lands in the desktop build the next time you rebuild, and opening the app starts both sidecars automatically (zero terminals needed).

## Layout

| Path | Purpose |
| --- | --- |
| `web/` | Next.js UI. `next build` exports a static bundle to `web/out`. |
| `web/src-tauri/` | Tauri shell. Starts/stops both `visionharness-server` (Python) and `visionharness-node` (`pi-bridge.mjs`) with the window. |
| `packaging/visionharness-server.spec` | PyInstaller recipe for the Python backend binary. |
| `scripts/build_desktop.ps1` | Windows PowerShell one-command builder (sidecars + `.msi` / `-setup.exe`). |
| `scripts/build_desktop.sh` | Bash builder for Git Bash / Unix shells. |

## Build installers

On Windows (PowerShell):

```powershell
.\scripts\build_desktop.ps1
```

Outputs on Windows:

- `web/src-tauri/target/release/bundle/msi/VisionHarness_0.1.0_x64_en-US.msi`
- `web/src-tauri/target/release/bundle/nsis/VisionHarness_0.1.0_x64-setup.exe`

Rebuild only the UI (reusing already-built sidecars):

```powershell
.\scripts\build_desktop.ps1 -SkipBackend -SkipPi
```

## Develop with hot reload

```bash
# terminal 1 – Python backend
python -m uvicorn visionharness.server:app --port 8000

# terminal 2 – Tauri window pointed at the Next dev server
cd web && npm run tauri dev
```

`tauri dev` runs `npm run dev` for you. The shell reuses a backend that is
already listening on port 8000 instead of starting its own.

## Runtime data

The installed app keeps writable state outside the install directory, in the
Tauri app-data folder (Windows: `%APPDATA%\com.visionharness.desktop`):

```
sessions/      chat history & memory
uploads/       uploaded footage
output/        rendered tracking videos & alert screenshots
workflows/     saved workflow specs
models_cache/  downloaded Hugging Face YOLO weights
.env           API keys (ANTHROPIC_*, GEMINI_API_KEY, etc.)
```

The sidecar receives this folder as `VISIONHARNESS_DATA_DIR`; a repo checkout
keeps using `./sessions`, `./uploads`, `./output`, `./workflows`.

## API key

The agent needs a Gemini key. For the installed app, create
`%APPDATA%\com.visionharness.desktop\.env`:

```
GEMINI_API_KEY=...
```

For a checkout, the existing root `.env` is used.
