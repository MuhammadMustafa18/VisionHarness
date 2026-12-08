// Prevents additional console window on Windows in release, DO NOT REMOVE!!
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Mutex;
use std::time::Duration;

use tauri::menu::{Menu, MenuItem};
use tauri::path::BaseDirectory;
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Manager, RunEvent, WindowEvent};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

/// The frontend talks to the Python backend on this fixed port.
const BACKEND_PORT: u16 = 8000;
/// The Python backend talks to the bundled Pi agent bridge on this port.
const PI_BRIDGE_PORT: u16 = 8787;

struct BackendProcess(Mutex<Option<CommandChild>>);
struct PiBridgeProcess(Mutex<Option<CommandChild>>);

fn port_open(port: u16) -> bool {
    let addr = format!("127.0.0.1:{port}");
    match addr.to_socket_addrs() {
        Ok(mut addrs) => addrs
            .next()
            .map(|a| TcpStream::connect_timeout(&a, Duration::from_millis(300)).is_ok())
            .unwrap_or(false),
        Err(_) => false,
    }
}

fn ensure_data_dir(app: &tauri::AppHandle) -> std::path::PathBuf {
    let data_dir = app
        .path()
        .app_data_dir()
        .unwrap_or_else(|_| std::path::PathBuf::from("."));
    if let Err(e) = std::fs::create_dir_all(&data_dir) {
        eprintln!("[visionharness] could not create data dir {data_dir:?}: {e}");
    }
    data_dir
}

/// Starts the bundled Python backend unless one is already listening (e.g. `tauri dev`
/// next to a running `uvicorn`).
fn start_backend(app: &tauri::AppHandle) {
    if port_open(BACKEND_PORT) {
        println!("[visionharness] reusing backend already listening on {BACKEND_PORT}");
        return;
    }

    let data_dir = ensure_data_dir(app);

    let sidecar = match app.shell().sidecar("visionharness-server") {
        Ok(cmd) => cmd,
        Err(e) => {
            eprintln!("[visionharness] backend sidecar unavailable: {e}");
            return;
        }
    };

    let spawned = sidecar
        .current_dir(data_dir.clone())
        .env("VISIONHARNESS_DATA_DIR", data_dir)
        .env("VISIONHARNESS_PORT", BACKEND_PORT.to_string())
        .env("VISIONHARNESS_HOST", "127.0.0.1")
        .env("PI_BRIDGE_URL", format!("http://127.0.0.1:{PI_BRIDGE_PORT}"))
        .env("VISIONHARNESS_USE_PI", "1")
        .env("PI_BRIDGE_REQUIRED", "0")
        .spawn();

    match spawned {
        Ok((mut rx, child)) => {
            app.manage(BackendProcess(Mutex::new(Some(child))));
            tauri::async_runtime::spawn(async move {
                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(line) | CommandEvent::Stderr(line) => {
                            print!("[backend] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Terminated(payload) => {
                            eprintln!("[visionharness] backend exited: {payload:?}");
                            break;
                        }
                        _ => {}
                    }
                }
            });
        }
        Err(e) => eprintln!("[visionharness] failed to start backend: {e}"),
    }
}

/// Starts the bundled Pi agent bridge unless one is already listening on PI_BRIDGE_PORT.
fn start_pi_bridge(app: &tauri::AppHandle) {
    if port_open(PI_BRIDGE_PORT) {
        println!("[visionharness] reusing Pi bridge already listening on {PI_BRIDGE_PORT}");
        return;
    }

    let data_dir = ensure_data_dir(app);

    let script_path = match app
        .path()
        .resolve("resources/pi-bridge.mjs", BaseDirectory::Resource)
    {
        Ok(p) if p.exists() => p,
        Ok(p) => {
            eprintln!("[visionharness] Pi bridge script missing at {p:?}");
            return;
        }
        Err(e) => {
            eprintln!("[visionharness] could not resolve Pi bridge script: {e}");
            return;
        }
    };

    let sidecar = match app.shell().sidecar("visionharness-node") {
        Ok(cmd) => cmd,
        Err(e) => {
            eprintln!("[visionharness] Pi node sidecar unavailable: {e}");
            return;
        }
    };

    let mut cmd = sidecar
        .args([script_path.to_string_lossy().to_string()])
        .current_dir(data_dir.clone())
        .env("VISIONHARNESS_DATA_DIR", data_dir)
        .env("PI_BRIDGE_PORT", PI_BRIDGE_PORT.to_string())
        .env(
            "VISIONHARNESS_API_URL",
            format!("http://127.0.0.1:{BACKEND_PORT}"),
        );

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            let backend_exe = exe_dir.join("visionharness-server.exe");
            if backend_exe.exists() {
                cmd = cmd.env(
                    "VISIONHARNESS_BACKEND_BIN",
                    backend_exe.to_string_lossy().to_string(),
                );
            }
        }
    }

    let spawned = cmd.spawn();

    match spawned {
        Ok((mut rx, child)) => {
            app.manage(PiBridgeProcess(Mutex::new(Some(child))));
            tauri::async_runtime::spawn(async move {
                while let Some(event) = rx.recv().await {
                    match event {
                        CommandEvent::Stdout(line) | CommandEvent::Stderr(line) => {
                            print!("[pi-bridge] {}", String::from_utf8_lossy(&line));
                        }
                        CommandEvent::Terminated(payload) => {
                            eprintln!("[visionharness] Pi bridge exited: {payload:?}");
                            break;
                        }
                        _ => {}
                    }
                }
            });
        }
        Err(e) => eprintln!("[visionharness] failed to start Pi bridge: {e}"),
    }
}

fn stop_sidecars(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<PiBridgeProcess>() {
        if let Some(child) = state.0.lock().ok().and_then(|mut c| c.take()) {
            let _ = child.kill();
        }
    }
    if let Some(state) = app.try_state::<BackendProcess>() {
        if let Some(child) = state.0.lock().ok().and_then(|mut c| c.take()) {
            let _ = child.kill();
        }
    }
}

fn setup_tray(app: &tauri::AppHandle) -> tauri::Result<()> {
    let show_i = MenuItem::with_id(app, "show", "Show VisionHarness", true, None::<&str>)?;
    let quit_i = MenuItem::with_id(app, "quit", "Quit & Stop Monitoring", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show_i, &quit_i])?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("VisionHarness — Live CCTV Monitoring")
        .on_menu_event(|app, event| match event.id.as_ref() {
            "show" => {
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.show();
                    let _ = w.unminimize();
                    let _ = w.set_focus();
                }
            }
            "quit" => {
                stop_sidecars(app);
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                if let Some(w) = app.get_webview_window("main") {
                    let _ = w.show();
                    let _ = w.unminimize();
                    let _ = w.set_focus();
                }
            }
        });

    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }
    let _tray = builder.build(app)?;
    Ok(())
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            start_backend(app.handle());
            start_pi_bridge(app.handle());
            if let Err(e) = setup_tray(app.handle()) {
                eprintln!("[visionharness] tray icon setup warning: {e}");
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                // Keep monitoring in the background by minimizing to the system tray
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
        .expect("error while running VisionHarness application");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            stop_sidecars(handle);
        }
    });
}
