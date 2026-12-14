mod config;
mod monitor;

use config::{AlertScope, DesktopConfig, DEFAULT_SERVER_URL, LOCAL_DEV_SERVER_URL};
use monitor::{spawn_background_monitor, MonitorRuntime};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tauri::{
    image::Image,
    menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager, State, WindowEvent,
};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt};
use tauri_plugin_notification::NotificationExt;
use tokio::sync::Notify;

struct SharedDesktopState {
    config: Arc<RwLock<DesktopConfig>>,
    config_dir: PathBuf,
    wake_now: Arc<Notify>,
}

fn show_and_focus_main(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

#[tauri::command]
fn get_desktop_config(state: State<'_, SharedDesktopState>) -> DesktopConfig {
    state
        .config
        .read()
        .map(|g| g.clone())
        .unwrap_or_default()
}

#[tauri::command]
fn sync_monitor_location(
    state: State<'_, SharedDesktopState>,
    name: String,
    county: String,
    lat: f64,
    lon: f64,
) {
    if let Ok(mut cfg) = state.config.write() {
        let clean_name = name.trim();
        if !clean_name.is_empty() {
            cfg.monitored_name = clean_name.to_string();
        }
        let clean_county = county.trim().trim_end_matches(" County").trim();
        if !clean_county.is_empty() {
            cfg.monitored_county = clean_county.to_string();
        }
        cfg.monitored_lat = lat;
        cfg.monitored_lon = lon;
        cfg.save(&state.config_dir);
    }
}

#[tauri::command]
fn set_server_url(app: AppHandle, state: State<'_, SharedDesktopState>, url: String) {
    let cleaned = url.trim().trim_end_matches('/').to_string();
    if !(cleaned.starts_with("https://") || cleaned.starts_with("http://")) {
        return;
    }
    if let Ok(mut cfg) = state.config.write() {
        cfg.server_url = cleaned.clone();
        cfg.save(&state.config_dir);
    }
    let _ = app.emit("heeler://server-changed", cleaned);
    state.wake_now.notify_one();
}

#[tauri::command]
fn trigger_alert_check(state: State<'_, SharedDesktopState>) {
    state.wake_now.notify_one();
}

#[tauri::command]
fn send_test_notification(app: AppHandle, state: State<'_, SharedDesktopState>) {
    let cfg = state
        .config
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    let _ = app
        .notification()
        .builder()
        .title("Heeler Weather — Native Alert Test")
        .body(&format!(
            "Native OS severe weather alerts are active for {}, AR ({} Co.) via {}.",
            cfg.monitored_name, cfg.monitored_county, cfg.server_url
        ))
        .show();
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_and_focus_main(app);
        }))
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_autostart::init(
            MacosLauncher::LaunchAgent,
            Some(vec!["--minimized"]),
        ))
        .invoke_handler(tauri::generate_handler![
            get_desktop_config,
            sync_monitor_location,
            set_server_url,
            trigger_alert_check,
            send_test_notification
        ])
        .setup(|app| {
            let config_dir = app
                .path()
                .app_config_dir()
                .unwrap_or_else(|_| PathBuf::from("."));
            let initial_cfg = DesktopConfig::load(&config_dir);
            let config = Arc::new(RwLock::new(initial_cfg.clone()));
            let wake_now = Arc::new(Notify::new());

            app.manage(SharedDesktopState {
                config: Arc::clone(&config),
                config_dir: config_dir.clone(),
                wake_now: Arc::clone(&wake_now),
            });

            // Build native System Tray menu
            let status_item = MenuItem::with_id(
                app,
                "status",
                format!("Monitoring {} · heelerwn.com", initial_cfg.monitored_name),
                false,
                None::<&str>,
            )?;
            let show_item = MenuItem::with_id(app, "show", "Show Heeler Weather", true, None::<&str>)?;
            let radar_item = MenuItem::with_id(app, "open_radar", "Open Live NEXRAD Radar", true, None::<&str>)?;

            let check_item = MenuItem::with_id(
                app,
                "check_warnings",
                "Check Severe Warnings Now",
                true,
                None::<&str>,
            )?;
            let test_notif_item = MenuItem::with_id(
                app,
                "test_notification",
                "Send Test Warning Alert",
                true,
                None::<&str>,
            )?;

            let scope_statewide = CheckMenuItem::with_id(
                app,
                "scope_statewide",
                "Alerts: All AR Severe + My County",
                true,
                initial_cfg.alert_scope == AlertScope::StatewideSevere,
                None::<&str>,
            )?;
            let scope_county = CheckMenuItem::with_id(
                app,
                "scope_county",
                "Alerts: My County Only",
                true,
                initial_cfg.alert_scope == AlertScope::CountyOnly,
                None::<&str>,
            )?;

            let srv_prod = CheckMenuItem::with_id(
                app,
                "server_prod",
                "Server: heelerwn.com (Live)",
                true,
                initial_cfg.server_url == DEFAULT_SERVER_URL,
                None::<&str>,
            )?;
            let srv_local = CheckMenuItem::with_id(
                app,
                "server_local",
                "Server: Local Dev (127.0.0.1:8000)",
                true,
                initial_cfg.server_url == LOCAL_DEV_SERVER_URL,
                None::<&str>,
            )?;

            let autostart_enabled = app.autolaunch().is_enabled().unwrap_or(false);
            let autostart_item = CheckMenuItem::with_id(
                app,
                "toggle_autostart",
                "Launch at Login (Background Tray)",
                true,
                autostart_enabled,
                None::<&str>,
            )?;

            let quit_item = MenuItem::with_id(app, "quit", "Quit Heeler Weather", true, None::<&str>)?;

            let sep1 = PredefinedMenuItem::separator(app)?;
            let sep2 = PredefinedMenuItem::separator(app)?;
            let sep3 = PredefinedMenuItem::separator(app)?;
            let sep4 = PredefinedMenuItem::separator(app)?;

            let menu = Menu::with_items(
                app,
                &[
                    &status_item,
                    &sep1,
                    &show_item,
                    &radar_item,
                    &sep2,
                    &check_item,
                    &test_notif_item,
                    &scope_statewide,
                    &scope_county,
                    &sep3,
                    &srv_prod,
                    &srv_local,
                    &autostart_item,
                    &sep4,
                    &quit_item,
                ],
            )?;

            let tray_icon = Image::from_bytes(include_bytes!("../icons/tray-icon.png"))?;

            let scope_statewide_cb = scope_statewide.clone();
            let scope_county_cb = scope_county.clone();
            let srv_prod_cb = srv_prod.clone();
            let srv_local_cb = srv_local.clone();
            let autostart_cb = autostart_item.clone();
            let cfg_for_menu = Arc::clone(&config);
            let cfg_dir_for_menu = config_dir.clone();
            let wake_for_menu = Arc::clone(&wake_now);

            let _tray = TrayIconBuilder::with_id("main-tray")
                .icon(tray_icon)
                .tooltip("Heeler Weather Network — Monitoring Arkansas Severe Warnings")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        let app = tray.app_handle();
                        if let Some(win) = app.get_webview_window("main") {
                            if win.is_visible().unwrap_or(false) {
                                let _ = win.hide();
                            } else {
                                show_and_focus_main(app);
                            }
                        }
                    }
                })
                .on_menu_event(move |app, event| match event.id.as_ref() {
                    "show" => show_and_focus_main(app),
                    "open_radar" => {
                        show_and_focus_main(app);
                        let _ = app.emit("heeler://open-radar", ());
                    }
                    "check_warnings" => {
                        wake_for_menu.notify_one();
                    }
                    "test_notification" => {
                        let cur = cfg_for_menu.read().map(|g| g.clone()).unwrap_or_default();
                        let _ = app
                            .notification()
                            .builder()
                            .title("Heeler Weather — Native Alert Test")
                            .body(&format!(
                                "24/7 Severe Weather Alerts are active for {}, AR ({} Co.).",
                                cur.monitored_name, cur.monitored_county
                            ))
                            .show();
                    }
                    "scope_statewide" => {
                        if let Ok(mut cur) = cfg_for_menu.write() {
                            cur.alert_scope = AlertScope::StatewideSevere;
                            cur.save(&cfg_dir_for_menu);
                        }
                        let _ = scope_statewide_cb.set_checked(true);
                        let _ = scope_county_cb.set_checked(false);
                    }
                    "scope_county" => {
                        if let Ok(mut cur) = cfg_for_menu.write() {
                            cur.alert_scope = AlertScope::CountyOnly;
                            cur.save(&cfg_dir_for_menu);
                        }
                        let _ = scope_statewide_cb.set_checked(false);
                        let _ = scope_county_cb.set_checked(true);
                    }
                    "server_prod" => {
                        if let Ok(mut cur) = cfg_for_menu.write() {
                            cur.server_url = DEFAULT_SERVER_URL.to_string();
                            cur.save(&cfg_dir_for_menu);
                        }
                        let _ = srv_prod_cb.set_checked(true);
                        let _ = srv_local_cb.set_checked(false);
                        let _ = app.emit("heeler://server-changed", DEFAULT_SERVER_URL);
                        wake_for_menu.notify_one();
                    }
                    "server_local" => {
                        if let Ok(mut cur) = cfg_for_menu.write() {
                            cur.server_url = LOCAL_DEV_SERVER_URL.to_string();
                            cur.save(&cfg_dir_for_menu);
                        }
                        let _ = srv_prod_cb.set_checked(false);
                        let _ = srv_local_cb.set_checked(true);
                        let _ = app.emit("heeler://server-changed", LOCAL_DEV_SERVER_URL);
                        wake_for_menu.notify_one();
                    }
                    "toggle_autostart" => {
                        let mgr = app.autolaunch();
                        let currently = mgr.is_enabled().unwrap_or(false);
                        let next = if currently {
                            let _ = mgr.disable();
                            false
                        } else {
                            let _ = mgr.enable();
                            true
                        };
                        let _ = autostart_cb.set_checked(next);
                    }
                    "quit" => {
                        app.exit(0);
                    }
                    _ => {}
                })
                .build(app)?;

            // Start minimized to tray when launched automatically at OS login
            let start_minimized = std::env::args().any(|arg| arg == "--minimized");
            if start_minimized {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.hide();
                }
            }

            // Spawn the 24/7 native Rust severe weather warning monitor
            let runtime = Arc::new(MonitorRuntime {
                config: Arc::clone(&config),
                wake_now: Arc::clone(&wake_now),
                status_menu_item: status_item,
            });
            spawn_background_monitor(app.handle().clone(), runtime);

            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                // Keep monitoring 24/7 in the system tray instead of exiting
                api.prevent_close();
                let _ = window.hide();

                let app = window.app_handle();
                if let Some(state) = app.try_state::<SharedDesktopState>() {
                    let should_notify = state
                        .config
                        .write()
                        .map(|mut cfg| {
                            if !cfg.tray_notice_shown {
                                cfg.tray_notice_shown = true;
                                cfg.save(&state.config_dir);
                                true
                            } else {
                                false
                            }
                        })
                        .unwrap_or(false);

                    if should_notify {
                        let _ = app
                            .notification()
                            .builder()
                            .title("Heeler Weather Minimized to Tray")
                            .body("Still monitoring Arkansas severe weather warnings in the background. Right-click the tray icon to open or quit.")
                            .show();
                    }
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running Heeler Weather Network desktop application");
}
