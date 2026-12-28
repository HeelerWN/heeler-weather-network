mod config;
mod monitor;
mod updater;

use config::{is_allowed_server_url, AlertScope, DesktopConfig, DEFAULT_SERVER_URL, LOCAL_DEV_SERVER_URL};
use monitor::{sanitize_notification_text, spawn_background_monitor, MonitorRuntime};
use updater::{check_latest_release, open_external_https_url, open_release_url, DesktopUpdateInfo, RELEASES_PAGE_URL};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tauri::{
    image::Image,
    menu::{CheckMenuItem, Menu, MenuItem, PredefinedMenuItem},
    tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent},
    AppHandle, Emitter, Manager, State, WindowEvent,
};
use tauri_plugin_autostart::{MacosLauncher, ManagerExt};
use tauri_plugin_notification::NotificationExt;
use tokio::sync::Notify;

fn allow_cooldown(slot: &Mutex<Option<Instant>>, secs: u64) -> bool {
    let Ok(mut guard) = slot.lock() else {
        return false;
    };
    let now = Instant::now();
    if let Some(prev) = *guard {
        if now.duration_since(prev) < Duration::from_secs(secs) {
            return false;
        }
    }
    *guard = Some(now);
    true
}

fn clean_place_str(raw: &str) -> String {
    sanitize_notification_text(raw.trim())
        .replace('\n', " ")
        .chars()
        .take(80)
        .collect::<String>()
        .trim()
        .to_string()
}

struct SharedDesktopState {
    config: Arc<RwLock<DesktopConfig>>,
    config_dir: PathBuf,
    wake_now: Arc<Notify>,
    manual_check_requested: Arc<AtomicBool>,
    latest_update: Arc<RwLock<Option<DesktopUpdateInfo>>>,
    update_check_lock: Arc<tokio::sync::Mutex<()>>,
    srv_prod_item: CheckMenuItem<tauri::Wry>,
    srv_local_item: CheckMenuItem<tauri::Wry>,
    cd_notify: Mutex<Option<Instant>>,
    cd_check: Mutex<Option<Instant>>,
    cd_update: Mutex<Option<Instant>>,
    cd_open: Mutex<Option<Instant>>,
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
    state_code: Option<String>,
    lat: f64,
    lon: f64,
) {
    let mut county_changed = false;
    if let Ok(mut cfg) = state.config.write() {
        let clean_name = clean_place_str(&name);
        if !clean_name.is_empty() {
            cfg.monitored_name = clean_name;
        }
        let clean_county = clean_place_str(
            county
                .trim()
                .trim_end_matches(" County")
                .trim_end_matches(" Parish"),
        );
        if !clean_county.is_empty() {
            if !cfg.monitored_county.eq_ignore_ascii_case(&clean_county) {
                county_changed = true;
            }
            cfg.monitored_county = clean_county;
        }
        if let Some(st) = state_code {
            let clean_st = st.trim().to_ascii_uppercase();
            if clean_st.len() == 2 && clean_st.chars().all(|c| c.is_ascii_alphabetic()) {
                if cfg.monitored_state != clean_st {
                    county_changed = true;
                }
                cfg.monitored_state = clean_st;
            }
        }
        if lat.is_finite() && lon.is_finite() && (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
            cfg.monitored_lat = lat;
            cfg.monitored_lon = lon;
        }
        cfg.save(&state.config_dir);
    }
    if county_changed {
        state.wake_now.notify_one();
    }
}

#[tauri::command]
fn set_server_url(app: AppHandle, state: State<'_, SharedDesktopState>, url: String) {
    let cleaned = url.trim().trim_end_matches('/').to_string();
    if !is_allowed_server_url(&cleaned) {
        return;
    }
    if let Ok(mut cfg) = state.config.write() {
        cfg.server_url = cleaned.clone();
        cfg.save(&state.config_dir);
    }
    let _ = state.srv_prod_item.set_checked(cleaned == DEFAULT_SERVER_URL);
    let _ = state.srv_local_item.set_checked(cleaned == LOCAL_DEV_SERVER_URL);
    let _ = app.emit("heeler://server-changed", cleaned);
    state.wake_now.notify_one();
}

#[tauri::command]
fn trigger_alert_check(state: State<'_, SharedDesktopState>) {
    if !allow_cooldown(&state.cd_check, 5) {
        return;
    }
    state.manual_check_requested.store(true, Ordering::SeqCst);
    state.wake_now.notify_one();
}

#[tauri::command]
fn send_test_notification(app: AppHandle, state: State<'_, SharedDesktopState>) {
    if !allow_cooldown(&state.cd_notify, 3) {
        return;
    }
    let cfg = state
        .config
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    let unit_short = if cfg.monitored_state.eq_ignore_ascii_case("LA") { "Parish" } else { "Co." };
    let safe_name = clean_place_str(&cfg.monitored_name);
    let safe_county = clean_place_str(&cfg.monitored_county);
    let _ = app
        .notification()
        .builder()
        .title("Heeler Weather — Native Alert Test")
        .body(&format!(
            "Native OS severe weather alerts are active for {}, {} ({} {}) via {}.",
            safe_name, cfg.monitored_state, safe_county, unit_short, cfg.server_url
        ))
        .show();
}

#[tauri::command]
async fn get_desktop_update_status(
    state: State<'_, SharedDesktopState>,
) -> Result<Option<DesktopUpdateInfo>, String> {
    let _guard = state.update_check_lock.lock().await;
    if let Ok(guard) = state.latest_update.read() {
        if guard.is_some() {
            return Ok(guard.clone());
        }
    }
    let fresh = check_latest_release().await;
    if let Some(ref info) = fresh {
        if let Ok(mut guard) = state.latest_update.write() {
            *guard = Some(info.clone());
        }
    }
    Ok(fresh)
}

#[tauri::command]
async fn check_desktop_updates(
    app: AppHandle,
    state: State<'_, SharedDesktopState>,
) -> Result<Option<DesktopUpdateInfo>, String> {
    if !allow_cooldown(&state.cd_update, 5) {
        return Ok(state.latest_update.read().ok().and_then(|g| g.clone()));
    }
    let fresh = check_latest_release().await;
    if let Some(ref info) = fresh {
        if let Ok(mut guard) = state.latest_update.write() {
            *guard = Some(info.clone());
        }
        if info.update_available {
            let _ = app.emit("heeler://update-available", info.clone());
        }
    }
    Ok(fresh)
}

#[tauri::command]
fn open_update_download(state: State<'_, SharedDesktopState>) {
    if !allow_cooldown(&state.cd_open, 3) {
        return;
    }
    let url = state
        .latest_update
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|u| u.download_url.clone()))
        .unwrap_or_else(|| RELEASES_PAGE_URL.to_string());
    open_release_url(&url);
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
            send_test_notification,
            get_desktop_update_status,
            check_desktop_updates,
            open_update_download
        ])
        .setup(|app| {
            let config_dir = app
                .path()
                .app_config_dir()
                .unwrap_or_else(|_| PathBuf::from("."));
            let initial_cfg = DesktopConfig::load(&config_dir);
            let config = Arc::new(RwLock::new(initial_cfg.clone()));
            let wake_now = Arc::new(Notify::new());
            let manual_check_requested = Arc::new(AtomicBool::new(false));
            let latest_update: Arc<RwLock<Option<DesktopUpdateInfo>>> = Arc::new(RwLock::new(None));
            let update_check_lock = Arc::new(tokio::sync::Mutex::new(()));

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
                cfg!(debug_assertions),
                initial_cfg.server_url == LOCAL_DEV_SERVER_URL,
                None::<&str>,
            )?;

            app.manage(SharedDesktopState {
                config: Arc::clone(&config),
                config_dir: config_dir.clone(),
                wake_now: Arc::clone(&wake_now),
                manual_check_requested: Arc::clone(&manual_check_requested),
                latest_update: Arc::clone(&latest_update),
                update_check_lock: Arc::clone(&update_check_lock),
                srv_prod_item: srv_prod.clone(),
                srv_local_item: srv_local.clone(),
                cd_notify: Mutex::new(None),
                cd_check: Mutex::new(None),
                cd_update: Mutex::new(None),
                cd_open: Mutex::new(None),
            });

            let autostart_enabled = app.autolaunch().is_enabled().unwrap_or(false);
            let autostart_item = CheckMenuItem::with_id(
                app,
                "toggle_autostart",
                "Launch at Login (Background Tray)",
                true,
                autostart_enabled,
                None::<&str>,
            )?;
            let update_item = MenuItem::with_id(
                app,
                "check_updates",
                format!("Check for Updates (v{})", env!("CARGO_PKG_VERSION")),
                true,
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
                    &update_item,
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
            let update_item_cb = update_item.clone();
            let update_item_bg = update_item.clone();
            let latest_update_menu = Arc::clone(&latest_update);
            let latest_update_bg = Arc::clone(&latest_update);
            let cfg_for_menu = Arc::clone(&config);
            let cfg_dir_for_menu = config_dir.clone();
            let wake_for_menu = Arc::clone(&wake_now);
            let manual_check_for_menu = Arc::clone(&manual_check_requested);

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
                        manual_check_for_menu.store(true, Ordering::SeqCst);
                        wake_for_menu.notify_one();
                    }
                    "test_notification" => {
                        let cur = cfg_for_menu.read().map(|g| g.clone()).unwrap_or_default();
                        let unit_short = if cur.monitored_state.eq_ignore_ascii_case("LA") { "Parish" } else { "Co." };
                        let safe_name = clean_place_str(&cur.monitored_name);
                        let safe_county = clean_place_str(&cur.monitored_county);
                        let _ = app
                            .notification()
                            .builder()
                            .title("Heeler Weather — Native Alert Test")
                            .body(&format!(
                                "24/7 Severe Weather Alerts are active for {}, {} ({} {}).",
                                safe_name, cur.monitored_state, safe_county, unit_short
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
                        if !cfg!(debug_assertions) {
                            return;
                        }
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
                        let res = if currently { mgr.disable() } else { mgr.enable() };
                        let actual = if res.is_ok() {
                            mgr.is_enabled().unwrap_or(!currently)
                        } else {
                            currently
                        };
                        let _ = autostart_cb.set_checked(actual);
                    }
                    "check_updates" => {
                        let app_handle = app.clone();
                        let store = Arc::clone(&latest_update_menu);
                        let item = update_item_cb.clone();
                        tauri::async_runtime::spawn(async move {
                            if let Some(info) = check_latest_release().await {
                                if let Ok(mut g) = store.write() {
                                    *g = Some(info.clone());
                                }
                                if info.update_available {
                                    let _ = item.set_text(format!(
                                        "Update Available (v{}) — View Changes",
                                        info.latest_version
                                    ));
                                    show_and_focus_main(&app_handle);
                                    let _ = app_handle.emit("heeler://update-available", info);
                                } else {
                                    let _ = app_handle
                                        .notification()
                                        .builder()
                                        .title("Heeler Weather Network is Up to Date")
                                        .body(&format!(
                                            "You are running the latest desktop app (v{}).",
                                            info.current_version
                                        ))
                                        .show();
                                }
                            } else {
                                open_release_url(RELEASES_PAGE_URL);
                            }
                        });
                    }
                    "quit" => {
                        app.exit(0);
                    }
                    _ => {}
                })
                .build(app)?;

            // Build the main WebView window programmatically with strict navigation + external-link guards:
            // - Same-window navigation restricted strictly to local Tauri app origin (plus devUrl in debug)
            // - External `<a target="_blank">` https:// links open safely in the user's OS browser (fixes Linux WebKitGTK & blocks unmanaged Windows popups)
            if let Some(win_cfg) = app.config().app.windows.first() {
                tauri::WebviewWindowBuilder::from_config(app.handle(), win_cfg)?
                    .on_navigation(|url| {
                        let scheme = url.scheme();
                        let host = url.host_str().unwrap_or("");
                        if scheme == "tauri" || (scheme == "http" && host == "tauri.localhost") || (scheme == "https" && host == "tauri.localhost") {
                            return true;
                        }
                        #[cfg(debug_assertions)]
                        if scheme == "http" && (host == "127.0.0.1" || host == "localhost") {
                            return true;
                        }
                        if scheme == "https" {
                            open_external_https_url(url.as_str());
                        }
                        false
                    })
                    .on_new_window(|url, _features| {
                        if url.scheme() == "https" {
                            open_external_https_url(url.as_str());
                        }
                        tauri::webview::NewWindowResponse::Deny
                    })
                    .build()?;
            }

            // Main window starts hidden in tauri.conf.json so `--minimized` OS login has ZERO window flash;
            // explicitly show it on normal interactive launch.
            let start_minimized = std::env::args().any(|arg| arg == "--minimized");
            if !start_minimized {
                show_and_focus_main(app.handle());
            }

            // Spawn the 24/7 native Rust severe weather warning monitor
            let runtime = Arc::new(MonitorRuntime {
                config: Arc::clone(&config),
                config_dir: config_dir.clone(),
                wake_now: Arc::clone(&wake_now),
                manual_check_requested: Arc::clone(&manual_check_requested),
                status_menu_item: status_item,
            });
            spawn_background_monitor(app.handle().clone(), runtime);

            // Quietly check Releases once on startup (shared lock prevents duplicate startup calls) and every 24h
            let update_app = app.handle().clone();
            let update_lock_bg = Arc::clone(&update_check_lock);
            tauri::async_runtime::spawn(async move {
                tokio::time::sleep(std::time::Duration::from_secs(10)).await;
                let mut first_pass = true;
                loop {
                    let info_opt = {
                        let _guard = update_lock_bg.lock().await;
                        let already_cached = first_pass
                            && latest_update_bg.read().ok().and_then(|g| g.clone()).is_some();
                        first_pass = false;
                        if already_cached {
                            latest_update_bg.read().ok().and_then(|g| g.clone())
                        } else {
                            let fresh = check_latest_release().await;
                            if let Some(ref info) = fresh {
                                if let Ok(mut g) = latest_update_bg.write() {
                                    *g = Some(info.clone());
                                }
                            }
                            fresh
                        }
                    };
                    if let Some(info) = info_opt {
                        if info.update_available {
                            let _ = update_item_bg.set_text(format!(
                                "Update Available (v{}) — View Changes",
                                info.latest_version
                            ));
                            let _ = update_app.emit("heeler://update-available", info);
                        }
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(86_400)).await;
                }
            });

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
