use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_SERVER_URL: &str = "https://heelerwn.com";
pub const LOCAL_DEV_SERVER_URL: &str = "http://127.0.0.1:8000";

pub fn is_allowed_server_url(url: &str) -> bool {
    let cleaned = url.trim().trim_end_matches('/');
    #[cfg(debug_assertions)]
    {
        return matches!(
            cleaned,
            "https://heelerwn.com"
                | "https://www.heelerwn.com"
                | "http://127.0.0.1:8000"
                | "http://localhost:8000"
        );
    }
    #[cfg(not(debug_assertions))]
    {
        matches!(cleaned, "https://heelerwn.com" | "https://www.heelerwn.com")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AlertScope {
    /// Notify for all Arkansas life-safety severe warnings (Tornado, Severe T-Storm,
    /// Flash Flood, Extreme Wind, Blizzard/Ice/Winter Storm) plus any alert in user's county.
    StatewideSevere,
    /// Notify only for warnings/watches affecting the user's selected Arkansas county/hometown.
    CountyOnly,
}

impl Default for AlertScope {
    fn default() -> Self {
        Self::StatewideSevere
    }
}

fn default_monitored_state() -> String {
    "AR".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopConfig {
    pub server_url: String,
    pub monitored_name: String,
    pub monitored_county: String,
    #[serde(default = "default_monitored_state")]
    pub monitored_state: String,
    pub monitored_lat: f64,
    pub monitored_lon: f64,
    pub alert_scope: AlertScope,
    #[serde(default)]
    pub tray_notice_shown: bool,
    #[serde(default)]
    pub seen_alert_ids: Vec<String>,
}

impl Default for DesktopConfig {
    fn default() -> Self {
        Self {
            server_url: DEFAULT_SERVER_URL.to_string(),
            monitored_name: "Beebe".to_string(),
            monitored_county: "White".to_string(),
            monitored_state: "AR".to_string(),
            monitored_lat: 35.0726,
            monitored_lon: -91.8915,
            alert_scope: AlertScope::StatewideSevere,
            tray_notice_shown: false,
            seen_alert_ids: Vec::new(),
        }
    }
}

impl DesktopConfig {
    pub fn config_path(config_dir: &Path) -> PathBuf {
        config_dir.join("desktop-config.json")
    }

    pub fn load(config_dir: &Path) -> Self {
        let path = Self::config_path(config_dir);
        let mut cfg = fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<DesktopConfig>(&raw).ok())
            .unwrap_or_default();
        let cleaned = cfg.server_url.trim().trim_end_matches('/').to_string();
        if is_allowed_server_url(&cleaned) {
            cfg.server_url = cleaned;
        } else {
            cfg.server_url = DEFAULT_SERVER_URL.to_string();
        }
        cfg
    }

    pub fn save(&self, config_dir: &Path) {
        if fs::create_dir_all(config_dir).is_err() {
            return;
        }
        let path = Self::config_path(config_dir);
        let tmp_path = config_dir.join(format!(".desktop-config.{}.tmp", std::process::id()));
        if let Ok(json) = serde_json::to_string_pretty(self) {
            #[cfg(unix)]
            let write_ok = {
                use std::io::Write;
                use std::os::unix::fs::OpenOptionsExt;
                fs::OpenOptions::new()
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .mode(0o600)
                    .open(&tmp_path)
                    .and_then(|mut f| f.write_all(json.as_bytes()))
                    .is_ok()
            };
            #[cfg(not(unix))]
            let write_ok = fs::write(&tmp_path, json).is_ok();
            if write_ok && fs::rename(&tmp_path, &path).is_err() {
                let _ = fs::remove_file(&tmp_path);
            }
        }
    }
}
