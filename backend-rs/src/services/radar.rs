use anyhow::{anyhow, Result};
use chrono::{Duration as ChronoDuration, Timelike, Utc};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadarSiteSpec {
    pub id: String,
    pub name: String,
    pub region: String,
    pub lat: f64,
    pub lon: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RadarProductSpec {
    pub id: String,
    pub label: String,
    pub short_label: String,
    pub unit: String,
    pub description: String,
    pub legend: Vec<(String, String)>,
}

pub fn radar_sites() -> Vec<RadarSiteSpec> {
    vec![
        site("KLZK", "Little Rock, AR", "Central AR", 34.8364, -92.2622),
        site("KSRX", "Fort Smith / W AR", "West AR & Ozarks", 35.2906, -94.3619),
        site("KNQA", "Memphis / E AR", "East AR & Delta", 35.3447, -89.8733),
        site("KSHV", "Shreveport / SW AR", "Southwest AR", 32.4508, -93.8414),
        site("KSGF", "Springfield / N AR", "North AR & Ozarks", 37.2353, -93.4006),
        site("KDGX", "Jackson / SE AR", "Southeast AR", 32.2800, -89.9844),
        site("KPAH", "Paducah / NE AR", "Far Northeast AR", 37.0683, -88.7719),
    ]
}

fn site(id: &str, name: &str, region: &str, lat: f64, lon: f64) -> RadarSiteSpec {
    RadarSiteSpec {
        id: id.into(),
        name: name.into(),
        region: region.into(),
        lat,
        lon,
    }
}

pub fn radar_products() -> Vec<RadarProductSpec> {
    vec![
        RadarProductSpec {
            id: "reflectivity".into(),
            label: "Base Reflectivity".into(),
            short_label: "Reflectivity".into(),
            unit: "dBZ".into(),
            description: "Precipitation intensity & storm structure (dBZ)".into(),
            legend: vec![
                ("12".into(), "#049ce8".into()),
                ("25".into(), "#00e600".into()),
                ("35".into(), "#008200".into()),
                ("40".into(), "#ffff00".into()),
                ("50".into(), "#ff8200".into()),
                ("55".into(), "#ff0000".into()),
                ("66".into(), "#ff00ff".into()),
                ("75+".into(), "#ffffff".into()),
            ],
        },
        RadarProductSpec {
            id: "velocity".into(),
            label: "Base Velocity".into(),
            short_label: "Velocity".into(),
            unit: "kt".into(),
            description: "Wind toward (green) and away from (red) the radar".into(),
            legend: vec![
                ("-65".into(), "#00ffff".into()),
                ("-26".into(), "#00d700".into()),
                ("-10".into(), "#008200".into()),
                ("0".into(), "#3a4452".into()),
                ("+10".into(), "#af0000".into()),
                ("+26".into(), "#f51414".into()),
                ("+46".into(), "#ff4ba5".into()),
                ("+65".into(), "#ffa0ff".into()),
            ],
        },
        RadarProductSpec {
            id: "srv".into(),
            label: "Storm-Relative Velocity".into(),
            short_label: "SRV".into(),
            unit: "kt".into(),
            description: "Mean storm motion subtracted to highlight mesocyclone rotation".into(),
            legend: vec![
                ("-65".into(), "#00ffff".into()),
                ("-26".into(), "#00d700".into()),
                ("-10".into(), "#008200".into()),
                ("0".into(), "#3a4452".into()),
                ("+10".into(), "#af0000".into()),
                ("+26".into(), "#f51414".into()),
                ("+46".into(), "#ff4ba5".into()),
                ("+65".into(), "#ffa0ff".into()),
            ],
        },
        RadarProductSpec {
            id: "cc".into(),
            label: "Correlation Coefficient".into(),
            short_label: "CC (Debris)".into(),
            unit: "".into(),
            description: "Uniform rain (~0.98 purple/red) vs. tornado debris/hail drops (<0.80 blue/cyan)".into(),
            legend: vec![
                ("0.50".into(), "#0284c7".into()),
                ("0.70".into(), "#22d3ee".into()),
                ("0.82".into(), "#facc15".into()),
                ("0.90".into(), "#f97316".into()),
                ("0.96".into(), "#dc2626".into()),
                ("1.00".into(), "#9333ea".into()),
            ],
        },
        RadarProductSpec {
            id: "zdr".into(),
            label: "Differential Reflectivity".into(),
            short_label: "ZDR (Hail)".into(),
            unit: "dB".into(),
            description: "Drop shape: near-0 dB (cyan) signals hail; high positive values indicate large raindrops / updraft columns".into(),
            legend: vec![
                ("-2".into(), "#312e81".into()),
                ("0".into(), "#38bdf8".into()),
                ("1.5".into(), "#22c55e".into()),
                ("3.0".into(), "#eab308".into()),
                ("4.5".into(), "#ef4444".into()),
                ("6.0".into(), "#e879f9".into()),
            ],
        },
        RadarProductSpec {
            id: "zdr_col".into(),
            label: "3D ZDR Column Depth".into(),
            short_label: "3D Updraft (ZDR Col)".into(),
            unit: "km".into(),
            description: "Depth of lofted supercooled raindrops above 0°C freezing level (10–25 min hail/tornado updraft precursor)".into(),
            legend: vec![
                ("0.5".into(), "#0ea5e9".into()),
                ("1.2".into(), "#22d3ee".into()),
                ("2.0".into(), "#facc15".into()),
                ("3.0".into(), "#f97316".into()),
                ("3.8".into(), "#ec4899".into()),
                ("4.5+".into(), "#ffffff".into()),
            ],
        },
        RadarProductSpec {
            id: "qpe_ra".into(),
            label: "Hybrid Rain Rate R(A)/R(KDP)".into(),
            short_label: "Rain Rate R(A)/KDP".into(),
            unit: "in/hr".into(),
            description: "Hybrid Dual-Pol Specific Attenuation R(A) + Hail-Core R(KDP) rain rate with dynamic alpha(K) and melting-layer guard".into(),
            legend: vec![
                ("0.1".into(), "#38bdf8".into()),
                ("0.5".into(), "#22c55e".into()),
                ("1.3".into(), "#facc15".into()),
                ("2.3".into(), "#f97316".into()),
                ("3.5".into(), "#ef4444".into()),
                ("5.0+".into(), "#d946ef".into()),
            ],
        },
        RadarProductSpec {
            id: "kdp".into(),
            label: "Specific Differential Phase (KDP)".into(),
            short_label: "Liquid Core (KDP)".into(),
            unit: "deg/km".into(),
            description: "Dual-Pol phase shift rate — isolates intense liquid rainfall & wet-hail cores immune to radar attenuation".into(),
            legend: vec![
                ("0.7".into(), "#38bdf8".into()),
                ("1.8".into(), "#22c55e".into()),
                ("3.1".into(), "#facc15".into()),
                ("4.4".into(), "#f97316".into()),
                ("5.4".into(), "#ef4444".into()),
                ("6.0+".into(), "#d946ef".into()),
            ],
        },
        RadarProductSpec {
            id: "sw".into(),
            label: "Spectrum Width".into(),
            short_label: "Spec Width".into(),
            unit: "kt".into(),
            description: "Velocity turbulence and shear variance within each radar gate".into(),
            legend: vec![
                ("2".into(), "#1e293b".into()),
                ("8".into(), "#0ea5e9".into()),
                ("15".into(), "#22c55e".into()),
                ("22".into(), "#f59e0b".into()),
                ("30+".into(), "#ec4899".into()),
            ],
        },
    ]
}

/// Generates `count` (3..=16) exact 5-minute UTC timestamped Regional NEXRAD Composite frames
/// via Iowa Environmental Mesonet's open archive (`ridge::USCOMP-N0Q-YYYYMMDDHHMM`), oldest -> newest.
pub fn mosaic_frames(count: usize) -> Value {
    let n = count.clamp(3, 16);
    // Step back 5 minutes from now and floor to the nearest 5-minute UTC boundary so tiles are always published
    let base = Utc::now() - ChronoDuration::minutes(5);
    let floored_min = (base.minute() / 5) * 5;
    let latest = base
        .with_minute(floored_min)
        .and_then(|dt| dt.with_second(0))
        .and_then(|dt| dt.with_nanosecond(0))
        .unwrap_or(base);

    let mut frames = Vec::with_capacity(n);
    for i in (0..n).rev() {
        let mins_ago = (i as i64) * 5;
        let ts = latest - ChronoDuration::minutes(mins_ago);
        let layer = format!("ridge::USCOMP-N0Q-{}", ts.format("%Y%m%d%H%M"));
        let label = if i == 0 {
            "Latest".to_string()
        } else {
            format!("-{}m", mins_ago)
        };
        frames.push(json!({
            "label": label,
            "layer": layer,
            "scan_time": ts.format("%Y-%m-%dT%H:%M:%SZ").to_string(),
        }));
    }
    Value::Array(frames)
}

pub fn validate_site(raw: &str) -> Result<String> {
    let up = raw.trim().to_uppercase();
    if radar_sites().iter().any(|s| s.id == up) {
        Ok(up)
    } else {
        Err(anyhow!("Unsupported radar site: {}", raw))
    }
}

pub fn validate_product(raw: &str) -> Result<String> {
    let lc = raw.trim().to_lowercase();
    if radar_products().iter().any(|p| p.id == lc) {
        Ok(lc)
    } else {
        Err(anyhow!("Unsupported radar product: {}", raw))
    }
}

pub fn validate_scan_key(site: &str, raw: &str) -> Result<String> {
    let s = raw.trim();
    if s.len() >= 160
        || s.contains("..")
        || s.contains('\\')
        || !s
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '_' | '-' | '.'))
    {
        return Err(anyhow!("Invalid scan_key for {}", site));
    }
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() != 6 || parts[0] != "unidata-nexrad-level2" || parts[4] != site {
        return Err(anyhow!("Invalid scan_key path for {}", site));
    }
    let (yr, mo, dy) = (parts[1], parts[2], parts[3]);
    if yr.len() != 4 || mo.len() != 2 || dy.len() != 2 {
        return Err(anyhow!("Invalid scan_key date segment for {}", site));
    }
    let date = chrono::NaiveDate::parse_from_str(&format!("{}-{}-{}", yr, mo, dy), "%Y-%m-%d")
        .map_err(|_| anyhow!("Invalid scan_key date for {}", site))?;
    let today = chrono::Utc::now().date_naive();
    let delta_days = (date - today).num_days();
    if !(-2..=1).contains(&delta_days) {
        return Err(anyhow!("scan_key outside allowed recent window for {}", site));
    }
    let base = parts[5];
    if base.is_empty() || base.len() > 80 || !base.starts_with(site) {
        return Err(anyhow!("Invalid scan_key basename for {}", site));
    }
    Ok(s.to_string())
}

pub fn is_safe_png_filename(name: &str) -> bool {
    !name.is_empty()
        && name.ends_with(".png")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
}

fn parse_scan_time_from_key(s3_key: &str) -> String {
    let fname = s3_key.rsplit('/').next().unwrap_or(s3_key);
    if fname.is_ascii() && fname.len() >= 19 {
        let ts = &fname[4..19]; // YYYYMMDD_HHMMSS
        if ts.as_bytes().get(8) == Some(&b'_')
            && ts[..8].bytes().all(|b| b.is_ascii_digit())
            && ts[9..15].bytes().all(|b| b.is_ascii_digit())
        {
            return format!(
                "{}-{}-{}T{}:{}:{}Z",
                &ts[0..4],
                &ts[4..6],
                &ts[6..8],
                &ts[9..11],
                &ts[11..13],
                &ts[13..15]
            );
        }
    }
    fname.to_string()
}

fn extract_s3_keys_from_xml(xml: &str, site: &str) -> Vec<String> {
    let expected_seg = format!("/{}/", site);
    let mut keys = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<Key>") {
        let after = &rest[start + 5..];
        let Some(end) = after.find("</Key>") else {
            break;
        };
        let raw_key = after[..end].trim();
        if !raw_key.ends_with("_MDM") && raw_key.contains(&expected_seg) {
            keys.push(format!("unidata-nexrad-level2/{}", raw_key));
        }
        rest = &after[end + 6..];
    }
    keys
}

fn extract_s3_tag_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    let start = xml.find(&open)? + open.len();
    let rest = &xml[start..];
    let end = rest.find(&close)?;
    let val = rest[..end]
        .trim()
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'");
    if val.is_empty() {
        None
    } else {
        Some(val)
    }
}

fn percent_encode_query_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 16);
    for b in raw.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Pure-Rust anonymous HTTPS S3 listing for NEXRAD Level II scans (~250ms, <1 MB RAM — zero Python spawn!).
/// Paginates S3 ListObjectsV2 (`IsTruncated` / `NextContinuationToken`) so all-day tornado outbreaks
/// exceeding 1,000 VCP 12/212 + SAILS + `_MDM` files per UTC day never truncate evening scans.
pub async fn list_level2_scans(client: &Client, site: &str, frames: u8) -> Result<Value> {
    crate::services::rate_limit::check_or_err("nexrad")?;
    let site_v = validate_site(site)?;
    let count = frames.clamp(3, 16) as usize;
    let site_spec = radar_sites()
        .into_iter()
        .find(|s| s.id == site_v)
        .ok_or_else(|| anyhow!("Unsupported radar site: {}", site_v))?;

    let now = Utc::now();
    let mut collected: Vec<String> = Vec::new();

    for day_offset in [0i64, 1i64] {
        if crate::services::rate_limit::is_cooling_down("nexrad") {
            break;
        }
        let d = now - ChronoDuration::days(day_offset);
        let prefix = format!("{}/{:02}/{:02}/{}/", d.format("%Y"), d.format("%m"), d.format("%d"), site_v);
        let mut day_keys: Vec<String> = Vec::new();
        let mut continuation_token: Option<String> = None;

        // Follow up to 6 S3 ListObjectsV2 pages (~6,000 objects) per UTC day
        for _page in 0..6 {
            if crate::services::rate_limit::is_cooling_down("nexrad") {
                break;
            }
            let url = match continuation_token.as_deref() {
                Some(tok) => format!(
                    "https://unidata-nexrad-level2.s3.amazonaws.com/?list-type=2&prefix={}&continuation-token={}",
                    prefix,
                    percent_encode_query_value(tok)
                ),
                None => format!(
                    "https://unidata-nexrad-level2.s3.amazonaws.com/?list-type=2&prefix={}",
                    prefix
                ),
            };
            let Ok(resp) = client
                .get(&url)
                .timeout(std::time::Duration::from_secs(12))
                .send()
                .await
            else {
                break;
            };
            let Ok(resp) = crate::services::rate_limit::check_response("nexrad", resp, 120, 1800) else {
                break;
            };
            if !resp.status().is_success() {
                break;
            }
            let Ok(xml) = resp.text().await else {
                break;
            };
            day_keys.extend(extract_s3_keys_from_xml(&xml, &site_v));
            let is_truncated = extract_s3_tag_text(&xml, "IsTruncated")
                .map(|s| s.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            if is_truncated {
                continuation_token = extract_s3_tag_text(&xml, "NextContinuationToken");
                if continuation_token.is_none() {
                    break;
                }
            } else {
                break;
            }
        }

        if !day_keys.is_empty() {
            day_keys.sort();
            day_keys.extend(collected);
            collected = day_keys;
            if collected.len() >= 16 {
                break;
            }
        }
    }

    if collected.is_empty() {
        return Err(anyhow!(
            "{} is currently offline on NOAA's NEXRAD Level II feed (likely NWS radar maintenance). Please try a neighboring site (KLZK, KSRX, KNQA) or Regional Mosaic.",
            site_v
        ));
    }

    collected.sort();
    collected.dedup();
    let take_start = collected.len().saturating_sub(count);
    let scans: Vec<Value> = collected[take_start..]
        .iter()
        .map(|k| {
            json!({
                "scan_key": k,
                "scan_time": parse_scan_time_from_key(k),
            })
        })
        .collect();

    Ok(json!({
        "site": site_spec.id,
        "site_name": site_spec.name,
        "site_lat": site_spec.lat,
        "site_lon": site_spec.lon,
        "scans": scans,
    }))
}

pub async fn render_level2_sweep(
    data_dir: &str,
    site: &str,
    product: &str,
    tilt: u8,
    scan_key: Option<&str>,
    frz_km: Option<f64>,
    tw_m10_km: Option<f64>,
) -> Result<Value> {
    let site_v = validate_site(site)?;
    let prod_v = validate_product(product)?;
    let tilt_clamped = tilt.clamp(1, 14);
    let valid_key = match scan_key {
        Some(k) if !k.trim().is_empty() => Some(validate_scan_key(&site_v, k)?),
        _ => None,
    };

    let python_bin = std::env::var("HEELER_PYTHON_BIN")
        .unwrap_or_else(|_| "../backend/.venv/bin/python".to_string());
    let script_path = std::env::var("HEELER_RADAR_SCRIPT")
        .unwrap_or_else(|_| "../backend/radar_worker.py".to_string());
    let cache_dir = PathBuf::from(data_dir).join("radar_cache");

    let mut cmd = Command::new(&python_bin);
    cmd.kill_on_drop(true);
    cmd.arg(&script_path)
        .arg("--action")
        .arg("render")
        .arg("--site")
        .arg(&site_v)
        .arg("--product")
        .arg(&prod_v)
        .arg("--tilt")
        .arg(tilt_clamped.to_string())
        .arg("--cache-dir")
        .arg(&cache_dir);

    if let Some(ref k) = valid_key {
        cmd.arg("--scan-key").arg(k);
    }
    if let Some(fk) = frz_km.filter(|v| v.is_finite() && *v >= 0.0 && *v <= 8.0) {
        cmd.arg("--frz-km").arg(format!("{:.2}", fk));
    }
    if let Some(mk) = tw_m10_km.filter(|v| v.is_finite() && *v >= 0.5 && *v <= 12.0) {
        cmd.arg("--tw-m10-km").arg(format!("{:.2}", mk));
    }

    let output = tokio::time::timeout(std::time::Duration::from_secs(45), cmd.output())
        .await
        .map_err(|_| anyhow!("Py-ART radar worker timed out after 45s (killed cleanly to protect semaphore)"))??;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!("Py-ART radar worker failed: {}", stderr.trim()));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let parsed: Value = serde_json::from_str(stdout.trim())
        .map_err(|e| anyhow!("Invalid JSON from radar worker: {} | out={}", e, stdout))?;
    Ok(parsed)
}
