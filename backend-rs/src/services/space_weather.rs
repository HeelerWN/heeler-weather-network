use std::time::Duration;

use anyhow::{anyhow, Result};
use chrono::Utc;
use reqwest::Client;
use serde_json::Value;

use crate::config::AppConfig;
use crate::models::{
    SpaceWeatherAlert, SpaceWeatherDayForecast, SpaceWeatherImpact, SpaceWeatherKpPoint,
    SpaceWeatherResponse, SpaceWeatherScale,
};
use crate::services::rag::MeteorologyRag;
use crate::services::{ai_analyst, rate_limit};

const SWPC_SCALES_URL: &str = "https://services.swpc.noaa.gov/products/noaa-scales.json";
const SWPC_KP_1M_URL: &str = "https://services.swpc.noaa.gov/json/planetary_k_index_1m.json";
const SWPC_KP_FCST_URL: &str =
    "https://services.swpc.noaa.gov/products/noaa-planetary-k-index-forecast.json";
const SWPC_WIND_SPEED_URL: &str =
    "https://services.swpc.noaa.gov/products/summary/solar-wind-speed.json";
const SWPC_WIND_MAG_URL: &str =
    "https://services.swpc.noaa.gov/products/summary/solar-wind-mag-field.json";
const SWPC_RTSW_MAG_URL: &str =
    "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json";
const SWPC_PROPAGATED_WIND_URL: &str =
    "https://services.swpc.noaa.gov/products/geospace/propagated-solar-wind-1-hour.json";
const SWPC_XRAYS_URL: &str = "https://services.swpc.noaa.gov/json/goes/primary/xrays-6-hour.json";
const SWPC_ALERTS_URL: &str = "https://services.swpc.noaa.gov/products/alerts.json";

pub const AURORA_NORTH_IMG: &str =
    "https://services.swpc.noaa.gov/images/animations/ovation/north/latest.jpg";
pub const SUN_SUVI_195_IMG: &str =
    "https://services.swpc.noaa.gov/images/animations/suvi/primary/195/latest.png";
pub const SUN_SUVI_131_IMG: &str =
    "https://services.swpc.noaa.gov/images/animations/suvi/primary/131/latest.png";

async fn fetch_json_opt(client: &Client, url: &str, user_agent: &str) -> Option<Value> {
    if rate_limit::is_cooling_down("noaa_swpc") {
        return None;
    }
    let resp = client
        .get(url)
        .header("User-Agent", user_agent)
        .timeout(Duration::from_secs(9))
        .send()
        .await
        .ok()?;
    let resp = rate_limit::check_response("noaa_swpc", resp, 120, 600).ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().await.ok()
}

fn parse_u8(v: Option<&Value>) -> u8 {
    match v {
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0).min(100) as u8,
        Some(Value::String(s)) => s.trim().parse::<u8>().unwrap_or(0).min(100),
        _ => 0,
    }
}

/// Strictly parses NOAA Space Weather R/S/G scale integers (`0..=5`), rejecting malformed sentinels (e.g. `255`/`999`) as `0`.
fn parse_noaa_scale(v: Option<&Value>) -> u8 {
    let raw = match v {
        Some(Value::Number(n)) => n.as_u64(),
        Some(Value::String(s)) => s.trim().parse::<u64>().ok(),
        _ => None,
    };
    match raw {
        Some(val) if val <= 5 => val as u8,
        _ => 0,
    }
}

fn parse_f64(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64().filter(|x| x.is_finite()),
        Some(Value::String(s)) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()),
        _ => None,
    }
}

pub fn xray_flux_to_class(flux: f64) -> String {
    if !flux.is_finite() || flux <= 0.0 {
        return "A0.0".to_string();
    }
    if flux >= 1e-4 {
        format!("X{:.1}", flux / 1e-4)
    } else if flux >= 1e-5 {
        format!("M{:.1}", flux / 1e-5)
    } else if flux >= 1e-6 {
        format!("C{:.1}", flux / 1e-6)
    } else if flux >= 1e-7 {
        format!("B{:.1}", flux / 1e-7)
    } else {
        format!("A{:.1}", (flux / 1e-8).max(0.1))
    }
}

fn scale_desc(code: &str, level: u8) -> (&'static str, &'static str) {
    match (code, level) {
        ("G", 0) => ("Quiet (G0)", "Earth's magnetic field is calm — no geomagnetic storm."),
        ("G", 1) => ("Minor (G1)", "Weak power-grid fluctuations; aurora stays near the US-Canada border."),
        ("G", 2) => ("Moderate (G2)", "High-latitude power & radio effects; aurora reaches northern states."),
        ("G", 3) => ("Strong (G3)", "Intermittent GPS/HF radio issues; faint northern horizon aurora possible in dark-sky northern Arkansas."),
        ("G", 4) => ("Severe (G4)", "Widespread GPS drift & voltage control alerts; aurora Borealis can become visible across Arkansas!"),
        ("G", _) => ("Extreme (G5)", "Major geomagnetic storm: bright aurora overhead across Arkansas + significant GPS, radio & power-grid impacts."),
        ("R", 0) => ("Quiet (R0)", "No solar flare radio blackouts on the sunlit side of Earth."),
        ("R", 1) => ("Minor (R1)", "Brief weak degradation of HF/ham radio and low-frequency navigation."),
        ("R", 2) => ("Moderate (R2)", "Limited HF radio blackout for tens of minutes on the sunlit side."),
        ("R", 3) => ("Strong (R3)", "Wide-area HF radio blackout (~1 hour) and temporary GPS/aviation comms degradation."),
        ("R", 4) => ("Severe (R4)", "Major HF radio outage (1–2 hours) and noticeable GPS accuracy errors."),
        ("R", _) => ("Extreme (R5)", "Complete sunlit-side HF radio blackout for hours; significant navigation & GPS disruption."),
        ("S", 0) => ("Quiet (S0)", "Normal background solar radiation levels."),
        ("S", 1) => ("Minor (S1)", "Minor polar HF radio impacts; zero ground-level effect in Arkansas."),
        ("S", 2) => ("Moderate (S2)", "Infrequent satellite single-event upsets; polar flight radiation advisory."),
        ("S", 3) => ("Strong (S3)", "Elevated radiation for astronauts/polar flights and satellite solar-panel noise."),
        ("S", 4) => ("Severe (S4)", "Significant satellite memory/star-tracker noise and polar HF blackout."),
        ("S", _) => ("Extreme (S5)", "Extreme solar radiation storm affecting satellites and high-latitude HF radio."),
        _ => ("Quiet", "Normal background conditions."),
    }
}

pub fn arkansas_aurora_assessment(
    kp_now: f64,
    kp_3day_max: f64,
    g_now: u8,
    g_3day_max: u8,
    bz_nt: Option<f64>,
) -> (String, String, String) {
    let peak_kp = kp_now.max(kp_3day_max);
    let peak_g = g_now.max(g_3day_max);
    let bz_south = bz_nt.map(|b| b <= -8.0).unwrap_or(false);

    if kp_now >= 7.5 || g_now >= 4 {
        (
            "likely".to_string(),
            "Aurora Possible Across Arkansas Tonight!".to_string(),
            format!(
                "Strong G{} geomagnetic storm in progress (Kp {:.1}). Under clear, dark skies away from city lights, look low to mid-sky due NORTH for red/pink or green glow — phone night-mode cameras pick it up even brighter than the naked eye.",
                g_now.max(4),
                kp_now
            ),
        )
    } else if kp_now >= 6.5 || g_now == 3 || (kp_now >= 6.0 && bz_south) {
        (
            "watch".to_string(),
            "Northern Arkansas Horizon Glow Possible".to_string(),
            format!(
                "Active G3-class geomagnetic storm (Kp {:.1}). Dark-sky locations in the Ozarks and northern Arkansas have a realistic chance of spotting a faint reddish/greenish glow right along the northern horizon — try a 3–5 second smartphone Night Mode photo facing due north.",
                kp_now
            ),
        )
    } else if peak_kp >= 6.5 || peak_g >= 3 {
        (
            "low".to_string(),
            format!("Watch Ahead: G{} Storm Forecast in Next 3 Days", peak_g.max(3)),
            format!(
                "Right now conditions are quieter (Kp {:.1}), but NOAA SWPC forecasts activity peaking near Kp {:.1} over the next 72 hours. If it strengthens to G3–G4 after dark with clear skies, northern Arkansas could catch a horizon aurora glow.",
                kp_now, peak_kp
            ),
        )
    } else {
        (
            "none".to_string(),
            "No Arkansas Aurora Expected Right Now".to_string(),
            format!(
                "Geomagnetic activity is quiet to unsettled (current Kp {:.1}, 3-day peak Kp {:.1}). At Arkansas's latitude (~35°N), it typically takes Kp 7+ (G3–G5) to see even a faint northern horizon glow.",
                kp_now, peak_kp
            ),
        )
    }
}

fn build_impacts(
    g_now: u8,
    g_max: u8,
    r_now: u8,
    r_max: u8,
    s_now: u8,
    aurora_level: &str,
    aurora_verdict: &str,
) -> Vec<SpaceWeatherImpact> {
    let gps_sev = if g_now >= 4 || r_now >= 4 {
        ("high", "Degraded Accuracy", "Strong geomagnetic/flare activity can cause temporary centimeter-to-meter GPS drift — Arkansas precision agriculture RTK tractors and survey drones may notice brief lock issues.")
    } else if g_now >= 2 || r_now >= 2 || g_max >= 3 {
        ("minor", "Minor Fluctuations", "Mild ionospheric ripples possible; standard phone/car GPS works normally, while high-precision RTK farm & drone gear may see occasional minor drift.")
    } else {
        ("quiet", "Normal", "Clean ionospheric conditions — standard GPS, precision farm RTK guidance, and drone navigation are operating normally across Arkansas.")
    };

    let radio_sev = if r_now >= 3 || g_now >= 4 {
        ("high", "Disrupted", "Strong solar flare or geomagnetic storm is degrading HF/amateur radio bands on the sunlit side of Earth.")
    } else if r_now >= 1 || g_now >= 2 || r_max >= 1 {
        ("minor", "Minor Fadeouts", "Occasional brief HF/ham radio signal fades possible on lower frequencies; VHF/UHF, NOAA Weather Radio, and cell service are unaffected.")
    } else {
        ("quiet", "Clear", "HF/ham radio propagation is quiet and stable; NOAA Weather Radio, FM/AM, and cellular networks are completely unaffected.")
    };

    let grid_sev = if g_now >= 4 {
        ("high", "Elevated Watch", "Severe geomagnetic currents (G4+) can prompt utility voltage-control actions and satellite drag adjustments; everyday household electronics are safe.")
    } else if g_now >= 2 || s_now >= 2 {
        ("minor", "Routine Monitoring", "Minor high-latitude grid & satellite tracking adjustments only — zero expected impact to Arkansas electric service.")
    } else {
        ("quiet", "Normal", "Zero geomagnetic stress on Arkansas power grids, transformers, or satellites.")
    };

    let aur_sev = match aurora_level {
        "likely" => "high",
        "watch" => "moderate",
        "low" => "minor",
        _ => "quiet",
    };

    vec![
        SpaceWeatherImpact {
            category: "Arkansas Aurora Viewing".to_string(),
            status: match aurora_level {
                "likely" => "Possible Tonight!".to_string(),
                "watch" => "Northern Horizon Watch".to_string(),
                "low" => "Monitor Next 3 Days".to_string(),
                _ => "Not Expected".to_string(),
            },
            severity: aur_sev.to_string(),
            summary: aurora_verdict.to_string(),
        },
        SpaceWeatherImpact {
            category: "GPS, Drones & Precision Ag".to_string(),
            status: gps_sev.1.to_string(),
            severity: gps_sev.0.to_string(),
            summary: gps_sev.2.to_string(),
        },
        SpaceWeatherImpact {
            category: "Ham / HF Radio".to_string(),
            status: radio_sev.1.to_string(),
            severity: radio_sev.0.to_string(),
            summary: radio_sev.2.to_string(),
        },
        SpaceWeatherImpact {
            category: "Power Grid & Satellites".to_string(),
            status: grid_sev.1.to_string(),
            severity: grid_sev.0.to_string(),
            summary: grid_sev.2.to_string(),
        },
    ]
}

fn kp_word(kp: f64) -> String {
    if kp >= 8.5 {
        "Extreme Storm (G5)".to_string()
    } else if kp >= 7.5 {
        "Severe Storm (G4)".to_string()
    } else if kp >= 6.5 {
        "Strong Storm (G3)".to_string()
    } else if kp >= 5.5 {
        "Moderate Storm (G2)".to_string()
    } else if kp >= 4.6 {
        "Minor Storm (G1)".to_string()
    } else if kp >= 3.6 {
        "Active".to_string()
    } else if kp >= 2.6 {
        "Unsettled".to_string()
    } else {
        "Quiet".to_string()
    }
}

pub async fn fetch_space_weather(
    client: &Client,
    cfg: &AppConfig,
    rag: &MeteorologyRag,
    simulate_ai_down: bool,
) -> Result<SpaceWeatherResponse> {
    let ua = &cfg.nws_user_agent;
    let (scales_v, kp_1m_v, kp_fcst_v, wind_spd_v, wind_mag_v, rtsw_mag_v, prop_wind_v, xrays_v, alerts_v) = tokio::join!(
        fetch_json_opt(client, SWPC_SCALES_URL, ua),
        fetch_json_opt(client, SWPC_KP_1M_URL, ua),
        fetch_json_opt(client, SWPC_KP_FCST_URL, ua),
        fetch_json_opt(client, SWPC_WIND_SPEED_URL, ua),
        fetch_json_opt(client, SWPC_WIND_MAG_URL, ua),
        fetch_json_opt(client, SWPC_RTSW_MAG_URL, ua),
        fetch_json_opt(client, SWPC_PROPAGATED_WIND_URL, ua),
        fetch_json_opt(client, SWPC_XRAYS_URL, ua),
        fetch_json_opt(client, SWPC_ALERTS_URL, ua),
    );

    // Prevent overwriting valid cached space weather with a synthetic "G0/Kp 0.0 all-clear" during a SWPC outage
    if scales_v.is_none() && kp_1m_v.is_none() && kp_fcst_v.is_none() {
        return Err(anyhow!("All core NOAA SWPC endpoints unavailable"));
    }

    // 1. Parse NOAA R/S/G Scales (current "0", past 24h "-1", forecast "1".."3")
    let cur_obj = scales_v.as_ref().and_then(|v| v.get("0"));
    let past_obj = scales_v.as_ref().and_then(|v| v.get("-1"));

    let g_now = parse_noaa_scale(cur_obj.and_then(|o| o.get("G")).and_then(|x| x.get("Scale")));
    let r_now = parse_noaa_scale(cur_obj.and_then(|o| o.get("R")).and_then(|x| x.get("Scale")));
    let s_now = parse_noaa_scale(cur_obj.and_then(|o| o.get("S")).and_then(|x| x.get("Scale")));

    let past_g = parse_noaa_scale(past_obj.and_then(|o| o.get("G")).and_then(|x| x.get("Scale")));
    let past_r = parse_noaa_scale(past_obj.and_then(|o| o.get("R")).and_then(|x| x.get("Scale")));
    let past_s = parse_noaa_scale(past_obj.and_then(|o| o.get("S")).and_then(|x| x.get("Scale")));

    let (g_lbl, g_desc) = scale_desc("G", g_now);
    let (r_lbl, r_desc) = scale_desc("R", r_now);
    let (s_lbl, s_desc) = scale_desc("S", s_now);

    // 2. Parse live 1-min Kp index
    let kp_current = kp_1m_v
        .as_ref()
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.last())
        .and_then(|row| {
            parse_f64(row.get("estimated_kp")).or_else(|| parse_f64(row.get("kp_index")))
        })
        .unwrap_or(0.0);

    // 3. Parse 3-hourly observed + predicted Kp forecast series (handles both object rows and array-of-arrays)
    let mut kp_series: Vec<SpaceWeatherKpPoint> = Vec::new();
    let mut day_kp_max: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    if let Some(arr) = kp_fcst_v.as_ref().and_then(|v| v.as_array()) {
        for row in arr {
            let (tt_opt, kp_opt, obs_str, ns_opt) = if let Some(cols) = row.as_array() {
                (
                    cols.first().and_then(|x| x.as_str()),
                    parse_f64(cols.get(1)),
                    cols.get(2).and_then(|x| x.as_str()).unwrap_or("observed"),
                    cols.get(3).and_then(|x| x.as_str()).map(|s| s.to_string()),
                )
            } else {
                (
                    row.get("time_tag").and_then(|x| x.as_str()),
                    parse_f64(row.get("kp")),
                    row.get("observed").and_then(|x| x.as_str()).unwrap_or("observed"),
                    row.get("noaa_scale").and_then(|x| x.as_str()).map(|s| s.to_string()),
                )
            };
            let (Some(tt), Some(kp)) = (tt_opt, kp_opt) else {
                continue;
            };
            let date_key = tt.get(0..10).unwrap_or("").to_string();
            let entry = day_kp_max.entry(date_key).or_insert(0.0);
            if kp > *entry {
                *entry = kp;
            }
            kp_series.push(SpaceWeatherKpPoint {
                time_tag: tt.to_string(),
                kp: (kp * 100.0).round() / 100.0,
                observed: obs_str.to_string(),
                noaa_scale: ns_opt,
            });
        }
    }
    // Keep last 32 3-hour bars (recent 24h observed + next 72h predicted)
    if kp_series.len() > 32 {
        kp_series = kp_series.split_off(kp_series.len() - 32);
    }

    // 4. Parse 3-day outlook from noaa-scales ("1", "2", "3")
    let mut forecast_3day: Vec<SpaceWeatherDayForecast> = Vec::new();
    let mut g_3day_max = g_now;
    let mut r_3day_max = r_now;
    for key in ["1", "2", "3"] {
        if let Some(d_obj) = scales_v.as_ref().and_then(|v| v.get(key)) {
            let date = d_obj
                .get("DateStamp")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let g_sc = parse_noaa_scale(d_obj.get("G").and_then(|x| x.get("Scale")));
            let g_tx = d_obj
                .get("G")
                .and_then(|x| x.get("Text"))
                .and_then(|x| x.as_str())
                .unwrap_or("none")
                .to_string();
            let r_min = parse_u8(d_obj.get("R").and_then(|x| x.get("MinorProb")));
            let r_maj = parse_u8(d_obj.get("R").and_then(|x| x.get("MajorProb")));
            let s_prb = parse_u8(d_obj.get("S").and_then(|x| x.get("Prob")));
            // NOAA G-scale mapping: G1=Kp5, G2=Kp6, G3=Kp7, G4=Kp8, G5=Kp9
            let fallback_kp = if g_sc > 0 { g_sc as f64 + 4.0 } else { 2.0 };
            let max_kp = *day_kp_max.get(&date).unwrap_or(&fallback_kp);
            if g_sc > g_3day_max {
                g_3day_max = g_sc;
            }
            if r_min >= 50 && r_3day_max < 1 {
                r_3day_max = 1;
            }
            forecast_3day.push(SpaceWeatherDayForecast {
                date,
                g_scale: g_sc,
                g_text: g_tx,
                r_minor_prob_pct: r_min,
                r_major_prob_pct: r_maj,
                s_prob_pct: s_prb,
                max_kp: (max_kp * 10.0).round() / 10.0,
            });
        }
    }

    let kp_3day_max = kp_series
        .iter()
        .filter(|p| p.observed == "predicted" || p.observed == "estimated")
        .map(|p| p.kp)
        .fold(kp_current, f64::max);

    // 5. Parse live L1 spacecraft solar wind (strictly active primary sensor; map SOLAR-1, IMAP, DSCOVR, ACE cleanly)
    let active_rtsw = rtsw_mag_v
        .as_ref()
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            arr.iter()
                .find(|row| row.get("active").and_then(|a| a.as_bool()) == Some(true) && parse_f64(row.get("bt")).is_some())
                .or_else(|| arr.iter().find(|row| row.get("active").and_then(|a| a.as_bool()) == Some(true)))
        });
    let l1_spacecraft = active_rtsw
        .and_then(|row| row.get("source").and_then(|s| s.as_str()))
        .map(|src| match src.trim().to_ascii_uppercase().as_str() {
            "SOLAR1" | "SWFO-L1" | "SWFOL1" => "NOAA SOLAR-1 (SWFO-L1)".to_string(),
            "IMAP" => "NASA IMAP".to_string(),
            "DSCOVR" => "NOAA DSCOVR".to_string(),
            "ACE" => "NASA ACE".to_string(),
            other => format!("NOAA L1 ({other})"),
        });

    let (prop_speed, prop_density, prop_bz, prop_bt, earth_arrival_eta_utc) =
        parse_propagated_solar_wind(prop_wind_v.as_ref());

    let wind_row = wind_spd_v.as_ref().and_then(|v| {
        v.as_array()
            .and_then(|a| a.last())
            .or(Some(v))
    });
    let solar_wind_speed_kms = prop_speed.or_else(|| {
        wind_row.and_then(|o| parse_f64(o.get("proton_speed")).or_else(|| parse_f64(o.get("WindSpeed"))))
    });
    let solar_wind_density_pcm3 = prop_density;

    let mag_row = wind_mag_v.as_ref().and_then(|v| {
        v.as_array()
            .and_then(|a| a.last())
            .or(Some(v))
    });
    let solar_wind_bt_nt = active_rtsw
        .and_then(|o| parse_f64(o.get("bt")))
        .or(prop_bt)
        .or_else(|| mag_row.and_then(|o| parse_f64(o.get("bt")).or_else(|| parse_f64(o.get("Bt")))));
    let solar_wind_bz_nt = active_rtsw
        .and_then(|o| parse_f64(o.get("bz_gsm")))
        .or(prop_bz)
        .or_else(|| mag_row.and_then(|o| parse_f64(o.get("bz_gsm")).or_else(|| parse_f64(o.get("Bz")))));

    let solar_wind_bz_label = match solar_wind_bz_nt {
        Some(b) if b <= -8.0 => "Strongly Southward (Aurora-Fueling)".to_string(),
        Some(b) if b <= -3.0 => "Mildly Southward".to_string(),
        Some(b) if b >= 3.0 => "Northward (Shielding Earth)".to_string(),
        Some(_) => "Neutral".to_string(),
        None => "Unavailable".to_string(),
    };

    // 6. Parse live GOES primary 0.1-0.8nm X-ray flux -> Solar Flare class
    let xray_flux_wm2 = xrays_v
        .as_ref()
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            arr.iter()
                .rev()
                .find(|row| row.get("energy").and_then(|e| e.as_str()) == Some("0.1-0.8nm"))
                .and_then(|row| parse_f64(row.get("flux")))
        });
    let xray_class = xray_flux_wm2
        .map(xray_flux_to_class)
        .unwrap_or_else(|| "Quiet".to_string());

    // 7. Parse top 5 recent NOAA SWPC alerts/watches/warnings
    let mut alerts: Vec<SpaceWeatherAlert> = Vec::new();
    if let Some(arr) = alerts_v.as_ref().and_then(|v| v.as_array()) {
        for row in arr.iter().take(5) {
            let pid = row
                .get("product_id")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let dt_s = row
                .get("issue_datetime")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let raw_msg = row
                .get("message")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .replace("\r\n", "\n");
            let headline = raw_msg
                .lines()
                .find(|l| {
                    let up = l.trim().to_uppercase();
                    up.starts_with("ALERT:")
                        || up.starts_with("WATCH:")
                        || up.starts_with("WARNING:")
                        || up.starts_with("CANCEL ")
                        || up.starts_with("CONTINUED ")
                        || up.starts_with("EXTENDED ")
                        || up.starts_with("SUMMARY:")
                })
                .map(|l| l.trim().to_string())
                .unwrap_or_else(|| format!("NOAA SWPC Bulletin ({})", pid));
            alerts.push(SpaceWeatherAlert {
                product_id: pid,
                issue_datetime: dt_s,
                headline,
                message: raw_msg.chars().take(650).collect(),
            });
        }
    }

    // 8. Arkansas Aurora Verdict & Impacts
    let (aurora_level, aurora_verdict, aurora_detail) =
        arkansas_aurora_assessment(kp_current, kp_3day_max, g_now, g_3day_max, solar_wind_bz_nt);
    let impacts = build_impacts(
        g_now,
        g_3day_max,
        r_now,
        r_3day_max,
        s_now,
        &aurora_level,
        &aurora_verdict,
    );

    // 9. Plain-English AI Space Weather Briefing via local heeler-met:14b-v3 (+ surge fallback)
    let facts = format!(
        "Live NOAA SWPC readings: G{g_now} ({g_lbl}, past 24h max G{past_g}, 3-day peak G{g_3day_max}), R{r_now} ({r_lbl}, GOES X-ray class {xray_class}), S{s_now} ({s_lbl}). Current Kp {kp_current:.1} ({kp_w}), 3-day peak Kp {kp_3day_max:.1}. Solar wind {spd} km/s, magnetic field Bz {bz} nT ({solar_wind_bz_label}). Arkansas aurora outlook level: {aurora_level}. Summarize what this means for Arkansas residents in 2-3 friendly sentences.",
        kp_w = kp_word(kp_current),
        spd = solar_wind_speed_kms
            .map(|x| format!("{:.0}", x))
            .unwrap_or_else(|| "N/A".to_string()),
        bz = solar_wind_bz_nt
            .map(|x| format!("{:+.1}", x))
            .unwrap_or_else(|| "N/A".to_string()),
    );

    let impact_tail = if g_now >= 3 || r_now >= 3 {
        "Strong solar activity may cause temporary precision-GPS drift and HF/ham radio fadeouts, while everyday phone, TV, and weather radio services remain unaffected."
    } else if g_3day_max >= 1 {
        "Everyday phone GPS, cell service, and Arkansas power grids are operating normally, with minor high-latitude geomagnetic activity possible over the next 3 days."
    } else {
        "Everyday phone GPS, cell service, and Arkansas electric grids are operating normally."
    };

    let fallback_briefing = format!(
        "NOAA Space Weather Prediction Center currently reports G{g_now} geomagnetic, R{r_now} radio blackout, and S{s_now} solar radiation levels (Kp {kp_current:.1}, GOES X-ray {xray_class}). {aurora_detail} {impact_tail}"
    );

    let (ai_briefing, ai_active) = if simulate_ai_down || cfg.force_nws_failover {
        (fallback_briefing, false)
    } else {
        let rag_ctx = rag.retrieve_by_keywords("space weather aurora Arkansas Kp Bz geomagnetic", 2);
        let sys_prompt = format!(
            "You are a friendly meteorologist for Heeler Weather Network covering Arkansas. \
            Write 2 to 3 concise, everyday plain-English sentences explaining today's space weather for Arkansas residents: \
            whether Northern Lights might be visible in Arkansas (remember Arkansas at ~35N usually needs Kp 7+ / G3-G5), \
            and what it means for GPS/farm equipment, radio, and the power grid. \
            Strict rules: Use ONLY the verified NOAA SWPC facts provided. Write strictly in English (never output non-English characters). If current G/R/S are all 0 (Quiet), clearly state that GPS, radio, and Arkansas power grids have zero impacts right now (even if a minor G1 storm is in the 3-day outlook, mention it only as a future high-latitude watch). Never invent storms, dates, or probabilities. Never use bullet lists or repeat raw key=value labels.\n\
            ARKANSAS SPACE WEATHER CONTEXT:\n{}",
            rag_ctx
        );
        match ai_analyst::synthesize_chat_briefing(client, cfg, &sys_prompt, &facts).await {
            Ok((txt, _model_used)) => {
                let cleaned = txt.trim().to_string();
                let looks_like_echo = cleaned.len() < 30
                    || cleaned.starts_with('-')
                    || cleaned.contains("\n- ")
                    || cleaned.starts_with("NOAA SWPC Current Scales:")
                    || cleaned.contains("Live Kp=");
                if looks_like_echo
                    || !verify_space_weather_briefing_with_past(
                        &cleaned,
                        g_now,
                        g_3day_max,
                        r_now,
                        s_now,
                        past_g,
                        past_r,
                        past_s,
                        kp_current,
                        kp_3day_max,
                    )
                {
                    (fallback_briefing, false)
                } else {
                    (cleaned, true)
                }
            }
            _ => (fallback_briefing, false),
        }
    };

    Ok(SpaceWeatherResponse {
        updated_at: Utc::now().to_rfc3339(),
        g_scale: SpaceWeatherScale {
            code: "G".to_string(),
            level: g_now,
            label: g_lbl.to_string(),
            description: g_desc.to_string(),
        },
        r_scale: SpaceWeatherScale {
            code: "R".to_string(),
            level: r_now,
            label: r_lbl.to_string(),
            description: r_desc.to_string(),
        },
        s_scale: SpaceWeatherScale {
            code: "S".to_string(),
            level: s_now,
            label: s_lbl.to_string(),
            description: s_desc.to_string(),
        },
        past_24h_max_g: past_g,
        past_24h_max_r: past_r,
        past_24h_max_s: past_s,
        kp_current: (kp_current * 100.0).round() / 100.0,
        kp_label: kp_word(kp_current),
        kp_3day_max: (kp_3day_max * 100.0).round() / 100.0,
        solar_wind_speed_kms,
        solar_wind_bt_nt,
        solar_wind_bz_nt,
        solar_wind_bz_label,
        solar_wind_density_pcm3,
        l1_spacecraft: l1_spacecraft.clone(),
        earth_arrival_eta_utc,
        xray_flux_wm2,
        xray_class,
        arkansas_aurora_level: aurora_level,
        arkansas_aurora_verdict: aurora_verdict,
        arkansas_aurora_detail: aurora_detail,
        impacts,
        ai_briefing,
        ai_active,
        forecast_3day,
        kp_series,
        alerts,
        aurora_north_image_url: AURORA_NORTH_IMG.to_string(),
        sun_suvi_195_url: SUN_SUVI_195_IMG.to_string(),
        sun_suvi_131_url: SUN_SUVI_131_IMG.to_string(),
        data_source_note: format!(
            "100% open federal data from NOAA Space Weather Prediction Center (SWPC), GOES-19 SUVI solar imagers, and {} L1 solar wind telemetry.",
            l1_spacecraft.as_deref().unwrap_or("NOAA SOLAR-1 (SWFO-L1) / DSCOVR / ACE")
        ),
    })
}

/// Parses SWPC `propagated-solar-wind-1-hour.json` header-row array-of-arrays:
/// `["time_tag", "speed", "density", "temperature", "bx", "by", "bz", "bt", "vx", "vy", "vz", "propagated_time_tag"]`
pub fn parse_propagated_solar_wind(
    val: Option<&Value>,
) -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>, Option<String>) {
    let Some(arr) = val.and_then(|v| v.as_array()).filter(|a| a.len() >= 2) else {
        return (None, None, None, None, None);
    };
    let Some(hdr) = arr[0].as_array() else {
        return (None, None, None, None, None);
    };
    let col_idx = |name: &str| -> Option<usize> {
        hdr.iter().position(|c| c.as_str().map(|s| s.eq_ignore_ascii_case(name)).unwrap_or(false))
    };
    let i_spd = col_idx("speed");
    let i_den = col_idx("density");
    let i_bz = col_idx("bz");
    let i_bt = col_idx("bt");
    let i_eta = col_idx("propagated_time_tag");

    // Accumulate latest non-null plasma (speed/density/ETA) and magnetometer (bz/bt) independently
    // so a 1-minute Faraday-cup plasma dropout never discards valid plasma readings from 1 min prior!
    let mut best_spd: Option<f64> = None;
    let mut best_den: Option<f64> = None;
    let mut best_eta: Option<String> = None;
    let mut best_bz: Option<f64> = None;
    let mut best_bt: Option<f64> = None;
    for row in arr[1..].iter().rev() {
        let Some(cols) = row.as_array() else { continue };
        if best_spd.is_none() {
            if let Some(spd) = i_spd.and_then(|i| parse_f64(cols.get(i))) {
                best_spd = Some(spd);
                best_den = i_den.and_then(|i| parse_f64(cols.get(i)));
                best_eta = i_eta.and_then(|i| cols.get(i).and_then(|v| v.as_str())).map(|s| s.to_string());
            }
        }
        if best_bz.is_none() {
            if let Some(bz) = i_bz.and_then(|i| parse_f64(cols.get(i))) {
                best_bz = Some(bz);
                best_bt = i_bt.and_then(|i| parse_f64(cols.get(i)));
            }
        }
        if best_spd.is_some() && best_bz.is_some() {
            break;
        }
    }
    (best_spd, best_den, best_bz, best_bt, best_eta)
}

/// Deterministic numeric & scale grounding verifier for Space Weather LLM briefings (E-02).
pub fn verify_space_weather_briefing(
    txt: &str,
    g_now: u8,
    g_3day_max: u8,
    r_now: u8,
    s_now: u8,
    kp_current: f64,
    kp_3day_max: f64,
) -> bool {
    verify_space_weather_briefing_with_past(txt, g_now, g_3day_max, r_now, s_now, 0, 0, 0, kp_current, kp_3day_max)
}

pub fn verify_space_weather_briefing_with_past(
    txt: &str,
    g_now: u8,
    g_3day_max: u8,
    r_now: u8,
    s_now: u8,
    past_g: u8,
    past_r: u8,
    past_s: u8,
    kp_current: f64,
    kp_3day_max: f64,
) -> bool {
    let up = txt.to_ascii_uppercase();
    let low = txt.to_ascii_lowercase();
    let bytes = up.as_bytes();
    let max_g = g_now.max(g_3day_max).min(5);
    let r_cap = r_now.min(5);
    let s_cap = s_now.min(5);
    let max_kp = kp_current.max(kp_3day_max);

    let floor_char_boundary = |s: &str, mut idx: usize| -> usize {
        idx = idx.min(s.len());
        while idx > 0 && !s.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    };

    let has_unframed_scale = |prefix_ch: char, min_lvl: u8, past_lvl: u8, allow_prob_framing: bool| -> bool {
        if min_lvl > 5 {
            return false;
        }
        for lvl in min_lvl..=5 {
            let needle = format!("{prefix_ch}{lvl}");
            for (pos, _) in up.match_indices(&needle) {
                // Enforce strict ASCII alphanumeric word boundaries so `AR3981` never matches `R3`
                let prev_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
                let end = pos + needle.len();
                let next_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
                if !prev_ok || !next_ok {
                    continue;
                }
                let start = floor_char_boundary(&low, pos.saturating_sub(42));
                let raw_prefix = &low[start..pos];
                let prefix = match raw_prefix.rfind(|c| matches!(c, '.' | '!' | '?' | ';' | '\n')) {
                    Some(sep) => &raw_prefix[sep + 1..],
                    None => raw_prefix,
                };
                // Only treat negated "no " as framed when immediately preceding the scale (avoiding "no doubt a G4"!)
                let negated_here = prefix.trim_end().ends_with("no")
                    || prefix.contains("no active ")
                    || prefix.contains("without ");
                let past_framed = lvl <= past_lvl
                    && (prefix.contains("past 24")
                        || prefix.contains("earlier")
                        || prefix.contains("reached")
                        || prefix.contains("reaching")
                        || prefix.contains("subsided")
                        || prefix.contains("yesterday"));
                let is_framed = prefix.contains("need")
                    || prefix.contains("requir")
                    || prefix.contains("threshold")
                    || prefix.contains("typically")
                    || prefix.contains("usually")
                    || prefix.contains("like ")
                    || prefix.contains("at least")
                    || prefix.contains("below ")
                    || negated_here
                    || past_framed
                    || (allow_prob_framing
                        && (prefix.contains("chance")
                            || prefix.contains("prob")
                            || prefix.contains("risk")
                            || prefix.contains("possible")
                            || prefix.contains("slight")));
                if !is_framed {
                    return true;
                }
            }
        }
        false
    };

    if has_unframed_scale('G', max_g.saturating_add(1), past_g.min(5), false) {
        return false;
    }
    if has_unframed_scale('R', r_cap.saturating_add(1), past_r.min(5), true) {
        return false;
    }
    if has_unframed_scale('S', s_cap.saturating_add(1), past_s.min(5), true) {
        return false;
    }
    // Block false reassurance during active Strong-to-Extreme storms (G3+, R3+, or S3+);
    // only block "no geomagnetic storm" when G3+ is actually active (an R3 flare with G0 can truthfully say so!)
    if g_now >= 3 && low.contains("no geomagnetic storm") {
        return false;
    }
    if (g_now >= 3 || r_now >= 3 || s_now >= 3)
        && (low.contains("zero impact")
            || low.contains("no impact")
            || low.contains("completely quiet")
            || low.contains("quiet conditions")
            || low.contains("all clear")
            || low.contains("operating normally"))
    {
        return false;
    }
    // Block claiming Arkansas aurora is visible tonight when peak Kp < 6.0 and max_g < 2
    if max_kp < 6.0
        && max_g < 2
        && (low.contains("aurora will be visible across arkansas")
            || low.contains("northern lights will be visible in arkansas"))
    {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xray_flux_classification_matches_noaa_thresholds() {
        assert_eq!(xray_flux_to_class(9.3e-8), "A9.3");
        assert_eq!(xray_flux_to_class(5.2e-7), "B5.2");
        assert_eq!(xray_flux_to_class(3.4e-6), "C3.4");
        assert_eq!(xray_flux_to_class(2.1e-5), "M2.1");
        assert_eq!(xray_flux_to_class(1.8e-4), "X1.8");
    }

    #[test]
    fn arkansas_aurora_levels_scale_honestly() {
        assert_eq!(arkansas_aurora_assessment(2.0, 3.0, 0, 0, Some(1.0)).0, "none");
        assert_eq!(arkansas_aurora_assessment(3.0, 7.0, 0, 3, Some(-2.0)).0, "low");
        assert_eq!(arkansas_aurora_assessment(6.7, 7.0, 3, 3, Some(-10.0)).0, "watch");
        assert_eq!(arkansas_aurora_assessment(8.3, 8.3, 4, 4, Some(-18.0)).0, "likely");
    }

    #[test]
    fn parses_swpc_propagated_solar_wind_and_verifies_briefing() {
        let prop = serde_json::json!([
            ["time_tag", "speed", "density", "temperature", "bx", "by", "bz", "bt", "vx", "vy", "vz", "propagated_time_tag"],
            ["2026-12-30T05:18:00Z", 567.8, 3.15, 301545.0, 7.72, -4.66, -9.3, 12.1, -563.5, 56.4, 40.5, "2026-12-30T05:52:22Z"]
        ]);
        let (spd, den, bz, bt, eta) = parse_propagated_solar_wind(Some(&prop));
        assert_eq!(spd, Some(567.8));
        assert_eq!(den, Some(3.15));
        assert_eq!(bz, Some(-9.3));
        assert_eq!(bt, Some(12.1));
        assert_eq!(eta.as_deref(), Some("2026-12-30T05:52:22Z"));

        // Hallucinated G3 during quiet G0 blocked; threshold reference allowed
        assert!(!verify_space_weather_briefing("A G3 geomagnetic storm is hitting Arkansas today.", 0, 0, 0, 0, 2.0, 2.5));
        assert!(verify_space_weather_briefing("Conditions are quiet (G0); Arkansas typically needs G3 or Kp 7+ for aurora.", 0, 0, 0, 0, 2.0, 2.5));
        // Multi-byte UTF-8 em-dash prefix before G3 must not panic and must block hallucination
        assert!(!verify_space_weather_briefing("Quiet skies — G3 geomagnetic storm is active over Arkansas.", 0, 0, 0, 0, 2.0, 2.5));
        // Second-match bypass: threshold mention first, hallucinated active storm second -> blocked!
        assert!(!verify_space_weather_briefing("Arkansas typically needs G3 for aurora. A G3 geomagnetic storm is now underway.", 0, 0, 0, 0, 2.0, 2.5));
        // Sunspot region AR3981 must NOT false-trigger R3 radio blackout!
        assert!(verify_space_weather_briefing("Sunspot region AR3981 produced a minor C-class flare; quiet G0 conditions continue.", 0, 0, 0, 0, 2.0, 2.5));
        // False reassurance during active G4 or S3 blocked
        assert!(!verify_space_weather_briefing("There is zero impact and completely quiet skies today.", 4, 4, 0, 0, 8.0, 8.0));
        assert!(!verify_space_weather_briefing("Conditions are completely quiet with zero impact today.", 0, 0, 0, 3, 2.0, 2.5));
        // Regression: malformed sentinel >5 rejected by parse_noaa_scale; R3 with G0 allowed to state no geomagnetic storm;
        // past-24h G3 allowed when framed; "no doubt a G4" must NOT bypass framing!
        assert_eq!(parse_noaa_scale(Some(&serde_json::json!(255))), 0);
        assert_eq!(parse_noaa_scale(Some(&serde_json::json!("999"))), 0);
        assert_eq!(parse_noaa_scale(Some(&serde_json::json!("4"))), 4);
        assert!(verify_space_weather_briefing("An R3 radio blackout is active, with no geomagnetic storm right now.", 0, 0, 3, 0, 2.0, 2.5));
        assert!(verify_space_weather_briefing_with_past("Conditions are quiet (G0) after reaching G3 in the past 24 hours.", 0, 0, 0, 0, 3, 0, 0, 2.0, 2.5));
        assert!(!verify_space_weather_briefing("There is no doubt a G4 storm is hitting Arkansas.", 0, 0, 0, 0, 2.0, 2.5));
    }
}
