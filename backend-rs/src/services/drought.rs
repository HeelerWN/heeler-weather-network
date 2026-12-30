use crate::config::{DOMAIN_MAX_LAT, DOMAIN_MAX_LON, DOMAIN_MIN_LAT, DOMAIN_MIN_LON};
use crate::models::{DroughtCategoryStat, DroughtResponse, FailoverMeta, FlashDroughtSignal};
use crate::services::s3_nwp::{FlashHydroSnapshot, HrrrS3Snapshot};
use anyhow::Result;
use chrono::{Datelike, Utc};
use reqwest::Client;
use serde_json::{json, Value};

/// Compute Saturation Vapor Pressure (hPa) from temperature in °F (clamped away from -243°C pole).
#[inline]
fn es_hpa_f(temp_f: f64) -> f64 {
    let tc = ((temp_f - 32.0) * 5.0 / 9.0).clamp(-60.0, 65.0);
    6.1094 * ((17.625 * tc) / (tc + 243.04)).exp()
}

/// 3-Tier Arkansas Flash Drought Early Warning (fuses 3 km HRRR `MSTAV` topsoil moisture,
/// 1 km NOAA NSSL FLASH CREST topsoil saturation, and live evaporative demand / VPD).
/// Bridges the 1–3 week lag of weekly USDM maps during rapid warm-season Arkansas drying.
pub fn compute_flash_drought_signal(
    hrrr: Option<&HrrrS3Snapshot>,
    flash: Option<&FlashHydroSnapshot>,
    peak_temp_f: Option<f64>,
    assoc_dewp_f: Option<f64>,
) -> Option<FlashDroughtSignal> {
    let month = Utc::now().month();
    let growing_season = (4..=10).contains(&month);

    let ok_pct = |v: f64| v.is_finite() && (1.0..=100.0).contains(&v);
    // Compute 25th-percentile Arkansas-hub HRRR MSTAV topsoil moisture (avoids single sandy/urban pixel outliers
    // while still catching regional Arkansas drying cleanly!).
    let (topsoil_pct, driest_hub) = hrrr
        .and_then(|h| {
            let mut ar_vals: Vec<(f64, String)> = h
                .cities
                .iter()
                .filter(|(slug, _)| slug.ends_with("-ar"))
                .filter_map(|(slug, m)| {
                    let v = m.soil_moisture_pct.filter(|&x| ok_pct(x))?;
                    Some((v, slug.clone()))
                })
                .collect();
            if ar_vals.is_empty() {
                let min_v = h.ar_peaks.min_soil_moisture_pct.filter(|&x| ok_pct(x))?;
                return Some((Some(min_v), h.ar_peaks.driest_soil_city.clone()));
            }
            ar_vals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let p25_idx = (ar_vals.len() / 4).min(ar_vals.len() - 1);
            let p25_v = ar_vals[p25_idx].0;
            let driest_city = h
                .ar_peaks
                .driest_soil_city
                .clone()
                .or_else(|| Some(ar_vals[0].1.clone()));
            Some((Some(p25_v), driest_city))
        })
        .unwrap_or((None, None));
    let flash_soil_sat = flash.and_then(|f| {
        f.p05_soil_sat_pct
            .filter(|&v| ok_pct(v))
            .or_else(|| f.mean_soil_sat_pct.filter(|&v| ok_pct(v)))
    });

    let peak_vpd_hpa = match (peak_temp_f, assoc_dewp_f) {
        (Some(t), Some(td)) if t.is_finite() && td.is_finite() => {
            let vpd = (es_hpa_f(t) - es_hpa_f(td.min(t))).max(0.0);
            if vpd.is_finite() { Some((vpd * 10.0).round() / 10.0) } else { None }
        }
        _ => None,
    };

    if topsoil_pct.is_none() && flash_soil_sat.is_none() && peak_vpd_hpa.is_none() {
        return None;
    }

    let mut signals: Vec<String> = Vec::new();
    let mut soil_score = 0u8;
    let mut vpd_score = 0u8;

    if let Some(sm) = topsoil_pct {
        if sm <= 14.0 {
            soil_score += 2;
            signals.push(format!(
                "HRRR 3km topsoil moisture critically low ({:.0}%{})",
                sm,
                driest_hub
                    .as_deref()
                    .map(|c| format!(" near {}", c))
                    .unwrap_or_default()
            ));
        } else if sm <= 22.0 {
            soil_score += 1;
            signals.push(format!(
                "HRRR 3km topsoil drying ({:.0}%{})",
                sm,
                driest_hub
                    .as_deref()
                    .map(|c| format!(" near {}", c))
                    .unwrap_or_default()
            ));
        }
    }

    if let Some(fs) = flash_soil_sat {
        if fs <= 22.0 {
            soil_score += 2;
            signals.push(format!("NSSL FLASH 1km CREST topsoil saturation low ({:.0}%)", fs));
        } else if fs <= 35.0 {
            soil_score += 1;
            signals.push(format!("NSSL FLASH 1km CREST topsoil below normal ({:.0}%)", fs));
        }
    }

    if let Some(vpd) = peak_vpd_hpa {
        if growing_season && vpd >= 28.0 {
            vpd_score += 2;
            signals.push(format!("High evaporative demand (VPD {:.1} hPa)", vpd));
        } else if growing_season && vpd >= 18.0 {
            vpd_score += 1;
            signals.push(format!("Elevated evaporative demand (VPD {:.1} hPa)", vpd));
        }
    }

    let score = soil_score + vpd_score;
    // Require confirmed soil-moisture deficit (`soil_score >= 1`) so a hot dry afternoon after recent heavy
    // rain (wet 55% HRRR / 75% FLASH soil) never falsely triggers "Watch (Rapid Drying)"!
    let (tier, summary) = if growing_season && soil_score >= 2 && score >= 4 {
        (
            "Flash Drought Warning",
            "Rapid topsoil moisture depletion and high evaporative demand signal active flash-drought intensification across parts of Arkansas ahead of the weekly USDM map.".to_string(),
        )
    } else if (growing_season && soil_score >= 1 && score >= 2) || (!growing_season && soil_score >= 3) {
        (
            "Watch (Rapid Drying)",
            "Drying topsoil and reduced soil saturation indicate elevated short-term drying potential; monitor local moisture deficits closely.".to_string(),
        )
    } else {
        (
            "Normal",
            "Topsoil moisture and atmospheric evaporative demand do not currently indicate rapid flash-drought onset across Arkansas.".to_string(),
        )
    };

    Some(FlashDroughtSignal {
        tier: tier.to_string(),
        topsoil_moisture_pct: topsoil_pct.map(|v| (v * 10.0).round() / 10.0),
        driest_hub,
        flash_soil_sat_pct: flash_soil_sat.map(|v| (v * 10.0).round() / 10.0),
        peak_vpd_hpa,
        summary,
        signals,
    })
}

/// Check if a GeoJSON Polygon's rings have a bounding box overlapping Arkansas + 50-mile buffer (with margin).
fn polygon_overlaps_domain(rings: &[Value]) -> bool {
    let min_lon = DOMAIN_MIN_LON - 1.0;
    let max_lon = DOMAIN_MAX_LON + 1.0;
    let min_lat = DOMAIN_MIN_LAT - 1.0;
    let max_lat = DOMAIN_MAX_LAT + 1.0;

    let mut p_min_lon = f64::INFINITY;
    let mut p_max_lon = f64::NEG_INFINITY;
    let mut p_min_lat = f64::INFINITY;
    let mut p_max_lat = f64::NEG_INFINITY;

    for ring in rings {
        if let Some(pts) = ring.as_array() {
            for pt in pts {
                if let Some(coords) = pt.as_array() {
                    if coords.len() >= 2 {
                        if let (Some(lon), Some(lat)) = (coords[0].as_f64(), coords[1].as_f64()) {
                            if lon < p_min_lon {
                                p_min_lon = lon;
                            }
                            if lon > p_max_lon {
                                p_max_lon = lon;
                            }
                            if lat < p_min_lat {
                                p_min_lat = lat;
                            }
                            if lat > p_max_lat {
                                p_max_lat = lat;
                            }
                        }
                    }
                }
            }
        }
    }

    p_max_lon >= min_lon && p_min_lon <= max_lon && p_max_lat >= min_lat && p_min_lat <= max_lat
}

pub async fn fetch_drought_map(client: &Client, user_agent: &str) -> Result<DroughtResponse> {
    crate::services::rate_limit::check_or_err("drought")?;
    // Direct U.S. Public Domain feed from National Drought Mitigation Center (University of Nebraska-Lincoln)
    let url = "https://droughtmonitor.unl.edu/data/json/usdm_current.json";

    let raw_resp = client
        .get(url)
        .header("User-Agent", user_agent)
        .timeout(std::time::Duration::from_secs(45))
        .send()
        .await?;
    let resp = crate::services::rate_limit::check_response("drought", raw_resp, 600, 7200)?
        .error_for_status()?;

    let last_mod = resp
        .headers()
        .get("last-modified")
        .and_then(|v| v.to_str().ok())
        .map(|s| format!("USDM Release: {}", s))
        .unwrap_or_else(|| "Current U.S. Drought Monitor (NDMC/UNL)".to_string());

    let raw: Value = resp.json().await?;

    let mut counts = [0usize; 5];
    let mut filtered_features: Vec<Value> = Vec::new();

    if let Some(feats) = raw.get("features").and_then(|v| v.as_array()) {
        for f in feats {
            let dm = f
                .pointer("/properties/DM")
                .or_else(|| f.pointer("/properties/dm"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let geom_type = f
                .pointer("/geometry/type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let coords = f.pointer("/geometry/coordinates").and_then(|v| v.as_array());

            match (geom_type, coords) {
                ("MultiPolygon", Some(polys)) => {
                    let kept: Vec<Value> = polys
                        .iter()
                        .filter(|poly| {
                            poly.as_array()
                                .map(|rings| polygon_overlaps_domain(rings))
                                .unwrap_or(false)
                        })
                        .cloned()
                        .collect();
                    if !kept.is_empty() {
                        if dm < 5 {
                            counts[dm] += kept.len();
                        }
                        filtered_features.push(json!({
                            "type": "Feature",
                            "properties": { "dm": dm },
                            "geometry": {
                                "type": "MultiPolygon",
                                "coordinates": kept
                            }
                        }));
                    }
                }
                ("Polygon", Some(rings)) => {
                    if polygon_overlaps_domain(rings) {
                        if dm < 5 {
                            counts[dm] += 1;
                        }
                        filtered_features.push(json!({
                            "type": "Feature",
                            "properties": { "dm": dm },
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": rings
                            }
                        }));
                    }
                }
                _ => {}
            }
        }
    }

    let geojson = json!({
        "type": "FeatureCollection",
        "features": filtered_features
    });

    let legend = vec![
        DroughtCategoryStat {
            code: "D0".into(),
            label: "Abnormally Dry".into(),
            color: "#FFFF00".into(),
            feature_count: counts[0],
        },
        DroughtCategoryStat {
            code: "D1".into(),
            label: "Moderate Drought".into(),
            color: "#FCD37F".into(),
            feature_count: counts[1],
        },
        DroughtCategoryStat {
            code: "D2".into(),
            label: "Severe Drought".into(),
            color: "#FFAA00".into(),
            feature_count: counts[2],
        },
        DroughtCategoryStat {
            code: "D3".into(),
            label: "Extreme Drought".into(),
            color: "#E60000".into(),
            feature_count: counts[3],
        },
        DroughtCategoryStat {
            code: "D4".into(),
            label: "Exceptional Drought".into(),
            color: "#730000".into(),
            feature_count: counts[4],
        },
    ];

    Ok(DroughtResponse {
        meta: FailoverMeta {
            source_mode: "official_gis".into(),
            ai_active: false,
            ai_model: None,
            fallback_reason: None,
            generated_at: Utc::now().to_rfc3339(),
            models_used: vec!["U.S. Drought Monitor (NDMC/UNL Public Domain)".into()],
        },
        published_label: last_mod,
        source_url: "https://www.drought.gov/states/arkansas".into(),
        legend,
        geojson,
        flash_drought: None,
    })
}
