use crate::config::{DOMAIN_MAX_LAT, DOMAIN_MAX_LON, DOMAIN_MIN_LAT, DOMAIN_MIN_LON};
use crate::models::{DroughtCategoryStat, DroughtResponse, FailoverMeta};
use anyhow::Result;
use chrono::Utc;
use reqwest::Client;
use serde_json::{json, Value};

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
    })
}
