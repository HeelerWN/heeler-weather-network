use crate::services::rate_limit;
use anyhow::Result;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpcBundle {
    pub cat: Value,
    pub torn: Value,
    pub wind: Value,
    pub hail: Value,
}

#[derive(Debug, Clone, Default)]
pub struct SpcPointRisk {
    pub category: String,
    pub torn_prob: u8,
    pub torn_sig: bool,
    pub wind_prob: u8,
    pub wind_sig: bool,
    pub hail_prob: u8,
    pub hail_sig: bool,
}

pub async fn fetch_spc_day1(client: &Client, user_agent: &str) -> Result<SpcBundle> {
    rate_limit::check_or_err("spc")?;
    let urls = [
        "https://www.spc.noaa.gov/products/outlook/day1otlk_cat.nolyr.geojson",
        "https://www.spc.noaa.gov/products/outlook/day1otlk_torn.nolyr.geojson",
        "https://www.spc.noaa.gov/products/outlook/day1otlk_wind.nolyr.geojson",
        "https://www.spc.noaa.gov/products/outlook/day1otlk_hail.nolyr.geojson",
    ];

    let empty = || json!({"type": "FeatureCollection", "features": []});

    let (r_cat, r_torn, r_wind, r_hail) = tokio::join!(
        fetch_json_or_empty(client, user_agent, urls[0]),
        fetch_json_or_empty(client, user_agent, urls[1]),
        fetch_json_or_empty(client, user_agent, urls[2]),
        fetch_json_or_empty(client, user_agent, urls[3]),
    );

    Ok(SpcBundle {
        cat: r_cat.unwrap_or_else(|_| empty()),
        torn: r_torn.unwrap_or_else(|_| empty()),
        wind: r_wind.unwrap_or_else(|_| empty()),
        hail: r_hail.unwrap_or_else(|_| empty()),
    })
}

async fn fetch_json_or_empty(client: &Client, user_agent: &str, url: &str) -> Result<Value> {
    rate_limit::check_or_err("spc")?;
    let resp = client
        .get(url)
        .header("User-Agent", user_agent)
        .send()
        .await?;
    let val: Value = rate_limit::check_response("spc", resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;
    Ok(val)
}

pub fn evaluate_point(bundle: &SpcBundle, lat: f64, lon: f64) -> SpcPointRisk {
    let mut risk = SpcPointRisk {
        category: "NONE".into(),
        ..Default::default()
    };

    // Categorical risk precedence
    let cat_rank = |label: &str| -> u8 {
        match label {
            "TSTM" => 1,
            "MRGL" => 2,
            "SLGT" => 3,
            "ENH" => 4,
            "MDT" => 5,
            "HIGH" => 6,
            _ => 0,
        }
    };

    let mut best_cat_rank = 0u8;
    if let Some(feats) = bundle.cat.get("features").and_then(|v| v.as_array()) {
        for f in feats {
            let label = f
                .pointer("/properties/LABEL")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            if let Some(g) = f.get("geometry") {
                if point_in_geojson_geometry(lat, lon, g) {
                    let r = cat_rank(label);
                    if r > best_cat_rank {
                        best_cat_rank = r;
                        risk.category = label.to_string();
                    }
                }
            }
        }
    }

    let (tp, ts) = max_prob_in_fc(&bundle.torn, lat, lon);
    let (wp, ws) = max_prob_in_fc(&bundle.wind, lat, lon);
    let (hp, hs) = max_prob_in_fc(&bundle.hail, lat, lon);

    risk.torn_prob = tp;
    risk.torn_sig = ts;
    risk.wind_prob = wp;
    risk.wind_sig = ws;
    risk.hail_prob = hp;
    risk.hail_sig = hs;
    risk
}

fn max_prob_in_fc(fc: &Value, lat: f64, lon: f64) -> (u8, bool) {
    let mut max_p = 0u8;
    let mut sig = false;
    let Some(feats) = fc.get("features").and_then(|v| v.as_array()) else {
        return (0, false);
    };
    for f in feats {
        let Some(g) = f.get("geometry") else {
            continue;
        };
        if !point_in_geojson_geometry(lat, lon, g) {
            continue;
        }
        let label = f
            .pointer("/properties/LABEL")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if label.eq_ignore_ascii_case("SIGN") || label.contains("CIG") {
            sig = true;
            continue;
        }
        if let Ok(frac) = label.parse::<f64>() {
            let pct = if frac <= 1.0 {
                (frac * 100.0).round() as u8
            } else {
                frac.round() as u8
            };
            if pct > max_p {
                max_p = pct;
            }
        } else if let Some(dn) = f.pointer("/properties/DN").and_then(|v| v.as_u64()) {
            let pct = dn.min(90) as u8;
            if pct > max_p {
                max_p = pct;
            }
        }
    }
    (max_p, sig)
}

pub fn point_in_geojson_geometry(lat: f64, lon: f64, geom: &Value) -> bool {
    let gtype = geom.get("type").and_then(|v| v.as_str()).unwrap_or_default();
    let Some(coords) = geom.get("coordinates").and_then(|v| v.as_array()) else {
        return false;
    };
    match gtype {
        "Polygon" => point_in_polygon(lat, lon, coords),
        "MultiPolygon" => coords.iter().any(|poly| {
            poly.as_array()
                .map(|rings| point_in_polygon(lat, lon, rings))
                .unwrap_or(false)
        }),
        _ => false,
    }
}

fn point_in_polygon(lat: f64, lon: f64, rings: &[Value]) -> bool {
    let Some(outer) = rings.first().and_then(|v| v.as_array()) else {
        return false;
    };
    if !point_in_ring(lat, lon, outer) {
        return false;
    }
    // Exclude holes
    for hole in rings.iter().skip(1) {
        if let Some(h) = hole.as_array() {
            if point_in_ring(lat, lon, h) {
                return false;
            }
        }
    }
    true
}

fn point_in_ring(lat: f64, lon: f64, ring: &[Value]) -> bool {
    let pts: Vec<(f64, f64)> = ring
        .iter()
        .filter_map(|p| {
            let a = p.as_array()?;
            Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
        })
        .collect();
    if pts.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = pts.len() - 1;
    for i in 0..pts.len() {
        let (xi, yi) = pts[i];
        let (xj, yj) = pts[j];
        let intersect = ((yi > lat) != (yj > lat))
            && (lon < (xj - xi) * (lat - yi) / ((yj - yi) + 1e-12) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_casting_detects_interior_point() {
        let poly = json!({
            "type": "Polygon",
            "coordinates": [[
                [-94.0, 33.0],
                [-90.0, 33.0],
                [-90.0, 36.5],
                [-94.0, 36.5],
                [-94.0, 33.0]
            ]]
        });
        assert!(point_in_geojson_geometry(35.08, -91.90, &poly));
        assert!(!point_in_geojson_geometry(40.0, -91.90, &poly));
    }
}
