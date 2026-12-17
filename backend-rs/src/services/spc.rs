use crate::config::{DOMAIN_MAX_LAT, DOMAIN_MAX_LON, DOMAIN_MIN_LAT, DOMAIN_MIN_LON};
use crate::models::{MesoscaleDiscussion, SpcFireWeatherResponse, WpcEroResponse, WpcWssiResponse};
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

/// Fetches official NOAA SPC Day 1, Day 2, or Day 3 Convective Outlook GeoJSON layers.
pub async fn fetch_spc_outlook_day(
    client: &Client,
    user_agent: &str,
    day: u8,
) -> Result<SpcBundle> {
    rate_limit::check_or_err("spc")?;
    let empty = || json!({"type": "FeatureCollection", "features": []});

    match day {
        2 => {
            let (r_cat, r_torn, r_wind, r_hail) = tokio::join!(
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day2otlk_cat.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day2otlk_torn.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day2otlk_wind.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day2otlk_hail.nolyr.geojson"),
            );
            Ok(SpcBundle {
                cat: r_cat.unwrap_or_else(|_| empty()),
                torn: r_torn.unwrap_or_else(|_| empty()),
                wind: r_wind.unwrap_or_else(|_| empty()),
                hail: r_hail.unwrap_or_else(|_| empty()),
            })
        }
        3 => {
            // Day 3 provides categorical + combined severe probabilistic outlook
            let (r_cat, r_prob) = tokio::join!(
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day3otlk_cat.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day3otlk_prob.nolyr.geojson"),
            );
            let prob = r_prob.unwrap_or_else(|_| empty());
            Ok(SpcBundle {
                cat: r_cat.unwrap_or_else(|_| empty()),
                torn: empty(),
                wind: prob,
                hail: empty(),
            })
        }
        _ => {
            let (r_cat, r_torn, r_wind, r_hail) = tokio::join!(
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_cat.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_torn.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_wind.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_hail.nolyr.geojson"),
            );
            Ok(SpcBundle {
                cat: r_cat.unwrap_or_else(|_| empty()),
                torn: r_torn.unwrap_or_else(|_| empty()),
                wind: r_wind.unwrap_or_else(|_| empty()),
                hail: r_hail.unwrap_or_else(|_| empty()),
            })
        }
    }
}

fn parse_spc_latlon_polygon(text: &str) -> Option<(Value, bool)> {
    let idx = text.find("LAT...LON")?;
    let tail = &text[idx + 9..];
    let mut ring: Vec<[f64; 2]> = Vec::new();
    let mut intersects = false;

    for line in tail.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !ring.is_empty() {
                break;
            }
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.is_empty() || !tokens.iter().all(|t| t.len() == 8 && t.bytes().all(|b| b.is_ascii_digit())) {
            if !ring.is_empty() {
                break;
            }
            continue;
        }
        for tok in tokens {
            let lat_i: f64 = tok[0..4].parse().ok()?;
            let lon_i: f64 = tok[4..8].parse().ok()?;
            let lat = lat_i / 100.0;
            let mut lon_w = lon_i / 100.0;
            if lon_w < 60.0 {
                lon_w += 100.0;
            }
            let lon = -lon_w;
            if (DOMAIN_MIN_LAT - 0.8..=DOMAIN_MAX_LAT + 0.8).contains(&lat)
                && (DOMAIN_MIN_LON - 0.8..=DOMAIN_MAX_LON + 0.8).contains(&lon)
            {
                intersects = true;
            }
            ring.push([lon, lat]);
        }
    }

    if ring.len() < 3 {
        return None;
    }
    if ring.first() != ring.last() {
        if let Some(first) = ring.first().copied() {
            ring.push(first);
        }
    }
    let coords: Vec<Value> = ring.into_iter().map(|[x, y]| json!([x, y])).collect();
    let geom = json!({
        "type": "Polygon",
        "coordinates": [coords],
    });
    // Also check polygon bbox intersection for large MDs whose vertices sit outside AR while covering AR
    if !intersects {
        intersects = geojson_geom_intersects_domain(&geom);
    }
    Some((geom, intersects))
}

fn ring_intersects_domain(ring: &[Value]) -> bool {
    let mut min_lat = f64::INFINITY;
    let mut max_lat = f64::NEG_INFINITY;
    let mut min_lon = f64::INFINITY;
    let mut max_lon = f64::NEG_INFINITY;
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(ring.len());
    for pt in ring {
        if let Some(arr) = pt.as_array() {
            if let (Some(lon), Some(lat)) = (arr.first().and_then(|v| v.as_f64()), arr.get(1).and_then(|v| v.as_f64())) {
                if lat >= DOMAIN_MIN_LAT && lat <= DOMAIN_MAX_LAT && lon >= DOMAIN_MIN_LON && lon <= DOMAIN_MAX_LON {
                    return true;
                }
                min_lat = min_lat.min(lat);
                max_lat = max_lat.max(lat);
                min_lon = min_lon.min(lon);
                max_lon = max_lon.max(lon);
                pts.push((lon, lat));
            }
        }
    }
    if !min_lat.is_finite()
        || max_lat < DOMAIN_MIN_LAT
        || min_lat > DOMAIN_MAX_LAT
        || max_lon < DOMAIN_MIN_LON
        || min_lon > DOMAIN_MAX_LON
    {
        return false;
    }
    // Check if any corner or center of Arkansas domain lies inside this individual polygon ring
    let probes = [
        (34.80, -92.18),
        (DOMAIN_MIN_LAT, DOMAIN_MIN_LON),
        (DOMAIN_MIN_LAT, DOMAIN_MAX_LON),
        (DOMAIN_MAX_LAT, DOMAIN_MIN_LON),
        (DOMAIN_MAX_LAT, DOMAIN_MAX_LON),
    ];
    for (plat, plon) in probes {
        if point_in_ring(plat, plon, ring) {
            return true;
        }
    }
    // Also check if any polygon edge crosses the Arkansas bbox
    if pts.len() >= 2 {
        for w in pts.windows(2) {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            let mid_x = 0.5 * (x0 + x1);
            let mid_y = 0.5 * (y0 + y1);
            if mid_y >= DOMAIN_MIN_LAT && mid_y <= DOMAIN_MAX_LAT && mid_x >= DOMAIN_MIN_LON && mid_x <= DOMAIN_MAX_LON {
                return true;
            }
        }
    }
    false
}

fn geojson_geom_intersects_domain(geom: &Value) -> bool {
    let gtype = geom.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let Some(coords) = geom.get("coordinates").and_then(|v| v.as_array()) else {
        return false;
    };
    match gtype {
        "Polygon" => coords
            .first()
            .and_then(|r| r.as_array())
            .map(|r| ring_intersects_domain(r))
            .unwrap_or(false),
        "MultiPolygon" => coords.iter().any(|poly| {
            poly.as_array()
                .and_then(|rings| rings.first())
                .and_then(|r| r.as_array())
                .map(|r| ring_intersects_domain(r))
                .unwrap_or(false)
        }),
        _ => false,
    }
}

fn extract_xml_tag(block: &str, tag: &str) -> String {
    let open = format!("<{}>", tag);
    let close = format!("</{}>", tag);
    let Some(s) = block.find(&open) else {
        return String::new();
    };
    let rest = &block[s + open.len()..];
    let Some(e) = rest.find(&close) else {
        return String::new();
    };
    rest[..e].trim().to_string()
}

fn extract_md_section(text: &str, label: &str) -> String {
    let Some(idx) = text.find(label) else {
        return String::new();
    };
    let rest = &text[idx + label.len()..];
    let mut lines = Vec::new();
    for line in rest.lines() {
        let t = line.trim();
        if t.is_empty() {
            if !lines.is_empty() {
                break;
            }
            continue;
        }
        lines.push(t);
    }
    lines.join(" ")
}

/// Parses active NOAA SPC Mesoscale Discussions RSS (`spcmdrss.xml`) and returns any MD
/// intersecting Arkansas + the 50-mile border buffer.
pub fn parse_spc_md_rss(xml: &str) -> Vec<MesoscaleDiscussion> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(s) = rest.find("<item>") {
        let after = &rest[s + 6..];
        let Some(e) = after.find("</item>") else {
            break;
        };
        let item = &after[..e];
        rest = &after[e + 7..];

        let title = extract_xml_tag(item, "title");
        if title.to_lowercase().contains("no mds") {
            continue;
        }
        let link = extract_xml_tag(item, "link");
        let desc = extract_xml_tag(item, "description");
        let pre = if let Some(ps) = desc.find("<pre>") {
            let after_p = &desc[ps + 5..];
            if let Some(pe) = after_p.find("</pre>") {
                &after_p[..pe]
            } else {
                after_p
            }
        } else {
            desc.as_str()
        };

        let areas = extract_md_section(pre, "Areas affected...");
        let concerning = extract_md_section(pre, "Concerning...");
        let summary = extract_md_section(pre, "SUMMARY...");
        let watch_prob = {
            let raw = extract_md_section(pre, "Probability of Watch Issuance...");
            if raw.is_empty() { None } else { Some(raw) }
        };
        let valid_window = pre
            .lines()
            .find(|l| l.trim().starts_with("Valid "))
            .map(|l| l.trim().to_string());

        let (geometry, poly_hits) = match parse_spc_latlon_polygon(pre) {
            Some((g, hit)) => (Some(g), hit),
            None => (None, false),
        };
        let areas_lc = areas.to_lowercase();
        let text_hits = areas_lc.contains("arkansas")
            || areas_lc.contains("ozark")
            || areas_lc.contains("arklatex")
            || areas_lc.contains("mid-south");

        if !(poly_hits || text_hits) {
            continue;
        }

        let id = title
            .to_lowercase()
            .replace(' ', "-");
        out.push(MesoscaleDiscussion {
            id,
            title: if title.is_empty() { "SPC Mesoscale Discussion".into() } else { title },
            areas_affected: if areas.is_empty() { "Arkansas Region".into() } else { areas },
            concerning: if concerning.is_empty() { "Severe / Mesoscale Potential".into() } else { concerning },
            watch_probability: watch_prob,
            summary: if summary.is_empty() {
                "Active Storm Prediction Center Mesoscale Discussion affecting the Arkansas region.".into()
            } else {
                summary
            },
            valid_window,
            link: if link.is_empty() {
                "https://www.spc.noaa.gov/products/md/".into()
            } else {
                link
            },
            geometry,
        });
    }
    out
}

pub async fn fetch_spc_mesoscale_discussions(
    client: &Client,
    user_agent: &str,
) -> Result<Vec<MesoscaleDiscussion>> {
    rate_limit::check_or_err("spc")?;
    let raw_resp = client
        .get("https://www.spc.noaa.gov/products/spcmdrss.xml")
        .header("User-Agent", user_agent)
        .timeout(std::time::Duration::from_secs(12))
        .send()
        .await?;
    let xml = rate_limit::check_response("spc", raw_resp, 300, 3600)?
        .error_for_status()?
        .text()
        .await?;
    Ok(parse_spc_md_rss(&xml))
}

/// Fetches official NOAA WPC Day 1–3 Excessive Rainfall Outlook (Flash Flood Risk) GeoJSON,
/// filtered to polygons intersecting Arkansas + 50-mile buffer.
pub async fn fetch_wpc_ero(
    client: &Client,
    user_agent: &str,
    day: u8,
) -> Result<WpcEroResponse> {
    rate_limit::check_or_err("wpc_ero")?;
    let clamped_day = day.clamp(1, 3);
    let layer_id = clamped_day - 1;
    let url = format!(
        "https://mapservices.weather.noaa.gov/vector/rest/services/hazards/wpc_precip_hazards/MapServer/{}/query?where=1%3D1&outFields=outlook,valid_time,dn&f=geojson",
        layer_id
    );
    let raw_resp = client
        .get(&url)
        .header("User-Agent", user_agent)
        .timeout(std::time::Duration::from_secs(15))
        .send()
        .await?;
    let raw: Value = rate_limit::check_response("wpc_ero", raw_resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let mut filtered = Vec::new();
    let mut max_dn = 0u64;
    let mut valid_time: Option<String> = None;

    if let Some(feats) = raw.get("features").and_then(|v| v.as_array()) {
        for f in feats {
            let geom_ok = f
                .get("geometry")
                .map(geojson_geom_intersects_domain)
                .unwrap_or(false);
            if !geom_ok {
                continue;
            }
            if let Some(props) = f.get("properties") {
                if let Some(dn) = props.get("dn").and_then(|v| v.as_u64()) {
                    if dn > max_dn {
                        max_dn = dn;
                    }
                }
                if valid_time.is_none() {
                    valid_time = props
                        .get("valid_time")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                }
            }
            filtered.push(f.clone());
        }
    }

    let max_category = match max_dn {
        4 => "HIGH",
        3 => "MDT",
        2 => "SLGT",
        1 => "MRGL",
        _ => "NONE",
    }
    .to_string();

    Ok(WpcEroResponse {
        day: clamped_day,
        max_category,
        valid_time,
        geojson: json!({
            "type": "FeatureCollection",
            "features": filtered,
        }),
    })
}

/// Fetches official NOAA WPC Winter Storm Severity Index (WSSI) Day 1–3 Overall Impact GeoJSON,
/// filtered to polygons intersecting Arkansas + 50-mile buffer.
pub async fn fetch_wpc_wssi(
    client: &Client,
    user_agent: &str,
    day: u8,
) -> Result<WpcWssiResponse> {
    rate_limit::check_or_err("wpc_wssi")?;
    let clamped_day = day.clamp(1, 3);
    // Layer IDs on wpc_wssi MapServer: 1 = Overall Impact Day 1, 2 = Day 2, 3 = Day 3
    let layer_id = clamped_day;
    let url = format!(
        "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/wpc_wssi/MapServer/{}/query?where=1%3D1&outFields=impact,valid_time,product&f=geojson",
        layer_id
    );
    let raw_resp = client
        .get(&url)
        .header("User-Agent", user_agent)
        .timeout(std::time::Duration::from_secs(15))
        .send()
        .await?;
    let raw: Value = rate_limit::check_response("wpc_wssi", raw_resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;

    let impact_rank = |s: &str| -> u8 {
        match s.trim().to_lowercase().as_str() {
            "extreme" => 5,
            "major" => 4,
            "moderate" => 3,
            "minor" => 2,
            "winter weather area" | "limited" => 1,
            _ => 0,
        }
    };

    let mut filtered = Vec::new();
    let mut best_rank = 0u8;
    let mut max_impact = "NONE".to_string();
    let mut valid_time: Option<String> = None;

    if let Some(feats) = raw.get("features").and_then(|v| v.as_array()) {
        for f in feats {
            let geom_ok = f
                .get("geometry")
                .map(geojson_geom_intersects_domain)
                .unwrap_or(false);
            if !geom_ok {
                continue;
            }
            if let Some(props) = f.get("properties") {
                if let Some(imp) = props.get("impact").and_then(|v| v.as_str()) {
                    let r = impact_rank(imp);
                    if r > best_rank {
                        best_rank = r;
                        max_impact = imp.trim().to_string();
                    }
                }
                if valid_time.is_none() {
                    valid_time = props
                        .get("valid_time")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                }
            }
            filtered.push(f.clone());
        }
    }

    Ok(WpcWssiResponse {
        day: clamped_day,
        max_impact,
        valid_time,
        geojson: json!({
            "type": "FeatureCollection",
            "features": filtered,
        }),
    })
}

/// Fetches official NOAA SPC Day 1 or Day 2 Fire Weather Outlooks (Wind/RH + Dry Thunderstorms),
/// filtered to polygons intersecting Arkansas + 50-mile buffer.
pub async fn fetch_spc_fire_weather(
    client: &Client,
    user_agent: &str,
    day: u8,
) -> Result<SpcFireWeatherResponse> {
    rate_limit::check_or_err("spc")?;
    let clamped_day = day.clamp(1, 2);
    let (u_wind, u_dryt) = if clamped_day == 2 {
        (
            "https://www.spc.noaa.gov/products/fire_wx/day2fw_windrh.nolyr.geojson",
            "https://www.spc.noaa.gov/products/fire_wx/day2fw_dryt.nolyr.geojson",
        )
    } else {
        (
            "https://www.spc.noaa.gov/products/fire_wx/day1fw_windrh.nolyr.geojson",
            "https://www.spc.noaa.gov/products/fire_wx/day1fw_dryt.nolyr.geojson",
        )
    };
    let empty = || json!({"type": "FeatureCollection", "features": []});
    let (r1, r2) = tokio::join!(
        fetch_json_or_empty(client, user_agent, u_wind),
        fetch_json_or_empty(client, user_agent, u_dryt),
    );

    let mut filtered = Vec::new();
    let mut best_rank = 0u8;
    let mut max_category = "NONE".to_string();
    let mut valid_time: Option<String> = None;

    for bundle in [r1.unwrap_or_else(|_| empty()), r2.unwrap_or_else(|_| empty())] {
        if let Some(feats) = bundle.get("features").and_then(|v| v.as_array()) {
            for f in feats {
                let dn = f.pointer("/properties/DN").and_then(|v| v.as_u64()).unwrap_or(0);
                if dn == 0 {
                    continue;
                }
                let geom_ok = f
                    .get("geometry")
                    .map(geojson_geom_intersects_domain)
                    .unwrap_or(false);
                if !geom_ok {
                    continue;
                }
                let label = f
                    .pointer("/properties/LABEL")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_uppercase();
                let (rank, cat_name) = match label.as_str() {
                    "EXTM" => (5u8, "EXTM"),
                    "CRIT" => (4u8, "CRIT"),
                    "SDRT" => (3u8, "SDRT"),
                    "ELEV" => (2u8, "ELEV"),
                    "IDRT" => (1u8, "IDRT"),
                    _ if dn >= 10 => (5u8, "EXTM"),
                    _ if dn >= 8 => (4u8, "CRIT"),
                    _ if dn >= 5 => (2u8, "ELEV"),
                    _ => (0u8, "NONE"),
                };
                if rank > best_rank {
                    best_rank = rank;
                    max_category = cat_name.to_string();
                }
                if valid_time.is_none() {
                    valid_time = f
                        .pointer("/properties/VALID")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                }
                filtered.push(f.clone());
            }
        }
    }

    Ok(SpcFireWeatherResponse {
        day: clamped_day,
        max_category,
        valid_time,
        geojson: json!({
            "type": "FeatureCollection",
            "features": filtered,
        }),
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

    #[test]
    fn parses_arkansas_spc_mesoscale_discussion_polygon() {
        let sample = r#"
        <rss><channel><item>
          <title>SPC MD 0412</title>
          <link>https://www.spc.noaa.gov/products/md/md0412.html</link>
          <description><![CDATA[<pre>
Areas affected...Central and Eastern Arkansas

Concerning...Tornado Watch likely

Valid 142150Z - 142345Z

Probability of Watch Issuance...80 percent

SUMMARY...Supercells developing across central Arkansas pose a tornado risk.

LAT...LON   34509300 35509300 35509100 34509100 34509300
</pre>]]></description>
        </item></channel></rss>"#;
        let mds = parse_spc_md_rss(sample);
        assert_eq!(mds.len(), 1);
        assert_eq!(mds[0].title, "SPC MD 0412");
        assert_eq!(mds[0].watch_probability.as_deref(), Some("80 percent"));
        assert!(mds[0].geometry.is_some());
    }
}
