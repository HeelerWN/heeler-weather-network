use crate::config::{
    BORDER_RING_MAX_LAT as DOMAIN_MAX_LAT,
    BORDER_RING_MAX_LON as DOMAIN_MAX_LON,
    BORDER_RING_MIN_LAT as DOMAIN_MIN_LAT,
    BORDER_RING_MIN_LON as DOMAIN_MIN_LON,
};
use crate::models::{MesoscaleDiscussion, SpcFireWeatherResponse, WpcEroResponse, WpcWssiResponse};
use crate::services::rate_limit;
use anyhow::Result;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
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
    /// Official March 2026 NOAA SPC Conditional Intensity Group (0 = None, 1 = CIG1/SIGN, 2 = CIG2, 3 = CIG3)
    pub torn_sig: u8,
    pub wind_prob: u8,
    pub wind_sig: u8,
    pub hail_prob: u8,
    pub hail_sig: u8,
}

/// Fetches official NOAA SPC Day 1, Day 2, or Day 3 Convective Outlook GeoJSON layers,
/// merging any transiently failed layer from `stale` and reporting `all_ok = true` only when every expected layer succeeded.
pub async fn fetch_spc_outlook_day_with_stale(
    client: &Client,
    user_agent: &str,
    day: u8,
    stale: Option<&SpcBundle>,
) -> Result<(SpcBundle, bool)> {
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
            if r_cat.is_err() && r_torn.is_err() && r_wind.is_err() && r_hail.is_err() {
                return Err(anyhow::anyhow!("All SPC Day 2 outlook feeds unavailable"));
            }
            let all_ok = r_cat.is_ok() && r_torn.is_ok() && r_wind.is_ok() && r_hail.is_ok();
            Ok((
                SpcBundle {
                    cat: r_cat.unwrap_or_else(|_| stale.map(|s| s.cat.clone()).unwrap_or_else(empty)),
                    torn: r_torn.unwrap_or_else(|_| stale.map(|s| s.torn.clone()).unwrap_or_else(empty)),
                    wind: r_wind.unwrap_or_else(|_| stale.map(|s| s.wind.clone()).unwrap_or_else(empty)),
                    hail: r_hail.unwrap_or_else(|_| stale.map(|s| s.hail.clone()).unwrap_or_else(empty)),
                },
                all_ok,
            ))
        }
        3 => {
            // Day 3 provides categorical + combined severe probabilistic outlook
            let (r_cat, r_prob) = tokio::join!(
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day3otlk_cat.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day3otlk_prob.nolyr.geojson"),
            );
            if r_cat.is_err() && r_prob.is_err() {
                return Err(anyhow::anyhow!("All SPC Day 3 outlook feeds unavailable"));
            }
            let all_ok = r_cat.is_ok() && r_prob.is_ok();
            let prob = r_prob.unwrap_or_else(|_| stale.map(|s| s.wind.clone()).unwrap_or_else(empty));
            Ok((
                SpcBundle {
                    cat: r_cat.unwrap_or_else(|_| stale.map(|s| s.cat.clone()).unwrap_or_else(empty)),
                    torn: empty(),
                    wind: prob,
                    hail: empty(),
                },
                all_ok,
            ))
        }
        _ => {
            let (r_cat, r_torn, r_wind, r_hail) = tokio::join!(
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_cat.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_torn.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_wind.nolyr.geojson"),
                fetch_json_or_empty(client, user_agent, "https://www.spc.noaa.gov/products/outlook/day1otlk_hail.nolyr.geojson"),
            );
            if r_cat.is_err() && r_torn.is_err() && r_wind.is_err() && r_hail.is_err() {
                return Err(anyhow::anyhow!("All SPC Day 1 outlook feeds unavailable"));
            }
            let all_ok = r_cat.is_ok() && r_torn.is_ok() && r_wind.is_ok() && r_hail.is_ok();
            Ok((
                SpcBundle {
                    cat: r_cat.unwrap_or_else(|_| stale.map(|s| s.cat.clone()).unwrap_or_else(empty)),
                    torn: r_torn.unwrap_or_else(|_| stale.map(|s| s.torn.clone()).unwrap_or_else(empty)),
                    wind: r_wind.unwrap_or_else(|_| stale.map(|s| s.wind.clone()).unwrap_or_else(empty)),
                    hail: r_hail.unwrap_or_else(|_| stale.map(|s| s.hail.clone()).unwrap_or_else(empty)),
                },
                all_ok,
            ))
        }
    }
}

#[allow(dead_code)]
pub async fn fetch_spc_outlook_day(
    client: &Client,
    user_agent: &str,
    day: u8,
) -> Result<SpcBundle> {
    Ok(fetch_spc_outlook_day_with_stale(client, user_agent, day, None).await?.0)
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
            link: if link.starts_with("https://www.spc.noaa.gov/") {
                link
            } else {
                "https://www.spc.noaa.gov/products/md/".into()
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
    if r1.is_err() && r2.is_err() {
        return Err(anyhow::anyhow!(
            "Both SPC Fire Weather Day {} endpoints failed",
            clamped_day
        ));
    }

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

async fn fetch_json_for_bucket(
    client: &Client,
    user_agent: &str,
    url: &str,
    bucket: &str,
) -> Result<Value> {
    rate_limit::check_or_err(bucket)?;
    let resp = client
        .get(url)
        .header("User-Agent", user_agent)
        .send()
        .await?;
    let val: Value = rate_limit::check_response(bucket, resp, 300, 3600)?
        .error_for_status()?
        .json()
        .await?;
    Ok(val)
}

async fn fetch_json_or_empty(client: &Client, user_agent: &str, url: &str) -> Result<Value> {
    fetch_json_for_bucket(client, user_agent, url, "spc").await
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

fn parse_spc_cig_tier(label: &str, label2: &str) -> u8 {
    let l1 = label.trim().to_ascii_uppercase();
    let l2 = label2.trim().to_ascii_uppercase();
    if l1.contains("CIG3") || l2.contains("CIG3") || l2.contains("INTENSITY GROUP 3") {
        3
    } else if l1.contains("CIG2") || l2.contains("CIG2") || l2.contains("INTENSITY GROUP 2") {
        2
    } else if l1.contains("CIG1")
        || l2.contains("CIG1")
        || l1 == "SIGN"
        || l1.contains("CIG")
        || l2.contains("CONDITIONAL INTENSITY")
        || l2.contains("SIGNIFICANT")
    {
        1
    } else {
        0
    }
}

fn max_prob_in_fc(fc: &Value, lat: f64, lon: f64) -> (u8, u8) {
    let mut max_p = 0u8;
    let mut max_cig = 0u8;
    let Some(feats) = fc.get("features").and_then(|v| v.as_array()) else {
        return (0, 0);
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
        let label2 = f
            .pointer("/properties/LABEL2")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        let cig = parse_spc_cig_tier(label, label2);
        if cig > 0 {
            max_cig = max_cig.max(cig);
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
    (max_p, max_cig)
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpcExtendedDayRaw {
    pub day: u8,
    pub status: String,
    pub max_prob_pct: u8,
    pub geojson: Value,
}

/// Parses an official NOAA MapServer or SPC Day 4-8 probabilistic GeoJSON, filtering out
/// NOAA's `dn=0` Atlantic dummy polygon and rejecting expired stale mirror features.
pub fn parse_spc_extended_geojson(
    raw: &Value,
    now_utc: chrono::DateTime<chrono::Utc>,
) -> (String, u8, Value) {
    let mut kept_features: Vec<Value> = Vec::new();
    let mut max_prob: u8 = 0;
    let mut saw_pred_low = false;

    if let Some(feats) = raw.get("features").and_then(|v| v.as_array()) {
        for f in feats {
            let props = f.get("properties").and_then(|v| v.as_object());
            // Reject expired polygons if EXPIRE_ISO or compact EXPIRE (YYYYMMDDHHMM) is in the past (>1h grace)
            let parsed_exp: Option<chrono::DateTime<chrono::Utc>> = props
                .and_then(|p| {
                    p.get("EXPIRE_ISO")
                        .or_else(|| p.get("expire_iso"))
                        .or_else(|| p.get("EXPIRE"))
                        .or_else(|| p.get("expire"))
                })
                .and_then(|v| v.as_str())
                .and_then(|s| {
                    let s = s.trim();
                    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(s) {
                        Some(dt.with_timezone(&chrono::Utc))
                    } else if s.len() >= 12 && s.as_bytes()[..12].iter().all(|b| b.is_ascii_digit()) {
                        chrono::NaiveDateTime::parse_from_str(&s[..12], "%Y%m%d%H%M")
                            .ok()
                            .map(|ndt| chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(ndt, chrono::Utc))
                    } else {
                        None
                    }
                });
            if let Some(exp_utc) = parsed_exp {
                if exp_utc < now_utc - chrono::Duration::hours(1) {
                    continue;
                }
            }

            let dn = props
                .and_then(|p| p.get("DN").or_else(|| p.get("dn")))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let lbl = props
                .and_then(|p| {
                    p.get("LABEL")
                        .or_else(|| p.get("label"))
                        .or_else(|| p.get("LABEL2"))
                        .or_else(|| p.get("label2"))
                })
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            let lbl_lc = lbl.to_lowercase();

            if lbl_lc.contains("predictability") {
                saw_pred_low = true;
                continue;
            }

            let prob: u8 = if dn >= 30 || lbl_lc.contains("0.30") || lbl_lc.contains("30%") {
                30
            } else if dn >= 15 || lbl_lc.contains("0.15") || lbl_lc.contains("15%") {
                15
            } else {
                0
            };

            if prob >= 15 && f.get("geometry").and_then(|g| g.as_object()).is_some() {
                max_prob = max_prob.max(prob);
                kept_features.push(f.clone());
            }
        }
    }

    let status = if max_prob >= 30 {
        "30% Severe".to_string()
    } else if max_prob >= 15 {
        "15% Severe".to_string()
    } else if saw_pred_low {
        "Predictability Too Low".to_string()
    } else {
        "Potential Too Low".to_string()
    };

    (
        status,
        max_prob,
        json!({
            "type": "FeatureCollection",
            "features": kept_features,
        }),
    )
}

/// Evaluates whether a (lat, lon) point falls inside an active SPC Day 4-8 15% or 30% polygon.
pub fn evaluate_extended_point(geojson: &Value, lat: f64, lon: f64) -> u8 {
    let mut best: u8 = 0;
    if let Some(feats) = geojson.get("features").and_then(|v| v.as_array()) {
        for f in feats {
            let Some(geom) = f.get("geometry") else {
                continue;
            };
            if !point_in_geojson_geometry(lat, lon, geom) {
                continue;
            }
            let props = f.get("properties").and_then(|v| v.as_object());
            let dn = props
                .and_then(|p| p.get("DN").or_else(|| p.get("dn")))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            let lbl = props
                .and_then(|p| p.get("LABEL").or_else(|| p.get("label")))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let prob = if dn >= 30 || lbl.contains("0.30") || lbl.contains("30") {
                30
            } else if dn >= 15 || lbl.contains("0.15") || lbl.contains("15") {
                15
            } else {
                0
            };
            best = best.max(prob);
        }
    }
    best
}

async fn fetch_single_spc_extended_day(
    client: &Client,
    user_agent: &str,
    day: u8,
    mapserver_layer: u8,
    now_utc: chrono::DateTime<chrono::Utc>,
) -> SpcExtendedDayRaw {
    let empty_fc = json!({"type": "FeatureCollection", "features": []});
    let ms_url = format!(
        "https://mapservices.weather.noaa.gov/vector/rest/services/outlooks/SPC_wx_outlks/MapServer/{}/query?where=1%3D1&outFields=*&f=geojson",
        mapserver_layer
    );
    if let Ok(raw) = fetch_json_for_bucket(client, user_agent, &ms_url, "noaa_mapservices").await {
        if raw.get("features").is_some() {
            let (status, max_prob_pct, geojson) = parse_spc_extended_geojson(&raw, now_utc);
            return SpcExtendedDayRaw {
                day,
                status,
                max_prob_pct,
                geojson,
            };
        }
    }

    // Tier-2 fallback: spc.noaa.gov day4-8 GeoJSON (strictly expiration-validated inside parser)
    let spc_url = format!(
        "https://www.spc.noaa.gov/products/exper/day4-8/day{}prob.nolyr.geojson",
        day
    );
    if let Ok(raw) = fetch_json_or_empty(client, user_agent, &spc_url).await {
        let (status, max_prob_pct, geojson) = parse_spc_extended_geojson(&raw, now_utc);
        return SpcExtendedDayRaw {
            day,
            status,
            max_prob_pct,
            geojson,
        };
    }

    SpcExtendedDayRaw {
        day,
        status: "Potential Too Low".into(),
        max_prob_pct: 0,
        geojson: empty_fc,
    }
}

/// Fetches official NOAA SPC Day 4 through Day 8 probabilistic severe outlooks in parallel.
pub async fn fetch_spc_day4_8_outlooks(
    client: &Client,
    user_agent: &str,
) -> Vec<SpcExtendedDayRaw> {
    let now_utc = chrono::Utc::now();
    if rate_limit::check_or_err("spc").is_err() {
        return (4..=8)
            .map(|d| SpcExtendedDayRaw {
                day: d,
                status: "Potential Too Low".into(),
                max_prob_pct: 0,
                geojson: json!({"type": "FeatureCollection", "features": []}),
            })
            .collect();
    }
    let (d4, d5, d6, d7, d8) = tokio::join!(
        fetch_single_spc_extended_day(client, user_agent, 4, 21, now_utc),
        fetch_single_spc_extended_day(client, user_agent, 5, 22, now_utc),
        fetch_single_spc_extended_day(client, user_agent, 6, 23, now_utc),
        fetch_single_spc_extended_day(client, user_agent, 7, 24, now_utc),
        fetch_single_spc_extended_day(client, user_agent, 8, 25, now_utc),
    );
    vec![d4, d5, d6, d7, d8]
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

    #[test]
    fn parses_spc_day4_8_filtering_dummy_and_expired_features() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-12-18T15:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);

        // NOAA MapServer dn=0 Atlantic dummy polygon -> Potential Too Low with 0 kept features
        let dummy = json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"dn": 0, "label": null},
                "geometry": {"type": "Polygon", "coordinates": [[[-70.2, 39.5], [-70.1, 39.5], [-70.1, 39.4], [-70.2, 39.5]]]}
            }]
        });
        let (st0, p0, fc0) = parse_spc_extended_geojson(&dummy, now);
        assert_eq!(st0, "Potential Too Low");
        assert_eq!(p0, 0);
        assert_eq!(fc0["features"].as_array().unwrap().len(), 0);

        // Expired stale polygon -> rejected
        let stale = json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"DN": 15, "LABEL": "0.15", "EXPIRE_ISO": "2026-12-06T12:00:00+00:00"},
                "geometry": {"type": "Polygon", "coordinates": [[[-94.0, 33.0], [-90.0, 33.0], [-90.0, 36.5], [-94.0, 36.5], [-94.0, 33.0]]]}
            }]
        });
        let (st_stale, p_stale, _) = parse_spc_extended_geojson(&stale, now);
        assert_eq!(st_stale, "Potential Too Low");
        assert_eq!(p_stale, 0);

        // Live 15% Arkansas polygon -> kept and point-matched
        let live = json!({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"dn": 15, "label": "0.15", "EXPIRE_ISO": "2026-12-23T12:00:00+00:00"},
                "geometry": {"type": "Polygon", "coordinates": [[[-94.0, 33.0], [-90.0, 33.0], [-90.0, 36.5], [-94.0, 36.5], [-94.0, 33.0]]]}
            }]
        });
        let (st_live, p_live, fc_live) = parse_spc_extended_geojson(&live, now);
        assert_eq!(st_live, "15% Severe");
        assert_eq!(p_live, 15);
        assert_eq!(evaluate_extended_point(&fc_live, 34.75, -92.29), 15);
        assert_eq!(evaluate_extended_point(&fc_live, 40.0, -92.29), 0);
    }

    #[test]
    fn parses_march_2026_spc_cig1_2_3_and_90pct_wind_tiers() {
        let poly = json!({"type": "Polygon", "coordinates": [[[-94.0, 33.0], [-90.0, 33.0], [-90.0, 36.5], [-94.0, 36.5], [-94.0, 33.0]]]});
        let fc = json!({
            "type": "FeatureCollection",
            "features": [
                { "type": "Feature", "properties": { "DN": 75, "LABEL": "0.75" }, "geometry": poly },
                { "type": "Feature", "properties": { "DN": 90, "LABEL": "0.90" }, "geometry": poly },
                { "type": "Feature", "properties": { "LABEL": "CIG1", "LABEL2": "Conditional Intensity Group 1" }, "geometry": poly },
                { "type": "Feature", "properties": { "LABEL": "CIG2", "LABEL2": "Conditional Intensity Group 2" }, "geometry": poly },
                { "type": "Feature", "properties": { "LABEL": "CIG3", "LABEL2": "Conditional Intensity Group 3" }, "geometry": poly }
            ]
        });
        let (p, cig) = max_prob_in_fc(&fc, 34.75, -92.29);
        assert_eq!(p, 90);
        assert_eq!(cig, 3);
        assert_eq!(parse_spc_cig_tier("SIGN", ""), 1);
        assert_eq!(parse_spc_cig_tier("cig2", ""), 2);
    }
}
