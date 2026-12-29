use serde::{Deserialize, Serialize};
use std::env;

/// Geographic bounding box for Arkansas + exact 20-mile active warning/border buffer in all directions.
pub const DOMAIN_MIN_LAT: f64 = 32.7145;
pub const DOMAIN_MAX_LAT: f64 = 36.7890;
pub const DOMAIN_MIN_LON: f64 = -94.9693;
pub const DOMAIN_MAX_LON: f64 = -89.3351;

/// Extended 100–125 mile 360° forecast/contour anchor ring around Arkansas
/// (gives border counties true 360° mesoscale smoothing and genuine outer-viewport severe/snow contours
/// while keeping active NWS warnings strictly focused on Arkansas + 20 miles).
pub const BORDER_RING_MIN_LAT: f64 = 31.80;
pub const BORDER_RING_MAX_LAT: f64 = 37.80;
pub const BORDER_RING_MIN_LON: f64 = -96.40;
pub const BORDER_RING_MAX_LON: f64 = -88.20;

pub const DEFAULT_LOCATION_ID: &str = "beebe-ar";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocationSpec {
    pub id: String,
    pub name: String,
    pub state: String,
    pub county: String,
    pub lat: f64,
    pub lon: f64,
    pub wfo: String,
    pub asos_station: String,
    pub in_arkansas: bool,
    pub region: String,
}

#[derive(Debug, Clone)]
pub struct LocalStationConfig {
    pub id: String,
    pub url: String,
    pub lat: f64,
    pub lon: f64,
}

/// Strictly restrict local station URLs to loopback or RFC1918 private LAN HTTP endpoints
/// so external SSRF targets can never be configured accidentally.
pub fn is_allowed_local_station_url(raw: &str) -> bool {
    let trimmed = raw.trim();
    let Some(rest) = trimmed.strip_prefix("http://") else {
        return false;
    };
    let host_port = rest.split('/').next().unwrap_or("");
    let host = host_port.split(':').next().unwrap_or("");
    if host == "localhost" || host == "127.0.0.1" {
        return true;
    }
    if let Ok(ip) = host.parse::<std::net::Ipv4Addr>() {
        return ip.is_private() || ip.is_loopback();
    }
    false
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub bind_addr: String,
    pub ollama_url: String,
    pub ollama_surge_url: Option<String>,
    pub ollama_primary_slots: usize,
    pub primary_model: String,
    pub surge_model: String,
    pub fallback_models: Vec<String>,
    #[allow(dead_code)]
    pub fast_model: String,
    pub ollama_timeout_secs: u64,
    pub force_nws_failover: bool,
    pub data_dir: String,
    pub db_path: String,
    pub donation_url: String,
    pub nws_user_agent: String,
    pub local_station: Option<LocalStationConfig>,
}

impl AppConfig {
    pub fn from_env() -> Self {
        let data_dir = env::var("HEELER_DATA_DIR").unwrap_or_else(|_| "data".to_string());
        let db_path = env::var("HEELER_DB_PATH")
            .unwrap_or_else(|_| format!("{}/heeler_cache.db", data_dir));
        let fallback_models: Vec<String> = env::var("HEELER_FALLBACK_MODELS")
            .unwrap_or_else(|_| "gemma4:26b,qwen3.6:35b,qwen3.5:4b".into())
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        let local_station = (|| -> Option<LocalStationConfig> {
            let url = env::var("HEELER_LOCAL_STATION_URL").ok()?.trim().to_string();
            if url.is_empty() || !is_allowed_local_station_url(&url) {
                return None;
            }
            let lat: f64 = env::var("HEELER_LOCAL_STATION_LAT").ok()?.trim().parse().ok()?;
            let lon: f64 = env::var("HEELER_LOCAL_STATION_LON").ok()?.trim().parse().ok()?;
            if !lat.is_finite() || !lon.is_finite() || !(-90.0..=90.0).contains(&lat) || !(-180.0..=180.0).contains(&lon) {
                return None;
            }
            let raw_id = env::var("HEELER_LOCAL_STATION_ID")
                .ok()
                .map(|s| s.trim().to_ascii_uppercase())
                .filter(|s| (3..=12).contains(&s.len()) && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
                .unwrap_or_else(|| "HWN01".to_string());
            Some(LocalStationConfig {
                id: raw_id,
                url,
                lat,
                lon,
            })
        })();

        Self {
            bind_addr: env::var("HEELER_BIND_ADDR").unwrap_or_else(|_| "127.0.0.1:8000".into()),
            ollama_url: env::var("HEELER_OLLAMA_URL")
                .unwrap_or_else(|_| "http://127.0.0.1:11434".into()),
            ollama_surge_url: env::var("HEELER_OLLAMA_SURGE_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            ollama_primary_slots: env::var("HEELER_OLLAMA_PRIMARY_SLOTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n: &usize| n >= 1)
                .unwrap_or(4),
            primary_model: env::var("HEELER_PRIMARY_MODEL").unwrap_or_else(|_| "heeler-met:14b-v6".into()),
            surge_model: env::var("HEELER_SURGE_MODEL").unwrap_or_else(|_| "heeler-met-surge:7b-v4".into()),
            fallback_models,
            fast_model: env::var("HEELER_FAST_MODEL").unwrap_or_else(|_| "qwen3.5:4b".into()),
            ollama_timeout_secs: env::var("HEELER_OLLAMA_TIMEOUT_SECS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(25),
            force_nws_failover: env::var("HEELER_FORCE_NWS_FAILOVER")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
            data_dir,
            db_path,
            donation_url: env::var("HEELER_DONATION_URL").unwrap_or_else(|_| {
                "https://www.paypal.com/donate/?hosted_button_id=W68MUXQBX9PRC".into()
            }),
            nws_user_agent: env::var("HEELER_NWS_USER_AGENT").unwrap_or_else(|_| {
                "HeelerWeatherNetwork/1.0 (https://heelerwn.com; admin@heelerwn.com)".into()
            }),
            local_station,
        }
    }

    /// Ordered local FOSS LLM failover chain: primary model first, then unique fallbacks.
    pub fn model_failover_chain(&self) -> Vec<String> {
        let mut chain = vec![self.primary_model.clone()];
        for m in &self.fallback_models {
            if !chain.iter().any(|existing| existing == m) {
                chain.push(m.clone());
            }
        }
        chain
    }
}

/// Core network of 43 Arkansas cities/towns plus 18 border-ring anchor stations (~50–125 mi 360° coverage).
pub fn domain_locations() -> Vec<LocationSpec> {
    vec![
        // Central Arkansas
        loc("beebe-ar", "Beebe", "AR", "White", 35.0864096, -91.9042742, "LZK", "KSRC", true, "Central AR"),
        loc("little-rock-ar", "Little Rock", "AR", "Pulaski", 34.7465, -92.2896, "LZK", "KLIT", true, "Central AR"),
        loc("north-little-rock-ar", "North Little Rock", "AR", "Pulaski", 34.7695, -92.2671, "LZK", "KORK", true, "Central AR"),
        loc("conway-ar", "Conway", "AR", "Faulkner", 35.0887, -92.4421, "LZK", "KCXW", true, "Central AR"),
        loc("searcy-ar", "Searcy", "AR", "White", 35.2506, -91.7363, "LZK", "KSRC", true, "Central AR"),
        loc("cabot-ar", "Cabot", "AR", "Lonoke", 34.9745, -92.0165, "LZK", "KLRF", true, "Central AR"),
        loc("jacksonville-ar", "Jacksonville", "AR", "Pulaski", 34.8662, -92.1101, "LZK", "KLRF", true, "Central AR"),
        loc("benton-ar", "Benton", "AR", "Saline", 34.5645, -92.5868, "LZK", "KSUZ", true, "Central AR"),
        loc("heber-springs-ar", "Heber Springs", "AR", "Cleburne", 35.4915, -92.0327, "LZK", "KSRC", true, "North Central AR"),
        loc("morrilton-ar", "Morrilton", "AR", "Conway", 35.1512, -92.7421, "LZK", "KBDQ", true, "AR River Valley"),
        // Ouachitas & Southwest / South Central AR
        loc("hot-springs-ar", "Hot Springs", "AR", "Garland", 34.5037, -93.0552, "LZK", "KHOT", true, "Ouachitas"),
        loc("malvern-ar", "Malvern", "AR", "Hot Spring", 34.3623, -92.8130, "LZK", "KHOT", true, "Central AR"),
        loc("arkadelphia-ar", "Arkadelphia", "AR", "Clark", 34.1209, -93.0538, "LZK", "KADF", true, "Southwest AR"),
        loc("mena-ar", "Mena", "AR", "Polk", 34.5862, -94.2397, "LZK", "KMEZ", true, "West AR / Ouachitas"),
        loc("de-queen-ar", "De Queen", "AR", "Sevier", 34.0379, -94.3413, "SHV", "KDEQ", true, "Southwest AR"),
        loc("hope-ar", "Hope", "AR", "Hempstead", 33.6671, -93.5916, "SHV", "KTXK", true, "Southwest AR"),
        loc("texarkana-ar", "Texarkana", "AR", "Miller", 33.4418, -94.0377, "SHV", "KTXK", true, "Southwest AR"),
        loc("camden-ar", "Camden", "AR", "Ouachita", 33.5846, -92.8343, "LZK", "KCDH", true, "South AR"),
        loc("magnolia-ar", "Magnolia", "AR", "Columbia", 33.2671, -93.2393, "SHV", "KAGO", true, "South AR"),
        loc("el-dorado-ar", "El Dorado", "AR", "Union", 33.2076, -92.6663, "SHV", "KELD", true, "South AR"),
        // Southeast & East Arkansas / Delta
        loc("pine-bluff-ar", "Pine Bluff", "AR", "Jefferson", 34.2284, -92.0032, "LZK", "KPBF", true, "Southeast AR"),
        loc("stuttgart-ar", "Stuttgart", "AR", "Arkansas", 34.5004, -91.5526, "LZK", "KSGT", true, "East AR / Grand Prairie"),
        loc("monticello-ar", "Monticello", "AR", "Drew", 33.6290, -91.7910, "LZK", "KLLQ", true, "Southeast AR"),
        loc("crossett-ar", "Crossett", "AR", "Ashley", 33.1287, -91.9646, "JAN", "KCRT", true, "Southeast AR"),
        loc("helena-ar", "Helena-West Helena", "AR", "Phillips", 34.5295, -90.5918, "MEG", "KHEE", true, "East AR / Delta"),
        loc("forrest-city-ar", "Forrest City", "AR", "St. Francis", 35.0081, -90.7898, "MEG", "KDRP", true, "East AR / Delta"),
        loc("west-memphis-ar", "West Memphis", "AR", "Crittenden", 35.1465, -90.1848, "MEG", "KAWM", true, "East AR / Delta"),
        loc("jonesboro-ar", "Jonesboro", "AR", "Craighead", 35.8423, -90.7043, "MEG", "KJBR", true, "Northeast AR / Delta"),
        loc("paragould-ar", "Paragould", "AR", "Greene", 36.0584, -90.4973, "MEG", "KPGR", true, "Northeast AR"),
        loc("blytheville-ar", "Blytheville", "AR", "Mississippi", 35.9273, -89.9190, "MEG", "KHKA", true, "Northeast AR / Delta"),
        loc("pocahontas-ar", "Pocahontas", "AR", "Randolph", 36.2615, -90.9712, "MEG", "KARG", true, "Northeast AR"),
        // North Central, River Valley & Ozarks / NW AR
        loc("batesville-ar", "Batesville", "AR", "Independence", 35.7698, -91.6410, "LZK", "KBVX", true, "North Central AR"),
        loc("mountain-home-ar", "Mountain Home", "AR", "Baxter", 36.3353, -92.3852, "LZK", "KBPK", true, "North AR / Ozarks"),
        loc("harrison-ar", "Harrison", "AR", "Boone", 36.2298, -93.1077, "LZK", "KHRO", true, "North AR / Ozarks"),
        loc("russellville-ar", "Russellville", "AR", "Pope", 35.2784, -93.1338, "LZK", "KRUE", true, "AR River Valley"),
        loc("clarksville-ar", "Clarksville", "AR", "Johnson", 35.4715, -93.4666, "LZK", "KRUE", true, "AR River Valley"),
        loc("fort-smith-ar", "Fort Smith", "AR", "Sebastian", 35.3859, -94.3985, "TSA", "KFSM", true, "AR River Valley"),
        loc("van-buren-ar", "Van Buren", "AR", "Crawford", 35.4368, -94.3483, "TSA", "KFSM", true, "AR River Valley"),
        loc("fayetteville-ar", "Fayetteville", "AR", "Washington", 36.0626, -94.1574, "TSA", "KFYV", true, "Ozarks / NW AR"),
        loc("springdale-ar", "Springdale", "AR", "Washington", 36.1867, -94.1288, "TSA", "KASG", true, "Ozarks / NW AR"),
        loc("rogers-ar", "Rogers", "AR", "Benton", 36.3320, -94.1185, "TSA", "KROG", true, "Ozarks / NW AR"),
        loc("bentonville-ar", "Bentonville", "AR", "Benton", 36.3729, -94.2088, "TSA", "KXNA", true, "Ozarks / NW AR"),
        loc("siloam-springs-ar", "Siloam Springs", "AR", "Benton", 36.1881, -94.5405, "TSA", "KSLG", true, "Ozarks / NW AR"),
        // 50–125 mile 360° Border Anchor Ring (in_arkansas: false — used for 360° mesoscale smoothing & outer-viewport contours;
        // never included in Arkansas Max badges, Arkansas tables, or Arkansas severe headlines)
        loc("memphis-tn", "Memphis", "TN", "Shelby", 35.1495, -90.0490, "MEG", "KMEM", false, "Border Ring (TN)"),
        loc("shreveport-la", "Shreveport", "LA", "Caddo", 32.5252, -93.7502, "SHV", "KSHV", false, "Border Ring (LA)"),
        loc("branson-mo", "Branson", "MO", "Taney", 36.6437, -93.2185, "SGF", "KBBG", false, "Border Ring (MO)"),
        loc("springfield-mo", "Springfield", "MO", "Greene", 37.2090, -93.2923, "SGF", "KSGF", false, "Border Ring (MO)"),
        loc("greenville-ms", "Greenville", "MS", "Washington", 33.4101, -91.0618, "JAN", "KGLH", false, "Border Ring (MS)"),
        loc("muskogee-ok", "Muskogee", "OK", "Muskogee", 35.7479, -95.3697, "TSA", "KMKO", false, "Border Ring (OK)"),
        // Outer ~100–125 mile 360° anchor ring eliminating 200+ mile border gaps on all 4 sides of Arkansas
        loc("joplin-mo", "Joplin", "MO", "Jasper", 37.0842, -94.5133, "SGF", "KJLN", false, "Border Ring (MO)"),
        loc("west-plains-mo", "West Plains", "MO", "Howell", 36.7281, -91.8524, "SGF", "KUNO", false, "Border Ring (MO)"),
        loc("poplar-bluff-mo", "Poplar Bluff", "MO", "Butler", 36.7570, -90.3929, "PAH", "KPOF", false, "Border Ring (MO)"),
        loc("cape-girardeau-mo", "Cape Girardeau", "MO", "Cape Girardeau", 37.3059, -89.5181, "PAH", "KCGI", false, "Border Ring (MO)"),
        loc("jackson-tn", "Jackson", "TN", "Madison", 35.6145, -88.8139, "MEG", "KMKL", false, "Border Ring (TN)"),
        loc("tupelo-ms", "Tupelo", "MS", "Lee", 34.2576, -88.7034, "MEG", "KTUP", false, "Border Ring (MS)"),
        loc("jackson-ms", "Jackson", "MS", "Hinds", 32.2988, -90.1848, "JAN", "KJAN", false, "Border Ring (MS)"),
        loc("monroe-la", "Monroe", "LA", "Ouachita", 32.5093, -92.1193, "SHV", "KMLU", false, "Border Ring (LA)"),
        loc("longview-tx", "Longview", "TX", "Gregg", 32.5007, -94.7405, "SHV", "KGGG", false, "Border Ring (TX)"),
        loc("paris-tx", "Paris", "TX", "Lamar", 33.6609, -95.5555, "FWD", "KPRX", false, "Border Ring (TX)"),
        loc("mcalester-ok", "McAlester", "OK", "Pittsburg", 34.9334, -95.7697, "TSA", "KMLC", false, "Border Ring (OK)"),
        loc("tulsa-ok", "Tulsa", "OK", "Tulsa", 36.1540, -95.9928, "TSA", "KTUL", false, "Border Ring (OK)"),
    ]
}

fn loc(
    id: &str,
    name: &str,
    state: &str,
    county: &str,
    lat: f64,
    lon: f64,
    wfo: &str,
    asos_station: &str,
    in_arkansas: bool,
    region: &str,
) -> LocationSpec {
    LocationSpec {
        id: id.into(),
        name: name.into(),
        state: state.into(),
        county: county.into(),
        lat,
        lon,
        wfo: wfo.into(),
        asos_station: asos_station.into(),
        in_arkansas,
        region: region.into(),
    }
}

pub fn find_location(id_or_query: Option<&str>) -> LocationSpec {
    let all = domain_locations();
    if let Some(q) = id_or_query {
        let ql = q.trim().to_lowercase();
        if let Some(found) = all.iter().find(|l| l.id == ql || l.name.to_lowercase() == ql) {
            return found.clone();
        }
        if let Some(found) = all.iter().find(|l| l.name.to_lowercase().contains(&ql)) {
            return found.clone();
        }
    }
    all.into_iter()
        .find(|l| l.id == DEFAULT_LOCATION_ID)
        .expect("default location exists")
}

pub fn point_in_domain_bbox(lat: f64, lon: f64) -> bool {
    (DOMAIN_MIN_LAT..=DOMAIN_MAX_LAT).contains(&lat)
        && (DOMAIN_MIN_LON..=DOMAIN_MAX_LON).contains(&lon)
}

pub fn point_in_extended_domain(lat: f64, lon: f64) -> bool {
    (BORDER_RING_MIN_LAT..=BORDER_RING_MAX_LAT).contains(&lat)
        && (BORDER_RING_MIN_LON..=BORDER_RING_MAX_LON).contains(&lon)
}

/// Finds the nearest known reference city/ASOS station in our domain for any clicked (lat, lon).
pub fn nearest_location(lat: f64, lon: f64) -> LocationSpec {
    let all = domain_locations();
    all.into_iter()
        .min_by(|a, b| {
            let da = haversine_miles(lat, lon, a.lat, a.lon);
            let db = haversine_miles(lat, lon, b.lat, b.lon);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("domain_locations is non-empty")
}

pub fn haversine_miles(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    let r = 3958.7613_f64;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = ((dlat / 2.0).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon / 2.0).sin().powi(2))
    .clamp(0.0, 1.0);
    2.0 * r * a.sqrt().asin()
}
