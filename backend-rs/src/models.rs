use crate::config::LocationSpec;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailoverMeta {
    /// "heeler_ai" when multi-model + local Ollama succeeded,
    /// "heeler_ensemble_only" when multi-model math ran but Ollama was unavailable,
    /// "nws_failover" when system failed over directly to live NWS data.
    pub source_mode: String,
    pub ai_active: bool,
    pub ai_model: Option<String>,
    pub fallback_reason: Option<String>,
    pub generated_at: String,
    pub models_used: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlertItem {
    pub id: String,
    pub event: String,
    pub severity: String,
    pub urgency: String,
    pub certainty: String,
    pub category: String, // "warning" | "watch" | "advisory" | "statement"
    pub headline: String,
    pub area_desc: String,
    pub description: String,
    pub instruction: Option<String>,
    pub effective: Option<String>,
    pub expires: Option<String>,
    pub sender_name: String,
    pub local_match: bool,
    #[serde(default)]
    pub geometry: Option<Value>,
    #[serde(default)]
    pub tornado_detection: Option<String>,
    #[serde(default)]
    pub max_wind_gust: Option<String>,
    #[serde(default)]
    pub max_hail_size: Option<String>,
    #[serde(default)]
    pub storm_motion: Option<String>,
    #[serde(default)]
    pub damage_threat: Option<String>,
    #[serde(default)]
    pub is_pds: bool,
    #[serde(default)]
    pub is_emergency: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBiasEntry {
    pub model: String,
    pub current_temp_f: Option<f64>,
    pub observed_temp_f: Option<f64>,
    pub bias_f: Option<f64>,
    pub weight_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurrentConditions {
    pub temp_f: f64,
    pub feels_like_f: f64,
    pub humidity_pct: u8,
    pub dewpoint_f: f64,
    pub wind_mph: f64,
    pub wind_dir: String,
    pub condition: String,
    pub uv_index: f64,
    pub observation_station: String,
    pub observed_at: Option<String>,
    #[serde(default)]
    pub heat_risk_level: Option<u8>,
    #[serde(default)]
    pub heat_risk_label: Option<String>,
    #[serde(default)]
    pub wbgt_f: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DailyForecast {
    pub date: String,
    pub day_label: String,
    pub high_min_f: i32,
    pub high_max_f: i32,
    pub low_min_f: i32,
    pub low_max_f: i32,
    pub condition: String,
    pub icon: String,
    pub precip_chance_pct: u8,
    pub precip_type: String,
    pub humidity_min_pct: u8,
    pub humidity_max_pct: u8,
    pub uv_index_max: Option<f64>,
    pub sunrise: Option<String>,
    pub sunset: Option<String>,
    pub special_events: Vec<String>,
    pub confidence_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HourlyForecast {
    pub time_iso: String,
    pub hour_label: String,
    pub temp_min_f: i32,
    pub temp_max_f: i32,
    pub precip_chance_pct: u8,
    pub precip_severity: String, // "None" | "Light" | "Moderate" | "Heavy" | "Severe"
    pub precip_type: String,
    pub humidity_min_pct: u8,
    pub humidity_max_pct: u8,
    pub condition: String,
    pub icon: String,
    pub uv_index: f64,
    pub wind_mph: i32,
    pub is_sunrise_hour: bool,
    pub is_sunset_hour: bool,
    #[serde(default)]
    pub sunrise_time: Option<String>,
    #[serde(default)]
    pub sunset_time: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SevereSummaryCard {
    pub tornado_prob_pct: u8,     // 0..=90 in 5% increments
    pub tornado_intensity: u8,    // 0..=3
    pub wind_prob_pct: u8,        // 0..=90 in 5% increments
    pub wind_intensity: u8,       // 0..=3
    pub hail_prob_pct: u8,        // 0..=90 in 5% increments
    pub hail_intensity: u8,       // 0..=3
    pub headline: String,
    pub arrival_window: Option<String>,
    pub end_window: Option<String>,
    pub spc_category: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AiBriefing {
    pub headline: String,
    pub summary: String,
    pub model_reasoning: String,
    pub special_events: Vec<String>,
    pub confidence_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnThisDayItem {
    pub year: Option<u16>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnThisDayWeather {
    pub date_label: String,
    pub scope: String,
    pub year: Option<u16>,
    pub summary: String,
    #[serde(default)]
    pub more_events: Vec<OnThisDayItem>,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomeResponse {
    pub location: LocationSpec,
    pub meta: FailoverMeta,
    pub alerts: Vec<AlertItem>,
    pub current: CurrentConditions,
    pub today: DailyForecast,
    pub hourly: Vec<HourlyForecast>,
    pub weekly: Vec<DailyForecast>,
    pub severe_summary: SevereSummaryCard,
    pub ai_briefing: AiBriefing,
    pub model_weights: Vec<ModelBiasEntry>,
    #[serde(default)]
    pub on_this_day: Option<OnThisDayWeather>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecipPoint {
    pub id: String,
    pub name: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub in_arkansas: bool,
    pub most_likely_min_in: f64,
    pub most_likely_max_in: f64,
    pub most_likely_label: String,
    pub worst_case_min_in: f64,
    pub worst_case_max_in: f64,
    pub worst_case_label: String,
    pub dominant_type: String, // "Rain" | "Snow" | "Freezing Rain" | "Sleet" | "Mixed" | "Dry"
    pub prob_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecipMapResponse {
    pub timeframe: String,   // "1d" | "3d" | "7d"
    pub precip_type: String, // "all" | "rain" | "snow" | "ice" | "sleet"
    pub meta: FailoverMeta,
    pub ai_summary: String,
    pub points: Vec<PrecipPoint>,
    pub max_most_likely_in: f64,
    pub max_worst_case_in: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeverePoint {
    pub id: String,
    pub name: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub in_arkansas: bool,
    pub tornado_prob_pct: u8,   // 0..=90, step 5
    pub tornado_intensity: u8,  // 0..=3
    pub wind_prob_pct: u8,      // 0..=90, step 5
    pub wind_intensity: u8,     // 0..=3
    pub hail_prob_pct: u8,      // 0..=90, step 5
    pub hail_intensity: u8,     // 0..=3
    pub spc_category: String,
    pub arrival_time: Option<String>,
    pub end_time: Option<String>,
    pub peak_cape_jkg: i32,
    pub peak_gust_mph: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MesoscaleDiscussion {
    pub id: String,
    pub title: String,
    pub areas_affected: String,
    pub concerning: String,
    pub watch_probability: Option<String>,
    pub summary: String,
    pub valid_window: Option<String>,
    pub link: String,
    #[serde(default)]
    pub geometry: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StormEnvironment {
    pub peak_cape_jkg: i32,
    pub cape_label: String,
    pub peak_gust_mph: i32,
    pub freezing_level_ft: Option<i32>,
    #[serde(default)]
    pub srh_0_1km: Option<i32>,
    #[serde(default)]
    pub srh_0_3km: Option<i32>,
    #[serde(default)]
    pub hslc_risk: bool,
    #[serde(default)]
    pub nocturnal_tornado_risk: bool,
    pub significant_severe: bool,
    pub significant_hazards: Vec<String>,
    pub environment_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SevereMapResponse {
    pub meta: FailoverMeta,
    pub ai_discussion: String,
    pub points: Vec<SeverePoint>,
    pub spc_overlays: Value,
    #[serde(default = "default_outlook_day")]
    pub outlook_day: u8,
    #[serde(default)]
    pub mesoscale_discussions: Vec<MesoscaleDiscussion>,
    #[serde(default)]
    pub storm_environment: Option<StormEnvironment>,
}

fn default_outlook_day() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WpcEroResponse {
    pub day: u8,
    pub max_category: String,
    pub valid_time: Option<String>,
    pub geojson: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WpcWssiResponse {
    pub day: u8,
    pub max_impact: String,
    pub valid_time: Option<String>,
    pub geojson: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpcFireWeatherResponse {
    pub day: u8,
    pub max_category: String,
    pub valid_time: Option<String>,
    pub geojson: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroughtCategoryStat {
    pub code: String, // D0..D4
    pub label: String,
    pub color: String,
    pub feature_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroughtResponse {
    pub meta: FailoverMeta,
    pub published_label: String,
    pub source_url: String,
    pub legend: Vec<DroughtCategoryStat>,
    pub geojson: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CountyWildfireStatus {
    pub county: String,
    pub fips: Option<String>,
    pub risk_level: String, // "Low" | "Moderate" | "High" | "Extreme"
    pub burn_ban: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WildfireResponse {
    pub meta: FailoverMeta,
    pub as_of: String,
    pub source_url: String,
    pub burn_ban_count: usize,
    pub burn_ban_counties: Vec<String>,
    pub risk_counts: Value,
    pub counties: Vec<CountyWildfireStatus>,
    pub geojson: Value,
    pub risk_definitions: Vec<(String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationProviderStat {
    pub provider_id: String,
    pub label: String,
    pub samples: usize,
    pub high_mae_f: Option<f64>,
    pub low_mae_f: Option<f64>,
    pub combined_mae_f: Option<f64>,
    pub high_bias_f: Option<f64>,
    pub low_bias_f: Option<f64>,
    pub within_3f_pct: Option<f64>,
    pub precip_brier: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationScorecard {
    pub window_days: u32,
    pub stations_tracked: usize,
    pub pending_forecasts: i64,
    pub observed_station_days: i64,
    pub adaptive_calibration_active: bool,
    pub last_verification_run: Option<String>,
    pub providers: Vec<VerificationProviderStat>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AboutResponse {
    pub project_name: String,
    pub domain_description: String,
    pub ollama_online: bool,
    pub active_models: Vec<String>,
    pub failover_ready: bool,
    pub archived_forecasts: i64,
    pub donation_url: String,
    pub disclaimer: String,
    pub data_sources: Vec<String>,
    #[serde(default)]
    pub verification: Option<VerificationScorecard>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StormReport {
    pub report_type: String, // "tornado" | "hail" | "wind"
    pub time_utc: String,
    pub magnitude: String,
    pub location: String,
    pub county: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub comments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StormReportsResponse {
    pub fetched_at: String,
    pub tornado_count: usize,
    pub hail_count: usize,
    pub wind_count: usize,
    pub reports: Vec<StormReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiverGauge {
    pub lid: String,
    pub name: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub observed_ft: Option<f64>,
    pub observed_unit: String,
    pub observed_category: String, // "no_flooding" | "action" | "minor" | "moderate" | "major" | "low_threshold" | "not_defined"
    pub observed_time: Option<String>,
    pub forecast_ft: Option<f64>,
    pub forecast_category: Option<String>,
    pub forecast_time: Option<String>,
    pub rfc: String,
    pub detail_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiversResponse {
    pub fetched_at: String,
    pub total_monitored: usize,
    pub major_count: usize,
    pub moderate_count: usize,
    pub minor_count: usize,
    pub action_count: usize,
    pub gauges: Vec<RiverGauge>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirQualityResponse {
    pub lat: f64,
    pub lon: f64,
    pub us_aqi: i32,
    pub category: String,
    pub color: String,
    pub pm2_5: Option<f64>,
    pub pm10: Option<f64>,
    pub ozone_ugm3: Option<f64>,
    pub health_note: String,
    pub observed_at: String,
}
