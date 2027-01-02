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
    #[serde(default)]
    pub ugc_codes: Vec<String>,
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
pub struct HeatRiskDay {
    pub date: String,
    pub level: u8,
    pub label: String,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wbgt_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ehf_c2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ehf_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heat_risk_7d: Option<Vec<HeatRiskDay>>,
    #[serde(default)]
    pub pressure_inhg: Option<f64>,
    #[serde(default)]
    pub pressure_hpa: Option<f64>,
    #[serde(default)]
    pub pressure_trend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visibility_mi: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freezing_fog_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freezing_fog_label: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct CsgdRainfallOdds {
    pub p_01_pct: u8,
    pub p_10_pct: u8,
    pub p_25_pct: u8,
    pub p_50_pct: u8,
    pub p_100_pct: u8,
    pub p_200_pct: u8,
    pub q50_in: f64,
    pub q90_in: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArrivalQuantileWindow {
    pub hazard: String,
    pub t10_label: String,
    pub t50_label: String,
    pub t90_label: String,
    pub spread_hours: f64,
    pub prob_pct: u8,
    pub is_ongoing: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t10_epoch: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t50_epoch: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t90_epoch: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HazardArrivalTimings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precip_onset: Option<ArrivalQuantileWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freeze_32f: Option<ArrivalQuantileWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_icing: Option<ArrivalQuantileWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wind_35mph: Option<ArrivalQuantileWindow>,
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
    #[serde(default)]
    pub pressure_inhg: Option<f64>,
    #[serde(default)]
    pub pressure_min_inhg: Option<f64>,
    #[serde(default)]
    pub pressure_max_inhg: Option<f64>,
    #[serde(default)]
    pub pressure_trend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precip_intensity: Option<String>, // "Light" | "Moderate" | "Heavy" | "Severe"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precip_arrival: Option<String>,   // e.g. "Ongoing now", "Around 7 PM"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freezing_fog_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freezing_fog_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_visibility_mi: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub csgd_rainfall: Option<CsgdRainfallOdds>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_bridge_temp_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_road_temp_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_ice_risk_pct: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecipOutlook {
    pub precip_type: String,
    pub intensity: String,
    pub arrival_label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t10: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t50: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t90: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_label: Option<String>,
    pub is_ongoing: bool,
    pub peak_chance_pct: u8,
    pub summary_line: String,
}

impl PrecipOutlook {
    pub fn format_intensity_type(intensity: &str, precip_type: &str) -> String {
        let int_trim = intensity.trim();
        let pt_trim = precip_type.trim();
        if pt_trim.is_empty() || pt_trim.eq_ignore_ascii_case("None") {
            return "Precipitation".to_string();
        }
        if int_trim.is_empty() || int_trim.eq_ignore_ascii_case("None") {
            return pt_trim.to_string();
        }
        if pt_trim
            .to_ascii_lowercase()
            .starts_with(&int_trim.to_ascii_lowercase())
        {
            return pt_trim.to_string();
        }
        format!("{} {}", int_trim, pt_trim)
    }

    pub fn intensity_type_label(&self) -> String {
        Self::format_intensity_type(&self.intensity, &self.precip_type)
    }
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
    #[serde(default)]
    pub pressure_inhg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visibility_mi: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freezing_fog_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_temp_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub road_temp_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_ice_risk_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub road_ice_risk_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pavement_state: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SevereSummaryCard {
    pub tornado_prob_pct: u8,     // 0..=90 in 5% increments (plus 2% marginal tornado)
    pub tornado_intensity: u8,    // 0..=5 (aligned with 0-5 severe risk scale)
    #[serde(default)]
    pub tornado_sig: u8,          // 0=None, 1=Heeler Sig (EF2+), 2=Heeler High Sig (EF3+)
    pub wind_prob_pct: u8,        // 0..=90 in 5% increments
    pub wind_intensity: u8,       // 0..=5
    #[serde(default)]
    pub wind_sig: u8,             // 0=None, 1=Heeler Sig (75+ mph), 2=Heeler High Sig (85+ mph)
    pub hail_prob_pct: u8,        // 0..=90 in 5% increments
    pub hail_intensity: u8,       // 0..=5
    #[serde(default)]
    pub hail_sig: u8,             // 0=None, 1=Heeler Sig (2"+), 2=Heeler High Sig (2.75"+)
    pub headline: String,
    pub arrival_window: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t10: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t50: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t90: Option<String>,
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
pub struct HourlyNowcastBase {
    pub time_iso: String,
    pub precip_chance_pct: u8,
    pub precip_severity: String,
    pub precip_type: String,
    pub condition: String,
    pub icon: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NowcastNwpBaseline {
    pub today_precip_chance_pct: u8,
    pub slots: Vec<HourlyNowcastBase>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precip_outlook: Option<PrecipOutlook>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub road_weather: Option<crate::services::road_weather::RoadWeatherSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_timings: Option<HazardArrivalTimings>,
    /// Internal pre-nowcast NWP baseline persisted in SQLite cache (stripped from HTTP responses)
    /// so repeated cached /api/home radar blends are strictly 100% idempotent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nwp_nowcast_base: Option<NowcastNwpBaseline>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_lpmm_qpf_in: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_ffri_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_apcp2_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_asnow1_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_asnow3_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freezing_fog_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_visibility_mi: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freezing_fog_window: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_fzfg_active: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_visibility_mi: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub csgd_rainfall: Option<CsgdRainfallOdds>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_bridge_temp_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_road_temp_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bridge_ice_risk_pct: Option<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecipMapResponse {
    pub timeframe: String,   // "1d" | "3d" | "7d"
    pub precip_type: String, // "all" | "rain" | "snow" | "ice" | "sleet" | "fzfg"
    pub meta: FailoverMeta,
    pub ai_summary: String,
    pub points: Vec<PrecipPoint>,
    pub max_most_likely_in: f64,
    pub max_worst_case_in: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_3km: Option<crate::services::refs::RefsPrecipSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_freezing_fog_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_visibility_mi: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeverePoint {
    pub id: String,
    pub name: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub in_arkansas: bool,
    pub tornado_prob_pct: u8,   // 0..=90, step 5 (plus 2% tornado marginal)
    pub tornado_intensity: u8,  // 0..=5 (aligned with 0-5 severe risk scale)
    #[serde(default)]
    pub tornado_sig: u8,        // 0=None, 1=Heeler Sig, 2=Heeler High Sig
    pub wind_prob_pct: u8,      // 0..=90, step 5
    pub wind_intensity: u8,     // 0..=5
    #[serde(default)]
    pub wind_sig: u8,           // 0=None, 1=Heeler Sig, 2=Heeler High Sig
    pub hail_prob_pct: u8,      // 0..=90, step 5
    pub hail_intensity: u8,     // 0..=5
    #[serde(default)]
    pub hail_sig: u8,           // 0=None, 1=Heeler Sig, 2=Heeler High Sig
    #[serde(default)]
    pub thunder_prob_pct: u8,   // 0 | 15..=95 (step 5) independent Heeler General Thunder / Lightning % within 25 mi
    #[serde(default)]
    pub thunder_tier: String,   // "None" | "Isolated" (15-34%) | "Scattered" (35-59%) | "Widespread" (60%+)
    pub spc_category: String,
    pub arrival_time: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t10: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t50: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t90: Option<String>,
    pub end_time: Option<String>,
    pub peak_cape_jkg: i32,
    pub peak_gust_mph: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_uh25_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_uh75_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_uh150_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_maxref50_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_cape1000_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_hlcy200_pct: Option<u8>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refs_3km: Option<crate::services::refs::RefsSevereSummary>,
}

fn default_outlook_day() -> u8 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SevereExtendedPoint {
    pub id: String,
    pub name: String,
    pub state: String,
    pub lat: f64,
    pub lon: f64,
    pub in_arkansas: bool,
    pub spc_prob_pct: u8,       // 0 | 15 | 30
    pub combined_prob_pct: u8,  // 0..=45, step 5 (honest Day 4-8 cap)
    #[serde(default)]
    pub model_consensus_prob_pct: u8, // 3-center consensus ingredients % (Euro 45% + GFS 35% + GEM 20%)
    #[serde(default)]
    pub euro_prob_pct: u8,
    #[serde(default)]
    pub gfs_prob_pct: u8,
    #[serde(default)]
    pub gem_prob_pct: u8,
    pub ingredients_level: String, // "None" | "Low" | "Elevated" | "Significant"
    pub peak_cape_jkg: i32,
    pub peak_shear_kt: i32,     // 0-6 km bulk shear (500mb - 10m vector)
    pub peak_dewpoint_f: i32,
    pub peak_gust_mph: i32,
    pub precip_in: f64,
    pub nocturnal_risk: bool,
    pub peak_window: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SevereExtendedDay {
    pub day_offset: u8,         // 4..=8
    pub date: String,
    pub day_label: String,
    pub spc_status: String,     // "Potential Too Low" | "Predictability Too Low" | "15% Severe" | "30% Severe"
    pub spc_max_prob_pct: u8,
    pub heeler_max_prob_pct: u8,
    pub ingredients_tier: String, // "Quiet" | "Low / Watchable" | "Elevated" | "Significant"
    pub uncertainty_level: String, // "High" (Days 4-5) | "Very High" (Days 6-8)
    pub peak_cape_jkg: i32,
    pub peak_shear_kt: i32,
    pub peak_dewpoint_f: i32,
    pub peak_gust_mph: i32,
    pub nocturnal_risk: bool,
    #[serde(default)]
    pub model_agreement: String,      // "High" | "Moderate" | "Low"
    #[serde(default)]
    pub model_agreement_note: String,
    #[serde(default)]
    pub euro_max_prob_pct: u8,
    #[serde(default)]
    pub gfs_max_prob_pct: u8,
    #[serde(default)]
    pub gem_max_prob_pct: u8,
    #[serde(default)]
    pub models_available: Vec<String>,
    pub summary: String,
    pub spc_geojson: Value,
    pub points: Vec<SevereExtendedPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SevereExtendedResponse {
    pub meta: FailoverMeta,
    pub window_label: String,
    pub uncertainty_notice: String,
    pub ai_discussion: String,
    pub days: Vec<SevereExtendedDay>,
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
pub struct FlashDroughtSignal {
    /// "Normal" | "Watch (Rapid Drying)" | "Flash Drought Warning"
    pub tier: String,
    pub topsoil_moisture_pct: Option<f64>,
    pub driest_hub: Option<String>,
    pub flash_soil_sat_pct: Option<f64>,
    pub peak_vpd_hpa: Option<f64>,
    pub summary: String,
    #[serde(default)]
    pub signals: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroughtResponse {
    pub meta: FailoverMeta,
    pub published_label: String,
    pub source_url: String,
    pub legend: Vec<DroughtCategoryStat>,
    pub geojson: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash_drought: Option<FlashDroughtSignal>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HdwWildfireSignal {
    /// Peak Arkansas fuel-gated Hot-Dry-Windy index (Srock et al. 2018; VPD_hPa * wind_ms)
    pub peak_hdw: f64,
    /// "Low" | "Elevated" | "High" | "Critical"
    pub tier: String,
    pub vpd_hpa: f64,
    pub wind_mph: f64,
    pub fuel_ready: bool,
    pub topsoil_moisture_pct: Option<f64>,
    pub goes_persistent_hotspots: usize,
    pub summary: String,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdw_index: Option<HdwWildfireSignal>,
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
    /// Strictly proper Extreme-Tail & Threshold-Weighted verification metrics (all-days twCRPS + all-days >=0.50" exceedance Brier; Lerch et al. 2017; Gneiting & Ranjan 2011)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extreme_cold_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extreme_heat_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heavy_precip_brier: Option<f64>,
    /// Proper Gaussian/deterministic Continuous Ranked Probability Score (CRPS °F) across all verified days
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_crps_f: Option<f64>,
    /// Proper all-days Threshold-Weighted CRPS for extreme heat (>=92°F) & freeze (<=28°F) — zero Forecaster's Dilemma bias
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twcrps_heat_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twcrps_cold_f: Option<f64>,
    /// Brier Skill Score (vs sample climatology) & CORP Isotonic PAV decomposition (Dimitriadis et al. 2021 PNAS)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precip_bss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precip_mcb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precip_dsc: Option<f64>,
    /// WMO/NCEP apples-to-apples head-to-head stats on exact matched (station_id, target_date, lead_days) vs Heeler
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_heeler_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_provider_mae_f: Option<f64>,
    /// `matched_provider_mae_f - matched_heeler_mae_f`: positive = Heeler beat this provider; negative = provider beat Heeler
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_delta_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_samples: Option<usize>,
    /// Spatially-aggregated Diebold-Mariano / Hering-Genton (2011) two-sided p-value on daily loss differentials vs Heeler
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_dm_p_value: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialRegionScore {
    pub region: String,
    pub pixel_count: usize,
    pub tmax_mae_f: Option<f64>,
    pub tmin_mae_f: Option<f64>,
    pub combined_mae_f: Option<f64>,
    pub tmax_bias_f: Option<f64>,
    pub tmin_bias_f: Option<f64>,
    pub qpe_mae_in: Option<f64>,
    pub fss_010_25km: Option<f64>,
    pub fss_050_25km: Option<f64>,
    /// Matched pixel-level NOAA NBM v5.1 2.5 km baseline combined MAE (`°F`) on the exact same lead-locked window
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nbm_combined_mae_f: Option<f64>,
    /// `nbm_combined_mae_f - combined_mae_f`: positive = Heeler lower MAE than NBM; negative = NBM lower MAE than Heeler
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_delta_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nbm_fss_010_25km: Option<f64>,
    /// Two-sided HAC Diebold-Mariano p-value across daily region-mean loss differentials (`Heeler` vs `NBM v5.1`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_dm_p_value: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialVerificationSummary {
    pub grid_resolution: String,
    pub verified_days: usize,
    pub total_pixel_samples: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_verified_date: Option<String>,
    pub statewide_tmax_mae_f: Option<f64>,
    pub statewide_tmin_mae_f: Option<f64>,
    pub statewide_combined_mae_f: Option<f64>,
    pub statewide_qpe_mae_in: Option<f64>,
    pub statewide_fss_010_25km: Option<f64>,
    pub statewide_fss_050_25km: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statewide_nbm_combined_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statewide_matched_delta_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statewide_dm_p_value: Option<f64>,
    pub regions: Vec<SpatialRegionScore>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HazardDiagnosticVerificationSummary {
    /// Rolling 30-day 1D METRo surface skin verification vs NOAA NCEI USCRN Batesville NIST IR radiometer (`SUR_TEMP`)
    pub uscrn_skin_verified_hours: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uscrn_skin_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uscrn_skin_bias_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uscrn_latest_soil_50cm_f: Option<f64>,
    /// Rolling 30-day Freezing Fog (`FZFG`) probabilistic verification vs ASOS/AWOS METARs (`vis < 1 mi & T <= 32°F` or `FZFG`)
    pub fzfg_verified_station_days: usize,
    pub fzfg_observed_events: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fzfg_brier_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fzfg_pod_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fzfg_far_pct: Option<f64>,
    /// Rolling 30-day `[t10, t90]` (`80%` nominal) hazard arrival-window capture verification (precip onset & `32°F` freeze crossing)
    pub arrival_windows_verified: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_capture_80pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrival_t50_mae_hours: Option<f64>,
    /// Rolling 30-day 360° QVP melting-layer rapid-collapse alert verification vs wintry METAR transitions within +3h
    pub qvp_alerts_verified: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qvp_changeover_hit_rate_pct: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct OcvAuditSummary {
    pub window_days: u32,
    pub briefings_audited: u64,
    pub claim_rewrites: u64,
    pub active_warning_overrides: u64,
    pub clean_pass_rate_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationScorecard {
    pub window_days: u32,
    pub stations_tracked: usize,
    pub pending_forecasts: i64,
    pub observed_station_days: i64,
    pub adaptive_calibration_active: bool,
    pub last_verification_run: Option<String>,
    /// Apples-to-apples Heeler vs Official NWS MAE on exact matched (station_id, target_date, lead_days) intersection
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_nws_heeler_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_nws_official_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_nws_samples: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_nws_dm_p_value: Option<f64>,
    /// True only while legacy pre-2027-01-02 12-hour NWS period rows remain in the rolling window (<10 new 24h-aligned NWS rows verified)
    #[serde(default)]
    pub nws_includes_legacy_12h_periods: bool,
    /// Spatially held-out Arkansas airports (7 ASOS/AWOS stations permanently quarantined from ML-MOS training)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_stations_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_matched_samples: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_heeler_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_nbm_mae_f: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unseen_dm_p_value: Option<f64>,
    /// Days 6-14 Long-Range verification summary from logged `heeler_long_range%` rows vs observed ASOS
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_range_verified_samples: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub long_range_combined_mae_f: Option<f64>,
    /// Statewide 16,384-pixel (`128×128`) 2.5 km NOAA URMA + 1 km MRMS Gauge-Corrected QPE Pass2 spatial verification
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_urma_mrms: Option<SpatialVerificationSummary>,
    /// Rolling 30-day diagnostic verification for 1D METRo USCRN surface skin, FZFG, [t10..t90] arrival windows & 360° QVP
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hazard_diagnostics: Option<HazardDiagnosticVerificationSummary>,
    /// Rolling 30-day production Output Claim Verification (`OCV`) LLM safety-gate audit telemetry
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocv_audit: Option<OcvAuditSummary>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash_hydro: Option<crate::services::s3_nwp::FlashHydroSnapshot>,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongRangeGridPoint {
    pub lat: f64,
    pub lon: f64,
    /// 500mb geopotential height in decameters (dam, e.g. 554.0)
    pub z500_dam: f64,
    /// 500mb height anomaly vs seasonal latitude normal in dam (negative = trough/L, positive = ridge/H)
    pub z500_anom_dam: f64,
    /// 500mb wind u/v in knots (for jet-stream steering arrows)
    pub u500_kt: f64,
    pub v500_kt: f64,
    pub wind500_kt: f64,
    /// 850mb temperature in °C (0°C line separates cold/frozen aloft from warm sector)
    pub t850_c: f64,
    /// Surface 2m temperature anomaly vs seasonal normal (°F)
    pub temp_anom_f: f64,
    /// Daily precipitation signal (inches)
    pub precip_in: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynopticFeatureMarker {
    /// "L" (Upper-Level Low / Trough) or "H" (Upper-Level Ridge)
    pub kind: String,
    pub label: String,
    pub lat: f64,
    pub lon: f64,
    pub value_dam: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongRangeMapSnapshot {
    pub id: String,
    pub label: String,
    pub valid_date: String,
    pub valid_label: String,
    pub rows: usize,
    pub cols: usize,
    pub min_lat: f64,
    pub max_lat: f64,
    pub min_lon: f64,
    pub max_lon: f64,
    pub points: Vec<LongRangeGridPoint>,
    pub markers: Vec<SynopticFeatureMarker>,
    #[serde(default)]
    pub model_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongRangeDayOutlook {
    pub day_offset: u8,
    pub date: String,
    pub day_label: String,
    pub high_p10_f: i32,
    pub high_p50_f: i32,
    pub high_p90_f: i32,
    pub low_p10_f: i32,
    pub low_p50_f: i32,
    pub low_p90_f: i32,
    pub normal_high_f: i32,
    pub normal_low_f: i32,
    pub temp_anomaly_f: i32,
    pub precip_prob_pct: u8,
    pub frozen_member_pct: u8,
    pub spread_deg_f: i32,
    pub euro_mean_high_f: Option<i32>,
    pub gefs_mean_high_f: Option<i32>,
    pub cmc_mean_high_f: Option<i32>,
    /// "High" | "Moderate" | "Low"
    pub agreement: String,
    pub is_key_system_day: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeleconnectionIndex {
    pub id: String,
    pub name: String,
    pub current_value: f64,
    pub day_8_14_mean: f64,
    /// "Positive" | "Negative" | "Neutral"
    pub phase: String,
    pub arkansas_impact: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecialEventSpotlight {
    pub name: String,
    pub date_range: String,
    pub badge: String,
    pub summary: String,
    pub precip_outlook: String,
    pub temp_outlook: String,
    pub best_travel_note: String,
    #[serde(default)]
    pub dates: Vec<String>,
    #[serde(default)]
    pub day_offsets: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArkansasRegionalSplit {
    pub ozarks_note: String,
    pub central_note: String,
    pub south_delta_note: String,
    pub cleanest_travel_window: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongRangeTrendShift {
    /// "steady" | "cooler" | "warmer" | "wetter" | "drier" | "baseline"
    pub direction: String,
    pub label: String,
    pub delta_temp_f: i32,
    pub delta_precip_pct: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongRangeSnowPoint {
    pub name: String,
    pub lat: f64,
    pub lon: f64,
    pub region: String,
    pub prob_dusting_pct: u8,
    pub prob_1in_pct: u8,
    pub prob_3in_pct: u8,
    pub p50_in: f64,
    pub p90_in: f64,
    pub max_outlier_in: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongRangeSnowOutlook {
    pub window_label: String,
    pub member_count: u16,
    pub peak_day_label: Option<String>,
    pub max_dusting_prob_pct: u8,
    pub max_1in_prob_pct: u8,
    pub max_outlier_in: f64,
    pub headline: String,
    pub bullets: Vec<String>,
    pub points: Vec<LongRangeSnowPoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LongRangeResponse {
    pub location: LocationSpec,
    pub generated_at: String,
    pub updated_at_label: String,
    pub next_update_label: String,
    pub next_update_iso: String,
    pub update_cadence_hours: u8,
    pub window_label: String,
    pub pattern_headline: String,
    pub bullets: Vec<String>,
    /// "Low Spread" | "Moderate Spread" | "High Spread"
    pub spread_level: String,
    pub spread_badge_note: String,
    pub avg_spread_deg_f: i32,
    pub temp_trend_label: String,
    pub temp_trend_pct: u8,
    pub precip_signal_label: String,
    pub precip_signal_pct: u8,
    pub hazard_signal_label: String,
    pub hazard_signal_pct: u8,
    pub trend_vs_prev_run: LongRangeTrendShift,
    pub special_event: Option<SpecialEventSpotlight>,
    #[serde(default)]
    pub special_events: Vec<SpecialEventSpotlight>,
    pub regional_split: ArkansasRegionalSplit,
    #[serde(default)]
    pub teleconnections: Vec<TeleconnectionIndex>,
    pub ensemble_member_count: u16,
    pub days: Vec<LongRangeDayOutlook>,
    pub maps: Vec<LongRangeMapSnapshot>,
    #[serde(default)]
    pub snow_potential: Option<LongRangeSnowOutlook>,
    pub cpc_temp_overlay_url: String,
    pub cpc_precip_overlay_url: String,
    #[serde(default)]
    pub cpc_6_10_temp_overlay_url: String,
    #[serde(default)]
    pub cpc_6_10_precip_overlay_url: String,
    #[serde(default)]
    pub cpc_6_10_temp: Option<CpcVerdict>,
    #[serde(default)]
    pub cpc_6_10_precip: Option<CpcVerdict>,
    #[serde(default)]
    pub cpc_8_14_temp: Option<CpcVerdict>,
    #[serde(default)]
    pub cpc_8_14_precip: Option<CpcVerdict>,
    #[serde(default)]
    pub heeler_6_10_temp: Option<CpcVerdict>,
    #[serde(default)]
    pub heeler_6_10_precip: Option<CpcVerdict>,
    #[serde(default)]
    pub heeler_8_14_temp: Option<CpcVerdict>,
    #[serde(default)]
    pub heeler_8_14_precip: Option<CpcVerdict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub week_3_4_outlook: Option<CpcWeek34Outlook>,
    pub model_sources: String,
    pub ai_model_used: Option<String>,
    pub failover: FailoverMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpcWeek34Outlook {
    pub valid_label: String,
    pub issued_label: String,
    pub summary: String,
    pub source_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpcVerdict {
    pub valid_label: String,
    pub category: String,
    pub probability_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnsoStatus {
    pub season_label: String,
    pub oni_c: f64,
    pub phase: String,
    pub arkansas_impact: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flavor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nino12_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nino4_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdo_index: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdo_phase: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeasonalRegionOutlook {
    pub region: String,
    pub temp_anomaly_f: f64,
    pub precip_anomaly_pct: i32,
    pub prob_above_temp_pct: u8,
    pub prob_below_temp_pct: u8,
    pub prob_above_precip_pct: u8,
    pub prob_below_precip_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeasonalMonthSlice {
    pub month_label: String,
    pub temp_anomaly_f: f64,
    pub avg_high_f: i32,
    pub avg_low_f: i32,
    pub normal_high_f: i32,
    pub normal_low_f: i32,
    pub total_precip_in: f64,
    pub precip_anomaly_pct: i32,
    pub prob_above_temp_pct: u8,
    #[serde(default)]
    pub prob_below_temp_pct: u8,
    pub prob_above_precip_pct: u8,
    #[serde(default)]
    pub prob_below_precip_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeasonalHorizonOutlook {
    pub horizon_id: String,
    pub title: String,
    pub window_label: String,
    pub model_name: String,
    pub member_count: u16,
    pub temp_anomaly_f: f64,
    pub temp_verdict: String,
    pub prob_above_temp_pct: u8,
    pub prob_near_temp_pct: u8,
    pub prob_below_temp_pct: u8,
    pub precip_anomaly_pct: i32,
    pub precip_verdict: String,
    pub prob_above_precip_pct: u8,
    pub prob_near_precip_pct: u8,
    pub prob_below_precip_pct: u8,
    pub cpc_temp: CpcVerdict,
    pub cpc_precip: CpcVerdict,
    pub cpc_temp_overlay_url: String,
    pub cpc_precip_overlay_url: String,
    pub regions: Vec<SeasonalRegionOutlook>,
    pub months: Vec<SeasonalMonthSlice>,
    pub bullets: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeasonalOutlookResponse {
    pub generated_at: String,
    pub updated_at_label: String,
    pub enso: EnsoStatus,
    pub one_month: SeasonalHorizonOutlook,
    pub three_month: SeasonalHorizonOutlook,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub week_3_4_outlook: Option<CpcWeek34Outlook>,
    pub ai_briefing: String,
    pub ai_model_used: Option<String>,
    pub model_sources: String,
    pub failover: FailoverMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceWeatherScale {
    /// "G" | "R" | "S"
    pub code: String,
    pub level: u8,
    pub label: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceWeatherDayForecast {
    pub date: String,
    pub g_scale: u8,
    pub g_text: String,
    pub r_minor_prob_pct: u8,
    pub r_major_prob_pct: u8,
    pub s_prob_pct: u8,
    pub max_kp: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceWeatherKpPoint {
    pub time_tag: String,
    pub kp: f64,
    /// "observed" | "estimated" | "predicted"
    pub observed: String,
    pub noaa_scale: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceWeatherAlert {
    pub product_id: String,
    pub issue_datetime: String,
    pub headline: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceWeatherImpact {
    pub category: String,
    pub status: String,
    /// "quiet" | "minor" | "moderate" | "high"
    pub severity: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceWeatherResponse {
    pub updated_at: String,
    pub g_scale: SpaceWeatherScale,
    pub r_scale: SpaceWeatherScale,
    pub s_scale: SpaceWeatherScale,
    pub past_24h_max_g: u8,
    pub past_24h_max_r: u8,
    pub past_24h_max_s: u8,
    pub kp_current: f64,
    pub kp_label: String,
    pub kp_3day_max: f64,
    pub solar_wind_speed_kms: Option<f64>,
    pub solar_wind_bt_nt: Option<f64>,
    pub solar_wind_bz_nt: Option<f64>,
    pub solar_wind_bz_label: String,
    #[serde(default)]
    pub solar_wind_density_pcm3: Option<f64>,
    #[serde(default)]
    pub l1_spacecraft: Option<String>,
    #[serde(default)]
    pub earth_arrival_eta_utc: Option<String>,
    pub xray_flux_wm2: Option<f64>,
    pub xray_class: String,
    pub arkansas_aurora_level: String,
    pub arkansas_aurora_verdict: String,
    pub arkansas_aurora_detail: String,
    pub impacts: Vec<SpaceWeatherImpact>,
    pub ai_briefing: String,
    pub ai_active: bool,
    pub forecast_3day: Vec<SpaceWeatherDayForecast>,
    pub kp_series: Vec<SpaceWeatherKpPoint>,
    pub alerts: Vec<SpaceWeatherAlert>,
    pub aurora_north_image_url: String,
    pub sun_suvi_195_url: String,
    pub sun_suvi_131_url: String,
    pub data_source_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StormVerificationDayRow {
    pub date: String,
    pub hubs_verified: usize,
    pub max_pred_severe_pct: u8,
    pub spc_reports_25mi: usize,
    pub mean_pred_qpf_in: f64,
    pub mean_actual_qpe_in: f64,
    pub qpe_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StormVerificationScorecard {
    pub window_days: u32,
    pub logged_hub_days: usize,
    pub verified_hub_days: usize,
    pub pending_hub_days: usize,
    pub total_spc_reports_25mi: usize,
    pub severe_brier_score: Option<f64>,
    pub severe_hit_rate_pct: Option<f64>,
    pub severe_false_alarm_pct: Option<f64>,
    pub qpf_mae_in: Option<f64>,
    pub qpf_bias_in: Option<f64>,
    pub calibration_active: bool,
    pub severe_prob_scale: f64,
    pub qpf_scale: f64,
    pub qpe_source: String,
    pub recent_days: Vec<StormVerificationDayRow>,
}
