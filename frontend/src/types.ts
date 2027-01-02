export type ViewMode = 'desktop' | 'tablet' | 'phone';
export type ThemeMode = 'dark' | 'medium' | 'light';

export interface LocationSpec {
  id: string;
  name: string;
  state: string;
  county: string;
  lat: number;
  lon: number;
  wfo: string;
  asos_station: string;
  in_arkansas: boolean;
  region: string;
}

export interface FailoverMeta {
  source_mode: 'heeler_ai' | 'heeler_ensemble_only' | 'nws_failover' | 'official_gis' | string;
  ai_active: boolean;
  ai_model: string | null;
  fallback_reason: string | null;
  generated_at: string;
  models_used: string[];
}

export interface AlertItem {
  id: string;
  event: string;
  severity: string;
  urgency: string;
  certainty: string;
  category: 'warning' | 'watch' | 'advisory' | 'statement' | string;
  headline: string;
  area_desc: string;
  description: string;
  instruction: string | null;
  effective: string | null;
  expires: string | null;
  sender_name: string;
  local_match: boolean;
  geometry?: any;
  tornado_detection?: string | null;
  max_wind_gust?: string | null;
  max_hail_size?: string | null;
  storm_motion?: string | null;
  damage_threat?: string | null;
  is_pds?: boolean;
  is_emergency?: boolean;
  ugc_codes?: string[];
}

export interface AlertsPolygonResponse {
  alerts: AlertItem[];
  polygon_count: number;
  fetched_at: string;
}

export interface ModelBiasEntry {
  model: string;
  current_temp_f: number | null;
  observed_temp_f: number | null;
  bias_f: number | null;
  weight_pct: number;
}

export interface HeatRiskDay {
  date: string;
  level: number;
  label: string;
}

export interface CurrentConditions {
  temp_f: number;
  feels_like_f: number;
  humidity_pct: number;
  dewpoint_f: number;
  wind_mph: number;
  wind_dir: string;
  condition: string;
  uv_index: number;
  observation_station: string;
  observed_at: string | null;
  heat_risk_level?: number | null;
  heat_risk_label?: string | null;
  wbgt_f?: number | null;
  wbgt_source?: string | null;
  ehf_c2?: number | null;
  ehf_label?: string | null;
  heat_risk_7d?: HeatRiskDay[] | null;
  pressure_inhg?: number | null;
  pressure_hpa?: number | null;
  pressure_trend?: 'Rising' | 'Falling' | 'Steady' | string | null;
  visibility_mi?: number | null;
  freezing_fog_pct?: number | null;
  freezing_fog_label?: string | null;
}

export interface CsgdRainfallOdds {
  p_01_pct: number;
  p_10_pct: number;
  p_25_pct: number;
  p_50_pct: number;
  p_100_pct: number;
  p_200_pct: number;
  q50_in: number;
  q90_in: number;
}

export interface ArrivalQuantileWindow {
  hazard: string;
  t10_label: string;
  t50_label: string;
  t90_label: string;
  spread_hours: number;
  prob_pct: number;
  is_ongoing: boolean;
  t10_epoch?: number | null;
  t50_epoch?: number | null;
  t90_epoch?: number | null;
}

export interface HazardArrivalTimings {
  precip_onset?: ArrivalQuantileWindow | null;
  freeze_32f?: ArrivalQuantileWindow | null;
  bridge_icing?: ArrivalQuantileWindow | null;
  wind_35mph?: ArrivalQuantileWindow | null;
}

export interface RoadWeatherSummary {
  min_bridge_temp_f: number;
  min_bridge_steel_girder_f?: number;
  min_bridge_concrete_girder_f?: number;
  min_road_temp_f: number;
  min_air_temp_f: number;
  max_bridge_ice_risk_pct: number;
  max_road_ice_risk_pct: number;
  bridge_freezes_before_road: boolean;
  first_bridge_freeze_idx?: number | null;
  first_road_freeze_idx?: number | null;
  headline_status: string;
  uscrn_soil_50cm_f?: number | null;
  uscrn_deep_soil_anomaly_f?: number | null;
  uscrn_valid_utc?: string | null;
}

export interface DailyForecast {
  date: string;
  day_label: string;
  high_min_f: number;
  high_max_f: number;
  low_min_f: number;
  low_max_f: number;
  condition: string;
  icon: string;
  precip_chance_pct: number;
  precip_type: string;
  humidity_min_pct: number;
  humidity_max_pct: number;
  uv_index_max: number | null;
  sunrise: string | null;
  sunset: string | null;
  special_events: string[];
  confidence_pct: number;
  pressure_inhg?: number | null;
  pressure_min_inhg?: number | null;
  pressure_max_inhg?: number | null;
  pressure_trend?: 'Rising' | 'Falling' | 'Steady' | string | null;
  precip_intensity?: 'Light' | 'Moderate' | 'Heavy' | 'Severe' | string | null;
  precip_arrival?: string | null;
  freezing_fog_pct?: number | null;
  freezing_fog_label?: string | null;
  min_visibility_mi?: number | null;
  csgd_rainfall?: CsgdRainfallOdds | null;
  min_bridge_temp_f?: number | null;
  min_road_temp_f?: number | null;
  bridge_ice_risk_pct?: number | null;
}

export interface PrecipOutlook {
  precip_type: string;
  intensity: 'Light' | 'Moderate' | 'Heavy' | 'Severe' | string;
  arrival_label: string;
  arrival_t10?: string | null;
  arrival_t50?: string | null;
  arrival_t90?: string | null;
  end_label?: string | null;
  is_ongoing: boolean;
  peak_chance_pct: number;
  summary_line: string;
}

export interface HourlyForecast {
  time_iso: string;
  hour_label: string;
  temp_min_f: number;
  temp_max_f: number;
  precip_chance_pct: number;
  precip_severity: 'None' | 'Light' | 'Moderate' | 'Heavy' | 'Severe' | string;
  precip_type: string;
  humidity_min_pct: number;
  humidity_max_pct: number;
  condition: string;
  icon: string;
  uv_index: number;
  wind_mph: number;
  is_sunrise_hour: boolean;
  is_sunset_hour: boolean;
  sunrise_time?: string | null;
  sunset_time?: string | null;
  pressure_inhg?: number | null;
  visibility_mi?: number | null;
  freezing_fog_pct?: number | null;
  bridge_temp_f?: number | null;
  road_temp_f?: number | null;
  bridge_ice_risk_pct?: number | null;
  road_ice_risk_pct?: number | null;
  pavement_state?: string | null;
}

export interface SevereSummaryCard {
  tornado_prob_pct: number;
  tornado_intensity: number;
  tornado_sig?: number;
  wind_prob_pct: number;
  wind_intensity: number;
  wind_sig?: number;
  hail_prob_pct: number;
  hail_intensity: number;
  hail_sig?: number;
  headline: string;
  arrival_window: string | null;
  arrival_t10?: string | null;
  arrival_t50?: string | null;
  arrival_t90?: string | null;
  end_window: string | null;
  spc_category: string;
}

export interface AiBriefing {
  headline: string;
  summary: string;
  model_reasoning: string;
  special_events: string[];
  confidence_note: string;
}

export interface OnThisDayItem {
  year: number | null;
  summary: string;
}

export interface OnThisDayWeather {
  date_label: string;
  scope: string;
  year: number | null;
  summary: string;
  more_events: OnThisDayItem[];
  source: string;
}

export interface HomeResponse {
  location: LocationSpec;
  meta: FailoverMeta;
  alerts: AlertItem[];
  current: CurrentConditions;
  today: DailyForecast;
  hourly: HourlyForecast[];
  weekly: DailyForecast[];
  severe_summary: SevereSummaryCard;
  ai_briefing: AiBriefing;
  model_weights: ModelBiasEntry[];
  on_this_day?: OnThisDayWeather | null;
  precip_outlook?: PrecipOutlook | null;
  road_weather?: RoadWeatherSummary | null;
  arrival_timings?: HazardArrivalTimings | null;
}

export interface RefsSevereSummary {
  cycle_label: string;
  members: number;
  resolution_km: number;
  day: number;
  uh25_peak_pct: number;
  uh75_peak_pct: number;
  uh150_peak_pct: number;
  top_city: string | null;
  maxref50_peak_pct: number;
  ltng_peak_pct: number;
  cape1000_peak_pct: number;
  cape2000_peak_pct: number;
  hlcy200_peak_pct: number;
  overlay_url: string | null;
  bounds: [[number, number], [number, number]];
  status_note: string;
}

export interface RefsPrecipSummary {
  cycle_label: string;
  members: number;
  resolution_km: number;
  lpmm_peak_in: number;
  lpmm_top_city: string | null;
  ffri_peak_pct: number;
  ffri_top_city: string | null;
  ari10_peak_pct: number;
  ari100_peak_pct: number;
  apcp1_peak_pct: number;
  apcp2_peak_pct: number;
  apcp3_peak_pct: number;
  apcp5_peak_pct: number;
  asnow1_peak_pct: number;
  asnow3_peak_pct: number;
  asnow6_peak_pct: number;
  ffri_overlay_url: string | null;
  snow_overlay_url: string | null;
  bounds: [[number, number], [number, number]];
  status_note: string;
}

export interface PrecipPoint {
  id: string;
  name: string;
  state: string;
  lat: number;
  lon: number;
  in_arkansas: boolean;
  most_likely_min_in: number;
  most_likely_max_in: number;
  most_likely_label: string;
  worst_case_min_in: number;
  worst_case_max_in: number;
  worst_case_label: string;
  dominant_type: string;
  prob_pct: number;
  refs_lpmm_qpf_in?: number | null;
  refs_ffri_pct?: number | null;
  refs_apcp2_pct?: number | null;
  refs_asnow1_pct?: number | null;
  refs_asnow3_pct?: number | null;
  freezing_fog_pct?: number | null;
  min_visibility_mi?: number | null;
  freezing_fog_window?: string | null;
  live_fzfg_active?: boolean | null;
  live_visibility_mi?: number | null;
  csgd_rainfall?: CsgdRainfallOdds | null;
  min_bridge_temp_f?: number | null;
  min_road_temp_f?: number | null;
  bridge_ice_risk_pct?: number | null;
}

export interface PrecipMapResponse {
  timeframe: string;
  precip_type: string;
  meta: FailoverMeta;
  ai_summary: string;
  points: PrecipPoint[];
  max_most_likely_in: number;
  max_worst_case_in: number;
  refs_3km?: RefsPrecipSummary | null;
  max_freezing_fog_pct?: number | null;
  min_visibility_mi?: number | null;
}

export interface SeverePoint {
  id: string;
  name: string;
  state: string;
  lat: number;
  lon: number;
  in_arkansas: boolean;
  tornado_prob_pct: number;
  tornado_intensity: number;
  tornado_sig?: number;
  wind_prob_pct: number;
  wind_intensity: number;
  wind_sig?: number;
  hail_prob_pct: number;
  hail_intensity: number;
  hail_sig?: number;
  thunder_prob_pct?: number;
  thunder_tier?: string;
  spc_category: string;
  arrival_time: string | null;
  arrival_t10?: string | null;
  arrival_t50?: string | null;
  arrival_t90?: string | null;
  end_time: string | null;
  peak_cape_jkg: number;
  peak_gust_mph: number;
  refs_uh25_pct?: number | null;
  refs_uh75_pct?: number | null;
  refs_uh150_pct?: number | null;
  refs_maxref50_pct?: number | null;
  refs_cape1000_pct?: number | null;
  refs_hlcy200_pct?: number | null;
}

export interface MesoscaleDiscussion {
  id: string;
  title: string;
  areas_affected: string;
  concerning: string;
  watch_probability: string | null;
  summary: string;
  valid_window: string | null;
  link: string;
  geometry?: any;
}

export interface StormEnvironment {
  peak_cape_jkg: number;
  cape_label: string;
  peak_gust_mph: number;
  freezing_level_ft: number | null;
  srh_0_1km?: number | null;
  srh_0_3km?: number | null;
  hslc_risk?: boolean;
  nocturnal_tornado_risk?: boolean;
  significant_severe: boolean;
  significant_hazards: string[];
  environment_note: string;
}

export interface SevereMapResponse {
  meta: FailoverMeta;
  ai_discussion: string;
  points: SeverePoint[];
  spc_overlays: {
    categorical: any;
    tornado: any;
    wind: any;
    hail: any;
  };
  outlook_day?: number;
  mesoscale_discussions?: MesoscaleDiscussion[];
  storm_environment?: StormEnvironment | null;
  refs_3km?: RefsSevereSummary | null;
}

export interface SevereExtendedPoint {
  id: string;
  name: string;
  state: string;
  lat: number;
  lon: number;
  in_arkansas: boolean;
  spc_prob_pct: number;
  combined_prob_pct: number;
  model_consensus_prob_pct?: number;
  euro_prob_pct?: number;
  gfs_prob_pct?: number;
  gem_prob_pct?: number;
  ingredients_level: string;
  peak_cape_jkg: number;
  peak_shear_kt: number;
  peak_dewpoint_f: number;
  peak_gust_mph: number;
  precip_in: number;
  nocturnal_risk: boolean;
  peak_window: string | null;
}

export interface SevereExtendedDay {
  day_offset: number;
  date: string;
  day_label: string;
  spc_status: string;
  spc_max_prob_pct: number;
  heeler_max_prob_pct: number;
  ingredients_tier: string;
  uncertainty_level: string;
  peak_cape_jkg: number;
  peak_shear_kt: number;
  peak_dewpoint_f: number;
  peak_gust_mph: number;
  nocturnal_risk: boolean;
  model_agreement?: string;
  model_agreement_note?: string;
  euro_max_prob_pct?: number;
  gfs_max_prob_pct?: number;
  gem_max_prob_pct?: number;
  models_available?: string[];
  summary: string;
  spc_geojson: any;
  points: SevereExtendedPoint[];
}

export interface SevereExtendedResponse {
  meta: FailoverMeta;
  window_label: string;
  uncertainty_notice: string;
  ai_discussion: string;
  days: SevereExtendedDay[];
}

export interface WpcEroResponse {
  day: number;
  max_category: string;
  valid_time: string | null;
  geojson: any;
}

export interface WpcWssiResponse {
  day: number;
  max_impact: string;
  valid_time: string | null;
  geojson: any;
}

export interface SpcFireWeatherResponse {
  day: number;
  max_category: string;
  valid_time: string | null;
  geojson: any;
}

export interface DroughtCategoryStat {
  code: string;
  label: string;
  color: string;
  feature_count: number;
}

export interface FlashDroughtSignal {
  tier: string;
  topsoil_moisture_pct?: number | null;
  driest_hub?: string | null;
  flash_soil_sat_pct?: number | null;
  peak_vpd_hpa?: number | null;
  summary: string;
  signals?: string[];
}

export interface DroughtResponse {
  meta: FailoverMeta;
  published_label: string;
  source_url: string;
  legend: DroughtCategoryStat[];
  geojson: any;
  flash_drought?: FlashDroughtSignal | null;
}

export interface HdwWildfireSignal {
  peak_hdw: number;
  tier: string;
  vpd_hpa: number;
  wind_mph: number;
  fuel_ready: boolean;
  topsoil_moisture_pct?: number | null;
  goes_persistent_hotspots: number;
  summary: string;
}

export interface CountyWildfireStatus {
  county: string;
  fips: string | null;
  risk_level: string;
  burn_ban: boolean;
}

export interface WildfireResponse {
  meta: FailoverMeta;
  as_of: string;
  source_url: string;
  burn_ban_count: number;
  burn_ban_counties: string[];
  risk_counts: Record<string, number>;
  counties: CountyWildfireStatus[];
  geojson: any;
  hdw_index?: HdwWildfireSignal | null;
  risk_definitions: [string, string][];
}

export interface VerificationProviderStat {
  provider_id: string;
  label: string;
  samples: number;
  high_mae_f?: number | null;
  low_mae_f?: number | null;
  combined_mae_f?: number | null;
  high_bias_f?: number | null;
  low_bias_f?: number | null;
  within_3f_pct?: number | null;
  precip_brier?: number | null;
  extreme_cold_mae_f?: number | null;
  extreme_heat_mae_f?: number | null;
  heavy_precip_brier?: number | null;
  temp_crps_f?: number | null;
  twcrps_heat_f?: number | null;
  twcrps_cold_f?: number | null;
  precip_bss?: number | null;
  precip_mcb?: number | null;
  precip_dsc?: number | null;
  matched_heeler_mae_f?: number | null;
  matched_provider_mae_f?: number | null;
  matched_delta_f?: number | null;
  matched_samples?: number | null;
  matched_dm_p_value?: number | null;
}

export interface SpatialRegionScore {
  region: string;
  pixel_count: number;
  tmax_mae_f?: number | null;
  tmin_mae_f?: number | null;
  combined_mae_f?: number | null;
  tmax_bias_f?: number | null;
  tmin_bias_f?: number | null;
  qpe_mae_in?: number | null;
  fss_010_25km?: number | null;
  fss_050_25km?: number | null;
  nbm_combined_mae_f?: number | null;
  matched_delta_mae_f?: number | null;
  nbm_fss_010_25km?: number | null;
  spatial_dm_p_value?: number | null;
}

export interface SpatialVerificationSummary {
  grid_resolution: string;
  verified_days: number;
  total_pixel_samples: number;
  latest_verified_date?: string | null;
  statewide_tmax_mae_f?: number | null;
  statewide_tmin_mae_f?: number | null;
  statewide_combined_mae_f?: number | null;
  statewide_qpe_mae_in?: number | null;
  statewide_fss_010_25km?: number | null;
  statewide_fss_050_25km?: number | null;
  statewide_nbm_combined_mae_f?: number | null;
  statewide_matched_delta_mae_f?: number | null;
  statewide_dm_p_value?: number | null;
  regions: SpatialRegionScore[];
}

export interface HazardDiagnosticVerificationSummary {
  uscrn_skin_verified_hours: number;
  uscrn_skin_mae_f?: number | null;
  uscrn_skin_bias_f?: number | null;
  uscrn_latest_soil_50cm_f?: number | null;
  fzfg_verified_station_days: number;
  fzfg_observed_events: number;
  fzfg_brier_score?: number | null;
  fzfg_pod_pct?: number | null;
  fzfg_far_pct?: number | null;
  arrival_windows_verified: number;
  arrival_capture_80pct?: number | null;
  arrival_t50_mae_hours?: number | null;
  qvp_alerts_verified: number;
  qvp_changeover_hit_rate_pct?: number | null;
}

export interface OcvAuditSummary {
  window_days: number;
  briefings_audited: number;
  claim_rewrites: number;
  active_warning_overrides: number;
  clean_pass_rate_pct: number;
}

export interface VerificationScorecard {
  window_days: number;
  stations_tracked: number;
  pending_forecasts: number;
  observed_station_days: number;
  adaptive_calibration_active: boolean;
  last_verification_run?: string | null;
  matched_nws_heeler_mae_f?: number | null;
  matched_nws_official_mae_f?: number | null;
  matched_nws_samples?: number | null;
  matched_nws_dm_p_value?: number | null;
  nws_includes_legacy_12h_periods?: boolean;
  unseen_stations_count?: number | null;
  unseen_matched_samples?: number | null;
  unseen_heeler_mae_f?: number | null;
  unseen_nbm_mae_f?: number | null;
  unseen_dm_p_value?: number | null;
  long_range_verified_samples?: number | null;
  long_range_combined_mae_f?: number | null;
  spatial_urma_mrms?: SpatialVerificationSummary | null;
  hazard_diagnostics?: HazardDiagnosticVerificationSummary | null;
  ocv_audit?: OcvAuditSummary | null;
  providers: VerificationProviderStat[];
}

export interface AboutResponse {
  project_name: string;
  domain_description: string;
  ollama_online: boolean;
  active_models: string[];
  failover_ready: boolean;
  archived_forecasts: number;
  donation_url: string;
  disclaimer: string;
  data_sources: string[];
  verification?: VerificationScorecard | null;
}

export interface StormReport {
  report_type: 'tornado' | 'hail' | 'wind' | string;
  time_utc: string;
  magnitude: string;
  location: string;
  county: string;
  state: string;
  lat: number;
  lon: number;
  comments: string;
}

export interface StormReportsResponse {
  fetched_at: string;
  tornado_count: number;
  hail_count: number;
  wind_count: number;
  reports: StormReport[];
}

export interface RiverGauge {
  lid: string;
  name: string;
  state: string;
  lat: number;
  lon: number;
  observed_ft?: number | null;
  observed_unit: string;
  observed_category: string;
  observed_time?: string | null;
  forecast_ft?: number | null;
  forecast_category?: string | null;
  forecast_time?: string | null;
  rfc: string;
  detail_url: string;
}

export interface FlashHydroHotspot {
  lat: number;
  lon: number;
  ffg_ratio_pct: number;
  crest_unit_q: number;
  nearest_hub: string;
}

export interface FlashHydroCity {
  ffg_ratio_pct: number;
  crest_unit_q: number;
  soil_sat_pct?: number | null;
}

export interface FlashHydroSnapshot {
  scan_utc: string;
  max_ffg_ratio_pct: number;
  max_crest_unit_q_cms_km2: number;
  mean_soil_sat_pct?: number | null;
  p05_soil_sat_pct?: number | null;
  p95_soil_sat_pct?: number | null;
  flash_flood_tier: string;
  hotspots?: FlashHydroHotspot[];
  cities?: Record<string, FlashHydroCity>;
  elapsed_ms: number;
}

export interface RiversResponse {
  fetched_at: string;
  total_monitored: number;
  major_count: number;
  moderate_count: number;
  minor_count: number;
  action_count: number;
  gauges: RiverGauge[];
  flash_hydro?: FlashHydroSnapshot | null;
}

export interface AirQualityResponse {
  lat: number;
  lon: number;
  us_aqi: number;
  category: string;
  color: string;
  pm2_5?: number | null;
  pm10?: number | null;
  ozone_ugm3?: number | null;
  health_note: string;
  observed_at: string;
}

export interface DomainGeoJson {
  domain: any;
  ar_counties: any;
  us_states?: any;
}

export interface RadarSiteSpec {
  id: string;
  name: string;
  region: string;
  lat: number;
  lon: number;
}

export interface RadarProductSpec {
  id: string;
  label: string;
  short_label: string;
  unit: string;
  description: string;
  legend: [string, string][];
}

export interface RadarTiltInfo {
  tilt: number;
  sweep_index: number;
  angle_deg: number;
  label: string;
}

export interface RadarMetaResponse {
  sites: RadarSiteSpec[];
  products: RadarProductSpec[];
  mosaic_frames: { label: string; layer: string; scan_time: string }[];
  mosaic_tile_template: string;
}

export interface RadarScanEntry {
  scan_key: string;
  scan_time: string;
}

export interface RadarScansResponse {
  site: string;
  site_name: string;
  site_lat: number;
  site_lon: number;
  scans: RadarScanEntry[];
}

export interface GroundStormReport {
  id: string;
  event: string;
  category: 'winter' | 'severe' | 'flood' | 'other' | string;
  magnitude: string;
  location: string;
  county: string;
  state: string;
  lat: number;
  lon: number;
  time_label: string;
  date_label: string;
  source: string;
  wfo: string;
  remarks: string;
}

export interface GroundStormReportsResponse {
  source: string;
  window_hours: number;
  fetched_utc: string;
  count: number;
  winter_count: number;
  severe_count: number;
  flood_count: number;
  reports: GroundStormReport[];
}

export interface RadarTdsDetection {
  lat: number;
  lon: number;
  min_cc: number;
  max_dbz: number;
  height_km: number;
}

export interface RadarMeltingLayerQvp {
  available: boolean;
  heights_km?: number[];
  z_dbz?: number[];
  zdr_db?: (number | null)[];
  cc?: number[];
  bright_band_detected?: boolean;
  bright_band_km?: number | null;
  bright_band_agl_ft?: number | null;
  bright_band_cc_min?: number | null;
  bright_band_z_max_dbz?: number | null;
  descent_rate_m_hr?: number | null;
  descent_rate_ft_hr?: number | null;
  rapid_collapse?: boolean;
  elev_used_deg?: number | null;
  history?: Array<{ scan_time: string; bb_km: number; agl_ft: number | null }>;
}

export interface RadarZdrColumnStats {
  tw0_km?: number;
  tw_minus10_km?: number;
  zdr_bias_db?: number;
  max_depth_km?: number;
  max_above_minus10_km?: number;
  active_updraft_gates?: number;
}

export interface RadarSweepResponse {
  site: string;
  site_name: string;
  site_lat: number;
  site_lon: number;
  product: string;
  product_label: string;
  unit: string;
  tilt: number;
  tilt_deg: number;
  tilt_label: string;
  tilts: RadarTiltInfo[];
  scan_key?: string;
  scan_time: string;
  image_filename: string;
  image_url: string;
  bounds: [[number, number], [number, number]];
  tds_detections?: RadarTdsDetection[];
  qvp?: RadarMeltingLayerQvp | null;
  zdr_column_meta?: RadarZdrColumnStats | null;
}

export interface LongRangeGridPoint {
  lat: number;
  lon: number;
  z500_dam: number;
  z500_anom_dam: number;
  u500_kt: number;
  v500_kt: number;
  wind500_kt: number;
  t850_c: number;
  temp_anom_f: number;
  precip_in: number;
}

export interface SynopticFeatureMarker {
  kind: 'L' | 'H' | string;
  label: string;
  lat: number;
  lon: number;
  value_dam: number;
}

export interface LongRangeMapSnapshot {
  id: string;
  label: string;
  valid_date: string;
  valid_label: string;
  rows: number;
  cols: number;
  min_lat: number;
  max_lat: number;
  min_lon: number;
  max_lon: number;
  points: LongRangeGridPoint[];
  markers: SynopticFeatureMarker[];
  model_source?: string;
}

export interface LongRangeDayOutlook {
  day_offset: number;
  date: string;
  day_label: string;
  high_p10_f: number;
  high_p50_f: number;
  high_p90_f: number;
  low_p10_f: number;
  low_p50_f: number;
  low_p90_f: number;
  normal_high_f: number;
  normal_low_f: number;
  temp_anomaly_f: number;
  precip_prob_pct: number;
  frozen_member_pct: number;
  spread_deg_f: number;
  euro_mean_high_f?: number | null;
  gefs_mean_high_f?: number | null;
  cmc_mean_high_f?: number | null;
  agreement: 'High' | 'Moderate' | 'Low' | string;
  is_key_system_day: boolean;
}

export interface TeleconnectionIndex {
  id: string;
  name: string;
  current_value: number;
  day_8_14_mean: number;
  phase: 'Positive' | 'Negative' | 'Neutral' | string;
  arkansas_impact: string;
}

export interface SpecialEventSpotlight {
  name: string;
  date_range: string;
  badge: string;
  summary: string;
  precip_outlook: string;
  temp_outlook: string;
  best_travel_note: string;
  dates?: string[];
  day_offsets?: number[];
}

export interface ArkansasRegionalSplit {
  ozarks_note: string;
  central_note: string;
  south_delta_note: string;
  cleanest_travel_window: string;
}

export interface LongRangeTrendShift {
  direction: string;
  label: string;
  delta_temp_f: number;
  delta_precip_pct: number;
}

export interface LongRangeSnowPoint {
  name: string;
  lat: number;
  lon: number;
  region: string;
  prob_dusting_pct: number;
  prob_1in_pct: number;
  prob_3in_pct: number;
  p50_in: number;
  p90_in: number;
  max_outlier_in: number;
}

export interface LongRangeSnowOutlook {
  window_label: string;
  member_count: number;
  peak_day_label?: string | null;
  max_dusting_prob_pct: number;
  max_1in_prob_pct: number;
  max_outlier_in: number;
  headline: string;
  bullets: string[];
  points: LongRangeSnowPoint[];
}

export interface LongRangeResponse {
  location: LocationSpec;
  generated_at: string;
  updated_at_label: string;
  next_update_label: string;
  next_update_iso: string;
  update_cadence_hours: number;
  window_label: string;
  pattern_headline: string;
  bullets: string[];
  spread_level: string;
  spread_badge_note: string;
  avg_spread_deg_f: number;
  temp_trend_label: string;
  temp_trend_pct: number;
  precip_signal_label: string;
  precip_signal_pct: number;
  hazard_signal_label: string;
  hazard_signal_pct: number;
  trend_vs_prev_run: LongRangeTrendShift;
  special_event?: SpecialEventSpotlight | null;
  special_events?: SpecialEventSpotlight[];
  regional_split: ArkansasRegionalSplit;
  teleconnections?: TeleconnectionIndex[];
  ensemble_member_count?: number;
  days: LongRangeDayOutlook[];
  maps: LongRangeMapSnapshot[];
  snow_potential?: LongRangeSnowOutlook | null;
  cpc_temp_overlay_url: string;
  cpc_precip_overlay_url: string;
  cpc_6_10_temp_overlay_url?: string;
  cpc_6_10_precip_overlay_url?: string;
  cpc_6_10_temp?: CpcVerdict | null;
  cpc_6_10_precip?: CpcVerdict | null;
  cpc_8_14_temp?: CpcVerdict | null;
  cpc_8_14_precip?: CpcVerdict | null;
  heeler_6_10_temp?: CpcVerdict | null;
  heeler_6_10_precip?: CpcVerdict | null;
  heeler_8_14_temp?: CpcVerdict | null;
  heeler_8_14_precip?: CpcVerdict | null;
  week_3_4_outlook?: CpcWeek34Outlook | null;
  model_sources: string;
  ai_model_used?: string | null;
  failover: FailoverMeta;
}

export interface CpcWeek34Outlook {
  valid_label: string;
  issued_label: string;
  summary: string;
  source_url: string;
}

export interface CpcVerdict {
  valid_label: string;
  category: string;
  probability_pct: number;
}

export interface EnsoStatus {
  season_label: string;
  oni_c: number;
  phase: string;
  arkansas_impact: string;
  flavor?: string | null;
  nino12_c?: number | null;
  nino4_c?: number | null;
  pdo_index?: number | null;
  pdo_phase?: string | null;
}

export interface SeasonalRegionOutlook {
  region: string;
  temp_anomaly_f: number;
  precip_anomaly_pct: number;
  prob_above_temp_pct: number;
  prob_below_temp_pct: number;
  prob_above_precip_pct: number;
  prob_below_precip_pct: number;
}

export interface SeasonalMonthSlice {
  month_label: string;
  temp_anomaly_f: number;
  avg_high_f: number;
  avg_low_f: number;
  normal_high_f: number;
  normal_low_f: number;
  total_precip_in: number;
  precip_anomaly_pct: number;
  prob_above_temp_pct: number;
  prob_above_precip_pct: number;
  prob_below_temp_pct?: number;
  prob_below_precip_pct?: number;
}

export interface SeasonalHorizonOutlook {
  horizon_id: string;
  title: string;
  window_label: string;
  model_name: string;
  member_count: number;
  temp_anomaly_f: number;
  temp_verdict: string;
  prob_above_temp_pct: number;
  prob_near_temp_pct: number;
  prob_below_temp_pct: number;
  precip_anomaly_pct: number;
  precip_verdict: string;
  prob_above_precip_pct: number;
  prob_near_precip_pct: number;
  prob_below_precip_pct: number;
  cpc_temp: CpcVerdict;
  cpc_precip: CpcVerdict;
  cpc_temp_overlay_url: string;
  cpc_precip_overlay_url: string;
  regions: SeasonalRegionOutlook[];
  months: SeasonalMonthSlice[];
  bullets: string[];
}

export interface SeasonalOutlookResponse {
  generated_at: string;
  updated_at_label: string;
  enso: EnsoStatus;
  one_month: SeasonalHorizonOutlook;
  three_month: SeasonalHorizonOutlook;
  week_3_4_outlook?: CpcWeek34Outlook | null;
  ai_briefing: string;
  ai_model_used?: string | null;
  model_sources: string;
  failover: FailoverMeta;
}

export interface NowcastFrame {
  offset_min: number;
  label: string;
  valid_time_utc: string;
  valid_label_ct: string;
  image_url: string;
  prob35_image_url?: string | null;
  max_dbz: number;
  max_prob_35dbz_pct?: number | null;
  max_prob_45dbz_pct?: number | null;
}

export interface NowcastSummary {
  storm_motion: string;
  storm_speed_mph: number;
  current_max_dbz_ar: number;
  forecast_max_dbz_ar: number;
  rain_coverage_2h_pct: number;
  storm_coverage_2h_pct: number;
  peak_2h_rain_in: number;
  max_prob_35dbz_2h_pct?: number | null;
  max_prob_45dbz_2h_pct?: number | null;
}

export interface NowcastVerifiedMetrics {
  unseen_csi_20?: number | null;
  unseen_csi_35?: number | null;
  unseen_csi_45?: number | null;
  optical_flow_csi_20?: number | null;
  optical_flow_csi_35?: number | null;
  wet_mae_dbz?: number | null;
  outbreaks_trained?: number | null;
  ci_recall_35?: number | null;
  v1_csi_20?: number | null;
  v1_csi_35?: number | null;
  v1_csi_45?: number | null;
  v1_ci_recall_35?: number | null;
  goes_pre_radar_ci_auc?: number | null;
  linda_p_bss_35?: number | null;
  linda_p_auc_35?: number | null;
  linda_p_bss_45?: number | null;
  linda_p_auc_45?: number | null;
}

export interface RadarNowcastResponse {
  model: string;
  source: string;
  goes_fused?: boolean;
  base_time_utc: string;
  base_label_ct: string;
  generated_utc: string;
  inference_ms: number;
  total_ms: number;
  bounds: [[number, number], [number, number]];
  summary: NowcastSummary;
  verified_metrics?: NowcastVerifiedMetrics | null;
  frames: NowcastFrame[];
}

export interface GoesOverlays {
  ir_url: string;
  fog_url?: string | null;
  vis_url?: string | null;
  ci_url?: string | null;
}

export interface GoesLightningJumpCell {
  lat: number;
  lon: number;
  rate_fpm: number;
  sigma: number;
  nearest_hub: string;
}

export interface GoesPreRadarCiHotspot {
  lat: number;
  lon: number;
  prob_pct: number;
  tb13_c: number;
  cooling_15m_c: number;
  nearest_hub: string;
}

export interface GoesSummary {
  min_cloud_top_c: number;
  cold_top_coverage_pct: number;
  overshooting_top_pct: number;
  max_15m_cooling_c: number;
  convective_initiation_pct: number;
  pre_radar_ci_max_pct?: number;
  pre_radar_ci_cells?: number;
  ci_hotspots?: GoesPreRadarCiHotspot[];
  fog_stratus_coverage_pct: number;
  statewide_cloud_pct: number;
  glm_flashes_5m: number;
  glm_flashes_prior_5m: number;
  lightning_jump: boolean;
  lightning_jump_cells?: GoesLightningJumpCell[];
  fire_hotspot_count: number;
}

export interface GoesLightningPoint {
  lat: number;
  lon: number;
  energy_fj: number;
  age_min: number;
}

export interface GoesFireHotspot {
  lat: number;
  lon: number;
  frp_mw?: number | null;
  temp_f?: number | null;
  confidence: string;
  mask_code: number;
  nearest_hub: string;
  persistent_frames?: number;
}

export interface GoesTimelineFrame {
  scan_time_utc: string;
  scan_label_ct: string;
  ir_url: string;
  fog_url: string | null;
  vis_url: string | null;
  is_daytime: boolean;
  lightning_points: GoesLightningPoint[];
}

export interface GoesResponse {
  satellite: string;
  source: string;
  scan_time_utc: string;
  scan_label_ct: string;
  generated_utc: string;
  is_daytime: boolean;
  sun_elevation_deg: number;
  bounds: [[number, number], [number, number]];
  domain_bounds: [[number, number], [number, number]];
  overlays: GoesOverlays;
  frames?: GoesTimelineFrame[];
  summary: GoesSummary;
  lightning_points: GoesLightningPoint[];
  fire_hotspots: GoesFireHotspot[];
  elapsed_ms: number;
}

export interface SpaceWeatherScale {
  code: string;
  level: number;
  label: string;
  description: string;
}

export interface SpaceWeatherDayForecast {
  date: string;
  g_scale: number;
  g_text: string;
  r_minor_prob_pct: number;
  r_major_prob_pct: number;
  s_prob_pct: number;
  max_kp: number;
}

export interface SpaceWeatherKpPoint {
  time_tag: string;
  kp: number;
  observed: string;
  noaa_scale: string | null;
}

export interface SpaceWeatherAlert {
  product_id: string;
  issue_datetime: string;
  headline: string;
  message: string;
}

export interface SpaceWeatherImpact {
  category: string;
  status: string;
  severity: 'quiet' | 'minor' | 'moderate' | 'high' | string;
  summary: string;
}

export interface SpaceWeatherResponse {
  updated_at: string;
  g_scale: SpaceWeatherScale;
  r_scale: SpaceWeatherScale;
  s_scale: SpaceWeatherScale;
  past_24h_max_g: number;
  past_24h_max_r: number;
  past_24h_max_s: number;
  kp_current: number;
  kp_label: string;
  kp_3day_max: number;
  solar_wind_speed_kms: number | null;
  solar_wind_bt_nt: number | null;
  solar_wind_bz_nt: number | null;
  solar_wind_bz_label: string;
  solar_wind_density_pcm3?: number | null;
  l1_spacecraft?: string | null;
  earth_arrival_eta_utc?: string | null;
  xray_flux_wm2: number | null;
  xray_class: string;
  arkansas_aurora_level: 'none' | 'low' | 'watch' | 'likely' | string;
  arkansas_aurora_verdict: string;
  arkansas_aurora_detail: string;
  impacts: SpaceWeatherImpact[];
  ai_briefing: string;
  ai_active: boolean;
  forecast_3day: SpaceWeatherDayForecast[];
  kp_series: SpaceWeatherKpPoint[];
  alerts: SpaceWeatherAlert[];
  aurora_north_image_url: string;
  sun_suvi_195_url: string;
  sun_suvi_131_url: string;
  data_source_note: string;
}

export interface ProbSevereCell {
  id: string;
  lat: number;
  lon: number;
  prob_severe: number;
  prob_tor: number;
  prob_hail: number;
  prob_wind: number;
  mesh_in: number;
  max_llaz_e3: number;
  max_mlaz_e3?: number;
  mucape_jkg?: number;
  ebshear_kt?: number;
  srh01_m2s2?: number;
  comp_ref_dbz: number;
  flash_rate: number;
  lightning_jump: boolean;
  motion_east_ms: number;
  motion_south_ms: number;
  geometry: any;
}

export interface ProbSevereResponse {
  product: string;
  valid_time: string;
  fetched_at: string;
  total_conus_cells: number;
  domain_cells: ProbSevereCell[];
  max_prob_severe: number;
  max_prob_tor: number;
  max_prob_hail: number;
  max_prob_wind: number;
}
