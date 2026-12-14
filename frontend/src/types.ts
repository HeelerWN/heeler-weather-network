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
}

export interface SevereSummaryCard {
  tornado_prob_pct: number;
  tornado_intensity: number;
  wind_prob_pct: number;
  wind_intensity: number;
  hail_prob_pct: number;
  hail_intensity: number;
  headline: string;
  arrival_window: string | null;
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
}

export interface PrecipMapResponse {
  timeframe: string;
  precip_type: string;
  meta: FailoverMeta;
  ai_summary: string;
  points: PrecipPoint[];
  max_most_likely_in: number;
  max_worst_case_in: number;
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
  wind_prob_pct: number;
  wind_intensity: number;
  hail_prob_pct: number;
  hail_intensity: number;
  spc_category: string;
  arrival_time: string | null;
  end_time: string | null;
  peak_cape_jkg: number;
  peak_gust_mph: number;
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

export interface DroughtResponse {
  meta: FailoverMeta;
  published_label: string;
  source_url: string;
  legend: DroughtCategoryStat[];
  geojson: any;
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
}

export interface VerificationScorecard {
  window_days: number;
  stations_tracked: number;
  pending_forecasts: number;
  observed_station_days: number;
  adaptive_calibration_active: boolean;
  last_verification_run?: string | null;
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

export interface RiversResponse {
  fetched_at: string;
  total_monitored: number;
  major_count: number;
  moderate_count: number;
  minor_count: number;
  action_count: number;
  gauges: RiverGauge[];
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
}
