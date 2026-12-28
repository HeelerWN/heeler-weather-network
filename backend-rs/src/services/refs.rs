//! Native 3 km NOAA REFS (Rapid Refresh Forecast System Ensemble — 14-Member Storm-Scale Ensemble)
//! service. REFS is NOAA's operational 2026 successor to legacy 10-member HREF, running every 6 hours
//! (00Z/06Z/12Z/18Z) out to 60 hours on NOMADS with `.grib2.idx` byte-range indexing.
//!
//! Fetches and caches (3h TTL, 24h stale fallback) Arkansas 3 km storm-scale fields via
//! `backend/refs_worker.py` (`eccodes` + `numpy` + `PIL`):
//! - 2–5 km Updraft Helicity neighborhood probabilities (`MXUPHL >25 / >75 / >150 m²/s²`)
//! - Official NOAA Flash Flood & Intense Rainfall Index (`FFRI / PPFFG` FFG exceedance + 10/100-yr ARI)
//! - Localized Probability-Matched Mean 24h QPF (`LPMM`) in inches
//! - 24h/48h Heavy Rain (`>1"`, `>2"`, `>3"`, `>5"`) & Heavy Snow (`>1"`, `>3"`, `>6"`) probabilities
//! - 3 km Storm Cores (`MAXREF >50 dBZ`), Lightning, `CAPE >1000/>2000`, `0–3 km HLCY >200`
//! - Transparent Web-Mercator 3 km PNG overlays served via `/api/radar/image/refs_*.png`

use crate::cache::CacheStore;
use crate::config::domain_locations;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;
use std::process::Stdio;
use std::sync::OnceLock;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::Semaphore;
use tracing::{info, warn};

const REFS_CACHE_KEY: &str = "noaa_refs_3km:v1";
const REFS_CACHE_TTL_SECS: i64 = 10_800; // 3 hours (refreshes cleanly on every 6h NOMADS cycle)

static REFS_SEMAPHORE: OnceLock<Semaphore> = OnceLock::new();

fn refs_semaphore() -> &'static Semaphore {
    REFS_SEMAPHORE.get_or_init(|| Semaphore::new(1))
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RefsOverlays {
    pub uh_day1: Option<String>,
    pub uh_day2: Option<String>,
    pub ffri_day1: Option<String>,
    pub snow_day1: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RefsDomainPeaks {
    pub uh25_d1_pct: u8,
    pub uh75_d1_pct: u8,
    pub uh150_d1_pct: u8,
    pub uh_d1_top_city: Option<String>,
    pub maxref50_d1_pct: u8,
    pub ltng_d1_pct: u8,
    pub cape1000_d1_pct: u8,
    pub cape2000_d1_pct: u8,
    pub hlcy200_d1_pct: u8,
    pub ffri_d1_pct: u8,
    pub ffri_d1_top_city: Option<String>,
    pub ari10_d1_pct: u8,
    pub ari100_d1_pct: u8,
    pub apcp1_d1_pct: u8,
    pub apcp2_d1_pct: u8,
    pub apcp3_d1_pct: u8,
    pub apcp5_d1_pct: u8,
    pub asnow1_d1_pct: u8,
    pub asnow3_d1_pct: u8,
    pub asnow6_d1_pct: u8,
    pub lpmm_qpf_d1_in: f64,
    pub lpmm_d1_top_city: Option<String>,
    pub uh25_d2_pct: u8,
    pub uh75_d2_pct: u8,
    pub uh150_d2_pct: u8,
    pub uh_d2_top_city: Option<String>,
    pub maxref50_d2_pct: u8,
    pub cape1000_d2_pct: u8,
    pub hlcy200_d2_pct: u8,
    pub ffri_d2_pct: u8,
    pub apcp1_d2_pct: u8,
    pub apcp3_d2_pct: u8,
    pub asnow1_d2_pct: u8,
    pub asnow3_d2_pct: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RefsCityMetrics {
    pub uh25_d1: u8,
    pub uh75_d1: u8,
    pub uh150_d1: u8,
    pub maxref50_d1: u8,
    pub ltng_d1: u8,
    pub cape1000_d1: u8,
    pub cape2000_d1: u8,
    pub hlcy200_d1: u8,
    pub ffri_d1: u8,
    pub ari10_d1: u8,
    pub ari100_d1: u8,
    pub apcp1_d1: u8,
    pub apcp2_d1: u8,
    pub apcp3_d1: u8,
    pub apcp5_d1: u8,
    pub asnow1_d1: u8,
    pub asnow3_d1: u8,
    pub asnow6_d1: u8,
    pub lpmm_qpf_d1_in: f64,
    pub uh25_d2: u8,
    pub uh75_d2: u8,
    pub uh150_d2: u8,
    pub maxref50_d2: u8,
    pub cape1000_d2: u8,
    pub hlcy200_d2: u8,
    pub ffri_d2: u8,
    pub apcp1_d2: u8,
    pub apcp3_d2: u8,
    pub asnow1_d2: u8,
    pub asnow3_d2: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RefsConvectiveCity {
    pub uh25: u8,
    pub uh75: u8,
    pub uh150: u8,
    pub maxref50: u8,
    pub cape1000: u8,
    pub hlcy200: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RefsConvectiveDay {
    pub date: String,
    #[serde(default)]
    pub hours_count: u8,
    pub uh25_peak_pct: u8,
    pub uh75_peak_pct: u8,
    pub uh150_peak_pct: u8,
    pub top_city: Option<String>,
    pub maxref50_peak_pct: u8,
    pub ltng_peak_pct: u8,
    pub cape1000_peak_pct: u8,
    pub cape2000_peak_pct: u8,
    pub hlcy200_peak_pct: u8,
    pub overlay_url: Option<String>,
    #[serde(default)]
    pub cities: HashMap<String, RefsConvectiveCity>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Refs3kmSnapshot {
    pub cycle_id: String,
    pub cycle_label: String,
    pub members: u8,
    pub resolution_km: u8,
    pub has_day2: bool,
    #[serde(default)]
    pub d1_date: Option<String>,
    #[serde(default)]
    pub d2_date: Option<String>,
    #[serde(default)]
    pub severe_by_date: HashMap<String, RefsConvectiveDay>,
    pub generated_at: String,
    pub elapsed_ms: u64,
    pub records_decoded: usize,
    pub bounds: [[f64; 2]; 2],
    pub overlays: RefsOverlays,
    pub peaks: RefsDomainPeaks,
    pub cities: HashMap<String, RefsCityMetrics>,
}

/// Compact summary attached to `/api/severe` responses (Day 1 or Day 2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefsSevereSummary {
    pub cycle_label: String,
    pub members: u8,
    pub resolution_km: u8,
    pub day: u8,
    pub uh25_peak_pct: u8,
    pub uh75_peak_pct: u8,
    pub uh150_peak_pct: u8,
    pub top_city: Option<String>,
    pub maxref50_peak_pct: u8,
    pub ltng_peak_pct: u8,
    pub cape1000_peak_pct: u8,
    pub cape2000_peak_pct: u8,
    pub hlcy200_peak_pct: u8,
    pub overlay_url: Option<String>,
    pub bounds: [[f64; 2]; 2],
    pub status_note: String,
}

/// Compact summary attached to `/api/precip` responses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RefsPrecipSummary {
    pub cycle_label: String,
    pub members: u8,
    pub resolution_km: u8,
    pub lpmm_peak_in: f64,
    pub lpmm_top_city: Option<String>,
    pub ffri_peak_pct: u8,
    pub ffri_top_city: Option<String>,
    pub ari10_peak_pct: u8,
    pub ari100_peak_pct: u8,
    pub apcp1_peak_pct: u8,
    pub apcp2_peak_pct: u8,
    pub apcp3_peak_pct: u8,
    pub apcp5_peak_pct: u8,
    pub asnow1_peak_pct: u8,
    pub asnow3_peak_pct: u8,
    pub asnow6_peak_pct: u8,
    pub ffri_overlay_url: Option<String>,
    pub snow_overlay_url: Option<String>,
    pub bounds: [[f64; 2]; 2],
    pub status_note: String,
}

impl Refs3kmSnapshot {
    /// Looks up exact SPC 12Z–12Z convective-date REFS city severe metrics when `severe_by_date` is present
    /// (preventing 00Z/06Z/12Z/18Z cycle-hour shifts from dumping Day 1 evening supercells onto Day 2!).
    pub fn city_severe_for_date(&self, city_id: &str, date_iso: &str, day: u8) -> Option<RefsConvectiveCity> {
        if !self.severe_by_date.is_empty() {
            return self
                .severe_by_date
                .get(date_iso)
                .and_then(|d| d.cities.get(city_id))
                .cloned();
        }
        let cm = self.cities.get(city_id)?;
        match day {
            1 => Some(RefsConvectiveCity {
                uh25: cm.uh25_d1,
                uh75: cm.uh75_d1,
                uh150: cm.uh150_d1,
                maxref50: cm.maxref50_d1,
                cape1000: cm.cape1000_d1,
                hlcy200: cm.hlcy200_d1,
            }),
            2 if self.has_day2 => Some(RefsConvectiveCity {
                uh25: cm.uh25_d2,
                uh75: cm.uh75_d2,
                uh150: cm.uh150_d2,
                maxref50: cm.maxref50_d2,
                cape1000: cm.cape1000_d2,
                hlcy200: cm.hlcy200_d2,
            }),
            _ => None,
        }
    }

    pub fn has_severe_for_date(&self, date_iso: &str, day: u8) -> bool {
        if !self.severe_by_date.is_empty() {
            return self
                .severe_by_date
                .get(date_iso)
                .map(|d| d.hours_count >= 2 || !d.cities.is_empty())
                .unwrap_or(false);
        }
        day == 1 || (day == 2 && self.has_day2)
    }

    pub fn severe_summary_for_date(&self, date_iso: &str, day: u8) -> Option<RefsSevereSummary> {
        if day == 0 || day > 2 {
            return None;
        }
        if !self.severe_by_date.is_empty() {
            let cd = self.severe_by_date.get(date_iso)?;
            let loc_tag = cd
                .top_city
                .as_ref()
                .map(|c| format!(" (highest near {})", c))
                .unwrap_or_default();
            let status_note = Self::build_status_note(
                cd.uh25_peak_pct,
                cd.uh75_peak_pct,
                cd.uh150_peak_pct,
                cd.maxref50_peak_pct,
                cd.hlcy200_peak_pct,
                cd.cape1000_peak_pct,
                &loc_tag,
            );
            return Some(RefsSevereSummary {
                cycle_label: self.cycle_label.clone(),
                members: self.members,
                resolution_km: self.resolution_km,
                day,
                uh25_peak_pct: cd.uh25_peak_pct,
                uh75_peak_pct: cd.uh75_peak_pct,
                uh150_peak_pct: cd.uh150_peak_pct,
                top_city: cd.top_city.clone(),
                maxref50_peak_pct: cd.maxref50_peak_pct,
                ltng_peak_pct: cd.ltng_peak_pct,
                cape1000_peak_pct: cd.cape1000_peak_pct,
                cape2000_peak_pct: cd.cape2000_peak_pct,
                hlcy200_peak_pct: cd.hlcy200_peak_pct,
                overlay_url: cd.overlay_url.clone(),
                bounds: self.bounds,
                status_note,
            });
        }
        self.severe_summary(day)
    }

    pub fn ai_severe_facts_for_date(&self, date_iso: &str, day: u8) -> Option<String> {
        let s = self.severe_summary_for_date(date_iso, day)?;
        Some(format!(
            "Native 3km NOAA REFS ({}-member, {}): Day {} ({}) AR peak rotating updraft probabilities: {}% exceed UH 25, {}% exceed UH 75, {}% exceed UH 150{}; {}% exceed 50 dBZ storm cores; {}% exceed 1000 J/kg CAPE ({}% exceed 2000 J/kg); {}% of members exceed 200 m²/s² 0-3km helicity. Summary: {}",
            s.members,
            s.cycle_label,
            day,
            date_iso,
            s.uh25_peak_pct,
            s.uh75_peak_pct,
            s.uh150_peak_pct,
            s.top_city
                .as_ref()
                .map(|c| format!(" near {}", c))
                .unwrap_or_default(),
            s.maxref50_peak_pct,
            s.cape1000_peak_pct,
            s.cape2000_peak_pct,
            s.hlcy200_peak_pct,
            s.status_note
        ))
    }

    fn build_status_note(
        uh25: u8,
        uh75: u8,
        uh150: u8,
        maxref50: u8,
        hlcy200: u8,
        cape1000: u8,
        loc_tag: &str,
    ) -> String {
        if uh150 >= 10 || uh75 >= 20 {
            format!(
                "Active high-resolution supercell rotation corridor across Arkansas: {}% chance of strong rotating storms ({}% intense supercell signal){}.",
                uh75, uh150, loc_tag
            )
        } else if uh25 >= 10 {
            format!(
                "Isolated to scattered rotating storm cores signaled: {}% chance of rotating updrafts and {}% chance of heavy storm/hail cores{}.",
                uh25, maxref50, loc_tag
            )
        } else if uh25 > 0 || uh75 > 0 || uh150 > 0 {
            format!(
                "Low-probability rotating storm signal across Arkansas: {}% chance of isolated rotating storms ({}% strong supercells){}.",
                uh25, uh75, loc_tag
            )
        } else if maxref50 >= 25 {
            format!(
                "Strong thunderstorm cores signaled ({}% heavy core chance), with 0% organized rotating supercell tracks across Arkansas.",
                maxref50
            )
        } else if hlcy200 >= 50 && cape1000 < 10 {
            format!(
                "Strong low-level wind shear ({}% chance of strong spin), but insufficient storm fuel ({}% chance of strong instability) — 0% rotating storm tracks across Arkansas.",
                hlcy200, cape1000
            )
        } else {
            "Quiet high-resolution storm-scale guidance: 0% rotating supercell tracks across Arkansas.".into()
        }
    }

    pub fn severe_summary(&self, day: u8) -> Option<RefsSevereSummary> {
        if day == 0 || day > 2 || (day == 2 && !self.has_day2) {
            return None;
        }
        let (uh25, uh75, uh150, top_city, maxref50, ltng, cape1000, cape2000, hlcy200, overlay_url) =
            if day == 2 {
                (
                    self.peaks.uh25_d2_pct,
                    self.peaks.uh75_d2_pct,
                    self.peaks.uh150_d2_pct,
                    self.peaks.uh_d2_top_city.clone(),
                    self.peaks.maxref50_d2_pct,
                    0,
                    self.peaks.cape1000_d2_pct,
                    0,
                    self.peaks.hlcy200_d2_pct,
                    self.overlays.uh_day2.clone(),
                )
            } else {
                (
                    self.peaks.uh25_d1_pct,
                    self.peaks.uh75_d1_pct,
                    self.peaks.uh150_d1_pct,
                    self.peaks.uh_d1_top_city.clone(),
                    self.peaks.maxref50_d1_pct,
                    self.peaks.ltng_d1_pct,
                    self.peaks.cape1000_d1_pct,
                    self.peaks.cape2000_d1_pct,
                    self.peaks.hlcy200_d1_pct,
                    self.overlays.uh_day1.clone(),
                )
            };

        let loc_tag = top_city
            .as_ref()
            .map(|c| format!(" (highest near {})", c))
            .unwrap_or_default();
        let status_note = if uh150 >= 10 || uh75 >= 20 {
            format!(
                "Active high-resolution supercell rotation corridor across Arkansas: {}% chance of strong rotating storms ({}% intense supercell signal){}.",
                uh75, uh150, loc_tag
            )
        } else if uh25 >= 10 {
            format!(
                "Isolated to scattered rotating storm cores signaled: {}% chance of rotating updrafts and {}% chance of heavy storm/hail cores{}.",
                uh25, maxref50, loc_tag
            )
        } else if uh25 > 0 || uh75 > 0 || uh150 > 0 {
            format!(
                "Low-probability rotating storm signal across Arkansas: {}% chance of isolated rotating storms ({}% strong supercells){}.",
                uh25, uh75, loc_tag
            )
        } else if maxref50 >= 25 {
            format!(
                "Strong thunderstorm cores signaled ({}% heavy core chance), with 0% organized rotating supercell tracks across Arkansas.",
                maxref50
            )
        } else if hlcy200 >= 50 && cape1000 < 10 {
            format!(
                "Strong low-level wind shear ({}% chance of strong spin), but insufficient storm fuel ({}% chance of strong instability) — 0% rotating storm tracks across Arkansas.",
                hlcy200, cape1000
            )
        } else {
            "Quiet high-resolution storm-scale guidance: 0% rotating supercell tracks across Arkansas.".into()
        };

        Some(RefsSevereSummary {
            cycle_label: self.cycle_label.clone(),
            members: self.members,
            resolution_km: self.resolution_km,
            day,
            uh25_peak_pct: uh25,
            uh75_peak_pct: uh75,
            uh150_peak_pct: uh150,
            top_city,
            maxref50_peak_pct: maxref50,
            ltng_peak_pct: ltng,
            cape1000_peak_pct: cape1000,
            cape2000_peak_pct: cape2000,
            hlcy200_peak_pct: hlcy200,
            overlay_url,
            bounds: self.bounds,
            status_note,
        })
    }

    pub fn precip_summary(&self) -> RefsPrecipSummary {
        let p = &self.peaks;
        let has_flood = p.ffri_d1_pct >= 25 || p.apcp3_d1_pct >= 20;
        let has_snow = p.asnow3_d1_pct >= 15 || p.asnow1_d1_pct >= 30;
        let status_note = if has_flood && has_snow {
            format!(
                "Split-storm 3 km signal across Arkansas: {}% FFG flash-flood risk (LPMM {:.2}\") in warm sector, alongside {}% >1\" / {}% >3\" snow band odds in cold sector.",
                p.ffri_d1_pct, p.lpmm_qpf_d1_in, p.asnow1_d1_pct, p.asnow3_d1_pct
            )
        } else if has_flood {
            let loc = p
                .ffri_d1_top_city
                .as_ref()
                .or(p.lpmm_d1_top_city.as_ref())
                .map(|c| format!(" near {}", c))
                .unwrap_or_default();
            format!(
                "Elevated 3 km flash-flood risk{}: {}% prob of exceeding Flash Flood Guidance, 24h LPMM peak {:.2}\" ({}% prob >3\").",
                loc, p.ffri_d1_pct, p.lpmm_qpf_d1_in, p.apcp3_d1_pct
            )
        } else if has_snow {
            format!(
                "3 km winter snow band signal across Arkansas: {}% prob >1\" snow, {}% prob >3\" snow over next 24h.",
                p.asnow1_d1_pct, p.asnow3_d1_pct
            )
        } else if p.lpmm_qpf_d1_in >= 0.25 || p.apcp1_d1_pct >= 10 {
            format!(
                "Localized 24h 3 km LPMM rainfall peak {:.2}\" ({}% prob >1\", {}% FFG exceedance).",
                p.lpmm_qpf_d1_in, p.apcp1_d1_pct, p.ffri_d1_pct
            )
        } else {
            "Quiet 3 km flash-flood & snow-band guidance: minimal 24h heavy precipitation across Arkansas.".into()
        };

        RefsPrecipSummary {
            cycle_label: self.cycle_label.clone(),
            members: self.members,
            resolution_km: self.resolution_km,
            lpmm_peak_in: p.lpmm_qpf_d1_in,
            lpmm_top_city: p.lpmm_d1_top_city.clone(),
            ffri_peak_pct: p.ffri_d1_pct,
            ffri_top_city: p.ffri_d1_top_city.clone(),
            ari10_peak_pct: p.ari10_d1_pct,
            ari100_peak_pct: p.ari100_d1_pct,
            apcp1_peak_pct: p.apcp1_d1_pct,
            apcp2_peak_pct: p.apcp2_d1_pct,
            apcp3_peak_pct: p.apcp3_d1_pct,
            apcp5_peak_pct: p.apcp5_d1_pct,
            asnow1_peak_pct: p.asnow1_d1_pct,
            asnow3_peak_pct: p.asnow3_d1_pct,
            asnow6_peak_pct: p.asnow6_d1_pct,
            ffri_overlay_url: self.overlays.ffri_day1.clone(),
            snow_overlay_url: self.overlays.snow_day1.clone(),
            bounds: self.bounds,
            status_note,
        }
    }

    #[allow(dead_code)]
    pub fn ai_severe_facts(&self, day: u8) -> Option<String> {
        let s = self.severe_summary(day)?;
        Some(format!(
            "Native 3km NOAA REFS ({}-member, {}): Day {} AR peak rotating updraft probabilities: {}% exceed UH 25, {}% exceed UH 75, {}% exceed UH 150{}; {}% exceed 50 dBZ storm cores; {}% exceed 1000 J/kg CAPE ({}% exceed 2000 J/kg); {}% of members exceed 200 m²/s² 0-3km helicity. Summary: {}",
            s.members,
            s.cycle_label,
            day,
            s.uh25_peak_pct,
            s.uh75_peak_pct,
            s.uh150_peak_pct,
            s.top_city
                .as_ref()
                .map(|c| format!(" near {}", c))
                .unwrap_or_default(),
            s.maxref50_peak_pct,
            s.cape1000_peak_pct,
            s.cape2000_peak_pct,
            s.hlcy200_peak_pct,
            s.status_note
        ))
    }

    pub fn ai_precip_facts(&self) -> String {
        let p = &self.peaks;
        format!(
            "Native 3km NOAA REFS ({}-member, {}): 24h AR peak LPMM QPF={:.2}\"{}, Flash Flood Guidance exceedance (FFRI)={}%, >1\" rain={}%, >2\" rain={}%, >3\" rain={}%, >1\" snow={}%, >3\" snow={}%.",
            self.members,
            self.cycle_label,
            p.lpmm_qpf_d1_in,
            p.lpmm_d1_top_city
                .as_ref()
                .map(|c| format!(" near {}", c))
                .unwrap_or_default(),
            p.ffri_d1_pct,
            p.apcp1_d1_pct,
            p.apcp2_d1_pct,
            p.apcp3_d1_pct,
            p.asnow1_d1_pct,
            p.asnow3_d1_pct
        )
    }

    /// Emits a concise 1-line 3 km REFS storm/flash-flood/snow heads-up for Home AI briefings ONLY
    /// when active local storm-scale signals exist for the requested city or nearest rural hub within 45 mi.
    pub fn ai_home_storm_note_at(&self, city_id: &str, lat: f64, lon: f64) -> Option<String> {
        let direct = self.cities.get(city_id);
        let resolved = direct.or_else(|| {
            // For clicked rural/GPS points (`pt-35.20--91.95`), resolve nearest hub present in REFS within 45 mi
            let mut best: Option<(f64, &RefsCityMetrics)> = None;
            for loc in crate::config::domain_locations() {
                if let Some(m) = self.cities.get(&loc.id) {
                    let d = crate::services::nws::haversine_miles(lat, lon, loc.lat, loc.lon);
                    if d <= 45.0 && best.map(|(bd, _)| d < bd).unwrap_or(true) {
                        best = Some((d, m));
                    }
                }
            }
            best.map(|(_, m)| m)
        });
        let Some(c) = resolved else {
            return None;
        };
        let p = &self.peaks;
        let city_uh25 = c.uh25_d1;
        let city_uh75 = c.uh75_d1;
        let city_ffri = c.ffri_d1;
        let city_lpmm = c.lpmm_qpf_d1_in;
        let city_snow1 = c.asnow1_d1;

        // Require actual LOCAL storm/heavy-precip/snow signal so distant statewide activity
        // does not bleed into a dry Arkansas town's Home AI briefing!
        if city_uh25 >= 10
            || city_uh75 >= 5
            || city_ffri >= 15
            || city_lpmm >= 0.75
            || city_snow1 >= 20
        {
            Some(format!(
                "3km NOAA REFS ({}-member {}): Local 24h UH>25={}%, UH>75={}%, FFG Flash Flood={}%, LPMM QPF={:.2}\", Snow>1\"={}%; Statewide peak UH>75={}%, FFRI={}%.",
                self.members,
                self.cycle_label,
                city_uh25,
                city_uh75,
                city_ffri,
                city_lpmm,
                city_snow1,
                p.uh75_d1_pct,
                p.ffri_d1_pct
            ))
        } else {
            None
        }
    }

    pub fn ai_home_storm_note(&self, city_id: &str) -> Option<String> {
        self.ai_home_storm_note_at(city_id, 34.75, -92.29)
    }
}

/// Returns cached 3 km REFS snapshot if fresh or stale within 12 hours (zero latency for visitors,
/// and never injects multi-day-old storm tracks during extended NOMADS outages).
pub fn get_cached_refs(cache: &CacheStore) -> Option<Refs3kmSnapshot> {
    if let Some(fresh) = cache.get_fresh::<Refs3kmSnapshot>(REFS_CACHE_KEY) {
        return Some(fresh);
    }
    cache
        .get_stale_with_age::<Refs3kmSnapshot>(REFS_CACHE_KEY)
        .filter(|(_, age_secs)| *age_secs <= 43_200)
        .map(|(snap, _)| snap)
}

fn resolve_python_and_script() -> (String, String) {
    let py = std::env::var("HEELER_PYTHON_BIN").unwrap_or_else(|_| {
        if Path::new("../backend/.venv/bin/python").exists() {
            "../backend/.venv/bin/python".to_string()
        } else {
            "backend/.venv/bin/python".to_string()
        }
    });
    let script = std::env::var("HEELER_REFS_SCRIPT").unwrap_or_else(|_| {
        if Path::new("../backend/refs_worker.py").exists() {
            "../backend/refs_worker.py".to_string()
        } else {
            "backend/refs_worker.py".to_string()
        }
    });
    (py, script)
}

/// Fetches or returns 3-hour cached 3 km NOAA REFS storm-scale ensemble snapshot.
/// Serialized through a 1-slot semaphore so concurrent callers never stampede NOMADS.
pub async fn fetch_refs_3km_snapshot(cache: &CacheStore, data_dir: &str) -> Result<Refs3kmSnapshot> {
    if let Some(fresh) = cache.get_fresh::<Refs3kmSnapshot>(REFS_CACHE_KEY) {
        return Ok(fresh);
    }

    let _permit = refs_semaphore()
        .acquire()
        .await
        .map_err(|e| anyhow!("REFS semaphore closed: {}", e))?;

    // Double-check after acquiring lock in case another caller just populated it
    if let Some(fresh) = cache.get_fresh::<Refs3kmSnapshot>(REFS_CACHE_KEY) {
        return Ok(fresh);
    }

    let (python_bin, script_path) = resolve_python_and_script();
    let cities_json: Vec<_> = domain_locations()
        .into_iter()
        .map(|l| {
            json!({
                "id": l.id,
                "name": l.name,
                "lat": l.lat,
                "lon": l.lon,
                "in_arkansas": l.in_arkansas,
            })
        })
        .collect();
    let stdin_payload = serde_json::to_vec(&json!({
        "data_dir": data_dir,
        "cities": cities_json,
    }))?;

    let mut cmd = Command::new(&python_bin);
    cmd.kill_on_drop(true)
        .arg(&script_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let run_res: Result<Refs3kmSnapshot> = async {
        let mut child = cmd
            .spawn()
            .map_err(|e| anyhow!("Failed to spawn REFS worker ({}): {}", python_bin, e))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&stdin_payload).await?;
            stdin.shutdown().await?;
        }
        let output = tokio::time::timeout(
            std::time::Duration::from_secs(75),
            child.wait_with_output(),
        )
        .await
        .map_err(|_| anyhow!("NOAA REFS 3km worker timed out after 75s"))??;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            return Err(anyhow!("NOAA REFS 3km worker failed: {}", err.trim()));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let parsed: Refs3kmSnapshot = serde_json::from_str(stdout.trim())
            .map_err(|e| anyhow!("Invalid JSON from NOAA REFS 3km worker: {}", e))?;
        Ok(parsed)
    }
    .await;

    match run_res {
        Ok(snap) => {
            info!(
                "NOAA REFS 3km ({}-member, {}) refreshed in {}ms ({} GRIB2 records; D1 peak UH>75={}%, FFRI={}%, LPMM={:.2}\")",
                snap.members,
                snap.cycle_label,
                snap.elapsed_ms,
                snap.records_decoded,
                snap.peaks.uh75_d1_pct,
                snap.peaks.ffri_d1_pct,
                snap.peaks.lpmm_qpf_d1_in
            );
            cache.set(REFS_CACHE_KEY, &snap, REFS_CACHE_TTL_SECS);
            Ok(snap)
        }
        Err(e) => {
            warn!("NOAA REFS 3km refresh error: {}", e);
            if let Some(stale) = get_cached_refs(cache) {
                return Ok(stale);
            }
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refs_summary_and_ai_facts_format_cleanly() {
        let mut cities = HashMap::new();
        cities.insert(
            "beebe-ar".to_string(),
            RefsCityMetrics {
                uh25_d1: 35,
                uh75_d1: 20,
                uh150_d1: 5,
                maxref50_d1: 55,
                ffri_d1: 40,
                lpmm_qpf_d1_in: 2.35,
                ..Default::default()
            },
        );
        let snap = Refs3kmSnapshot {
            cycle_id: "2026121600".into(),
            cycle_label: "2026-12-16 00Z".into(),
            members: 14,
            resolution_km: 3,
            has_day2: true,
            d1_date: None,
            d2_date: None,
            severe_by_date: HashMap::new(),
            generated_at: "2026-12-16T05:30:00Z".into(),
            elapsed_ms: 4200,
            records_decoded: 121,
            bounds: [[31.8, -95.9], [37.6, -88.4]],
            overlays: RefsOverlays {
                uh_day1: Some("/api/radar/image/refs_uh_d1_2026121600.png".into()),
                uh_day2: None,
                ffri_day1: Some("/api/radar/image/refs_ffri_d1_2026121600.png".into()),
                snow_day1: None,
            },
            peaks: RefsDomainPeaks {
                uh25_d1_pct: 45,
                uh75_d1_pct: 25,
                uh150_d1_pct: 10,
                uh_d1_top_city: Some("Beebe".into()),
                maxref50_d1_pct: 60,
                cape1000_d1_pct: 80,
                hlcy200_d1_pct: 90,
                ffri_d1_pct: 45,
                ffri_d1_top_city: Some("Beebe".into()),
                apcp3_d1_pct: 30,
                lpmm_qpf_d1_in: 2.85,
                lpmm_d1_top_city: Some("Beebe".into()),
                ..Default::default()
            },
            cities,
        };

        let sev = snap.severe_summary(1).expect("day 1 summary");
        assert_eq!(sev.uh75_peak_pct, 25);
        assert!(sev.status_note.contains("supercell rotation corridor"));
        assert!(snap.severe_summary(3).is_none());

        let precip = snap.precip_summary();
        assert_eq!(precip.ffri_peak_pct, 45);
        assert!(precip.status_note.contains("flash-flood risk"));

        let home_note = snap.ai_home_storm_note("beebe-ar").expect("active storm note");
        assert!(home_note.contains("UH>75=20%"));
        assert!(home_note.contains("LPMM QPF=2.35\""));
    }
}
