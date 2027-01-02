use crate::config::LocationSpec;
use crate::models::{DailyForecast, SevereSummaryCard};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::path::Path;
use tracing::{info, warn};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagChunk {
    pub id: String,
    pub topic: String,
    pub regimes: Vec<String>,
    pub source: String,
    pub content: String,
}

#[derive(Debug, Clone, Default)]
pub struct MeteorologyRag {
    chunks: Vec<RagChunk>,
}

impl MeteorologyRag {
    /// Loads the Arkansas Meteorology & AFD RAG knowledge base once into memory at startup.
    /// Reads `meteorology_rag.db` (curated playbooks + recent NWS AFD synoptic excerpts) first,
    /// falling back gracefully to git-tracked `meteorology_playbooks.json` if the SQLite DB is absent.
    pub fn load(data_dir: &str) -> Self {
        let db_path = Path::new(data_dir).join("meteorology_rag.db");
        if db_path.exists() {
            if let Ok(conn) = Connection::open(&db_path) {
                if let Ok(mut stmt) = conn.prepare(
                    "SELECT id, topic, regimes, source, content FROM rag_chunks",
                ) {
                    let rows = stmt
                        .query_map([], |row| {
                            let regimes_raw: String = row.get(2)?;
                            let regimes = regimes_raw
                                .split(',')
                                .map(|s| s.trim().to_lowercase())
                                .filter(|s| !s.is_empty())
                                .collect();
                            Ok(RagChunk {
                                id: row.get(0)?,
                                topic: row.get(1)?,
                                regimes,
                                source: row.get(3)?,
                                content: row.get(4)?,
                            })
                        })
                        .ok();
                    if let Some(iter) = rows {
                        // Exclude frozen historical AFD rows from RAG retrieval so stale past-date synoptic
                        // forecasts never contaminate live AI briefings (fresh live AFD is injected directly).
                        let chunks: Vec<RagChunk> = iter
                            .filter_map(|r| r.ok())
                            .filter(|c| !c.id.starts_with("afd-"))
                            .collect();
                        if !chunks.is_empty() {
                            info!(
                                "Loaded Arkansas Meteorology RAG knowledge base: {} chunks from {:?}",
                                chunks.len(),
                                db_path
                            );
                            return Self { chunks };
                        }
                    }
                }
            }
        }

        let json_path = Path::new(data_dir).join("meteorology_playbooks.json");
        if let Ok(raw) = std::fs::read_to_string(&json_path) {
            if let Ok(chunks) = serde_json::from_str::<Vec<RagChunk>>(&raw) {
                info!(
                    "Loaded Arkansas Meteorology RAG playbooks: {} chunks from {:?}",
                    chunks.len(),
                    json_path
                );
                return Self { chunks };
            }
        }

        warn!(
            "No Meteorology RAG knowledge base found in {}; continuing without RAG context.",
            data_dir
        );
        Self { chunks: Vec::new() }
    }

    #[allow(dead_code)]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Zero-latency, zero-VRAM-thrash meteorological playbook retrieval (< 0.05 ms).
    /// Matches Arkansas geographic terrain zone + active weather regimes + synoptic keywords
    /// to inject the top `top_k` operational meteorology playbooks into the local LLM prompt.
    pub fn retrieve_for_forecast(
        &self,
        loc: &LocationSpec,
        today: &DailyForecast,
        severe: &SevereSummaryCard,
        daypart: &str,
        top_k: usize,
    ) -> Vec<RagChunk> {
        self.retrieve_for_forecast_with_low(loc, today, severe, daypart, today.low_min_f, top_k)
    }

    pub fn retrieve_for_forecast_with_low(
        &self,
        loc: &LocationSpec,
        today: &DailyForecast,
        severe: &SevereSummaryCard,
        daypart: &str,
        effective_low_f: i32,
        top_k: usize,
    ) -> Vec<RagChunk> {
        if self.chunks.is_empty() || top_k == 0 {
            return Vec::new();
        }

        let mut active_regimes: Vec<(&str, f64)> = Vec::new();
        let mut keywords: Vec<&str> = Vec::new();

        // 1. Arkansas geographic terrain zone matching
        let reg_lc = loc.region.to_lowercase();
        let county_lc = loc.county.to_lowercase();
        if reg_lc.contains("ozark") || reg_lc.contains("nw ar") || loc.lat >= 35.65 && loc.lon <= -91.9 {
            keywords.extend(["ozark", "boston", "plateau", "elevation", "orographic"]);
        } else if reg_lc.contains("ouachita") || county_lc == "polk" || county_lc == "garland" || county_lc == "montgomery" {
            keywords.extend(["ouachita", "magazine", "orographic", "low-water"]);
        } else if reg_lc.contains("river valley") || county_lc == "sebastian" || county_lc == "pope" || county_lc == "conway" {
            keywords.extend(["river valley", "channeling", "fog", "i-40"]);
        } else if reg_lc.contains("delta") || reg_lc.contains("east") || reg_lc.contains("northeast") || loc.lon >= -91.35 {
            keywords.extend(["delta", "crowley", "flat", "evapotranspiration"]);
        } else if reg_lc.contains("south") || reg_lc.contains("arklatex") || loc.lat <= 34.15 {
            keywords.extend(["south arkansas", "gulf", "coastal plain", "arklatex", "warm front"]);
        } else {
            keywords.extend(["fall line", "central arkansas", "white", "pulaski", "faulkner"]);
        }

        // 2. Active meteorological regime signals
        let ptype_lc = today.precip_type.to_lowercase();
        let cond_lc = today.condition.to_lowercase();

        if ptype_lc.contains("ice") || ptype_lc.contains("freezing") {
            active_regimes.push(("ice", 4.0));
            active_regimes.push(("winter", 3.5));
            keywords.extend(["warm nose", "0.25", "freezing rain", "glaze", "power"]);
        } else if ptype_lc.contains("snow") || ptype_lc.contains("sleet") || ptype_lc.contains("mix") {
            active_regimes.push(("snow", 3.5));
            active_regimes.push(("winter", 3.5));
            keywords.extend(["warm nose", "sleet", "snow", "arctic", "refreeze"]);
        }

        if effective_low_f <= 34 {
            active_regimes.push(("frost", 2.8));
            active_regimes.push(("freeze", 2.8));
            active_regimes.push(("temperature", 2.0));
            keywords.extend(["radiational", "cooling", "black ice", "frost", "inversion", "dewpoint"]);
        } else if today.high_max_f >= 90 {
            active_regimes.push(("heat", 3.8));
            keywords.extend(["heatrisk", "wbgt", "dewpoint", "gulf", "oppressive"]);
        }

        if severe.tornado_prob_pct >= 5 || severe.wind_prob_pct >= 15 || severe.hail_prob_pct >= 15 || severe.spc_category != "NONE" {
            active_regimes.push(("severe", 4.0));
            if severe.tornado_prob_pct >= 5 {
                active_regimes.push(("tornado", 4.5));
                keywords.extend(["hslc", "nocturnal", "srh", "supercell", "llj"]);
            }
            if severe.hail_prob_pct >= 15 {
                active_regimes.push(("hail", 3.0));
                keywords.extend(["hail", "freezing level"]);
            }
            if severe.wind_prob_pct >= 15 {
                active_regimes.push(("wind", 2.5));
                keywords.extend(["bow echo", "qlcs", "squall"]);
            }
        }

        if today.precip_chance_pct >= 50 || cond_lc.contains("rain") || cond_lc.contains("storm") {
            active_regimes.push(("precip", 2.2));
            active_regimes.push(("flood", 2.0));
            keywords.extend(["pop", "training", "flash flood", "river"]);
        } else if today.humidity_min_pct <= 35 {
            active_regimes.push(("wildfire", 2.8));
            keywords.extend(["wildfire", "burn ban", "cured", "post-frontal"]);
        }

        if daypart == "night" || daypart == "evening" {
            active_regimes.push(("night", 1.8));
        }

        if active_regimes.is_empty() {
            active_regimes.push(("general", 1.5));
            active_regimes.push(("temperature", 1.5));
        }

        let mut scored: Vec<(f64, &RagChunk)> = self
            .chunks
            .iter()
            .map(|chunk| {
                let mut score = 0.0;
                for (reg, w) in &active_regimes {
                    if chunk.regimes.iter().any(|r| r == reg) {
                        score += w;
                    }
                }
                let haystack = format!("{} {}", chunk.topic, chunk.content).to_lowercase();
                for kw in &keywords {
                    if haystack.contains(kw) {
                        score += 1.4;
                    }
                }
                // Slight preference for curated operational playbooks over raw AFD snippets
                if chunk.id.starts_with("afd-") {
                    score *= 0.65;
                }
                (score, chunk)
            })
            .filter(|(s, _)| *s > 0.5)
            .collect();

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(top_k)
            .map(|(_, c)| c.clone())
            .collect()
    }

    pub fn retrieve_by_keywords(&self, query: &str, top_k: usize) -> String {
        use std::collections::HashSet;
        const STOPWORDS: &[&str] = &[
            "arkansas", "the", "and", "for", "with", "from", "day", "days", "weather",
            "pattern", "outlook", "model", "models", "spread", "track", "signal", "near",
            "across", "noaa", "cpc", "live", "today", "tonight", "this", "that", "into",
            "over", "high", "low", "max", "min", "avg", "extended", "season", "active",
        ];
        let stop: HashSet<&str> = STOPWORDS.iter().copied().collect();
        let query_words: Vec<String> = query
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() >= 2 && !stop.contains(w))
            .map(|w| w.to_string())
            .collect();
        if query_words.is_empty() {
            return String::new();
        }
        let is_extended_sev = query.to_ascii_lowercase().contains("hslc")
            || query.to_ascii_lowercase().contains("supercell");
        let mut scored: Vec<(f64, &RagChunk)> = self
            .chunks
            .iter()
            .filter(|c| !c.id.starts_with("afd-"))
            .filter(|c| !(is_extended_sev && c.id.contains("refs")))
            .map(|chunk| {
                let topic_tokens: HashSet<String> = chunk
                    .topic
                    .to_lowercase()
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_string())
                    .collect();
                let regime_tokens: HashSet<String> = chunk
                    .regimes
                    .iter()
                    .flat_map(|r| r.split(|c: char| !c.is_alphanumeric()))
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_lowercase())
                    .collect();
                let content_tokens: HashSet<String> = chunk
                    .content
                    .to_lowercase()
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .map(|w| w.to_string())
                    .collect();
                let mut score = 0.0;
                for w in &query_words {
                    if regime_tokens.contains(w.as_str()) {
                        score += 3.0;
                    } else if topic_tokens.contains(w.as_str()) {
                        score += 2.2;
                    } else if content_tokens.contains(w.as_str()) {
                        score += 1.2;
                    }
                }
                (score, chunk)
            })
            .filter(|(s, _)| *s >= 2.2)
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let top: Vec<RagChunk> = scored.into_iter().take(top_k).map(|(_, c)| c.clone()).collect();
        self.format_prompt_context(&top)
    }

    pub fn format_prompt_context(&self, chunks: &[RagChunk]) -> String {
        if chunks.is_empty() {
            return String::new();
        }
        let mut out = String::from("\nVERIFIED ARKANSAS METEOROLOGY PLAYBOOK CONTEXT:\n");
        for c in chunks {
            out.push_str(&format!("- [{}]: {}\n", c.topic, c.content));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::find_location;

    fn sample_today(hi: i32, lo: i32, pop: u8, ptype: &str) -> DailyForecast {
        DailyForecast {
            date: "2026-12-15".into(),
            day_label: "Today".into(),
            high_min_f: hi - 1,
            high_max_f: hi,
            low_min_f: lo,
            low_max_f: lo + 1,
            condition: if ptype == "Ice" { "Freezing Rain".into() } else { "Clear".into() },
            icon: "clear".into(),
            precip_chance_pct: pop,
            precip_type: ptype.into(),
            humidity_min_pct: 45,
            humidity_max_pct: 90,
            uv_index_max: Some(3.0),
            sunrise: None,
            sunset: None,
            special_events: vec![],
            confidence_pct: 85,
            pressure_inhg: None,
            pressure_min_inhg: None,
            pressure_max_inhg: None,
            pressure_trend: None,
            precip_intensity: None,
            precip_arrival: None,
            freezing_fog_pct: None,
            freezing_fog_label: None,
            min_visibility_mi: None,
            csgd_rainfall: None,
            min_bridge_temp_f: None,
            min_road_temp_f: None,
            bridge_ice_risk_pct: None,
        }
    }

    fn quiet_severe() -> SevereSummaryCard {
        SevereSummaryCard {
            tornado_prob_pct: 0,
            tornado_intensity: 0,
            tornado_sig: 0,
            wind_prob_pct: 0,
            wind_intensity: 0,
            wind_sig: 0,
            hail_prob_pct: 0,
            hail_intensity: 0,
            hail_sig: 0,
            headline: "Quiet".into(),
            arrival_window: None,
            arrival_t10: None,
            arrival_t50: None,
            arrival_t90: None,
            end_window: None,
            spc_category: "NONE".into(),
        }
    }

    #[test]
    fn retrieves_cold_fall_line_and_severe_playbooks_cleanly() {
        let rag = MeteorologyRag::load("data");
        assert!(rag.chunk_count() >= 20, "expected >= 20 RAG playbooks loaded");

        // 1. Cold December night in Beebe (White County Fall Line)
        let beebe = find_location(Some("beebe-ar"));
        let cold = rag.retrieve_for_forecast(&beebe, &sample_today(46, 28, 0, "None"), &quiet_severe(), "night", 3);
        assert_eq!(cold.len(), 3);
        assert!(
            cold.iter().any(|c| c.id.contains("fall-line") || c.id.contains("radiational")),
            "expected Fall Line / radiational cooling playbook, got {:?}",
            cold.iter().map(|c| &c.id).collect::<Vec<_>>()
        );

        // 2. Nocturnal tornado risk in Little Rock
        let mut sev = quiet_severe();
        sev.tornado_prob_pct = 15;
        sev.spc_category = "ENH".into();
        let lr = find_location(Some("little-rock-ar"));
        let torn = rag.retrieve_for_forecast(&lr, &sample_today(68, 56, 80, "Rain"), &sev, "night", 3);
        assert!(
            torn.iter().any(|c| c.id.contains("hslc") || c.id.contains("nocturnal")),
            "expected HSLC/nocturnal tornado playbook, got {:?}",
            torn.iter().map(|c| &c.id).collect::<Vec<_>>()
        );
    }
}
