use crate::config::{AppConfig, LocationSpec};
use crate::models::{AiBriefing, DailyForecast, ModelBiasEntry, SevereSummaryCard};
use anyhow::{anyhow, Result};
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Duration;
use tracing::warn;

#[derive(Debug, Deserialize)]
struct OllamaBriefingJson {
    headline: String,
    summary: String,
    model_reasoning: String,
    #[serde(default)]
    special_events: Vec<String>,
    confidence_note: String,
}

pub async fn check_ollama_health(client: &Client, cfg: &AppConfig) -> (bool, Vec<String>) {
    if cfg.force_nws_failover {
        return (false, vec![]);
    }
    let url = format!("{}/api/tags", cfg.ollama_url);
    let Ok(resp) = client
        .get(&url)
        .timeout(Duration::from_secs(3))
        .send()
        .await
    else {
        return (false, vec![]);
    };
    let Ok(val) = resp.json::<Value>().await else {
        return (false, vec![]);
    };
    let models = val
        .get("models")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    (true, models)
}

/// Calls local FOSS Ollama (walking primary -> fallback models, e.g. gemma4:26b -> qwen3.6:35b -> qwen3.5:4b)
/// to synthesize an original, bias-corrected probabilistic weather briefing.
/// Returns `(AiBriefing, model_name_used)`.
pub async fn synthesize_daily_briefing(
    client: &Client,
    cfg: &AppConfig,
    loc: &LocationSpec,
    today: &DailyForecast,
    severe: &SevereSummaryCard,
    weights: &[ModelBiasEntry],
    afd_excerpt: Option<&str>,
) -> Result<(AiBriefing, String)> {
    if cfg.force_nws_failover {
        return Err(anyhow!("Forced NWS failover enabled via config"));
    }

    let weights_str = weights
        .iter()
        .map(|w| {
            format!(
                "{}: weight {}%, bias {}",
                w.model,
                w.weight_pct,
                w.bias_f
                    .map(|b| format!("{:+.1}°F", b))
                    .unwrap_or_else(|| "n/a".into())
            )
        })
        .collect::<Vec<_>>()
        .join("; ");

    let afd_block = afd_excerpt
        .map(|t| t.chars().take(1400).collect::<String>())
        .unwrap_or_else(|| "Not available".into());

    let prompt = format!(
        r#"You are the lead meteorologist for Heeler Weather Network covering Arkansas and a 50-mile border buffer.
Produce an original, independent probabilistic weather briefing for {city}, {state} ({county} County) — do NOT copy or regurgitate NWS text verbatim.
Strictly ground every number in the verified multi-model data below. Never invent higher/lower temperatures or probabilities than given.

VERIFIED MULTI-MODEL ENSEMBLE DATA (Today {date}):
- Calibrated High Range: {hi_min}–{hi_max}°F | Low Range: {lo_min}–{lo_max}°F
- Condition: {cond} | Precip Chance: {pop}% ({ptype}) | Humidity Range: {rh_min}–{rh_max}%
- Max UV Index: {uv:.1} | Sunrise: {sr} | Sunset: {ss}
- Live ASOS Bias-Corrected Model Weights: {weights}
- Independent Severe Diagnostics: Tornado {tp}% (Intensity {ti}/3), Wind {wp}% (Intensity {wi}/3), Hail {hp}% (Intensity {hi}/3), SPC Cat: {spc}
- Synoptic Context (NWS {wfo} AFD excerpt): {afd}

Respond ONLY as valid JSON with exactly these keys:
{{
  "headline": "concise 6-12 word meteorological headline",
  "summary": "2-3 clear sentences explaining today's probabilistic forecast and what residents should expect",
  "model_reasoning": "1-2 sentences explaining how our 6-model Physics + AI hybrid (NOAA GFS+HRRR, NOAA NBM 2.5km, ECMWF IFS, ECMWF AIFS, DWD ICON, CMC RDPS+GEM), 133-member ensembles, and live ASOS bias-correction shaped the temperature/precip ranges",
  "special_events": ["0 to 3 short tags like 'Morning Fog' or 'Sub-Freezing Low', empty array if none"],
  "confidence_note": "1 short sentence stating forecast confidence ({conf}%) and primary uncertainty driver"
}}"#,
        city = loc.name,
        state = loc.state,
        county = loc.county,
        date = today.date,
        hi_min = today.high_min_f,
        hi_max = today.high_max_f,
        lo_min = today.low_min_f,
        lo_max = today.low_max_f,
        cond = today.condition,
        pop = today.precip_chance_pct,
        ptype = today.precip_type,
        rh_min = today.humidity_min_pct,
        rh_max = today.humidity_max_pct,
        uv = today.uv_index_max.unwrap_or(0.0),
        sr = today.sunrise.as_deref().unwrap_or("n/a"),
        ss = today.sunset.as_deref().unwrap_or("n/a"),
        weights = weights_str,
        tp = severe.tornado_prob_pct,
        ti = severe.tornado_intensity,
        wp = severe.wind_prob_pct,
        wi = severe.wind_intensity,
        hp = severe.hail_prob_pct,
        hi = severe.hail_intensity,
        spc = severe.spc_category,
        wfo = loc.wfo,
        afd = afd_block,
        conf = today.confidence_pct,
    );

    let url = format!("{}/api/generate", cfg.ollama_url);
    let mut last_err = anyhow!("No Ollama models configured");

    for model_name in cfg.model_failover_chain() {
        let body = json!({
            "model": model_name,
            "prompt": prompt,
            "format": "json",
            "think": false,
            "stream": false,
            "options": {
                "num_predict": 380,
                "temperature": 0.25
            }
        });

        let attempt = async {
            let resp: Value = client
                .post(&url)
                .timeout(Duration::from_secs(cfg.ollama_timeout_secs))
                .json(&body)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;

            let raw_text = resp
                .get("response")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("Ollama returned empty response"))?;

            let parsed: OllamaBriefingJson = serde_json::from_str(raw_text)
                .map_err(|e| anyhow!("Invalid JSON from Ollama ({}): {}", model_name, e))?;

            Ok::<AiBriefing, anyhow::Error>(AiBriefing {
                headline: parsed.headline,
                summary: parsed.summary,
                model_reasoning: parsed.model_reasoning,
                special_events: parsed.special_events,
                confidence_note: parsed.confidence_note,
            })
        }
        .await;

        match attempt {
            Ok(briefing) => return Ok((briefing, model_name)),
            Err(err) => {
                warn!(
                    "Ollama model '{}' failed daily briefing ({}); trying next backup model if available.",
                    model_name, err
                );
                last_err = err;
            }
        }
    }

    Err(last_err)
}

pub async fn synthesize_short_discussion(
    client: &Client,
    cfg: &AppConfig,
    topic: &str,
    facts: &str,
) -> Result<String> {
    if cfg.force_nws_failover {
        return Err(anyhow!("Forced NWS failover enabled"));
    }

    let prompt = format!(
        "You are a meteorologist for Heeler Weather Network covering Arkansas and a 50-mile buffer. \
         In 2-3 concise, plain-English sentences, summarize the {topic} outlook strictly from these verified model numbers (do not invent numbers):\n{facts}"
    );

    let url = format!("{}/api/generate", cfg.ollama_url);
    let mut last_err = anyhow!("No Ollama models configured");

    for model_name in cfg.model_failover_chain() {
        let body = json!({
            "model": model_name,
            "prompt": prompt,
            "think": false,
            "stream": false,
            "options": {
                "num_predict": 180,
                "temperature": 0.25
            }
        });

        let attempt = async {
            let resp: Value = client
                .post(&url)
                .timeout(Duration::from_secs(cfg.ollama_timeout_secs))
                .json(&body)
                .send()
                .await?
                .error_for_status()?
                .json()
                .await?;

            let text = resp
                .get("response")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow!("Empty AI discussion from {}", model_name))?;

            Ok::<String, anyhow::Error>(text)
        }
        .await;

        match attempt {
            Ok(text) => return Ok(text),
            Err(err) => {
                warn!(
                    "Ollama model '{}' failed short discussion ({}); trying next backup model if available.",
                    model_name, err
                );
                last_err = err;
            }
        }
    }

    Err(last_err)
}
