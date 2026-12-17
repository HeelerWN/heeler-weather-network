use crate::cache::CacheStore;
use crate::models::{OnThisDayItem, OnThisDayWeather};
use reqwest::Client;

const NWS_LZK_WHATDAY_URL: &str = "https://www.weather.gov/source/lzk/whatday.js";

const MONTH_FULL: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

const MONTH_ABR: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

fn decode_html_entities(input: &str) -> String {
    input
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#039;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("\\'", "'")
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn collapse_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Scores an Arkansas weather history entry so dramatic/memorable events (tornadoes, ice storms,
/// blizzards, major floods, records, power outages) rank above trivial minor notes.
fn notability_score(year: Option<u16>, text: &str) -> i32 {
    let low = text.to_lowercase();
    let mut score = 0;

    let high_impact = [
        ("tornado", 35),
        ("ice storm", 34),
        ("blizzard", 32),
        ("hurricane", 30),
        ("tropical", 24),
        ("outbreak", 28),
        ("historic", 26),
        ("record", 22),
        ("flood", 22),
        ("drought", 20),
        ("killed", 26),
        ("fatalit", 26),
        ("injur", 18),
        ("electricity", 24),
        ("power", 18),
        ("damage", 16),
        ("destroyed", 22),
        ("arctic", 18),
        ("below zero", 18),
        ("hail", 16),
        ("heavy snow", 20),
        ("sleet", 14),
        ("inches of rain", 16),
        ("inches of snow", 18),
        ("frozen over", 20),
    ];

    for (kw, pts) in high_impact {
        if low.contains(kw) {
            score += pts;
        }
    }

    // Slightly favor richer, descriptive entries and more relatable modern/20th-21st century events
    if text.len() >= 70 {
        score += 8;
    }
    if let Some(y) = year {
        if y >= 1950 {
            score += 6;
        } else if y >= 1900 {
            score += 3;
        }
    }
    score
}

fn parse_year_prefix(line: &str) -> (Option<u16>, String) {
    let trimmed = line.trim();
    if let Some(first4) = trimmed.get(..4) {
        if first4.len() == 4 && first4.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(y) = first4.parse::<u16>() {
                if (1700..=2100).contains(&y) {
                    let rest = trimmed[4..]
                        .trim_start_matches(|c: char| {
                            c == ' ' || c == '-' || c == '–' || c == '—' || c == ':'
                        })
                        .trim();
                    if !rest.is_empty() {
                        return (Some(y), rest.to_string());
                    }
                }
            }
        }
    }
    (None, trimmed.to_string())
}

fn parse_lzk_day_entries(js: &str, mmdd: &str) -> Vec<OnThisDayItem> {
    let needle_single = format!("chooseday == '{}'", mmdd);
    let needle_compact = format!("chooseday=='{}'", mmdd);
    let start_pos = match js.find(&needle_single).or_else(|| js.find(&needle_compact)) {
        Some(p) => p,
        None => return Vec::new(),
    };

    let after = &js[start_pos..];
    let inner_pos = match after.find("innerHTML") {
        Some(p) => p,
        None => return Vec::new(),
    };
    let after_inner = &after[inner_pos..];
    let q_start = match after_inner.find('\'') {
        Some(p) => p + 1,
        None => return Vec::new(),
    };
    let rest = &after_inner[q_start..];
    let q_end = match rest.find("';") {
        Some(p) => p,
        None => return Vec::new(),
    };
    let html_blob = &rest[..q_end];

    // Split on paragraph / line-break separators used by NWS LZK
    let normalized = html_blob
        .replace("<br />", "\n")
        .replace("<br/>", "\n")
        .replace("<br>", "\n")
        .replace("</p>", "\n");

    let mut items = Vec::new();
    for raw_line in normalized.lines() {
        let clean = collapse_whitespace(&decode_html_entities(&strip_html_tags(raw_line)));
        if clean.len() < 12 {
            continue;
        }
        let (year, summary) = parse_year_prefix(&clean);
        if year.is_some() && summary.len() >= 12 {
            items.push(OnThisDayItem { year, summary });
        }
    }
    items
}

fn safe_prefix_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn truncate_sentence(text: &str, max_chars: usize) -> String {
    if text.len() <= max_chars {
        return text.to_string();
    }
    let slice = safe_prefix_bytes(text, max_chars);
    if let Some(pos) = slice.rfind(". ") {
        if pos >= max_chars / 2 {
            return format!("{}.", &slice[..pos]);
        }
    }
    if let Some(pos) = slice.rfind(' ') {
        return format!("{}...", &slice[..pos]);
    }
    format!("{}...", slice)
}

async fn fetch_national_fallback(
    client: &Client,
    user_agent: &str,
    month: u32,
    day: u32,
    date_label: &str,
) -> Option<OnThisDayWeather> {
    if crate::services::rate_limit::is_cooling_down("nws_history") {
        return None;
    }
    let mon_abr = MONTH_ABR.get((month.saturating_sub(1)) as usize)?;
    let url = format!(
        "https://www.weather.gov/abr/This_Day_in_Weather_History_{}_{}",
        mon_abr, day
    );
    let raw_resp = client
        .get(&url)
        .header("User-Agent", user_agent)
        .timeout(std::time::Duration::from_secs(12))
        .send()
        .await
        .ok()?;
    let html = crate::services::rate_limit::check_response("nws_history", raw_resp, 600, 7200)
        .ok()?
        .error_for_status()
        .ok()?
        .text()
        .await
        .ok()?;

    // Extract U.S.A and Global Events section (fallback when Arkansas had nothing notable)
    let marker = "U.S.A and Global Events";
    let idx = html.find(marker)?;
    let section = safe_prefix_bytes(&html[idx..], 5000);
    let end_idx = section
        .find("Click")
        .or_else(|| section.find("-->"))
        .unwrap_or(section.len());
    let plain = decode_html_entities(&strip_html_tags(&section[..end_idx]));
    let lines: Vec<String> = plain
        .lines()
        .map(collapse_whitespace)
        .filter(|l| l.len() > 15 && !l.starts_with("U.S.A and Global Events"))
        .collect();

    if lines.is_empty() {
        return None;
    }

    // Find year in lines like "December 13, 1997:"
    let mut year: Option<u16> = None;
    let mut body_parts = Vec::new();
    for line in &lines {
        if line.len() <= 30 && line.ends_with(':') {
            for tok in line.split(|c: char| !c.is_ascii_digit()) {
                if tok.len() == 4 {
                    if let Ok(y) = tok.parse::<u16>() {
                        if (1700..=2100).contains(&y) {
                            year = Some(y);
                        }
                    }
                }
            }
        } else {
            body_parts.push(line.as_str());
        }
    }

    let combined = body_parts.join(" ");
    if combined.len() < 20 {
        return None;
    }

    Some(OnThisDayWeather {
        date_label: date_label.to_string(),
        scope: "U.S. / Global".to_string(),
        year,
        summary: truncate_sentence(&combined, 230),
        more_events: Vec::new(),
        source: "NWS National Weather History".to_string(),
    })
}

/// Fetches "On This Day in Weather" for a `YYYY-MM-DD` date string (Arkansas local date).
/// Prioritizes official NWS Little Rock Arkansas history first; falls back to NWS National/Global
/// weather history if nothing notable occurred in Arkansas on that date.
pub async fn fetch_on_this_day(
    client: &Client,
    cache: &CacheStore,
    user_agent: &str,
    iso_date: &str,
) -> Option<OnThisDayWeather> {
    let parts: Vec<&str> = iso_date.split('-').collect();
    if parts.len() != 3 {
        return None;
    }
    let month: u32 = parts[1].parse().ok()?;
    let day: u32 = parts[2].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    let mmdd = format!("{:02}{:02}", month, day);
    let date_label = format!(
        "{} {}",
        MONTH_FULL.get((month - 1) as usize)?,
        day
    );

    let day_cache_key = format!("on_this_day:{}", mmdd);
    if let Some(cached) = cache.get_fresh::<OnThisDayWeather>(&day_cache_key) {
        return Some(cached);
    }

    // 1. Fetch & cache official NWS Little Rock 366-day Arkansas weather history dataset (7-day TTL)
    let raw_js = match cache.get_fresh::<String>("nws_lzk_whatday_js") {
        Some(js) => Some(js),
        None if crate::services::rate_limit::is_cooling_down("nws_history") => {
            cache.get_stale::<String>("nws_lzk_whatday_js")
        }
        None => match client
            .get(NWS_LZK_WHATDAY_URL)
            .header("User-Agent", user_agent)
            .timeout(std::time::Duration::from_secs(15))
            .send()
            .await
        {
            Ok(resp) => match crate::services::rate_limit::check_response("nws_history", resp, 600, 7200) {
                Ok(ok_resp) if ok_resp.status().is_success() => match ok_resp.text().await {
                    Ok(text) if text.len() > 10_000 => {
                        cache.set("nws_lzk_whatday_js", &text, 86400 * 7);
                        Some(text)
                    }
                    _ => cache.get_stale::<String>("nws_lzk_whatday_js"),
                },
                _ => cache.get_stale::<String>("nws_lzk_whatday_js"),
            },
            _ => cache.get_stale::<String>("nws_lzk_whatday_js"),
        },
    };

    // 2. Arkansas-first selection: pick the most notable Arkansas weather event on this date
    if let Some(js) = raw_js {
        let mut ar_items = parse_lzk_day_entries(&js, &mmdd);
        if !ar_items.is_empty() {
            ar_items.sort_by(|a, b| {
                notability_score(b.year, &b.summary).cmp(&notability_score(a.year, &a.summary))
            });
            let top_score = notability_score(ar_items[0].year, &ar_items[0].summary);

            // If a genuinely notable Arkansas event occurred (score >= 12), use Arkansas first!
            if top_score >= 12 {
                let primary = ar_items.remove(0);
                let more_events = ar_items
                    .into_iter()
                    .take(3)
                    .map(|it| OnThisDayItem {
                        year: it.year,
                        summary: truncate_sentence(&it.summary, 180),
                    })
                    .collect();

                let result = OnThisDayWeather {
                    date_label,
                    scope: "Arkansas".to_string(),
                    year: primary.year,
                    summary: truncate_sentence(&primary.summary, 230),
                    more_events,
                    source: "NWS Little Rock Weather History".to_string(),
                };
                cache.set(&day_cache_key, &result, 86400);
                return Some(result);
            }

            // Otherwise check national/global weather history first; if unavailable, keep Arkansas item
            if let Some(nat) =
                fetch_national_fallback(client, user_agent, month, day, &date_label).await
            {
                cache.set(&day_cache_key, &nat, 86400);
                return Some(nat);
            }

            let primary = ar_items.remove(0);
            let result = OnThisDayWeather {
                date_label,
                scope: "Arkansas".to_string(),
                year: primary.year,
                summary: truncate_sentence(&primary.summary, 230),
                more_events: ar_items.into_iter().take(2).collect(),
                source: "NWS Little Rock Weather History".to_string(),
            };
            cache.set(&day_cache_key, &result, 86400);
            return Some(result);
        }
    }

    // 3. No Arkansas entries available for this date -> look elsewhere (NWS National / Global)
    if let Some(nat) = fetch_national_fallback(client, user_agent, month, day, &date_label).await {
        cache.set(&day_cache_key, &nat, 86400);
        return Some(nat);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lzk_block_and_ranks_notable_event() {
        let sample = r#"
if (chooseday == '1213') {
document.getElementById('postrecs').innerHTML = '<p><b>Dec 13</b></p>1865 - One inch of snow fell at Helena.<br />&nbsp;<br />2000 - An ice storm occurred in most of the state with central and southern sections the hardest hit. About 300,000 homes and businesses lost electricity.<br />&nbsp;<br />';
}
"#;
        let mut items = parse_lzk_day_entries(sample, "1213");
        assert_eq!(items.len(), 2);
        items.sort_by(|a, b| {
            notability_score(b.year, &b.summary).cmp(&notability_score(a.year, &a.summary))
        });
        assert_eq!(items[0].year, Some(2000));
        assert!(items[0].summary.contains("ice storm"));
    }
}
