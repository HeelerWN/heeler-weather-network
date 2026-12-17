use serde::{Deserialize, Serialize};
use std::time::Duration;

pub const RELEASES_PAGE_URL: &str =
    "https://github.com/HeelerWN/heeler-weather-network/releases/latest";
const RELEASES_API_URL: &str =
    "https://api.github.com/repos/HeelerWN/heeler-weather-network/releases/latest";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopUpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub update_available: bool,
    pub release_title: String,
    pub summary_bullets: Vec<String>,
    pub download_url: String,
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: Option<String>,
    name: Option<String>,
    body: Option<String>,
    html_url: Option<String>,
    draft: Option<bool>,
    prerelease: Option<bool>,
}

/// Parses a SemVer string like `"v1.0.6"` or `"1.2.3-beta"` into `(major, minor, patch)`.
pub fn parse_semver(raw: &str) -> Option<(u32, u32, u32)> {
    let cleaned = raw.trim().trim_start_matches(['v', 'V']);
    let core = cleaned.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    Some((major, minor, patch))
}

pub fn is_newer_version(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some(l), Some(c)) => l > c,
        _ => false,
    }
}

/// Strips markdown noise and technical/install boilerplate from GitHub Release notes,
/// returning at most 3 short, plain-English basic highlights for the expandable banner.
pub fn summarize_release_notes(body: &str, title: &str) -> Vec<String> {
    let mut bullets: Vec<String> = Vec::new();

    for raw_line in body.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("```")
            || trimmed.starts_with("---")
            || trimmed.starts_with('|')
            || trimmed.starts_with("<!--")
        {
            continue;
        }

        // Strip leading markdown list markers
        let without_bullet = trimmed
            .trim_start_matches(['-', '*', '•', '+'])
            .trim();
        if without_bullet.len() < 8 {
            continue;
        }

        // Strip basic markdown emphasis and inline code backticks
        let mut clean = strip_inline_markdown(without_bullet);
        // Strip GitHub PR/commit trailer like " by @user in https://..."
        if let Some(idx) = clean.find(" by @") {
            clean.truncate(idx);
            clean = clean.trim().to_string();
        }
        // Strip conventional commit prefix if present ("feat: ", "fix: ", "ui: ")
        for prefix in ["feat:", "fix:", "ui:", "perf:", "refactor:"] {
            if clean.to_lowercase().starts_with(prefix) {
                clean = clean[prefix.len()..].trim().to_string();
                if let Some(first) = clean.chars().next() {
                    clean = format!("{}{}", first.to_uppercase(), &clean[first.len_utf8()..]);
                }
                break;
            }
        }
        let lc = clean.to_lowercase();

        // Skip installation instructions, checksums, URLs, and overly technical/critical lines
        if lc.starts_with("docs:")
            || lc.starts_with("chore:")
            || lc.contains("native linux and windows desktop installers")
            || lc.contains("http://")
            || lc.contains("https://")
            || lc.contains(".exe")
            || lc.contains(".msi")
            || lc.contains(".rpm")
            || lc.contains(".deb")
            || lc.contains(".appimage")
            || lc.contains("sha256")
            || lc.contains("checksum")
            || lc.contains("full changelog")
            || lc.contains("sudo ")
            || lc.contains("dnf ")
            || lc.contains("apt ")
            || lc.contains("critical")
            || lc.contains("cve-")
            || lc.contains("security advisory")
        {
            continue;
        }

        let shortened = truncate_sentence(&clean, 120);
        if !shortened.is_empty() && !bullets.iter().any(|b| b.eq_ignore_ascii_case(&shortened)) {
            bullets.push(shortened);
        }
        if bullets.len() >= 3 {
            break;
        }
    }

    if bullets.is_empty() {
        // Fall back cleanly to the release title if it has a short description after ":" or "—"
        let title_clean = strip_inline_markdown(title);
        if let Some((_, desc)) = title_clean
            .split_once('—')
            .or_else(|| title_clean.split_once(':'))
        {
            let d = truncate_sentence(desc.trim(), 130);
            if d.len() >= 8 {
                bullets.push(d);
            }
        }
    }

    if bullets.is_empty() {
        bullets.push(
            "Includes general desktop app improvements, refreshed weather displays, and stability updates."
                .to_string(),
        );
    }

    bullets
}

fn strip_inline_markdown(input: &str) -> String {
    // Convert markdown links `[text](url)` -> `text`
    let mut s = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '[' {
            if let Some(close_br) = chars[i + 1..].iter().position(|&c| c == ']') {
                let close_br_idx = i + 1 + close_br;
                if close_br_idx + 1 < chars.len() && chars[close_br_idx + 1] == '(' {
                    if let Some(close_par) = chars[close_br_idx + 2..].iter().position(|&c| c == ')')
                    {
                        let link_text: String = chars[i + 1..close_br_idx].iter().collect();
                        s.push_str(&link_text);
                        i = close_br_idx + 2 + close_par + 1;
                        continue;
                    }
                }
            }
        }
        if chars[i] != '*' && chars[i] != '`' && chars[i] != '_' {
            s.push(chars[i]);
        }
        i += 1;
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_sentence(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut cut: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    if let Some(last_space) = cut.rfind(' ') {
        if last_space > max_chars / 2 {
            cut.truncate(last_space);
        }
    }
    format!("{}…", cut.trim_end_matches([',', ';', ':', '-', ' ']))
}

pub async fn check_latest_release() -> Option<DesktopUpdateInfo> {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(12))
        .user_agent(format!("HeelerWeatherDesktop/{}", current))
        .build()
        .ok()?;

    let resp = client
        .get(RELEASES_API_URL)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .ok()?;

    if !resp.status().is_success() {
        return None;
    }

    let rel: GitHubRelease = resp.json().await.ok()?;
    if rel.draft.unwrap_or(false) || rel.prerelease.unwrap_or(false) {
        return None;
    }

    let tag = rel.tag_name?.trim().to_string();
    let latest_clean = tag.trim_start_matches(['v', 'V']).to_string();
    let update_available = is_newer_version(&latest_clean, &current);
    let release_title = rel
        .name
        .unwrap_or_else(|| format!("Heeler Weather Network v{}", latest_clean));
    let summary_bullets = summarize_release_notes(rel.body.as_deref().unwrap_or(""), &release_title);
    let download_url = rel
        .html_url
        .filter(|u| is_safe_release_url(u))
        .unwrap_or_else(|| RELEASES_PAGE_URL.to_string());

    Some(DesktopUpdateInfo {
        current_version: current,
        latest_version: latest_clean,
        update_available,
        release_title,
        summary_bullets,
        download_url,
    })
}

fn is_safe_release_url(url: &str) -> bool {
    url.starts_with("https://github.com/HeelerWN/heeler-weather-network/releases")
        && url.len() <= 256
        && url.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(b, b':' | b'/' | b'.' | b'-' | b'_' | b'~' | b'%' | b'#')
        })
}

/// Safely opens the official Heeler Weather Network GitHub Releases URL in the user's OS browser.
pub fn open_release_url(url: &str) {
    let target = if is_safe_release_url(url) {
        url
    } else {
        RELEASES_PAGE_URL
    };

    #[cfg(target_os = "windows")]
    {
        // Avoid `cmd /C start` shell interpretation; invoke ShellExecute via rundll32 directly
        let _ = std::process::Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", target])
            .spawn();
    }

    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(target).spawn();
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(target).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_works() {
        assert!(is_newer_version("v1.0.6", "1.0.5"));
        assert!(is_newer_version("1.1.0", "1.0.9"));
        assert!(is_newer_version("2.0.0", "1.9.9"));
        assert!(!is_newer_version("1.0.5", "1.0.5"));
        assert!(!is_newer_version("v1.0.4", "1.0.5"));
    }

    #[test]
    fn release_notes_summarizer_extracts_clean_basics() {
        let body = r#"
## What's New
- Added expandable **update notices** in the desktop app so you know when a new version is out.
- Improved local temperature and feels-like accuracy across rural Arkansas.
- Fixed [radar display](https://example.com/radar) labels on smaller windows.
- Download `heeler-weather-desktop_1.0.6.exe` or check SHA256 checksums below.
- Critical CVE-2026-0001 security advisory note (should be skipped).
- Extra fourth bullet that should be capped to keep the banner brief.

Native Linux and Windows desktop installers for **Heeler Weather Network**.
"#;
        let bullets = summarize_release_notes(body, "v1.0.6");
        assert_eq!(bullets.len(), 3);
        assert!(bullets[0].contains("expandable update notices"));
        assert!(bullets[1].contains("local temperature"));
        assert!(bullets[2].contains("Fixed radar display labels"));
        assert!(bullets.iter().all(|b| !b.contains(".exe") && !b.contains("CVE-") && !b.contains("Native Linux")));
    }
}
