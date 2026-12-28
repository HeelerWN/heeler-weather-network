use serde::{Deserialize, Serialize};
use std::time::Duration;

pub const RELEASES_PAGE_URL: &str =
    "https://github.com/HeelerWN/heeler-weather-network/releases/latest";
const EDGE_RELEASES_API_URL: &str = "https://heelerwn.com/api/desktop/latest";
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

/// Parses a SemVer string like `"v1.0.6"` or `"1.2.3-beta"` into `(major, minor, patch, is_prerelease)`.
/// Rejects malformed or unexpectedly long suffixes.
pub fn parse_semver(raw: &str) -> Option<(u32, u32, u32, bool)> {
    let cleaned = raw.trim().trim_start_matches(['v', 'V']);
    if cleaned.is_empty() || cleaned.len() > 48 {
        return None;
    }
    // SemVer 2.0.0: strip and validate +build metadata BEFORE splitting -prerelease
    // so valid stable tags like "1.4.3+build-1" are never misclassified as prereleases.
    let core_pre = match cleaned.split_once('+') {
        Some((c, bld)) => {
            if bld.is_empty() || !bld.chars().all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-')) {
                return None;
            }
            c
        }
        None => cleaned,
    };
    let (core, has_pre) = match core_pre.split_once('-') {
        Some((c, pre)) => {
            if pre.is_empty() || !pre.chars().all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-')) {
                return None;
            }
            (c, true)
        }
        None => (core_pre, false),
    };
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next()?.parse::<u32>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u32>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch, has_pre))
}

pub fn is_newer_version(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some((lm, ln, lp, lpre)), Some((cm, cn, cp, cpre))) => {
            // Never offer a prerelease tag as a production desktop update
            if lpre {
                return false;
            }
            if (lm, ln, lp) != (cm, cn, cp) {
                (lm, ln, lp) > (cm, cn, cp)
            } else {
                // Stable release is newer than same-version prerelease
                cpre
            }
        }
        _ => false,
    }
}

/// Strips markdown noise and technical/install boilerplate from GitHub Release notes,
/// returning at most 3 short, plain-English basic highlights for the expandable banner.
pub fn summarize_release_notes(body: &str, title: &str) -> Vec<String> {
    let mut bullets: Vec<String> = Vec::new();
    let mut in_code_block = false;

    for raw_line in body.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_code_block = !in_code_block;
            continue;
        }
        if in_code_block
            || trimmed.is_empty()
            || trimmed.starts_with('#')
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

fn updater_http_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .https_only(true)
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(12))
            .user_agent(format!("HeelerWeatherDesktop/{}", env!("CARGO_PKG_VERSION")))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

pub async fn check_latest_release() -> Option<DesktopUpdateInfo> {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let client = updater_http_client();

    // Try 15-min Edge-cached proxy first (avoids GitHub's 60 req/hr unauthenticated IP cap on shared/CGNAT ISPs),
    // then transparently fall back to direct GitHub Releases API if Edge is unreachable.
    let mut rel_opt: Option<GitHubRelease> = None;
    for url in [EDGE_RELEASES_API_URL, RELEASES_API_URL] {
        if let Ok(mut resp) = client
            .get(url)
            .header("Accept", "application/vnd.github+json")
            .send()
            .await
        {
            if resp.status().is_success() {
                // Cap release JSON payload to 512 KiB before parsing
                let mut buf = Vec::new();
                let mut ok_size = true;
                while let Ok(Some(chunk)) = resp.chunk().await {
                    if buf.len().saturating_add(chunk.len()) > 512 * 1024 {
                        ok_size = false;
                        break;
                    }
                    buf.extend_from_slice(&chunk);
                }
                if ok_size {
                    if let Ok(parsed) = serde_json::from_slice::<GitHubRelease>(&buf) {
                        rel_opt = Some(parsed);
                        break;
                    }
                }
            }
        }
    }
    let rel = rel_opt?;
    if rel.draft.unwrap_or(false) || rel.prerelease.unwrap_or(false) {
        return None;
    }

    let tag = rel.tag_name?.trim().to_string();
    let (maj, min, pat, is_pre) = parse_semver(&tag)?;
    if is_pre {
        return None;
    }
    let latest_clean = format!("{}.{}.{}", maj, min, pat);
    let update_available = is_newer_version(&latest_clean, &current);
    let release_title = rel
        .name
        .unwrap_or_else(|| format!("Heeler Weather Network v{}", latest_clean));
    let summary_bullets = summarize_release_notes(rel.body.as_deref().unwrap_or(""), &release_title);
    let download_url = rel
        .html_url
        .and_then(|u| canonical_safe_release_url(&u))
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

fn canonical_safe_release_url(url: &str) -> Option<String> {
    if url.is_empty()
        || url.len() > 256
        || !url
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\'' && b != b'\\')
    {
        return None;
    }
    let parsed = reqwest::Url::parse(url).ok()?;
    if parsed.scheme() != "https" || parsed.host_str() != Some("github.com") {
        return None;
    }
    if !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.port().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return None;
    }
    let path = parsed.path();
    let tag_ok = if let Some(tag) = path.strip_prefix("/HeelerWN/heeler-weather-network/releases/tag/") {
        !tag.is_empty()
            && tag.len() <= 40
            && tag
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    } else {
        false
    };
    let path_ok = path == "/HeelerWN/heeler-weather-network/releases"
        || path == "/HeelerWN/heeler-weather-network/releases/latest"
        || tag_ok;
    if !path_ok {
        return None;
    }
    Some(parsed.as_str().to_string())
}

fn spawn_and_reap(mut cmd: std::process::Command) {
    if let Ok(mut child) = cmd.spawn() {
        std::thread::spawn(move || {
            let _ = child.wait();
        });
    }
}

fn open_url_in_os_browser(target: &str) {
    #[cfg(target_os = "windows")]
    {
        // Avoid `cmd /C start` shell interpretation; invoke ShellExecute via rundll32 directly
        let mut cmd = std::process::Command::new("rundll32");
        cmd.args(["url.dll,FileProtocolHandler", target]);
        spawn_and_reap(cmd);
    }

    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("open");
        cmd.arg(target);
        spawn_and_reap(cmd);
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let mut cmd = std::process::Command::new("xdg-open");
        cmd.arg(target);
        spawn_and_reap(cmd);
    }
}

/// Validates and opens an external `https://` link in the user's OS browser (refuses non-HTTPS, credentials, control chars).
pub fn open_external_https_url(raw_url: &str) {
    let trimmed = raw_url.trim();
    if trimmed.is_empty()
        || trimmed.len() > 2048
        || !trimmed.bytes().all(|b| b >= 0x21 && b <= 0x7e)
    {
        return;
    }
    let Ok(parsed) = reqwest::Url::parse(trimmed) else {
        return;
    };
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.host_str().is_none()
    {
        return;
    }
    open_url_in_os_browser(parsed.as_str());
}

/// Safely opens the official Heeler Weather Network GitHub Releases URL in the user's OS browser.
pub fn open_release_url(url: &str) {
    let target = canonical_safe_release_url(url).unwrap_or_else(|| RELEASES_PAGE_URL.to_string());
    open_url_in_os_browser(&target);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_comparison_works() {
        assert!(is_newer_version("v1.0.6", "1.0.5"));
        assert!(is_newer_version("1.1.0", "1.0.9"));
        assert!(is_newer_version("1.10.0", "1.2.0"));
        assert!(is_newer_version("2.0.0", "1.9.9"));
        assert!(!is_newer_version("1.0.5", "1.0.5"));
        assert!(!is_newer_version("v1.0.4", "1.0.5"));
        // Prerelease & malformed tags must NEVER be offered as stable updates
        assert!(!is_newer_version("v2.0.0-beta.1", "1.0.5"));
        assert!(!is_newer_version("1.0.6-rc1", "1.0.5"));
        assert!(!is_newer_version("1.0.6;evil", "1.0.5"));
        // Valid SemVer build metadata (including hyphenated build IDs) parses cleanly as stable
        assert_eq!(parse_semver("1.0.6+build.5"), Some((1, 0, 6, false)));
        assert_eq!(parse_semver("1.4.3+build-1"), Some((1, 4, 3, false)));
        assert!(is_newer_version("1.0.6+build.5", "1.0.5"));
        assert!(is_newer_version("1.4.3+build-1", "1.4.2"));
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
