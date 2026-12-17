/** Shared XSS sanitization, safe external URL validation, and storage/alert helpers. */

export function escapeHtml(raw: unknown): string {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function safeExternalUrl(raw: unknown): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return parsed.href;
    }
  } catch {
    return null;
  }
  return null;
}

export function safeStorageGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function safeStorageSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    // Ignore SecurityError / QuotaExceededError in private browsing
  }
}

const STATE_FULL_NAMES: Record<string, string> = {
  AR: 'ARKANSAS',
  MO: 'MISSOURI',
  TN: 'TENNESSEE',
  MS: 'MISSISSIPPI',
  LA: 'LOUISIANA',
  TX: 'TEXAS',
  OK: 'OKLAHOMA',
};

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function normalizeCountyToken(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/\b(?:saint|st\.)\s+/g, 'st ')
    .replace(/\s+(?:county|parish)\b/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * State-validated county matcher for NWS alert `area_desc` lists.
 *
 * - Matches strictly on the user's selected county (falling back to townName only
 *   when no county is available) so towns that share names with other Arkansas counties
 *   (e.g. Searcy in White County vs Searcy County, Conway in Faulkner County vs Conway
 *   County, Benton in Saline County vs Benton County) never trigger false positives.
 * - Handles NWS directional/elevation zone names (e.g. "Northern White, AR",
 *   "Eastern, Central, and Southern Searcy County Higher Elevations", "St. Francis, AR").
 * - Rejects out-of-state collisions (e.g. "White, TN", "Pulaski, MO") and substring
 *   collisions (e.g. "Whitehall" for White, "Hot Springs" for Hot Spring).
 */
export function alertMatchesLocation(
  areaDesc: string | undefined | null,
  county: string | undefined | null,
  townName: string | undefined | null,
  stateCode: string | undefined | null = 'AR'
): boolean {
  if (!areaDesc) return false;
  const c = normalizeCountyToken(county || '');
  const fallbackTown = !c ? normalizeCountyToken(townName || '') : '';
  const target = c || fallbackTown;
  if (!target) return false;

  const stTarget = (stateCode || 'AR').trim().toUpperCase();
  const stFull = STATE_FULL_NAMES[stTarget] || stTarget;
  const targetPattern = new RegExp(`(?:^|[^a-z0-9])${escapeRegExp(target)}(?:[^a-z0-9]|$)`);

  for (const rawPart of areaDesc.split(';')) {
    const part = rawPart.trim();
    if (!part) continue;

    // Only strip a trailing state code/name (avoid breaking Oxford commas in zone names).
    let areaToken = part;
    const trailingState = part.match(
      /,\s*([A-Za-z]{2}|Arkansas|Missouri|Tennessee|Mississippi|Louisiana|Texas|Oklahoma)\s*$/i
    );
    if (trailingState) {
      const partState = trailingState[1].trim().toUpperCase();
      if (partState !== stTarget && partState !== stFull) {
        continue;
      }
      areaToken = part.slice(0, trailingState.index).trim();
    }

    const norm = normalizeCountyToken(areaToken);
    if (norm && targetPattern.test(norm)) {
      return true;
    }
  }
  return false;
}
