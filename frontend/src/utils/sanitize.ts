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

/**
 * Exact token + state matcher so a White, TN or Pulaski, MO warning never falsely
 * highlights as a local warning for White County, AR or Pulaski County, AR.
 */
export function alertMatchesLocation(
  areaDesc: string | undefined | null,
  county: string | undefined | null,
  townName: string | undefined | null,
  stateCode: string | undefined | null = 'AR'
): boolean {
  if (!areaDesc) return false;
  const c = (county || '').trim().toLowerCase().replace(/\s+(county|parish)$/i, '').trim();
  const t = (townName || '').trim().toLowerCase();
  const stTarget = (stateCode || 'AR').trim().toUpperCase();
  if (!c && !t) return false;

  for (const rawPart of areaDesc.split(';')) {
    const part = rawPart.trim();
    if (!part) continue;
    const commaIdx = part.lastIndexOf(',');
    let areaToken = part;
    if (commaIdx !== -1) {
      const partState = part.slice(commaIdx + 1).trim().toUpperCase();
      if (partState && partState !== stTarget && partState !== 'ARKANSAS') {
        continue;
      }
      areaToken = part.slice(0, commaIdx).trim();
    }
    const norm = areaToken.toLowerCase().replace(/\s+(county|parish)$/i, '').trim();
    if ((c && norm === c) || (t && norm === t)) {
      return true;
    }
  }
  return false;
}
