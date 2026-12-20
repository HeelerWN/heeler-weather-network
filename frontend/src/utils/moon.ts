// Lightweight perturbation-corrected Moon phase calculator (~1.5 KB) for the Home page
// so the 53 KB Star Dome / Constellation / Meteor Shower engine only loads on /space-weather.

export interface BasicMoonInfo {
  phaseName: string;
  emoji: string;
  illuminationPct: number;
  ageDays: number;
}

const DEG2RAD = Math.PI / 180;

function normDeg(deg: number): number {
  const x = deg % 360;
  return x < 0 ? x + 360 : x;
}

function julianDate(date: Date): number {
  return date.getTime() / 86_400_000 + 2440587.5;
}

export function computeMoonBasic(date: Date = new Date()): BasicMoonInfo {
  const jd = julianDate(date);
  const d = jd - 2451545.0;
  const g = normDeg(357.529 + 0.98560028 * d) * DEG2RAD;
  const q = normDeg(280.459 + 0.98564736 * d);
  const sunLon = normDeg(q + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g));

  const L = normDeg(218.316 + 13.176396 * d);
  const M = normDeg(134.963 + 13.064993 * d) * DEG2RAD;
  const D = normDeg(L - q) * DEG2RAD;
  const moonLon = normDeg(
    L + 6.289 * Math.sin(M) + 1.274 * Math.sin(2 * D - M) + 0.658 * Math.sin(2 * D) - 0.186 * Math.sin(g)
  );
  const elong = normDeg(moonLon - sunLon);
  const synodic = 29.530588853;
  const age = (elong / 360) * synodic;
  const illum = Math.round(((1 - Math.cos(elong * DEG2RAD)) / 2) * 100);

  let phaseName = 'New Moon';
  let emoji = '🌑';
  if (elong < 9 || elong >= 351) {
    phaseName = 'New Moon';
    emoji = '🌑';
  } else if (elong < 81) {
    phaseName = 'Waxing Crescent';
    emoji = '🌒';
  } else if (elong < 99) {
    phaseName = 'First Quarter';
    emoji = '🌓';
  } else if (elong < 171) {
    phaseName = 'Waxing Gibbous';
    emoji = '🌔';
  } else if (elong < 189) {
    phaseName = 'Full Moon';
    emoji = '🌕';
  } else if (elong < 261) {
    phaseName = 'Waning Gibbous';
    emoji = '🌖';
  } else if (elong < 279) {
    phaseName = 'Last Quarter';
    emoji = '🌗';
  } else {
    phaseName = 'Waning Crescent';
    emoji = '🌘';
  }

  return {
    phaseName,
    emoji,
    illuminationPct: illum,
    ageDays: Math.round(age * 10) / 10,
  };
}

/** Compute Moon phase at ~9:00 PM Central Time (03:00 UTC next day) for any YYYY-MM-DD date */
export function computeMoonForIsoDateBasic(isoDate: string): BasicMoonInfo {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(isoDate.trim());
  if (!m) return computeMoonBasic(new Date());
  const d = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]) + 1, 2, 30, 0));
  return computeMoonBasic(d);
}
