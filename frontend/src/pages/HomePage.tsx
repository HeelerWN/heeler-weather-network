import { Suspense, useEffect, useMemo, useState } from 'react';
import {
  AlertOctagon,
  ArrowRight,
  BellRing,
  ChevronDown,
  ChevronUp,
  Clock,
  Cloud,
  CloudFog,
  CloudLightning,
  CloudRain,
  CloudSnow,
  Droplets,
  Gauge,
  HelpCircle,
  History,
  Moon,
  Radio,
  ShieldAlert,
  ShieldCheck,
  Sun,
  Sunrise,
  Sunset,
  Wind,
} from 'lucide-react';
import { computeMoonBasic, computeMoonForIsoDateBasic } from '../utils/moon';
import { lazyWithRetry } from '../utils/lazyWithRetry';
import type {
  AirQualityResponse,
  AlertItem,
  DailyForecast,
  DomainGeoJson,
  HomeResponse,
  HourlyForecast,
  PrecipOutlook,
  ViewMode,
} from '../types';

const LiveRadarPanel = lazyWithRetry(() =>
  import('../components/LiveRadarPanel').then((m) => ({ default: m.LiveRadarPanel }))
);

interface Props {
  data: HomeResponse;
  liveAlerts?: AlertItem[];
  aqi?: AirQualityResponse | null;
  dark: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint: (lat: number, lon: number) => void;
  onOpenSevereTab: () => void;
  onOpenFreezingFogTab?: () => void;
  onOpenAlertsSignup?: () => void;
}

function formatIntensityType(intensity?: string | null, precipType?: string | null): string {
  const pt = (precipType || '').trim();
  const int = (intensity || '').trim();
  if (!pt || pt.toLowerCase() === 'none') return 'Mostly Dry';
  if (!int || int.toLowerCase() === 'none') return pt;
  if (pt.toLowerCase().startsWith(int.toLowerCase())) return pt;
  return `${int} ${pt}`;
}

function confidenceTierLabel(pct: number): string {
  if (pct >= 75) return 'High Confidence';
  if (pct >= 60) return 'Moderate Confidence';
  return 'Lower Confidence';
}

function precipOutlookBadgeStyle(po: PrecipOutlook): {
  box: string;
  dot: string;
  accent: string;
} {
  const pt = po.precip_type.toLowerCase();
  const int = po.intensity.toLowerCase();
  if (pt.includes('freezing') || pt.includes('ice')) {
    return {
      box: 'bg-fuchsia-500/12 dark:bg-fuchsia-950/35 border-fuchsia-500/35 text-fuchsia-950 dark:text-fuchsia-200',
      dot: 'bg-fuchsia-500',
      accent: 'text-fuchsia-700 dark:text-fuchsia-300',
    };
  }
  if (pt.includes('snow') || pt.includes('sleet') || pt.includes('wintry')) {
    return {
      box: 'bg-sky-500/12 dark:bg-sky-950/40 border-sky-400/35 text-sky-950 dark:text-sky-200',
      dot: 'bg-sky-400',
      accent: 'text-sky-700 dark:text-sky-300',
    };
  }
  if (int === 'severe' || pt.includes('thunder')) {
    return {
      box: 'bg-amber-500/12 dark:bg-amber-950/35 border-amber-500/35 text-amber-950 dark:text-amber-200',
      dot: 'bg-amber-500',
      accent: 'text-amber-700 dark:text-amber-300',
    };
  }
  return {
    box: 'bg-[#2c6e91]/10 dark:bg-[#82b8d9]/12 border-[#2c6e91]/30 dark:border-[#82b8d9]/30 text-[#1d4c66] dark:text-[#cbe3f2]',
    dot: 'bg-[#2c6e91] dark:bg-[#82b8d9]',
    accent: 'text-[#2c6e91] dark:text-[#82b8d9]',
  };
}

function derivePrecipOutlookFallback(
  hourly: HourlyForecast[],
  today: DailyForecast
): PrecipOutlook | null {
  if (!hourly.length) return null;
  const near = hourly.slice(0, 18);
  const maxPop = near.reduce((m, h) => Math.max(m, h.precip_chance_pct || 0), 0);
  if (maxPop < 20 && today.precip_chance_pct < 20) return null;
  const onset = maxPop >= 50 ? 30 : 20;
  const endT = maxPop >= 50 ? 25 : 15;
  const startIdx = near.findIndex(
    (h) => h.precip_chance_pct >= onset && h.precip_type && h.precip_type !== 'None'
  );
  if (startIdx < 0) return null;
  let endIdx = startIdx;
  for (let i = startIdx + 1; i < hourly.length; i++) {
    if (hourly[i].precip_chance_pct >= endT && hourly[i].precip_type !== 'None') {
      endIdx = i;
    } else {
      break;
    }
  }
  const win = hourly.slice(startIdx, endIdx + 1);
  const rank = (s: string) =>
    s === 'Severe' ? 4 : s === 'Heavy' ? 3 : s === 'Moderate' ? 2 : s === 'Light' ? 1 : 0;
  const hasStorm = win.some((h) => h.icon === 'storm' || /thunder/i.test(h.condition));
  let maxR = win.reduce((m, h) => Math.max(m, rank(h.precip_severity)), 1);
  if (maxR >= 4 && !hasStorm) maxR = 3;
  const intensity = maxR === 4 ? 'Severe' : maxR === 3 ? 'Heavy' : maxR === 2 ? 'Moderate' : 'Light';
  const ptype =
    win.find((h) => /freezing/i.test(h.precip_type))?.precip_type ||
    win.find((h) => /sleet|mix/i.test(h.precip_type))?.precip_type ||
    win.find((h) => /snow/i.test(h.precip_type))?.precip_type ||
    (hasStorm ? 'Thunderstorms' : win[0].precip_type || today.precip_type || 'Rain');
  const isOngoing = startIdx === 0;
  const startIso = hourly[startIdx].time_iso || '';
  const isNextDay = Boolean(today.date && startIso && !startIso.startsWith(today.date));
  const startHrMatch = startIso.match(/T(\d{2}):/);
  const startHrNum = startHrMatch ? Number(startHrMatch[1]) : 12;
  const arrivalSuffix = isNextDay && startHrNum >= 6 ? ' tomorrow' : '';
  const arrivalTimeText = `${hourly[startIdx].hour_label}${arrivalSuffix}`;
  const arrivalLabel = isOngoing ? 'Ongoing now' : `Around ${arrivalTimeText}`;
  const endLabel = endIdx + 1 < hourly.length ? hourly[endIdx + 1].hour_label : null;
  const kind = formatIntensityType(intensity, ptype);
  const summaryLine = isOngoing
    ? endLabel
      ? `${kind} · Ongoing now (ends ~${endLabel})`
      : `${kind} · Ongoing now`
    : endLabel
    ? `${kind} · Arrives ~${arrivalTimeText} (ends ~${endLabel})`
    : `${kind} · Arrives ~${arrivalTimeText}`;
  return {
    precip_type: ptype,
    intensity,
    arrival_label: arrivalLabel,
    end_label: endLabel,
    is_ongoing: isOngoing,
    peak_chance_pct: Math.max(maxPop, today.precip_chance_pct),
    summary_line: summaryLine,
  };
}

export function WeatherGlyph({ icon, className = 'w-5 h-5' }: { icon: string; className?: string }) {
  switch (icon) {
    case 'clear':
      return <Sun className={`${className} text-[#e5a852]`} />;
    case 'clear-night':
      return <Moon className={`${className} text-[#82b8d9]`} />;
    case 'partly-cloudy':
      return <Cloud className={`${className} text-[#82b8d9]`} />;
    case 'cloudy':
      return <Cloud className={`${className} text-stone-400`} />;
    case 'fog':
      return <CloudFog className={`${className} text-stone-300`} />;
    case 'rain':
      return <CloudRain className={`${className} text-[#5b9ac0]`} />;
    case 'snow':
    case 'ice':
      return <CloudSnow className={`${className} text-[#9ec5e6]`} />;
    case 'storm':
      return <CloudLightning className={`${className} text-[#e5a852]`} />;
    default:
      return <Cloud className={`${className} text-[#82b8d9]`} />;
  }
}

function parseClockMinutes(label?: string | null): number | null {
  if (!label) return null;
  const m = label.trim().match(/^(\d{1,2}):(\d{2})\s*(AM|PM)$/i);
  if (!m) return null;
  let hr = Number(m[1]) % 12;
  const min = Number(m[2]);
  if (m[3].toUpperCase() === 'PM') hr += 12;
  return hr * 60 + min;
}

function getCentralMinutesOfDay(now: Date): number {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
    }).formatToParts(now);
    const hr = Number(parts.find((p) => p.type === 'hour')?.value ?? 12) % 24;
    const min = Number(parts.find((p) => p.type === 'minute')?.value ?? 0);
    return hr * 60 + min;
  } catch {
    return now.getHours() * 60 + now.getMinutes();
  }
}

function deriveCurrentHeroIcon(
  condition: string,
  fallbackIcon: string,
  now: Date,
  sunrise?: string | null,
  sunset?: string | null
): string {
  const c = (condition || '').toLowerCase();
  const nowMin = getCentralMinutesOfDay(now);
  const riseMin = parseClockMinutes(sunrise) ?? 7 * 60;
  const setMin = parseClockMinutes(sunset) ?? 19 * 60;
  const isNight = nowMin < riseMin || nowMin >= setMin;

  if (c.includes('thunder') || c.includes('t-storm') || c.includes('storm') || c.includes('lightning')) return 'storm';
  if (c.includes('freezing fog')) return 'fog';
  if (c.includes('freezing') || c.includes('ice') || c.includes('sleet')) return 'ice';
  if (c.includes('snow') || c.includes('flurr')) return 'snow';
  if (c.includes('rain') || c.includes('shower') || c.includes('drizzle')) return 'rain';
  if (c.includes('fog') || c.includes('mist') || c.includes('haze')) return 'fog';
  if (c.includes('overcast') || c.includes('mostly cloudy') || c === 'cloudy') return 'cloudy';
  if (c.includes('partly') || c.includes('scattered')) return 'partly-cloudy';
  if (c.includes('clear') || c.includes('fair') || c.includes('sunny')) {
    return isNight ? 'clear-night' : 'clear';
  }
  if (fallbackIcon === 'clear' && isNight) return 'clear-night';
  return fallbackIcon;
}

function formatObservedAge(observedAt?: string | null, nowMs: number = Date.now()): string | null {
  if (!observedAt) return null;
  const ms = Date.parse(observedAt);
  if (Number.isNaN(ms)) return null;
  const diffMin = Math.round((nowMs - ms) / 60_000);
  if (diffMin < 2) return 'just now';
  if (diffMin < 90) return `${diffMin}m ago`;
  const hrs = Math.round(diffMin / 60);
  return hrs <= 24 ? `${hrs}h ago` : null;
}

const STATE_NAMES: Record<string, string> = {
  AR: 'Arkansas',
  MO: 'Missouri',
  TN: 'Tennessee',
  MS: 'Mississippi',
  LA: 'Louisiana',
  TX: 'Texas',
  OK: 'Oklahoma',
};

function atmosphericWash(icon: string, dark: boolean): string {
  if (dark) {
    switch (icon) {
      case 'clear':
        return 'linear-gradient(135deg, rgba(229,164,76,0.12) 0%, rgba(28,30,34,0.0) 55%)';
      case 'rain':
      case 'storm':
        return 'linear-gradient(135deg, rgba(91,154,192,0.14) 0%, rgba(28,30,34,0.0) 58%)';
      case 'snow':
      case 'ice':
        return 'linear-gradient(135deg, rgba(165,190,218,0.13) 0%, rgba(28,30,34,0.0) 58%)';
      default:
        return 'linear-gradient(135deg, rgba(148,163,184,0.10) 0%, rgba(28,30,34,0.0) 55%)';
    }
  }
  switch (icon) {
    case 'clear':
      return 'linear-gradient(135deg, rgba(229,164,76,0.16) 0%, rgba(255,255,255,0.0) 58%)';
    case 'rain':
    case 'storm':
      return 'linear-gradient(135deg, rgba(91,154,192,0.15) 0%, rgba(255,255,255,0.0) 58%)';
    case 'snow':
    case 'ice':
      return 'linear-gradient(135deg, rgba(148,175,205,0.16) 0%, rgba(255,255,255,0.0) 58%)';
    default:
      return 'linear-gradient(135deg, rgba(186,178,164,0.16) 0%, rgba(255,255,255,0.0) 55%)';
  }
}

function uvIndexCategory(uv: number): { label: string; cls: string } {
  if (uv >= 11) return { label: 'Extreme (11+)', cls: 'text-purple-600 dark:text-purple-300' };
  if (uv >= 8) return { label: 'Very High (8–10)', cls: 'text-[#b84339] dark:text-[#f08b81]' };
  if (uv >= 6) return { label: 'High (6–7)', cls: 'text-[#b36b24] dark:text-[#e5a852]' };
  if (uv >= 3) return { label: 'Moderate (3–5)', cls: 'text-[#9e6424] dark:text-[#e2b472]' };
  return { label: 'Low (0–2)', cls: 'text-[#3c7a57] dark:text-[#78c096]' };
}

function spcCategoryBadge(cat: string): { label: string; cls: string } {
  switch ((cat || '').toUpperCase()) {
    case 'HIGH':
      return { label: 'SPC 5/5 · High', cls: 'bg-fuchsia-500/20 text-fuchsia-700 dark:text-fuchsia-300 border-fuchsia-500/40' };
    case 'MDT':
      return { label: 'SPC 4/5 · Moderate', cls: 'bg-rose-500/20 text-rose-700 dark:text-rose-300 border-rose-500/40' };
    case 'ENH':
      return { label: 'SPC 3/5 · Enhanced', cls: 'bg-orange-500/20 text-orange-700 dark:text-orange-300 border-orange-500/40' };
    case 'SLGT':
      return { label: 'SPC 2/5 · Slight', cls: 'bg-amber-500/20 text-amber-800 dark:text-amber-300 border-amber-500/40' };
    case 'MRGL':
      return { label: 'SPC 1/5 · Marginal', cls: 'bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 border-emerald-500/40' };
    case 'TSTM':
      return { label: 'SPC General Thunder', cls: 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/35' };
    case 'UNAVAILABLE':
      return { label: 'SPC Unavailable · Backup Active', cls: 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/40' };
    default:
      return { label: 'SPC 0/5 · None', cls: 'bg-stone-500/10 text-stone-600 dark:text-stone-400 border-stone-500/25' };
  }
}

function dewpointComfort(dewF: number): { label: string; cls: string } {
  if (dewF >= 75) {
    return {
      label: 'Tropical · Extreme Fuel',
      cls: 'text-[#b84339] dark:text-[#f08b81]',
    };
  }
  if (dewF >= 70) {
    return {
      label: 'Oppressive · High Storm Fuel',
      cls: 'text-[#b36b24] dark:text-[#e5a852]',
    };
  }
  if (dewF >= 65) {
    return {
      label: 'Humid · Storm Fuel',
      cls: 'text-[#9e6424] dark:text-[#e2b472]',
    };
  }
  if (dewF >= 60) {
    return {
      label: 'Sticky',
      cls: 'text-[#787166] dark:text-[#b4afa5]',
    };
  }
  if (dewF >= 55) {
    return {
      label: 'Comfortable',
      cls: 'text-[#2c6e91] dark:text-[#82b8d9]',
    };
  }
  return {
    label: 'Crisp & Dry',
    cls: 'text-[#3c7a57] dark:text-[#78c096]',
  };
}

function getCentralCurrentHourUtcMs(now: Date): number {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      hour12: false,
    }).formatToParts(now);
    const get = (type: string) => Number(parts.find((p) => p.type === type)?.value ?? 0);
    const yr = get('year');
    const mo = get('month');
    const dy = get('day');
    const hr = get('hour') % 24;
    if (yr > 2000 && mo >= 1 && dy >= 1) {
      return Date.UTC(yr, mo - 1, dy, hr);
    }
  } catch {
    // Fallback below if Intl timeZone is unavailable
  }
  return Date.UTC(now.getFullYear(), now.getMonth(), now.getDate(), now.getHours());
}

/**
 * Returns true once an hourly forecast block's 1-hour window has completed.
 * Example: at 12:42 PM CST, 11:00 AM (11:00–11:59) is completed and removed,
 * while 12:00 PM (12:00–12:59) remains visible until 1:00 PM CST.
 */
function isHourBlockCompleted(timeIso: string, now: Date, centralNowHourUtcMs: number): boolean {
  if (!timeIso) return false;
  // Explicit timezone offset / Z (e.g., direct NWS failover timestamps)
  if (/(?:Z|[+-]\d{2}:\d{2})$/i.test(timeIso)) {
    const startMs = Date.parse(timeIso);
    if (!Number.isNaN(startMs)) {
      return now.getTime() >= startMs + 3_600_000;
    }
  }
  // Naive Arkansas Central Time ISO (e.g., "2026-12-18T12:00")
  const m = timeIso.match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2})/);
  if (m) {
    const blockUtcMs = Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]));
    return blockUtcMs < centralNowHourUtcMs;
  }
  return false;
}

function intensityLabel(level: number): { text: string; cls: string } {
  switch (level) {
    case 5:
      return {
        text: 'High (5/5)',
        cls: 'bg-fuchsia-500/15 text-fuchsia-700 dark:text-fuchsia-300 border-fuchsia-500/40',
      };
    case 4:
      return {
        text: 'Moderate (4/5)',
        cls: 'bg-[#b84339]/15 text-[#9f2e25] dark:text-[#f08b81] border-[#b84339]/35',
      };
    case 3:
      return {
        text: 'Enhanced (3/5)',
        cls: 'bg-[#c97e35]/15 text-[#9a5718] dark:text-[#e5a852] border-[#c97e35]/35',
      };
    case 2:
      return {
        text: 'Slight (2/5)',
        cls: 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35',
      };
    case 1:
      return {
        text: 'Marginal (1/5)',
        cls: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35',
      };
    default:
      return {
        text: 'Quiet (0/5)',
        cls: 'bg-stone-500/10 text-stone-600 dark:text-stone-400 border-stone-500/20',
      };
  }
}

export function HomePage({
  data,
  liveAlerts,
  aqi,
  dark,
  viewMode,
  domainGeo,
  onSelectPoint,
  onOpenSevereTab,
  onOpenFreezingFogTab,
  onOpenAlertsSignup,
}: Props) {
  const {
    location,
    meta,
    current,
    today,
    hourly,
    weekly,
    severe_summary,
    ai_briefing,
    model_weights,
    on_this_day,
  } = data;

  const [showModelBlend, setShowModelBlend] = useState(false);
  const [showMoreHistory, setShowMoreHistory] = useState(false);
  const [showAllHours, setShowAllHours] = useState(false);
  const [showPopTip, setShowPopTip] = useState(false);
  const [showObsTip, setShowObsTip] = useState(false);
  const [showHeatTip, setShowHeatTip] = useState(false);
  const [showAqiTip, setShowAqiTip] = useState(false);
  const [showFzfgTip, setShowFzfgTip] = useState(false);
  const [nowDate, setNowDate] = useState(() => new Date());

  const moonNow = useMemo(() => computeMoonBasic(nowDate), [nowDate]);

  useEffect(() => {
    const tickNow = () => {
      if (typeof document === 'undefined' || !document.hidden) {
        setNowDate(new Date());
      }
    };
    const id = window.setInterval(tickNow, 15_000);
    document.addEventListener('visibilitychange', tickNow);
    window.addEventListener('pageshow', tickNow);
    window.addEventListener('focus', tickNow);
    return () => {
      window.clearInterval(id);
      document.removeEventListener('visibilitychange', tickNow);
      window.removeEventListener('pageshow', tickNow);
      window.removeEventListener('focus', tickNow);
    };
  }, []);

  const currentTimeStr = useMemo(() => {
    try {
      return new Intl.DateTimeFormat('en-US', {
        timeZone: 'America/Chicago',
        hour: 'numeric',
        minute: '2-digit',
        timeZoneName: 'short',
      }).format(nowDate);
    } catch {
      return nowDate.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
    }
  }, [nowDate]);

  const currentDateStr = useMemo(() => {
    try {
      return new Intl.DateTimeFormat('en-US', {
        timeZone: 'America/Chicago',
        weekday: 'short',
        month: 'short',
        day: 'numeric',
      }).format(nowDate);
    } catch {
      return '';
    }
  }, [nowDate]);

  const isFailover = meta.source_mode === 'nws_failover';
  const isPhone = viewMode === 'phone';
  const isTablet = viewMode === 'tablet';
  const isDesktop = viewMode === 'desktop';
  const stateFull = STATE_NAMES[location.state] ?? location.state;
  const countySuffix = (location.state || '').toUpperCase() === 'LA' ? 'Parish' : 'County';
  const heroIcon = useMemo(
    () => deriveCurrentHeroIcon(current.condition, today.icon, nowDate, today.sunrise, today.sunset),
    [current.condition, today.icon, nowDate, today.sunrise, today.sunset]
  );
  const observedAgeLabel = useMemo(
    () => formatObservedAge(current.observed_at, nowDate.getTime()),
    [current.observed_at, nowDate]
  );
  const obsLeadingCode = (current.observation_station || '').trim().split(/\s+/)[0] || '';
  const isFaaIcaoStation = /^K[A-Z0-9]{3}$/i.test(obsLeadingCode);

  const weekEnvelope = useMemo(() => {
    if (!weekly.length) return { min: 30, max: 80, span: 50 };
    const min = Math.min(...weekly.map((d) => d.low_min_f));
    const max = Math.max(...weekly.map((d) => d.high_max_f));
    return { min, max, span: Math.max(10, max - min) };
  }, [weekly]);

  const upcomingHourly = useMemo(() => {
    const centralNowHourUtcMs = getCentralCurrentHourUtcMs(nowDate);
    const active = hourly.filter((h) => !isHourBlockCompleted(h.time_iso, nowDate, centralNowHourUtcMs));
    return active.length > 0 ? active : hourly;
  }, [hourly, nowDate]);

  const visibleHourly = useMemo(
    () => (showAllHours ? upcomingHourly : upcomingHourly.slice(0, 6)),
    [upcomingHourly, showAllHours]
  );

  const hasActiveEhf =
    current.ehf_c2 != null &&
    current.ehf_c2 > 0 &&
    Boolean(current.ehf_label) &&
    !/^(none|normal|low)$/i.test(current.ehf_label!.trim());

  const peakHeatRisk7d = useMemo(() => {
    const days = current.heat_risk_7d ?? [];
    let best: { date: string; level: number; label: string } | null = null;
    for (const d of days) {
      if (d.level >= 2 && (!best || d.level > best.level)) {
        best = d;
      }
    }
    return best;
  }, [current.heat_risk_7d]);

  const showHeatStressPill =
    (current.heat_risk_level != null && current.heat_risk_level >= 2) ||
    (current.wbgt_f != null && current.wbgt_f >= 80) ||
    hasActiveEhf;

  const curFzPct = current.freezing_fog_pct ?? 0;
  const dayFzPct = today.freezing_fog_pct ?? 0;
  const peakFzfgPct = Math.max(curFzPct, dayFzPct);
  const showFzfgPill = peakFzfgPct >= 20;
  const fzfgLabelText =
    (curFzPct >= dayFzPct ? current.freezing_fog_label : today.freezing_fog_label) ??
    today.freezing_fog_label ??
    current.freezing_fog_label ??
    (peakFzfgPct >= 65 ? 'Dense Freezing Fog' : peakFzfgPct >= 40 ? 'Freezing Fog Likely' : 'Patchy Freezing Fog');
  const fzfgMinVis =
    today.min_visibility_mi != null && current.visibility_mi != null
      ? Math.min(today.min_visibility_mi, current.visibility_mi)
      : today.min_visibility_mi ?? current.visibility_mi ?? null;

  const heatRiskColor = (lv?: number | null) => {
    if (lv === 4) return '#d946ef';
    if (lv === 3) return '#ef4444';
    if (lv === 2) return '#f97316';
    if (lv === 1) return '#eab308';
    return '#22c55e';
  };

  const pressureTrendMeta = (trend?: string | null) => {
    const t = (trend ?? '').toLowerCase();
    if (t === 'rising') {
      return { arrow: '↗', label: 'Rising', cls: 'text-[#3c7a57] dark:text-[#78c096]' };
    }
    if (t === 'falling') {
      return { arrow: '↘', label: 'Falling', cls: 'text-[#b36b24] dark:text-[#e5a852]' };
    }
    return { arrow: '→', label: 'Steady', cls: 'text-[#6d665b] dark:text-[#98938a]' };
  };

  const showNocturnalTornadoCallout = useMemo(() => {
    const activeAlertsList = liveAlerts ?? data.alerts ?? [];
    const hasTornAlert = activeAlertsList.some(
      (a) => a.local_match && a.event.toLowerCase().includes('tornado')
    );
    const hasTornRisk = severe_summary.tornado_prob_pct >= 5 || hasTornAlert;
    if (!hasTornRisk) return false;
    let hrCentral = nowDate.getHours();
    try {
      hrCentral = Number(
        new Intl.DateTimeFormat('en-US', {
          timeZone: 'America/Chicago',
          hour: 'numeric',
          hour12: false,
        }).format(nowDate)
      );
    } catch {
      // Fallback to local clock if IANA timezone database is unavailable
    }
    const isDarkNow = hrCentral >= 18 || hrCentral <= 6;
    const winTxt = `${severe_summary.arrival_window ?? ''} ${severe_summary.end_window ?? ''}`.toUpperCase();
    const nightWin = /\b(7|8|9|10|11)(?::\d{2})?\s*PM\b|\b(12|1|2|3|4|5|6)(?::\d{2})?\s*AM\b/.test(winTxt);
    return isDarkNow || nightWin;
  }, [liveAlerts, data.alerts, severe_summary, nowDate]);

  return (
    <div className={isPhone ? 'space-y-5' : 'space-y-7'}>
      {showNocturnalTornadoCallout && (
        <div className="rounded-xl border-2 border-purple-500/60 bg-purple-950/15 dark:bg-purple-950/45 px-4 py-3 flex items-start gap-3 text-xs sm:text-sm text-purple-950 dark:text-purple-100">
          <Moon className="w-5 h-5 text-purple-500 dark:text-purple-300 shrink-0 mt-0.5" />
          <div>
            <p className="font-bold">Overnight / After-Dark Tornado Readiness ({location.name})</p>
            <p className="text-xs opacity-90 mt-0.5 leading-relaxed">
              After-dark Arkansas tornadoes are often rain-wrapped and invisible. Do not wait to see or hear a storm —
              keep a NOAA Weather Radio or phone lock-screen alerts loud enough to wake you, and plan your lowest-floor
              interior shelter before going to sleep.
            </p>
          </div>
        </div>
      )}
      {isFailover && (
        <div className="rounded-xl border border-[#c97e35]/40 bg-[#c97e35]/10 px-4 py-3 flex items-start gap-3 text-sm text-[#7a4b19] dark:text-[#f0c78a]">
          <AlertOctagon className="w-5 h-5 text-[#c97e35] shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Showing Official National Weather Service Backup Forecast</p>
            <p className="text-xs opacity-90 mt-0.5">
              {meta.fallback_reason ||
                'Our live forecast engine is reconnecting, so official National Weather Service guidance is shown automatically.'}
            </p>
          </div>
        </div>
      )}

      {/* 1. Warm Editorial Weather Hero Card */}
      <section
        style={{ backgroundImage: atmosphericWash(heroIcon, dark) }}
        className="rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] shadow-sm overflow-hidden"
      >
        <div
          className={`${isPhone ? 'p-4' : 'p-6 sm:p-7'} grid ${
            isDesktop ? 'grid-cols-1 lg:grid-cols-12 gap-8' : 'grid-cols-1 gap-6'
          }`}
        >
          {/* Left: Location, Current Temp, High/Low Range & Natural Weather Facts */}
          <div className={`${isDesktop ? 'lg:col-span-7' : ''} flex flex-col justify-between`}>
            <div>
              <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#6d665b] dark:text-[#98938a]">
                {/\b(county|parish)$/i.test(location.county) ? location.county : `${location.county} ${countySuffix}`} · {location.region}
              </p>
              <div className="mt-1 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
                <h1
                  className={`font-editorial ${
                    isPhone ? 'text-3xl' : 'text-4xl'
                  } font-semibold tracking-tight text-[#1f1d1a] dark:text-[#f5f2eb]`}
                >
                  {location.name}, {stateFull}
                </h1>
                <div className="inline-flex items-center gap-1.5 text-right shrink-0">
                  <Clock className="w-3.5 h-3.5 text-[#787166] dark:text-[#98938a]" />
                  <span className="font-mono text-sm sm:text-base font-semibold text-[#2c2925] dark:text-[#e6e2da]">
                    {currentTimeStr}
                  </span>
                  {currentDateStr && !isPhone && (
                    <span className="text-xs text-[#787166] dark:text-[#98938a]">· {currentDateStr}</span>
                  )}
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-x-6 gap-y-3">
                <div className="flex items-center gap-3.5">
                  <WeatherGlyph icon={heroIcon} className={isPhone ? 'w-11 h-11' : 'w-12 h-12'} />
                  <span
                    className={`font-editorial ${
                      isPhone ? 'text-6xl' : 'text-7xl'
                    } font-medium leading-none tracking-tight text-[#1f1d1a] dark:text-[#f8f5ef]`}
                  >
                    {Math.round(current.temp_f)}°
                  </span>
                </div>

                <div className="space-y-1">
                  <p className="text-base sm:text-lg font-medium text-[#2c2925] dark:text-[#e6e2da]">
                    {current.condition}
                    <span className="text-[#787166] dark:text-[#9a958c] font-normal">
                      {' '}
                      · Feels like {Math.round(current.feels_like_f)}°
                    </span>
                  </p>
                  <p className="text-sm text-[#5e584e] dark:text-[#b4afa5]">
                    High{' '}
                    <strong className="font-semibold text-[#b36b24] dark:text-[#e5a852]">
                      {today.high_min_f}–{today.high_max_f}°
                    </strong>
                    <span className="mx-2 opacity-40">·</span>
                    Low{' '}
                    <strong className="font-semibold text-[#2c6e91] dark:text-[#82b8d9]">
                      {today.low_min_f}–{today.low_max_f}°
                    </strong>
                  </p>
                  {(today.sunrise || today.sunset) && (
                    <div className="space-y-0.5">
                      <p className="text-xs text-[#6d665b] dark:text-[#a6a095] flex flex-wrap items-center gap-x-3 gap-y-0.5">
                        {today.sunrise && (
                          <span className="inline-flex items-center gap-1">
                            <Sunrise className="w-3.5 h-3.5 text-[#d4923f]" />
                            Sunrise <strong className="font-semibold text-[#2c2925] dark:text-[#e6e2da]">{today.sunrise}</strong>
                          </span>
                        )}
                        {today.sunset && (
                          <span className="inline-flex items-center gap-1">
                            <Sunset className="w-3.5 h-3.5 text-[#c96e35]" />
                            Sunset <strong className="font-semibold text-[#2c2925] dark:text-[#e6e2da]">{today.sunset}</strong>
                          </span>
                        )}
                      </p>
                    </div>
                  )}
                  <p className="text-xs text-[#6d665b] dark:text-[#a6a095] flex flex-wrap items-center gap-x-2 gap-y-0.5 pt-0.5">
                    <span className="inline-flex items-center gap-1">
                      <span aria-hidden="true" className="text-[13px] leading-none">{moonNow.emoji}</span>
                      Moon{' '}
                      <strong className="font-semibold text-[#2c2925] dark:text-[#e6e2da]">
                        {moonNow.phaseName}
                      </strong>
                      <span className="opacity-75">({moonNow.illuminationPct}% lit)</span>
                    </span>
                  </p>
                  {current.observation_station && (
                    <div className="pt-0.5">
                      <button
                        type="button"
                        onClick={() => setShowObsTip((v) => !v)}
                        title="Live ground-truth sensor sources informing current temperature & conditions. Select for quality-control details."
                        className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#6d665b] dark:text-[#a6a095] hover:text-[#2c6e91] dark:hover:text-[#82b8d9] transition cursor-pointer text-left"
                      >
                        {current.observation_station.includes('(QC)') ? (
                          <ShieldCheck className="w-3.5 h-3.5 text-[#3c7a57] dark:text-[#78c096] shrink-0" />
                        ) : (
                          <Radio className="w-3.5 h-3.5 text-[#2c6e91] dark:text-[#82b8d9] shrink-0" />
                        )}
                        <span>
                          Live:{' '}
                          <span className="font-mono text-[10.5px] font-semibold text-[#2c2925] dark:text-[#e6e2da]">
                            {current.observation_station}
                          </span>
                          {observedAgeLabel && (
                            <span className="opacity-75"> · {observedAgeLabel}</span>
                          )}
                        </span>
                      </button>
                      {showObsTip && (
                        <div className="mt-1.5 max-w-md p-2.5 rounded-xl border border-[#e2dcd0] dark:border-[#393d46] bg-[#faf7f2] dark:bg-[#17191d] text-[11px] leading-relaxed text-[#4f4a42] dark:text-[#c7c2b8] shadow-sm">
                          <strong className="text-[#1f1d1a] dark:text-[#f2efe8]">How we verify live temperature:</strong>{' '}
                          Official airport weather stations always carry the most weight (and 100% of wind readings). Away from an airport, we blend nearby verified research and local Arkansas stations marked <span className="font-mono">(QC)</span> only after they pass automatic accuracy checks.
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {(today.special_events.length > 0 || aqi || showHeatStressPill || showFzfgPill) && (
                <div className="mt-4 space-y-2">
                  <div className="flex flex-wrap items-center gap-2">
                    {showFzfgPill && (
                      <button
                        type="button"
                        onClick={() => setShowFzfgTip((v) => !v)}
                        title="Tap for Freezing Fog, visibility & icy bridge details"
                        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-cyan-500/15 dark:bg-cyan-950/50 text-cyan-900 dark:text-cyan-200 border border-cyan-500/45 cursor-pointer"
                      >
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{
                            backgroundColor:
                              peakFzfgPct >= 70 ? '#f43f5e' : peakFzfgPct >= 45 ? '#818cf8' : '#38bdf8',
                          }}
                        />
                        {fzfgLabelText} {peakFzfgPct}%
                        {fzfgMinVis != null && fzfgMinVis < 5 && (
                          <span className="font-mono text-[10.5px] opacity-90">
                            · Vis {fzfgMinVis < 1 ? fzfgMinVis.toFixed(2) : fzfgMinVis.toFixed(1)} mi
                          </span>
                        )}
                      </button>
                    )}
                    {showHeatStressPill && (
                      <button
                        type="button"
                        onClick={() => setShowHeatTip((v) => !v)}
                        title="Tap for details on HeatRisk and Direct-Sun Heat (WBGT)"
                        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-500/15 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200 border border-amber-500/40 cursor-pointer"
                      >
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ backgroundColor: heatRiskColor(current.heat_risk_level) }}
                        />
                        {current.heat_risk_level != null && current.heat_risk_level >= 1
                          ? `HeatRisk ${current.heat_risk_level}/4 (${current.heat_risk_label ?? 'Elevated'})`
                          : 'Direct-Sun Heat Stress'}
                        {current.wbgt_f != null && (
                          <span className="font-mono text-[10.5px] opacity-90">
                            · Sun Heat {Math.round(current.wbgt_f)}°F
                          </span>
                        )}
                        {hasActiveEhf && current.ehf_label && (
                          <span className="font-mono text-[10.5px] opacity-90">
                            · {current.ehf_label}
                          </span>
                        )}
                      </button>
                    )}
                    {aqi && (
                      <button
                        type="button"
                        onClick={() => setShowAqiTip((v) => !v)}
                        title="Tap for Air Quality & smoke details"
                        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-[#f3ece0] dark:bg-[#25282e] text-[#2c2925] dark:text-[#e6e2da] border border-[#e5d8c3] dark:border-[#393d46] cursor-pointer"
                      >
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ backgroundColor: aqi.color }}
                        />
                        Air Quality {aqi.us_aqi} · {aqi.category}
                      </button>
                    )}
                    {today.special_events
                      .filter((ev) => !(showFzfgPill && /freezing fog/i.test(ev)))
                      .map((ev) => (
                      <span
                        key={ev}
                        className="px-2.5 py-1 rounded-full text-xs font-medium bg-[#f3ece0] dark:bg-[#272a30] text-[#8a5520] dark:text-[#e2b472] border border-[#e5d8c3] dark:border-[#393d46]"
                      >
                        {ev}
                      </span>
                    ))}
                  </div>
                  {showFzfgTip && showFzfgPill && (
                    <div className="max-w-md p-2.5 rounded-xl border border-cyan-500/40 bg-[#faf7f2] dark:bg-[#17191d] text-[11px] leading-relaxed text-[#4f4a42] dark:text-[#c7c2b8] space-y-1.5">
                      <div>
                        <strong className="text-[#1f1d1a] dark:text-[#f2efe8]">
                          {fzfgLabelText} ({peakFzfgPct}%):
                        </strong>{' '}
                        Supercooled fog droplets can freeze on elevated bridges, overpasses, and river-valley roads even when radar is dry.
                        {fzfgMinVis != null && fzfgMinVis < 10
                          ? ` Lowest modeled/observed visibility near ${fzfgMinVis < 1 ? fzfgMinVis.toFixed(2) : fzfgMinVis.toFixed(1)} mi.`
                          : ''}
                      </div>
                      {onOpenFreezingFogTab && (
                        <button
                          type="button"
                          onClick={onOpenFreezingFogTab}
                          className="inline-flex items-center gap-1 text-[11px] font-semibold text-cyan-700 dark:text-cyan-300 hover:underline cursor-pointer"
                        >
                          Open Statewide Freezing Fog &amp; Visibility Maps →
                        </button>
                      )}
                    </div>
                  )}
                  {showHeatTip && showHeatStressPill && (
                    <div className="max-w-md p-2.5 rounded-xl border border-amber-500/35 bg-[#faf7f2] dark:bg-[#17191d] text-[11px] leading-relaxed text-[#4f4a42] dark:text-[#c7c2b8]">
                      <strong className="text-[#1f1d1a] dark:text-[#f2efe8]">HeatRisk, Direct-Sun WBGT &amp; Heatwave (EHF):</strong>{' '}
                      NWS HeatRisk (0–4) rates heat danger for Arkansas including overnight cooling. Sun Heat (physical Liljegren WBGT{current.wbgt_f != null ? ` ${Math.round(current.wbgt_f)}°F` : ''}) measures heat stress working or playing in direct sunlight—unlike shaded Heat Index.
                      {hasActiveEhf && current.ehf_label
                        ? ` Excess Heat Factor (EHF) flags ${current.ehf_label} multi-day heatwave load relative to recent 30-day Arkansas acclimatization.`
                        : ''}
                      {peakHeatRisk7d
                        ? ` 7-day peak HeatRisk reaches Level ${peakHeatRisk7d.level}/4 (${peakHeatRisk7d.label}) on ${peakHeatRisk7d.date}.`
                        : ''}
                    </div>
                  )}
                  {showAqiTip && aqi && (
                    <div className="max-w-md p-2.5 rounded-xl border border-[#e2dcd0] dark:border-[#393d46] bg-[#faf7f2] dark:bg-[#17191d] text-[11px] leading-relaxed text-[#4f4a42] dark:text-[#c7c2b8]">
                      <strong className="text-[#1f1d1a] dark:text-[#f2efe8]">Air Quality ({aqi.us_aqi} · {aqi.category}):</strong>{' '}
                      {aqi.health_note}
                      {aqi.pm2_5 != null ? ` Fine smoke/particles (PM2.5): ${aqi.pm2_5} µg/m³.` : ''}
                    </div>
                  )}
                </div>
              )}
            </div>

            <div
              className={`mt-6 pt-5 border-t border-[#e8e2d6] dark:border-[#2b2e35] grid ${
                isPhone ? 'grid-cols-2 gap-4' : 'grid-cols-2 sm:grid-cols-5 gap-4'
              }`}
            >
              <div className="relative">
                <div className="flex items-center gap-1">
                  <p className="text-[11px] uppercase tracking-wider text-[#787166] dark:text-[#8f8a82] font-medium">
                    Precipitation
                  </p>
                  <button
                    type="button"
                    onClick={() => setShowPopTip((v) => !v)}
                    aria-label="What does precipitation percentage mean?"
                    title="What does precipitation percentage (PoP) mean?"
                    className="text-[#787166] dark:text-[#8f8a82] hover:text-[#2c6e91] dark:hover:text-[#82b8d9] transition cursor-pointer"
                  >
                    <HelpCircle className="w-3.5 h-3.5" />
                  </button>
                </div>
                <p className="text-lg font-semibold text-[#2c6e91] dark:text-[#82b8d9] mt-0.5">
                  {today.precip_chance_pct}%
                </p>
                {(() => {
                  const po = data.precip_outlook ?? derivePrecipOutlookFallback(upcomingHourly, today);
                  if (po) {
                    const kind = formatIntensityType(po.intensity, po.precip_type);
                    const arrShort = po.is_ongoing
                      ? 'Ongoing now'
                      : `Arrives ${po.arrival_label.replace(/^Around /i, '~')}`;
                    return (
                      <div
                        className="space-y-0.5"
                        title={po.summary_line}
                      >
                        <p className="text-xs font-semibold text-[#1f1d1a] dark:text-[#f2efe8] leading-snug">
                          {kind}
                        </p>
                        <p className="text-[11px] font-medium text-[#2c6e91] dark:text-[#82b8d9] leading-snug">
                          {arrShort}
                          {!po.is_ongoing &&
                          po.arrival_t10 &&
                          po.arrival_t90 &&
                          po.arrival_t10 !== po.arrival_t90
                            ? ` (${po.arrival_t10}–${po.arrival_t90})`
                            : ''}
                          {po.end_label ? ` · Ends ~${po.end_label}` : ''}
                        </p>
                      </div>
                    );
                  }
                  return (
                    <p className="text-xs text-[#6d665b] dark:text-[#98938a]">
                      {today.precip_type !== 'None'
                        ? formatIntensityType(today.precip_intensity, today.precip_type)
                        : 'Mostly Dry'}
                    </p>
                  );
                })()}
                {today.csgd_rainfall && today.csgd_rainfall.p_10_pct >= 10 && (
                  <p
                    className="mt-1 text-[10.5px] font-mono text-[#5e584e] dark:text-[#b4afa5] leading-tight"
                    title={`Calibrated CSGD point rainfall odds (Scheuerer & Hamill 2015): ≥0.10" ${today.csgd_rainfall.p_10_pct}% · ≥0.25" ${today.csgd_rainfall.p_25_pct}% · ≥0.50" ${today.csgd_rainfall.p_50_pct}% · ≥1.0" ${today.csgd_rainfall.p_100_pct}% · ≥2.0" ${today.csgd_rainfall.p_200_pct}% (Median ${today.csgd_rainfall.q50_in.toFixed(2)}", High-End p90 ${today.csgd_rainfall.q90_in.toFixed(2)}")`}
                  >
                    ≥0.25&quot; {today.csgd_rainfall.p_25_pct}%
                    {today.csgd_rainfall.p_50_pct >= 5 ? ` · ≥0.5" ${today.csgd_rainfall.p_50_pct}%` : ''}
                    {today.csgd_rainfall.p_100_pct >= 3 ? ` · ≥1" ${today.csgd_rainfall.p_100_pct}%` : ''}
                  </p>
                )}
                {showPopTip && (
                  <div className="mt-2 p-2.5 rounded-xl border border-[#e2dcd0] dark:border-[#393d46] bg-[#faf7f2] dark:bg-[#17191d] text-[11px] leading-relaxed text-[#4f4a42] dark:text-[#c7c2b8] shadow-sm">
                    <strong className="text-[#1f1d1a] dark:text-[#f2efe8]">PoP = Confidence × Coverage:</strong>{' '}
                    Your exact-spot chance of seeing ≥ 0.01&quot; of measurable rain or snow (per NWS). E.g., 80% confidence × 50% area coverage = 40% chance.
                  </div>
                )}
              </div>

              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#787166] dark:text-[#8f8a82] font-medium">
                  Wind
                </p>
                <p className="text-lg font-semibold text-[#1f1d1a] dark:text-[#f2efe8] mt-0.5">
                  {Math.round(current.wind_mph)} mph {current.wind_dir}
                </p>
                <p
                  className="text-xs text-[#6d665b] dark:text-[#98938a] truncate"
                  title={
                    isFaaIcaoStation
                      ? `Official airport wind reading (${obsLeadingCode})`
                      : `Local surface wind (${current.observation_station || 'Model Blend'})`
                  }
                >
                  {isFaaIcaoStation
                    ? `Airport (${obsLeadingCode})`
                    : current.observation_station
                    ? `Station (${obsLeadingCode})`
                    : 'Estimated Wind'}
                </p>
              </div>

              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#787166] dark:text-[#8f8a82] font-medium">
                  Dew Point · Humidity
                </p>
                <p className="text-lg font-semibold text-[#1f1d1a] dark:text-[#f2efe8] mt-0.5">
                  {Math.round(current.dewpoint_f)}°{' '}
                  <span className="text-xs font-medium text-[#787166] dark:text-[#98938a]">
                    · {current.humidity_pct}% Humidity
                  </span>
                </p>
                <p className={`text-xs font-medium ${dewpointComfort(current.dewpoint_f).cls}`}>
                  {dewpointComfort(current.dewpoint_f).label}
                </p>
              </div>

              <div>
                <p className="text-[11px] uppercase tracking-wider text-[#787166] dark:text-[#8f8a82] font-medium">
                  UV Index (EPA)
                </p>
                <p className="text-lg font-semibold text-[#1f1d1a] dark:text-[#f2efe8] mt-0.5">
                  {today.uv_index_max != null ? (
                    <>
                      UV {today.uv_index_max.toFixed(1)}{' '}
                      <span className={`text-xs font-semibold ${uvIndexCategory(today.uv_index_max).cls}`}>
                        · {uvIndexCategory(today.uv_index_max).label.split(' (')[0]}
                      </span>
                    </>
                  ) : (
                    'N/A'
                  )}
                </p>
                <p className="text-xs text-[#6d665b] dark:text-[#98938a]">
                  Now {current.uv_index.toFixed(1)} · {uvIndexCategory(current.uv_index).label}
                </p>
              </div>

              <div
                className={
                  isPhone
                    ? 'col-span-2 pt-3 border-t border-[#e8e2d6]/80 dark:border-[#2b2e35]/80 flex items-center justify-between gap-3'
                    : ''
                }
                title={
                  current.pressure_inhg != null
                    ? `Sea-level barometric pressure: ${current.pressure_inhg.toFixed(2)} inHg${
                        current.pressure_hpa != null ? ` (${current.pressure_hpa.toFixed(1)} mb / hPa)` : ''
                      }${current.pressure_trend ? ` · 3-hr trend: ${current.pressure_trend}` : ''}`
                    : 'Sea-level barometric pressure'
                }
              >
                <div>
                  <p className="text-[11px] uppercase tracking-wider text-[#787166] dark:text-[#8f8a82] font-medium flex items-center gap-1">
                    <Gauge className="w-3.5 h-3.5 text-[#2c6e91] dark:text-[#82b8d9]" />
                    Barometer
                  </p>
                  <p className="text-lg font-semibold text-[#1f1d1a] dark:text-[#f2efe8] mt-0.5 tabular-nums">
                    {current.pressure_inhg != null ? (
                      <>
                        {current.pressure_inhg.toFixed(2)}{' '}
                        <span className="text-xs font-medium text-[#787166] dark:text-[#98938a]">inHg</span>
                        {current.pressure_trend && (
                          <span className={`ml-1 text-sm font-bold ${pressureTrendMeta(current.pressure_trend).cls}`}>
                            {pressureTrendMeta(current.pressure_trend).arrow}
                          </span>
                        )}
                      </>
                    ) : (
                      '—'
                    )}
                  </p>
                </div>
                <p
                  className={`text-xs font-medium ${
                    current.pressure_trend
                      ? pressureTrendMeta(current.pressure_trend).cls
                      : 'text-[#6d665b] dark:text-[#98938a]'
                  }`}
                >
                  {current.pressure_inhg != null ? (
                    <>
                      {current.pressure_trend ? pressureTrendMeta(current.pressure_trend).label : 'Sea-level'}
                      {current.pressure_hpa != null ? ` · ${Math.round(current.pressure_hpa)} mb` : ''}
                    </>
                  ) : (
                    'Updating...'
                  )}
                </p>
              </div>
            </div>
          </div>

          {/* Right: Forecast Desk Briefing */}
          <div
            className={`${
              isDesktop
                ? 'lg:col-span-5 lg:border-l lg:border-[#e8e2d6] lg:dark:border-[#2b2e35] lg:pl-7'
                : 'pt-5 border-t border-[#e8e2d6] dark:border-[#2b2e35]'
            } flex flex-col justify-between`}
          >
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[#2c6e91] dark:text-[#82b8d9]">
                  {meta.ai_active ? 'Forecast Desk Briefing' : 'NWS Failover Briefing'}
                </span>
                <span className="text-[11px] font-medium text-[#787166] dark:text-[#9a948b] tabular-nums shrink-0">
                  {confidenceTierLabel(today.confidence_pct)} · {today.confidence_pct}%
                </span>
              </div>

              <h3 className="font-editorial text-xl sm:text-2xl font-medium text-[#1f1d1a] dark:text-[#f5f2eb] leading-snug mt-2">
                {ai_briefing.headline}
              </h3>

              {(() => {
                const po = data.precip_outlook ?? derivePrecipOutlookFallback(upcomingHourly, today);
                if (!po) return null;
                const st = precipOutlookBadgeStyle(po);
                return (
                  <div
                    className={`mt-2.5 px-3 py-2 rounded-xl border text-xs flex flex-wrap items-center gap-x-2 gap-y-1 ${st.box}`}
                  >
                    <span className={`w-2 h-2 rounded-full shrink-0 ${st.dot}`} />
                    <span className="font-bold">
                      {formatIntensityType(po.intensity, po.precip_type)}
                    </span>
                    <span className="opacity-60">·</span>
                    <span className="inline-flex items-center gap-1 font-semibold">
                      <Clock className="w-3 h-3 shrink-0" />
                      {po.is_ongoing
                        ? 'Ongoing now'
                        : `Arrives ${po.arrival_label.replace(/^Around /i, 'around ')}`}
                      {!po.is_ongoing &&
                        po.arrival_t10 &&
                        po.arrival_t90 &&
                        po.arrival_t10 !== po.arrival_t90 && (
                          <span
                            className="font-mono text-[10.5px] opacity-85"
                            title="10th–90th percentile multi-model arrival timing window (early vs. late scenario)"
                          >
                            [{po.arrival_t10}–{po.arrival_t90}]
                          </span>
                        )}
                    </span>
                    {po.end_label && (
                      <>
                        <span className="opacity-60">·</span>
                        <span className="opacity-90">Ends ~{po.end_label}</span>
                      </>
                    )}
                    <span className={`ml-auto font-mono text-[11px] font-bold ${st.accent}`}>
                      Peak {po.peak_chance_pct}%
                    </span>
                  </div>
                );
              })()}

              <p className="text-[14.5px] leading-relaxed text-[#3d3933] dark:text-[#d5d0c7] mt-3">
                {ai_briefing.summary}
              </p>

              {ai_briefing.confidence_note && ai_briefing.confidence_note.trim().length > 12 && (
                <p className="text-[11.5px] leading-snug text-[#787166] dark:text-[#8f8a82] mt-2">
                  {ai_briefing.confidence_note}
                </p>
              )}

              {/* Modeled 1D METRo Bridge-Deck vs. Highway Roadbed Pavement Card */}
              {data.road_weather &&
                Boolean(data.road_weather.headline_status) &&
                Number.isFinite(data.road_weather.min_bridge_temp_f) &&
                (data.road_weather.min_bridge_temp_f <= 36 ||
                  data.road_weather.max_bridge_ice_risk_pct >= 15) && (
                  <div
                    className={`mt-3 px-3 py-2.5 rounded-xl border text-xs space-y-1 ${
                      data.road_weather.max_bridge_ice_risk_pct >= 30
                        ? 'border-fuchsia-500/45 bg-fuchsia-500/10 dark:bg-fuchsia-950/35 text-fuchsia-950 dark:text-fuchsia-100'
                        : 'border-sky-500/35 bg-sky-500/10 dark:bg-sky-950/30 text-sky-950 dark:text-sky-100'
                    }`}
                    title="Modeled 1D Crank–Nicolson multi-layer heat-conduction estimate (Crevier & Delage 2001 METRo): 7-node elevated concrete bridge deck vs. 9-node asphalt/aggregate/subgrade roadbed. Theoretical heat-balance model estimate (not a direct in-pavement sensor reading)."
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="font-bold inline-flex items-center gap-1.5">
                        <CloudSnow className="w-3.5 h-3.5 shrink-0" />
                        Modeled Bridge &amp; Roadway Temps (1D METRo)
                      </span>
                      {data.road_weather.bridge_freezes_before_road &&
                        data.road_weather.min_bridge_temp_f <= 32.2 && (
                          <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-amber-500/20 text-amber-800 dark:text-amber-200 border border-amber-500/40">
                            Bridge Freezes First
                          </span>
                        )}
                    </div>
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono text-[11px]">
                      <span>
                        Bridge Min:{' '}
                        <strong
                          className={
                            data.road_weather.min_bridge_temp_f <= 32
                              ? 'text-fuchsia-700 dark:text-fuchsia-300'
                              : ''
                          }
                        >
                          {data.road_weather.min_bridge_temp_f.toFixed(1)}°F
                        </strong>
                        {typeof data.road_weather.min_bridge_steel_girder_f === 'number' &&
                          typeof data.road_weather.min_bridge_concrete_girder_f === 'number' &&
                          Math.abs(
                            data.road_weather.min_bridge_concrete_girder_f -
                              data.road_weather.min_bridge_steel_girder_f
                          ) >= 0.2 && (
                            <span
                              className="ml-1 opacity-80"
                              title="Structural overpass thermal-mass envelope: [0.14 m steel-girder overpass, 0.24 m concrete-girder deck]"
                            >
                              [{data.road_weather.min_bridge_steel_girder_f.toFixed(1)}–
                              {data.road_weather.min_bridge_concrete_girder_f.toFixed(1)}°F]
                            </span>
                          )}
                      </span>
                      <span>
                        Roadbed Min: <strong>{data.road_weather.min_road_temp_f.toFixed(1)}°F</strong>
                      </span>
                      {data.road_weather.max_bridge_ice_risk_pct >= 10 && (
                        <span>
                          Bridge Ice Risk: <strong>{data.road_weather.max_bridge_ice_risk_pct}%</strong>
                        </span>
                      )}
                      {typeof data.road_weather.uscrn_soil_50cm_f === 'number' && (
                        <span
                          className="opacity-80"
                          title="Deep-soil lower boundary anchored to live NOAA NCEI USCRN Batesville 50 cm subsurface thermistor"
                        >
                          USCRN 50cm Soil: {data.road_weather.uscrn_soil_50cm_f.toFixed(1)}°F
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] opacity-90 leading-snug">
                      {data.road_weather.headline_status}
                    </p>
                  </div>
                )}

              {/* Multi-Model [t10 – t50 – t90] Hazard Arrival Quantile Windows */}
              {data.arrival_timings && (() => {
                const windows = [
                  data.arrival_timings.precip_onset,
                  data.arrival_timings.freeze_32f,
                  data.arrival_timings.bridge_icing,
                  data.arrival_timings.wind_35mph,
                ].filter((w): w is NonNullable<typeof w> => Boolean(w));
                if (!windows.length) return null;
                return (
                  <div className="mt-2.5 rounded-xl border border-[#e2dcd0] dark:border-[#2d3139] bg-[#faf8f4] dark:bg-[#16181b] px-3 py-2 text-[11px] space-y-1">
                    <div className="font-semibold text-[#5e584e] dark:text-[#b4afa5] flex items-center justify-between">
                      <span>Arrival Timing Spread (Early p10 · Most Likely · Late p90)</span>
                    </div>
                    {windows.map((w) => (
                      <div
                        key={w.hazard}
                        className="flex flex-wrap items-center justify-between gap-1.5 text-[#2c2925] dark:text-[#e6e2da]"
                      >
                        <span className="font-medium">{w.hazard}</span>
                        <span className="font-mono text-[10.5px] text-[#2c6e91] dark:text-[#82b8d9]">
                          {w.is_ongoing
                            ? 'Active now'
                            : w.t10_label === w.t90_label
                            ? `~${w.t50_label}`
                            : `${w.t10_label} · ~${w.t50_label} · ${w.t90_label}`}
                        </span>
                      </div>
                    ))}
                  </div>
                );
              })()}

              {/* CSGD Sub-Grid Point Rainfall Exceedance Odds Strip (when wet signal >= 15%) */}
              {today.csgd_rainfall && today.csgd_rainfall.p_25_pct >= 15 && (
                <div className="mt-2.5 rounded-xl border border-[#2c6e91]/25 dark:border-[#82b8d9]/25 bg-[#2c6e91]/6 dark:bg-[#82b8d9]/8 px-3 py-2 text-[11px]">
                  <div className="font-semibold text-[#1d4c66] dark:text-[#cbe3f2] flex items-center justify-between gap-2">
                    <span>Point Rainfall Exceedance Odds (CSGD)</span>
                    <span className="font-mono text-[10.5px]">
                      p50 {today.csgd_rainfall.q50_in.toFixed(2)}&quot; · p90 {today.csgd_rainfall.q90_in.toFixed(2)}&quot;
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 font-mono text-[10.5px] text-[#3d3933] dark:text-[#d5d0c7]">
                    <span>≥0.10&quot;: <strong>{today.csgd_rainfall.p_10_pct}%</strong></span>
                    <span>≥0.25&quot;: <strong>{today.csgd_rainfall.p_25_pct}%</strong></span>
                    <span>≥0.50&quot;: <strong>{today.csgd_rainfall.p_50_pct}%</strong></span>
                    <span>≥1.0&quot;: <strong>{today.csgd_rainfall.p_100_pct}%</strong></span>
                    {today.csgd_rainfall.p_200_pct >= 2 && (
                      <span>≥2.0&quot;: <strong>{today.csgd_rainfall.p_200_pct}%</strong></span>
                    )}
                  </div>
                </div>
              )}
            </div>

            {model_weights.length > 0 && (
              <div className="mt-5 pt-4 border-t border-[#e8e2d6] dark:border-[#2b2e35]">
                <button
                  type="button"
                  onClick={() => setShowModelBlend((v) => !v)}
                  className="w-full flex items-center justify-between text-xs font-medium text-[#6d665b] dark:text-[#a6a096] hover:text-[#1f1d1a] dark:hover:text-[#f2efe8] transition cursor-pointer"
                >
                  <span>
                    Model guidance &amp; live station calibration ({model_weights.length} models
                    {meta.ai_model ? ` · ${meta.ai_model}` : ''})
                  </span>
                  {showModelBlend ? (
                    <ChevronUp className="w-4 h-4 shrink-0" />
                  ) : (
                    <ChevronDown className="w-4 h-4 shrink-0" />
                  )}
                </button>

                {showModelBlend && (
                  <div className="mt-3 space-y-3">
                    <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5] border-l-2 border-[#5b9ac0]/50 pl-3">
                      {ai_briefing.model_reasoning}
                    </p>
                    <div className="grid grid-cols-2 gap-2">
                      {model_weights.map((m) => (
                        <div
                          key={m.model}
                          className="rounded-lg bg-[#f6f3ec] dark:bg-[#141517] border border-[#e5dfd4] dark:border-[#2b2e35] px-2.5 py-2 text-[11px]"
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-semibold text-[#2c2925] dark:text-[#e6e2da]">
                              {m.model}
                            </span>
                            <span className="font-mono text-[#2c6e91] dark:text-[#82b8d9]">
                              {m.weight_pct}%
                            </span>
                          </div>
                          {m.bias_f != null && (
                            <p className="text-[10px] text-[#787166] dark:text-[#8f8a82] mt-0.5 font-mono">
                              Recent error:{' '}
                              {m.bias_f > 0
                                ? `+${m.bias_f}°F warm`
                                : m.bias_f < 0
                                ? `${m.bias_f}°F cool`
                                : 'On target'}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Almanac Strip: Compact "On This Day in Weather" */}
        {on_this_day && (
          <div className="px-6 py-3 bg-[#f6f3ec]/80 dark:bg-[#17191c] border-t border-[#e8e2d6] dark:border-[#2b2e35]">
            <div className="flex items-start gap-2.5 text-xs text-[#5e584e] dark:text-[#b4afa5]">
              <History className="w-3.5 h-3.5 text-[#8a6a43] dark:text-[#cfa56a] shrink-0 mt-0.5" />
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-[#2c2925] dark:text-[#e6e2da]">
                    On This Day in Weather · {on_this_day.date_label}
                  </span>
                  <span className="px-1.5 py-0.5 rounded text-[10px] font-medium bg-[#e8e2d6] dark:bg-[#272a30] text-[#5e584e] dark:text-[#c7c2b8]">
                    {on_this_day.scope}
                  </span>
                  {on_this_day.more_events.length > 0 && (
                    <button
                      type="button"
                      onClick={() => setShowMoreHistory((v) => !v)}
                      className="ml-auto text-[11px] font-medium text-[#2c6e91] dark:text-[#82b8d9] hover:underline cursor-pointer"
                    >
                      {showMoreHistory ? 'Hide extra' : `+${on_this_day.more_events.length} more`}
                    </button>
                  )}
                </div>
                <p className="mt-0.5 leading-snug">
                  {on_this_day.year && (
                    <strong className="font-semibold text-[#1f1d1a] dark:text-[#f2efe8] mr-1.5">
                      {on_this_day.year} —
                    </strong>
                  )}
                  {on_this_day.summary}
                </p>
                {showMoreHistory && on_this_day.more_events.length > 0 && (
                  <ul className="mt-2 space-y-1 pl-3 border-l border-[#d8d1c4] dark:border-[#363a43] text-[11.5px] text-[#6d665b] dark:text-[#98938a]">
                    {on_this_day.more_events.map((item, idx) => (
                      <li key={idx}>
                        {item.year && (
                          <strong className="font-semibold text-[#3d3933] dark:text-[#d5d0c7] mr-1">
                            {item.year}:
                          </strong>
                        )}
                        {item.summary}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          </div>
        )}
      </section>

      {/* 2. Hour-by-Hour Outlook (Next 6 Hours Default, Expandable, Completed Blocks Auto-Removed) */}
      <section className="rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="font-editorial text-xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb]">
              Hour-by-Hour Outlook
            </h3>
            <p className="text-xs text-[#6d665b] dark:text-[#98938a]">
              {showAllHours
                ? `Next ${upcomingHourly.length} hours`
                : `Next ${Math.min(6, upcomingHourly.length)} hours`}{' '}
              · Expected temperature ranges, rain chance, wind, humidity &amp; barometer
            </p>
          </div>
          {upcomingHourly.length > 6 && (
            <button
              type="button"
              onClick={() => setShowAllHours((v) => !v)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border border-[#ddd6c8] dark:border-[#2f333b] bg-[#faf8f4] dark:bg-[#16181b] text-[#2c6e91] dark:text-[#82b8d9] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] transition cursor-pointer"
            >
              {showAllHours ? (
                <>
                  Show Next 6 Hours
                  <ChevronUp className="w-3.5 h-3.5" />
                </>
              ) : (
                <>
                  Expand ({upcomingHourly.length} hrs)
                  <ChevronDown className="w-3.5 h-3.5" />
                </>
              )}
            </button>
          )}
        </div>

        {/* Zero horizontal side-scrolling across Phone (3-col), Tablet (3-col / 6-col), and Desktop (6-col) */}
        <div
          className={
            isPhone
              ? 'grid grid-cols-3 gap-2'
              : isTablet
              ? 'grid grid-cols-3 sm:grid-cols-6 gap-2.5'
              : 'grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5'
          }
        >
          {visibleHourly.map((h) => (
            <div
              key={h.time_iso}
              className={`${
                isPhone ? 'px-2 py-2.5 min-w-0' : 'px-3 py-3 min-w-0'
              } rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] flex flex-col justify-between gap-2 text-center`}
            >
              <span className="text-xs font-semibold text-[#5e584e] dark:text-[#c7c2b8]">
                {h.hour_label}
              </span>

              <div className="flex flex-col items-center gap-1">
                <WeatherGlyph icon={h.icon} className="w-5 h-5" />
                {h.is_sunrise_hour && (
                  <span className="inline-flex items-center gap-0.5 text-[10px] font-semibold text-[#b36b24] dark:text-[#e5a852] whitespace-nowrap">
                    <Sunrise className="w-3 h-3 shrink-0" />
                    {h.sunrise_time ?? 'Sunrise'}
                  </span>
                )}
                {h.is_sunset_hour && (
                  <span className="inline-flex items-center gap-0.5 text-[10px] font-semibold text-[#c96e35] dark:text-[#eb9c5c] whitespace-nowrap">
                    <Sunset className="w-3 h-3 shrink-0" />
                    {h.sunset_time ?? 'Sunset'}
                  </span>
                )}
              </div>

              <div>
                <p className={`${isPhone ? 'text-sm' : 'text-base'} font-bold text-[#1f1d1a] dark:text-[#f5f2eb]`}>
                  {h.temp_min_f}–{h.temp_max_f}°
                </p>
                <p
                  className="text-[11px] text-[#6d665b] dark:text-[#98938a] truncate mt-0.5"
                  title={h.condition}
                >
                  {h.condition}
                </p>
              </div>

              <div className="pt-2 border-t border-[#ece6da] dark:border-[#25282e] space-y-1 text-[11px]">
                <div className="flex items-center justify-center gap-1 text-[#2c6e91] dark:text-[#82b8d9] font-semibold">
                  <Droplets className="w-3 h-3" />
                  <span>{h.precip_chance_pct}%</span>
                </div>
                {h.precip_chance_pct >= 20 &&
                  h.precip_severity &&
                  h.precip_severity !== 'None' && (
                    <div
                      className={`text-[10px] font-semibold leading-tight truncate ${
                        h.precip_type.toLowerCase().includes('freezing') ||
                        h.precip_type.toLowerCase().includes('ice')
                          ? 'text-fuchsia-600 dark:text-fuchsia-300'
                          : h.precip_severity === 'Severe' || h.precip_severity === 'Heavy'
                          ? 'text-amber-700 dark:text-amber-300'
                          : 'text-[#5e584e] dark:text-[#b4afa5]'
                      }`}
                      title={`${h.precip_severity} ${h.precip_type !== 'None' ? h.precip_type : ''}`.trim()}
                    >
                      {h.precip_severity}
                      {h.precip_type && h.precip_type !== 'None' ? ` · ${h.precip_type}` : ''}
                    </div>
                  )}
                <div className="text-[10px] text-[#787166] dark:text-[#8f8a82] flex flex-wrap items-center justify-center gap-1">
                  <span className="inline-flex items-center gap-0.5">
                    <Wind className="w-2.5 h-2.5" /> {h.wind_mph} mph
                  </span>
                  {!isPhone && (
                    <>
                      <span>·</span>
                      <span>Hum {h.humidity_max_pct}%</span>
                    </>
                  )}
                </div>
                {h.freezing_fog_pct != null && h.freezing_fog_pct >= 20 ? (
                  <div
                    className="text-[10px] font-semibold leading-tight text-cyan-700 dark:text-cyan-300"
                    title={`Freezing Fog Risk ${h.freezing_fog_pct}%${h.visibility_mi != null ? ` · Visibility ${h.visibility_mi < 1 ? h.visibility_mi.toFixed(2) : h.visibility_mi.toFixed(1)} mi` : ''}`}
                  >
                    <div>FZFG {h.freezing_fog_pct}%</div>
                    {h.visibility_mi != null && h.visibility_mi < 5 && (
                      <div className="text-[9.5px] opacity-90">
                        Vis {h.visibility_mi < 1 ? h.visibility_mi.toFixed(2) : h.visibility_mi.toFixed(1)} mi
                      </div>
                    )}
                  </div>
                ) : h.visibility_mi != null && h.visibility_mi < 3.0 ? (
                  <div
                    className="text-[10px] font-semibold leading-tight text-indigo-600 dark:text-indigo-300 truncate"
                    title={`Reduced surface visibility near ${h.visibility_mi < 1 ? h.visibility_mi.toFixed(2) : h.visibility_mi.toFixed(1)} miles`}
                  >
                    Vis {h.visibility_mi < 1 ? h.visibility_mi.toFixed(2) : h.visibility_mi.toFixed(1)} mi
                  </div>
                ) : null}
                {h.bridge_temp_f != null &&
                  (h.bridge_temp_f <= 34.0 || (h.bridge_ice_risk_pct ?? 0) >= 15) && (
                    <div
                      className={`text-[10px] font-mono font-semibold leading-tight ${
                        (h.bridge_ice_risk_pct ?? 0) >= 35
                          ? 'text-fuchsia-600 dark:text-fuchsia-300'
                          : h.bridge_temp_f <= 32.0
                          ? 'text-sky-700 dark:text-sky-300'
                          : 'text-[#6d665b] dark:text-[#a6a095]'
                      }`}
                      title={`Modeled 1D METRo Bridge Deck: ${h.bridge_temp_f.toFixed(1)}°F · Roadbed: ${(h.road_temp_f ?? h.bridge_temp_f).toFixed(1)}°F${(h.bridge_ice_risk_pct ?? 0) > 0 ? ` · Bridge Ice Risk ${h.bridge_ice_risk_pct}%` : ''} (heat-balance estimate)`}
                    >
                      Bridge {Math.round(h.bridge_temp_f)}°F
                      {(h.bridge_ice_risk_pct ?? 0) >= 25 ? ` · Ice ${h.bridge_ice_risk_pct}%` : ''}
                    </div>
                  )}
                {h.pressure_inhg != null && (
                  <div
                    className="text-[10px] text-[#6d665b] dark:text-[#98938a] inline-flex items-center justify-center gap-0.5 tabular-nums"
                    title={`Barometric pressure: ${h.pressure_inhg.toFixed(2)} inHg (${Math.round(
                      h.pressure_inhg * 33.8638866667
                    )} mb)`}
                  >
                    <Gauge className="w-2.5 h-2.5 text-[#2c6e91] dark:text-[#82b8d9] shrink-0" />
                    <span>{h.pressure_inhg.toFixed(2)}</span>
                    {!isPhone && <span className="opacity-75">inHg</span>}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
        {upcomingHourly.length > 6 && (
          <div className="mt-3 text-center">
            <button
              type="button"
              onClick={() => setShowAllHours((v) => !v)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold border border-[#ddd6c8] dark:border-[#2f333b] bg-[#faf8f4] dark:bg-[#16181b] text-[#2c6e91] dark:text-[#82b8d9] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] transition cursor-pointer"
            >
              {showAllHours ? (
                <>
                  Show Next 6 Hours
                  <ChevronUp className="w-3.5 h-3.5" />
                </>
              ) : (
                <>
                  Show All {upcomingHourly.length} Hours
                  <ChevronDown className="w-3.5 h-3.5" />
                </>
              )}
            </button>
          </div>
        )}
      </section>

      {/* 3. 7-Day Forecast (Visual Temp Bars) + Local Severe Watch */}
      <div className={`grid ${isDesktop ? 'grid-cols-1 lg:grid-cols-12' : 'grid-cols-1'} gap-6`}>
        <section
          className={`${
            isDesktop ? 'lg:col-span-8' : ''
          } rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] ${
            isPhone ? 'p-4' : 'p-5'
          } shadow-sm`}
        >
          <div className="mb-4">
            <h3 className="font-editorial text-xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb]">
              7-Day Forecast
            </h3>
            <p className="text-xs text-[#6d665b] dark:text-[#98938a]">
              Expected daily high/low ranges, precipitation chances, barometric pressure, and humidity across the coming week
            </p>
          </div>

          <div className="divide-y divide-[#ece6da] dark:divide-[#262930]">
            {weekly.map((d, idx) => {
              const leftPct = Math.max(
                0,
                Math.min(100, ((d.low_min_f - weekEnvelope.min) / weekEnvelope.span) * 100)
              );
              const rightPct = Math.max(
                leftPct + 8,
                Math.min(100, ((d.high_max_f - weekEnvelope.min) / weekEnvelope.span) * 100)
              );
              const widthPct = Math.max(8, rightPct - leftPct);
              const dayMoon = computeMoonForIsoDateBasic(d.date);

              return (
                <div key={d.date} className="py-3 space-y-1.5 text-sm">
                  <div className="flex items-center justify-between gap-3">
                    <div className={isPhone ? 'min-w-0 flex-1' : 'w-24 sm:w-28 shrink-0'}>
                      <p
                        className={`font-semibold ${
                          idx === 0
                            ? 'text-[#2c6e91] dark:text-[#82b8d9]'
                            : 'text-[#1f1d1a] dark:text-[#f2efe8]'
                        }`}
                      >
                        {idx === 0 ? 'Today' : d.day_label}
                      </p>
                      <p
                        className="text-[11px] text-[#787166] dark:text-[#8f8a82] truncate"
                        title={
                          d.precip_chance_pct >= 20 && d.precip_type !== 'None' && d.precip_intensity
                            ? formatIntensityType(d.precip_intensity, d.precip_type)
                            : d.condition
                        }
                      >
                        {d.precip_chance_pct >= 20 && d.precip_type !== 'None' && d.precip_intensity
                          ? formatIntensityType(d.precip_intensity, d.precip_type)
                          : d.condition}
                      </p>
                    </div>

                    <div className={`flex items-center gap-1.5 ${isPhone ? 'w-14' : 'w-20'} shrink-0`}>
                      <WeatherGlyph icon={d.icon} className="w-5 h-5 shrink-0" />
                      <span className="text-xs font-semibold text-[#2c6e91] dark:text-[#82b8d9]">
                        {d.precip_chance_pct}%
                      </span>
                    </div>

                    <div
                      className={`${
                        isPhone ? 'flex items-center justify-end gap-2 shrink-0' : 'flex-1 flex items-center gap-2.5 min-w-0'
                      }`}
                    >
                      <div className={`flex items-baseline justify-end gap-1 shrink-0 ${isPhone ? '' : 'w-[86px] sm:w-[92px]'}`}>
                        <span className="text-[10px] font-semibold uppercase tracking-wide text-[#2c6e91] dark:text-[#82b8d9]">
                          Low
                        </span>
                        <span className="text-xs font-medium text-[#5e584e] dark:text-[#c7c2b8] tabular-nums">
                          {d.low_min_f}–{d.low_max_f}°
                        </span>
                      </div>

                      {!isPhone && (
                        <div className="flex-1 h-2 rounded-full bg-[#ede8de] dark:bg-[#272a30] relative overflow-hidden">
                          <div
                            className="absolute top-0 bottom-0 rounded-full"
                            style={{
                              left: `${leftPct}%`,
                              width: `${widthPct}%`,
                              background: 'linear-gradient(90deg, #5b9ac0 0%, #e5a852 100%)',
                            }}
                          />
                        </div>
                      )}

                      <div className={`flex items-baseline gap-1 shrink-0 ${isPhone ? '' : 'w-[86px] sm:w-[92px]'}`}>
                        <span className="text-[10px] font-semibold uppercase tracking-wide text-[#b36b24] dark:text-[#e5a852]">
                          High
                        </span>
                        <span className="text-xs font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] tabular-nums">
                          {d.high_min_f}–{d.high_max_f}°
                        </span>
                      </div>
                    </div>

                    {!isPhone && (
                      <span className="hidden sm:inline text-[11px] text-[#787166] dark:text-[#8f8a82] w-24 text-right shrink-0">
                        Hum {d.humidity_min_pct}–{d.humidity_max_pct}%
                      </span>
                    )}
                  </div>

                  {(d.sunrise ||
                    d.sunset ||
                    d.pressure_inhg != null ||
                    Boolean(d.csgd_rainfall && d.csgd_rainfall.p_25_pct >= 15) ||
                    (d.min_bridge_temp_f != null &&
                      (d.min_bridge_temp_f <= 33.0 || (d.bridge_ice_risk_pct ?? 0) >= 20)) ||
                    (d.precip_chance_pct >= 20 && d.precip_type !== 'None' && (d.precip_intensity || d.precip_arrival))) && (
                    <div className="flex flex-wrap items-center gap-x-3.5 gap-y-0.5 text-[11px] text-[#6d665b] dark:text-[#98938a]">
                      {d.precip_chance_pct >= 20 &&
                        d.precip_type !== 'None' &&
                        (d.precip_intensity || d.precip_arrival) && (
                          <span className="inline-flex items-center gap-1 font-medium text-[#2c6e91] dark:text-[#82b8d9]">
                            <Droplets className="w-3 h-3 shrink-0" />
                            {formatIntensityType(d.precip_intensity, d.precip_type)}
                            {d.precip_arrival
                              ? ` · ${
                                  d.precip_arrival.toLowerCase().includes('ongoing')
                                    ? 'Ongoing'
                                    : `Arrives ${d.precip_arrival.replace(/^Around /i, '~')}`
                                }`
                              : ''}
                          </span>
                        )}
                      {d.sunrise && (
                        <span className="inline-flex items-center gap-1">
                          <Sunrise className="w-3 h-3 text-[#d4923f]" />
                          Sunrise {d.sunrise}
                        </span>
                      )}
                      {d.sunset && (
                        <span className="inline-flex items-center gap-1">
                          <Sunset className="w-3 h-3 text-[#c96e35]" />
                          Sunset {d.sunset}
                        </span>
                      )}
                      {d.pressure_inhg != null && (() => {
                        const pMeta = pressureTrendMeta(d.pressure_trend);
                        const hasRange =
                          d.pressure_min_inhg != null &&
                          d.pressure_max_inhg != null &&
                          d.pressure_max_inhg - d.pressure_min_inhg >= 0.12;
                        const pText = hasRange
                          ? `${d.pressure_min_inhg!.toFixed(2)}–${d.pressure_max_inhg!.toFixed(2)} inHg`
                          : `${d.pressure_inhg.toFixed(2)} inHg`;
                        const avgMb = Math.round(d.pressure_inhg * 33.8638866667);
                        const pTitle = `Barometric pressure: ${
                          d.pressure_min_inhg != null && d.pressure_max_inhg != null
                            ? `${d.pressure_min_inhg.toFixed(2)}–${d.pressure_max_inhg.toFixed(2)} inHg (avg ${d.pressure_inhg.toFixed(2)} inHg · ${avgMb} mb)`
                            : `${d.pressure_inhg.toFixed(2)} inHg (${avgMb} mb)`
                        }${d.pressure_trend ? ` · ${d.pressure_trend}` : ''}`;
                        return (
                          <span className="inline-flex items-center gap-1 tabular-nums" title={pTitle}>
                            <Gauge className="w-3 h-3 text-[#2c6e91] dark:text-[#82b8d9]" />
                            Barometer {pText}
                            {d.pressure_trend && (
                              <span className={`font-bold ${pMeta.cls}`}>{pMeta.arrow}</span>
                            )}
                          </span>
                        );
                      })()}
                      <span className="inline-flex items-center gap-1">
                        <span aria-hidden="true" className="text-[11px] leading-none">{dayMoon.emoji}</span>
                        {dayMoon.phaseName} ({dayMoon.illuminationPct}%)
                      </span>
                      {d.csgd_rainfall && d.csgd_rainfall.p_25_pct >= 15 && (
                        <span
                          className="font-mono text-[10.5px] text-[#2c6e91] dark:text-[#82b8d9]"
                          title={`Calibrated CSGD point rainfall odds: ≥0.25" ${d.csgd_rainfall.p_25_pct}% · ≥0.50" ${d.csgd_rainfall.p_50_pct}% · ≥1.0" ${d.csgd_rainfall.p_100_pct}% (p90 ${d.csgd_rainfall.q90_in.toFixed(2)}")`}
                        >
                          ≥0.25&quot; {d.csgd_rainfall.p_25_pct}%
                          {d.csgd_rainfall.p_50_pct >= 10 ? ` · ≥0.5" ${d.csgd_rainfall.p_50_pct}%` : ''}
                          {d.csgd_rainfall.p_100_pct >= 5 ? ` · ≥1" ${d.csgd_rainfall.p_100_pct}%` : ''}
                        </span>
                      )}
                      {d.min_bridge_temp_f != null &&
                        (d.min_bridge_temp_f <= 33.0 || (d.bridge_ice_risk_pct ?? 0) >= 20) && (
                          <span
                            className={`font-mono text-[10.5px] font-semibold ${
                              (d.bridge_ice_risk_pct ?? 0) >= 35
                                ? 'text-fuchsia-600 dark:text-fuchsia-300'
                                : 'text-sky-700 dark:text-sky-300'
                            }`}
                            title={`Modeled 1D METRo Bridge Deck Min: ${d.min_bridge_temp_f.toFixed(1)}°F · Highway Roadbed Min: ${(d.min_road_temp_f ?? d.min_bridge_temp_f).toFixed(1)}°F (heat-balance estimate)`}
                          >
                            Bridge Min {d.min_bridge_temp_f.toFixed(0)}°F
                            {(d.bridge_ice_risk_pct ?? 0) >= 25 ? ` (${d.bridge_ice_risk_pct}% ice)` : ''}
                          </span>
                        )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        <section
          className={`${
            isDesktop ? 'lg:col-span-4' : ''
          } rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-5 shadow-sm flex flex-col justify-between`}
        >
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <ShieldAlert className="w-4 h-4 text-[#c97e35]" />
                <h3 className="font-editorial text-xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb]">
                  Severe Outlook
                </h3>
              </div>
              <span
                className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${spcCategoryBadge(severe_summary.spc_category).cls}`}
              >
                {spcCategoryBadge(severe_summary.spc_category).label}
              </span>
            </div>
            <p className="text-xs text-[#6d665b] dark:text-[#98938a] mt-1 leading-relaxed">
              {severe_summary.headline}
              {severe_summary.arrival_window
                ? ` · Window: ${severe_summary.arrival_window}${
                    severe_summary.arrival_t10 &&
                    severe_summary.arrival_t90 &&
                    severe_summary.arrival_t10 !== severe_summary.arrival_t90
                      ? ` [onset ${severe_summary.arrival_t10}–${severe_summary.arrival_t90}]`
                      : ''
                  } – ${severe_summary.end_window ?? 'TBD'}`
                : severe_summary.spc_category && !['NONE', 'TSTM'].includes(severe_summary.spc_category.toUpperCase())
                ? ' · Official NWS SPC outlook active nearby — check the Severe tab for full statewide timing.'
                : ' · No severe storm window expected in the next 24 hours.'}
            </p>
            <p className="text-[11px] text-[#787166] dark:text-[#8f8a82] mt-1.5 leading-snug">
              Heeler Model odds (% = chance within 25 miles; 5–10% tornado risk is serious, unlike a 10% rain chance).
              {((severe_summary.tornado_sig ?? 0) >= 1 || (severe_summary.wind_sig ?? 0) >= 1 || (severe_summary.hail_sig ?? 0) >= 1) && (
                <> <strong className="text-pink-600 dark:text-pink-300">Sig</strong> = stronger-storm potential (EF2+ tornado, 75+ mph wind, or 2&quot;+ hail).</>
              )}
            </p>

            <div className="mt-4 space-y-2.5">
              {[
                {
                  name: 'Tornado Risk',
                  prob: severe_summary.tornado_prob_pct,
                  intensity: severe_summary.tornado_intensity,
                  sig: severe_summary.tornado_sig ?? 0,
                },
                {
                  name: 'Damaging Wind',
                  prob: severe_summary.wind_prob_pct,
                  intensity: severe_summary.wind_intensity,
                  sig: severe_summary.wind_sig ?? 0,
                },
                {
                  name: 'Large Hail',
                  prob: severe_summary.hail_prob_pct,
                  intensity: severe_summary.hail_intensity,
                  sig: severe_summary.hail_sig ?? 0,
                },
              ].map((item) => {
                const badge = intensityLabel(item.intensity);
                return (
                  <div
                    key={item.name}
                    className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] px-3.5 py-2.5 flex items-center justify-between gap-2"
                  >
                    <div>
                      <p className="text-xs font-medium text-[#6d665b] dark:text-[#98938a]">
                        {item.name}
                      </p>
                      <p className="text-xl font-bold text-[#1f1d1a] dark:text-[#f5f2eb]">
                        {item.prob}%
                      </p>
                    </div>
                    <div className="flex items-center gap-1.5 shrink-0">
                      {item.sig >= 1 && (
                        <span
                          title={
                            item.name.includes('Tornado')
                              ? 'Heeler Sig: elevated chance of stronger EF2+ tornadoes'
                              : item.name.includes('Wind')
                              ? 'Heeler Sig: elevated chance of 75+ mph damaging gusts'
                              : 'Heeler Sig: elevated chance of 2"+ hail'
                          }
                          className="px-2 py-1 rounded-lg text-[10.5px] font-bold border bg-pink-500/15 text-pink-600 dark:text-pink-300 border-pink-500/40"
                        >
                          {item.sig >= 2 ? 'High Sig' : 'Sig'}
                        </span>
                      )}
                      <span
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border ${badge.cls}`}
                      >
                        {badge.text}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-5 space-y-2">
            <button
              type="button"
              onClick={onOpenSevereTab}
              className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2.5 rounded-xl text-xs font-semibold bg-[#2c6e91] hover:bg-[#367fa6] text-white transition cursor-pointer"
            >
              Open Full Severe Maps
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
            {onOpenAlertsSignup && (
              <button
                type="button"
                onClick={onOpenAlertsSignup}
                className="w-full inline-flex items-center justify-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-semibold border border-[#ddd6c8] dark:border-[#2f333b] bg-[#faf8f4] dark:bg-[#16181b] text-[#2c6e91] dark:text-[#82b8d9] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] transition cursor-pointer"
              >
                <BellRing className="w-3.5 h-3.5" />
                Enable Free County Severe Alerts
              </button>
            )}
          </div>
        </section>
      </div>

      {/* 4. Live Single / Dual NEXRAD Radar + Click-Anywhere Map (lazy-loaded below the fold) */}
      <div id="live-radar-section">
        <Suspense
          fallback={
            <div className="rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 text-center text-xs text-[#6d665b] dark:text-[#98938a]">
              Loading live Arkansas radar &amp; satellite map…
            </div>
          }
        >
          <LiveRadarPanel
            location={location}
            alerts={liveAlerts ?? data.alerts}
            dark={dark}
            viewMode={viewMode}
            domainGeo={domainGeo}
            onSelectPoint={onSelectPoint}
            currentTempF={current.temp_f}
          />
        </Suspense>
      </div>
    </div>
  );
}
