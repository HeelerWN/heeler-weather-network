import { useEffect, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Compass,
  ExternalLink,
  HelpCircle,
  Radio,
  Satellite,
  ShieldAlert,
  Sparkles,
  Sun,
  Zap,
} from 'lucide-react';
import { ForecastLoadingCard, ForecastUpdatingBanner } from '../components/ForecastLoadingState';
import { NightSkyGuide } from '../components/NightSkyGuide';
import { safeExternalUrl } from '../utils/sanitize';

function withCacheBust(rawUrl: string | undefined | null, token: string): string {
  const safe = safeExternalUrl(rawUrl);
  if (!safe) return '';
  const sep = safe.includes('?') ? '&' : '?';
  return `${safe}${sep}t=${encodeURIComponent(token)}`;
}
import type { HomeResponse, SpaceWeatherResponse, ViewMode } from '../types';

interface Props {
  data: SpaceWeatherResponse | null;
  loading: boolean;
  onRetry?: () => void;
  viewMode: ViewMode;
  homeData: HomeResponse | null;
}

function scaleCardStyle(level: number): { badge: string; border: string; num: string } {
  if (level >= 4) {
    return {
      badge: 'bg-fuchsia-500/20 text-fuchsia-700 dark:text-fuchsia-200 border-fuchsia-500/45',
      border: 'border-fuchsia-500/45',
      num: 'text-fuchsia-600 dark:text-fuchsia-300',
    };
  }
  if (level === 3) {
    return {
      badge: 'bg-rose-500/20 text-rose-700 dark:text-rose-200 border-rose-500/45',
      border: 'border-rose-500/40',
      num: 'text-rose-600 dark:text-rose-300',
    };
  }
  if (level === 2) {
    return {
      badge: 'bg-orange-500/20 text-orange-800 dark:text-orange-200 border-orange-500/45',
      border: 'border-orange-500/40',
      num: 'text-orange-600 dark:text-orange-300',
    };
  }
  if (level === 1) {
    return {
      badge: 'bg-amber-500/20 text-amber-800 dark:text-amber-200 border-amber-500/45',
      border: 'border-amber-500/35',
      num: 'text-amber-600 dark:text-amber-300',
    };
  }
  return {
    badge: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35',
    border: 'border-slate-200 dark:border-slate-800',
    num: 'text-emerald-600 dark:text-emerald-400',
  };
}

function severityPillCls(sev: string): string {
  if (sev === 'high') return 'bg-rose-500/20 text-rose-700 dark:text-rose-300 border-rose-500/45';
  if (sev === 'moderate') return 'bg-amber-500/20 text-amber-800 dark:text-amber-300 border-amber-500/45';
  if (sev === 'minor') return 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/35';
  return 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35';
}

function kpBarColor(kp: number): string {
  if (kp >= 7.5) return 'bg-fuchsia-500';
  if (kp >= 6.5) return 'bg-rose-500';
  if (kp >= 4.6) return 'bg-amber-400';
  if (kp >= 3.6) return 'bg-yellow-400';
  return 'bg-emerald-400';
}

function auroraBannerStyle(level: string): { box: string; pill: string; pillText: string } {
  if (level === 'likely') {
    return {
      box: 'bg-slate-950 border-fuchsia-500/50 bg-gradient-to-br from-fuchsia-950/75 via-slate-900/95 to-emerald-950/75',
      pill: 'bg-fuchsia-500/25 text-fuchsia-100 border-fuchsia-400/50',
      pillText: 'HIGH ARKANSAS AURORA CHANCE',
    };
  }
  if (level === 'watch') {
    return {
      box: 'bg-slate-950 border-emerald-500/45 bg-gradient-to-br from-emerald-950/75 via-slate-900/95 to-cyan-950/70',
      pill: 'bg-emerald-500/25 text-emerald-100 border-emerald-400/50',
      pillText: 'NORTHERN AR HORIZON WATCH',
    };
  }
  if (level === 'low') {
    return {
      box: 'bg-slate-950 border-amber-500/40 bg-gradient-to-br from-amber-950/65 via-slate-900/95 to-indigo-950/70',
      pill: 'bg-amber-500/25 text-amber-100 border-amber-400/50',
      pillText: 'STORM FORECAST IN NEXT 3 DAYS',
    };
  }
  return {
    box: 'bg-slate-950 border-indigo-500/35 bg-gradient-to-br from-slate-900 via-indigo-950/80 to-slate-900',
    pill: 'bg-indigo-500/25 text-indigo-100 border-indigo-400/45',
    pillText: 'QUIET SOLAR CONDITIONS',
  };
}

function skyViewingNote(homeData: HomeResponse | null): string | null {
  if (!homeData) return null;
  const cond = (homeData.current.condition || '').toLowerCase();
  const loc = `${homeData.location.name}, ${homeData.location.state}`;
  if (cond.includes('partly') || cond.includes('few') || cond.includes('scattered')) {
    return `Live Sky Check (${loc}): ${homeData.current.condition} — partial sky breaks available for viewing between clouds.`;
  }
  if (cond.includes('clear') || cond.includes('fair') || cond.includes('sunny')) {
    return `Live Sky Check (${loc}): ${homeData.current.condition} — great transparency for stargazing or scanning the northern horizon after dark!`;
  }
  return `Live Sky Check (${loc}): ${homeData.current.condition} — cloud cover would likely block faint horizon aurora right now; check our hourly forecast for clearing.`;
}

function cleanSwpcBulletinText(raw: string): string {
  return (raw || '')
    .split(/\r?\n/)
    .filter((line) => !/^(Space Weather Message Code|Serial Number|Issue Time)\s*:/i.test(line.trim()))
    .join('\n')
    .trim();
}

function formatDayShort(isoDate: string): string {
  if (!isoDate) return 'Day';
  const d = new Date(`${isoDate}T12:00:00Z`);
  if (Number.isNaN(d.getTime())) return isoDate;
  return d.toLocaleDateString('en-US', { weekday: 'short', month: 'short', day: 'numeric', timeZone: 'UTC' });
}

export function SpaceWeatherPage({ data, loading, onRetry, viewMode, homeData }: Props) {
  const [sunBand, setSunBand] = useState<'195' | '131'>('195');
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [expandedAlertIdx, setExpandedAlertIdx] = useState<number | null>(null);
  const [auroraImgErr, setAuroraImgErr] = useState<boolean>(false);
  const [sunImgErr, setSunImgErr] = useState<boolean>(false);

  useEffect(() => {
    setAuroraImgErr(false);
    setSunImgErr(false);
  }, [data?.updated_at]);

  if (loading && !data) {
    return (
      <div className="space-y-5">
        <ForecastLoadingCard
          accent="indigo"
          title="Loading Live NOAA Space Weather & Arkansas Aurora Outlook..."
          detail="Fetching official NOAA Space Weather Prediction Center (SWPC) G/R/S scales, NOAA SOLAR-1 (SWFO-L1) solar wind telemetry, GOES X-ray solar flare readings, live GOES-19 Sun imagery, and Northern Hemisphere OVATION aurora oval..."
        />
        {/* 100% client-side Star Dome, 7-Day Moon Phases & Meteor Showers load instantaneously even while SWPC fetches */}
        <NightSkyGuide homeData={homeData} viewMode={viewMode} />
      </div>
    );
  }

  if (!data) {
    return (
      <div className="space-y-5">
        <div className="rounded-2xl border border-amber-500/40 bg-white dark:bg-slate-900/80 p-5 flex flex-wrap items-center justify-between gap-3 text-sm text-slate-700 dark:text-slate-300">
          <div>
            <h1 className="font-bold text-base text-slate-900 dark:text-white">
              Live NOAA SWPC Space Weather Feeds Temporarily Unavailable
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Our 100% offline Arkansas Star Dome, 7-Day Moon Phase Calendar, and Meteor Shower Forecast remain fully live below.
            </p>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-3.5 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold cursor-pointer transition"
            >
              Retry NOAA SWPC
            </button>
          )}
        </div>
        <NightSkyGuide homeData={homeData} viewMode={viewMode} />
      </div>
    );
  }

  const auroraStyle = auroraBannerStyle(data.arkansas_aurora_level);
  const skyNote = skyViewingNote(homeData);
  const isPhone = viewMode === 'phone';
  const cacheBust = data.updated_at.slice(0, 16);

  return (
    <div className="space-y-5">
      {loading && (
        <ForecastUpdatingBanner
          accent="indigo"
          message="Updating live NOAA Space Weather telemetry..."
          detail="Refreshing SWPC Kp index, G/R/S storm scales, solar wind & GOES-19 imagery..."
        />
      )}

      {/* Top Header + Arkansas Aurora Verdict Banner */}
      <div className={`rounded-2xl border p-4 sm:p-5 shadow-sm ${auroraStyle.box}`}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1.5 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wider border ${auroraStyle.pill}`}>
                <Sparkles className="w-3.5 h-3.5" />
                {auroraStyle.pillText}
              </span>
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-slate-800/80 text-slate-200 border border-slate-700 font-mono">
                Aurora Index: Kp {data.kp_current.toFixed(1)}/9 · {data.kp_label} (AR needs 7+)
              </span>
            </div>

            <h1 className="font-editorial text-xl sm:text-2xl font-bold text-white">
              Space Weather, Arkansas Aurora &amp; Night Sky Guide
            </h1>
            <p className="text-[11.5px] text-indigo-200/90">
              Official NOAA Space Weather &amp; Aurora Outlook · Interactive Star Dome · 7-Day Moon Phases · Arkansas Meteor Showers
            </p>
            <p className="text-sm font-semibold text-amber-200">
              {data.arkansas_aurora_verdict}
            </p>
            <p className="text-xs sm:text-sm text-slate-300 leading-relaxed max-w-3xl">
              {data.arkansas_aurora_detail}
            </p>
            {skyNote && (
              <p className="text-xs text-cyan-200/95 bg-cyan-950/45 border border-cyan-500/30 rounded-xl px-3 py-2 mt-2 inline-block">
                {skyNote}
              </p>
            )}
          </div>

          <a
            href="https://www.swpc.noaa.gov/"
            target="_blank"
            rel="noopener noreferrer"
            className="shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-800/80 hover:bg-slate-700 text-slate-200 border border-slate-600/60 transition"
          >
            <span>NOAA Space Weather</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      {/* Plain-English AI Space Weather Briefing */}
      <div className="rounded-2xl border border-indigo-500/30 bg-indigo-50/70 dark:bg-indigo-950/25 px-4 py-3.5 flex items-start gap-2.5">
        <Sparkles className="w-4 h-4 text-indigo-500 dark:text-indigo-400 shrink-0 mt-0.5" />
        <div className="space-y-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-bold uppercase tracking-wider text-indigo-700 dark:text-indigo-300">
              Plain-English Space Weather Briefing
            </span>
            <span className="text-[10.5px] font-semibold px-2 py-0.5 rounded-full bg-indigo-500/15 text-indigo-700 dark:text-indigo-200 border border-indigo-500/30">
              {data.ai_active ? 'Heeler AI · Grounded in NOAA SWPC' : 'Official NOAA SWPC Summary'}
            </span>
          </div>
          <p className="text-sm text-slate-800 dark:text-slate-200 leading-relaxed">
            {data.ai_briefing}
          </p>
        </div>
      </div>

      {/* Official NOAA 3-Scale Dashboard (G / R / S) */}
      <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-3'} gap-3.5`}>
        {[
          {
            scale: data.g_scale,
            title: 'Geomagnetic Storms',
            subtitle: 'Northern Lights (Aurora) & Power Grid',
            past: data.past_24h_max_g,
            icon: <Compass className="w-4 h-4 text-emerald-400" />,
          },
          {
            scale: data.r_scale,
            title: 'Radio Blackouts',
            subtitle: `Solar Flares (${data.xray_class} — ${
              /^[X]/i.test(data.xray_class)
                ? 'Extreme'
                : /^[M]/i.test(data.xray_class)
                ? 'Strong'
                : /^[C]/i.test(data.xray_class)
                ? 'Minor'
                : 'Quiet'
            })`,
            past: data.past_24h_max_r,
            icon: <Radio className="w-4 h-4 text-amber-400" />,
          },
          {
            scale: data.s_scale,
            title: 'Solar Radiation',
            subtitle: 'Satellites & High-Altitude Aviation',
            past: data.past_24h_max_s,
            icon: <Satellite className="w-4 h-4 text-cyan-400" />,
          },
        ].map(({ scale, title, subtitle, past, icon }) => {
          const st = scaleCardStyle(scale.level);
          return (
            <div
              key={scale.code}
              className={`rounded-2xl border ${st.border} bg-white dark:bg-slate-900/80 p-4 flex flex-col justify-between gap-2 shadow-sm`}
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
                    {icon}
                    {title}
                  </span>
                  <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${st.badge}`}>
                    {scale.label}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">{subtitle}</p>
                <div className="mt-2 flex items-baseline gap-2">
                  <span className={`text-3xl font-extrabold font-mono ${st.num}`}>
                    {scale.code}{scale.level}
                  </span>
                  <span className="text-xs text-slate-500 dark:text-slate-400">
                    out of {scale.code}5 · 24h peak: {scale.code}{past}
                  </span>
                </div>
              </div>
              <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
                {scale.description}
              </p>
            </div>
          );
        })}
      </div>

      {/* Live Visuals: NOAA Aurora Oval Map + Live GOES-19 Sun Photo */}
      <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-2' : 'grid-cols-1'} gap-5`}>
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden shadow-sm">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-bold text-sm text-slate-900 dark:text-white flex items-center gap-1.5">
                <Sparkles className="w-4 h-4 text-emerald-400" />
                Live Northern Hemisphere Aurora Forecast
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Official NOAA 30–90 min aurora map · Arkansas sits at ~35°N
              </p>
            </div>
            <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
              LIVE NOAA
            </span>
          </div>
          <div className="bg-slate-950 flex items-center justify-center p-2 min-h-[220px]">
            {auroraImgErr ? (
              <div className="p-6 text-center text-xs text-slate-400">
                NOAA OVATION aurora oval imagery is temporarily unavailable upstream.
              </div>
            ) : (
              <img
                src={withCacheBust(data.aurora_north_image_url, cacheBust)}
                alt="Live NOAA SWPC Northern Hemisphere OVATION Aurora Probability Map"
                loading="lazy"
                onError={() => setAuroraImgErr(true)}
                className="w-full max-h-[420px] object-contain rounded-lg"
              />
            )}
          </div>
          <p className="px-4 py-2.5 text-[11px] text-slate-500 dark:text-slate-400">
            Green = low/moderate aurora overhead · Red = intense aurora. Even when the green oval stays over
            Iowa/Missouri, a tall red/green curtain can still appear low on Arkansas&apos;s northern horizon.
          </p>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden shadow-sm">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-bold text-sm text-slate-900 dark:text-white flex items-center gap-1.5">
                <Sun className="w-4 h-4 text-amber-400" />
                Live View of the Sun (NOAA Satellite)
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Bright white knots = active sunspot/flare regions · Dark patches = fast solar-wind holes
              </p>
            </div>
            <div className="inline-flex rounded-lg bg-slate-100 dark:bg-slate-950 p-0.5 border border-slate-200 dark:border-slate-800">
              <button
                type="button"
                onClick={() => { setSunBand('195'); setSunImgErr(false); }}
                className={`px-2 py-0.5 text-[11px] font-semibold rounded-md transition cursor-pointer ${
                  sunBand === '195'
                    ? 'bg-emerald-600 text-white'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                Sunspots &amp; Wind (195Å)
              </button>
              <button
                type="button"
                onClick={() => { setSunBand('131'); setSunImgErr(false); }}
                className={`px-2 py-0.5 text-[11px] font-semibold rounded-md transition cursor-pointer ${
                  sunBand === '131'
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-600 dark:text-slate-300'
                }`}
              >
                Solar Flares (131Å)
              </button>
            </div>
          </div>
          <div className="bg-slate-950 flex items-center justify-center p-2 min-h-[220px]">
            {sunImgErr ? (
              <div className="p-6 text-center text-xs text-slate-400">
                NOAA GOES SUVI solar imagery is temporarily unavailable upstream.
              </div>
            ) : (
              <img
                src={withCacheBust(sunBand === '195' ? data.sun_suvi_195_url : data.sun_suvi_131_url, cacheBust)}
                alt={`Live NOAA GOES Solar Ultraviolet Imager (${sunBand} Angstrom) view of the Sun`}
                loading="lazy"
                onError={() => setSunImgErr(true)}
                className="w-full max-h-[420px] object-contain rounded-lg"
              />
            )}
          </div>
          <p className="px-4 py-2.5 text-[11px] text-slate-500 dark:text-slate-400">
            Live extreme-ultraviolet view of the Sun from NOAA&apos;s GOES weather satellite (22,236 miles above
            Earth). Earth-facing eruptions typically take 1–3 days to travel 93 million miles to Earth.
          </p>
        </div>
      </div>

      {/* What Today's Space Weather Means for Arkansas (4 Simple Cards) */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-3">
        <h2 className="font-bold text-sm text-slate-900 dark:text-white flex items-center gap-1.5">
          <Zap className="w-4 h-4 text-amber-400" />
          What Today&apos;s Space Weather Means for Arkansas
        </h2>
        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-2 lg:grid-cols-4'} gap-3`}>
          {data.impacts.map((imp) => (
            <div
              key={imp.category}
              className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold text-slate-900 dark:text-white">{imp.category}</span>
              </div>
              <div>
                <span className={`inline-block px-2 py-0.5 rounded-full text-[10.5px] font-bold border ${severityPillCls(imp.severity)}`}>
                  {imp.status}
                </span>
              </div>
              <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">{imp.summary}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Official NOAA 3-Day Space Weather Outlook */}
      {data.forecast_3day.length > 0 && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-3">
          <h2 className="font-bold text-sm text-slate-900 dark:text-white">
            Official NOAA 3-Day Space Weather Outlook
          </h2>
          <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-3'} gap-3`}>
            {data.forecast_3day.map((day) => {
              const st = scaleCardStyle(day.g_scale);
              return (
                <div
                  key={day.date}
                  className={`rounded-xl border ${st.border} bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1.5`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-bold text-sm text-slate-900 dark:text-white">
                      {formatDayShort(day.date)}
                    </span>
                    <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${st.badge}`}>
                      G{day.g_scale} ({day.g_text === 'none' ? 'Quiet' : day.g_text})
                    </span>
                  </div>
                  <div className="text-xs text-slate-600 dark:text-slate-300 space-y-1">
                    <div>
                      Aurora Peak: <strong className="font-mono">Kp {day.max_kp.toFixed(1)}/9</strong>{' '}
                      <span className="text-[11px] text-slate-500 dark:text-slate-400">
                        ({day.max_kp >= 7 ? 'AR horizon possible!' : day.max_kp >= 6 ? 'Watch N horizon' : 'Too low for AR'})
                      </span>
                    </div>
                    <div>
                      Radio Blackout Odds: <strong className="font-mono">{day.r_minor_prob_pct}%</strong> minor ·{' '}
                      <strong className="font-mono">{day.r_major_prob_pct}%</strong> strong
                    </div>
                    <div>
                      Radiation Storm Odds: <strong className="font-mono">{day.s_prob_pct}%</strong>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Tonight's Arkansas Night Sky — Interactive Star Dome, Constellations & How to Find Them */}
      <NightSkyGuide homeData={homeData} viewMode={viewMode} />

      {/* Expandable Advanced Solar Telemetry (Collapsed by Default for Everyday Visitors) */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          aria-expanded={showAdvanced}
          className="w-full px-4 py-3.5 flex items-center justify-between gap-3 text-left hover:bg-slate-50 dark:hover:bg-slate-800/50 transition cursor-pointer"
        >
          <div className="flex items-center gap-2 min-w-0">
            <Activity className="w-4 h-4 text-cyan-500 shrink-0" />
            <div className="min-w-0">
              <div className="font-bold text-sm text-slate-900 dark:text-white">
                Advanced Solar Telemetry &amp; NOAA SWPC Bulletins
              </div>
              <div className="text-[11px] text-slate-500 dark:text-slate-400">
                Solar wind speed, magnetic field direction, flare readings, 3-hourly Kp chart &amp; official NOAA alerts
              </div>
            </div>
          </div>
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-200 shrink-0">
            {showAdvanced ? 'Hide' : 'Expand'}
            {showAdvanced ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </span>
        </button>

        {showAdvanced && (
          <div className="px-4 pb-4 pt-2 border-t border-slate-200 dark:border-slate-800 space-y-4">
            {/* Raw Telemetry Strip */}
            <div className={`grid ${isPhone ? 'grid-cols-2' : 'grid-cols-4'} gap-2.5`}>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3">
                <div className="text-[10.5px] uppercase font-bold text-slate-500">Solar Wind Speed</div>
                <div className="mt-1 font-mono text-base sm:text-lg font-bold text-slate-900 dark:text-white">
                  {data.solar_wind_speed_kms != null
                    ? `~${Math.round((data.solar_wind_speed_kms * 2236.936) / 10000) * 10000 >= 1000000
                        ? `${((data.solar_wind_speed_kms * 2236.936) / 1000000).toFixed(2)}M`
                        : `${Math.round((data.solar_wind_speed_kms * 2236.936) / 1000).toLocaleString()}k`} mph`
                    : '--'}
                </div>
                <div className="text-[10.5px] text-slate-500">
                  {[
                    data.solar_wind_speed_kms != null ? `${Math.round(data.solar_wind_speed_kms)} km/s` : null,
                    data.solar_wind_density_pcm3 != null ? `${data.solar_wind_density_pcm3.toFixed(1)} p/cm³` : null,
                    data.l1_spacecraft || 'Normal ~800k',
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3">
                <div className="text-[10.5px] uppercase font-bold text-slate-500">Magnetic Tilt (Bz)</div>
                <div className={`mt-1 font-mono text-lg font-bold ${
                  (data.solar_wind_bz_nt ?? 0) <= -8
                    ? 'text-fuchsia-500'
                    : (data.solar_wind_bz_nt ?? 0) <= -3
                    ? 'text-amber-500'
                    : 'text-slate-900 dark:text-white'
                }`}>
                  {data.solar_wind_bz_nt != null ? `${data.solar_wind_bz_nt > 0 ? '+' : ''}${data.solar_wind_bz_nt.toFixed(1)} nT` : '--'}
                </div>
                <div className="text-[10.5px] text-slate-500 truncate">{data.solar_wind_bz_label} (negative = more aurora)</div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3">
                <div className="text-[10.5px] uppercase font-bold text-slate-500">Magnetic Field Strength (Bt)</div>
                <div className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {data.solar_wind_bt_nt != null ? `${data.solar_wind_bt_nt.toFixed(1)} nT` : '--'}
                </div>
                <div className="text-[10.5px] text-slate-500">Strong solar storms: 15–30+ nT</div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3">
                <div className="text-[10.5px] uppercase font-bold text-slate-500">Solar Flare Level</div>
                <div className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {data.xray_class}
                </div>
                <div className="text-[10.5px] text-slate-500">A/B Quiet · C Minor · M/X Strong</div>
              </div>
            </div>

            {/* 3-Hourly Kp Index Bar Chart */}
            {data.kp_series.length > 0 && (
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-bold text-slate-900 dark:text-white">
                    3-Hourly Aurora Index (Kp 0–9 · Observed + 3-Day Forecast)
                  </span>
                  <span className="text-[11px] text-rose-500 dark:text-rose-400 font-semibold">
                    Dashed line = Kp 7 (Arkansas Northern Horizon Threshold)
                  </span>
                </div>
                <div className="pt-2">
                <div className="relative h-32 flex items-end gap-0.5 sm:gap-1">
                  {/* Kp 7 reference line */}
                  <div
                    className="absolute left-0 right-0 border-t border-dashed border-rose-500/75 pointer-events-none flex justify-end"
                    style={{ bottom: `${(7 / 9) * 100}%` }}
                  >
                    <span className="-mt-4 px-1 rounded bg-rose-500/15 text-[9.5px] font-mono font-bold text-rose-500 dark:text-rose-300">
                      Kp 7 (AR)
                    </span>
                  </div>
                  {data.kp_series.slice(-32).map((pt) => {
                    const pct = Math.max(6, Math.min(100, (pt.kp / 9) * 100));
                    const isPred = pt.observed === 'predicted';
                    return (
                      <div
                        key={pt.time_tag}
                        title={`${pt.time_tag} UTC · Kp ${pt.kp.toFixed(1)} (${pt.observed})`}
                        className="flex-1 h-full flex flex-col justify-end items-center"
                      >
                        <div
                          className={`w-full rounded-t-sm ${kpBarColor(pt.kp)} ${isPred ? 'opacity-65' : 'opacity-100'}`}
                          style={{ height: `${pct}%` }}
                        />
                      </div>
                    );
                  })}
                </div>
                </div>
                <div className="flex items-center justify-between text-[10.5px] text-slate-500 font-mono">
                  <span>Recent Observed (Solid)</span>
                  <span>3-Day NOAA Forecast (Translucent)</span>
                </div>
              </div>
            )}

            {/* Recent Official NOAA Space Weather Bulletins */}
            {data.alerts.length > 0 && (
              <div className="space-y-2">
                <div className="text-xs font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                  <ShieldAlert className="w-3.5 h-3.5 text-amber-500" />
                  Recent Official NOAA Space Weather Bulletins
                </div>
                <div className="space-y-2">
                  {data.alerts.slice(0, 4).map((al, idx) => {
                    const cleanedMsg = cleanSwpcBulletinText(al.message);
                    const isExpanded = expandedAlertIdx === idx;
                    const ctStamp = (() => {
                      const iso = al.issue_datetime.includes('T')
                        ? al.issue_datetime
                        : al.issue_datetime.replace(' ', 'T') + 'Z';
                      const d = new Date(iso);
                      return Number.isNaN(d.getTime())
                        ? `${al.issue_datetime.slice(0, 16)} UTC`
                        : d.toLocaleString('en-US', {
                            timeZone: 'America/Chicago',
                            month: 'short',
                            day: 'numeric',
                            hour: 'numeric',
                            minute: '2-digit',
                            timeZoneName: 'short',
                          });
                    })();
                    return (
                    <div
                      key={`${al.product_id}-${idx}`}
                      className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3 text-xs space-y-1"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-bold text-slate-900 dark:text-white">{al.headline}</span>
                        <span className="font-mono text-[10.5px] text-slate-500">{ctStamp}</span>
                      </div>
                      <p className={`text-[11px] text-slate-600 dark:text-slate-400 whitespace-pre-line ${isExpanded ? '' : 'line-clamp-3'}`}>
                        {cleanedMsg}
                      </p>
                      {cleanedMsg.length > 180 && (
                        <button
                          type="button"
                          onClick={() => setExpandedAlertIdx(isExpanded ? null : idx)}
                          className="text-[11px] font-semibold text-indigo-600 dark:text-indigo-400 hover:underline cursor-pointer"
                        >
                          {isExpanded ? 'Show less' : 'Read full bulletin'}
                        </button>
                      )}
                    </div>
                    );
                  })}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Plain-English Space Weather Mini-Glossary */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-3">
        <h2 className="font-bold text-sm text-slate-900 dark:text-white flex items-center gap-1.5">
          <HelpCircle className="w-4 h-4 text-cyan-500" />
          New to Space Weather? Plain-English Cheat Sheet
        </h2>
        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-2'} gap-3 text-xs text-slate-600 dark:text-slate-300`}>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1">
            <div className="font-bold text-slate-900 dark:text-white">What is the Kp Index (0–9)?</div>
            <p className="leading-relaxed">
              Think of Kp like a Richter scale for Earth&apos;s magnetic field. 0–3 is calm. 5–6 brings aurora to
              northern states. <strong>Kp 7+ (G3–G5)</strong> is the magic zone where Arkansans can start seeing
              Northern Lights low on the northern horizon under clear, dark skies.
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1">
            <div className="font-bold text-slate-900 dark:text-white">Solar Flares vs. CMEs</div>
            <p className="leading-relaxed">
              A <strong>Solar Flare</strong> is a flash of X-ray light that reaches Earth in 8 minutes (causing brief
              radio blackouts). A <strong>CME</strong> (Coronal Mass Ejection) is a giant cloud of magnetized solar
              plasma that arrives 1–3 days later and creates geomagnetic storms &amp; aurora.
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1">
            <div className="font-bold text-slate-900 dark:text-white">Why does &quot;Southward Bz&quot; matter?</div>
            <p className="leading-relaxed">
              Earth&apos;s magnetic field points north. When incoming solar wind has a <strong>negative (southward) Bz</strong>,
              the two magnetic fields connect like opposite ends of a magnet — pouring energy into the atmosphere
              and supercharging aurora.
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1">
            <div className="font-bold text-slate-900 dark:text-white">Can Space Weather hurt people on the ground?</div>
            <p className="leading-relaxed">
              No — Earth&apos;s thick atmosphere and magnetic field shield everyone on the ground. Space weather mainly
              produces beautiful aurora displays and occasional temporary hiccups in high-precision GPS, HF radio,
              satellites, or utility voltage regulators.
            </p>
          </div>
        </div>
        <p className="text-[11px] text-slate-500 dark:text-slate-400">{data.data_source_note}</p>
      </div>
    </div>
  );
}
