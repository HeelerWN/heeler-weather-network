import { useEffect, useMemo, useState } from 'react';
import { CalendarDays, Clock, Compass, Eye, Flame, Hand, Moon, Sparkles, Star, Telescope } from 'lucide-react';
import type { HomeResponse, ViewMode } from '../types';
import {
  computeMeteorShowerForecast,
  computeNightSkySnapshot,
  computeWeeklyMoonPhases,
  isCurrentlyDarkInArkansas,
  projectToSkyDome,
  type SkyStar,
  type SkyTimePreset,
  type VisibleConstellation,
} from '../utils/nightSky';

interface Props {
  homeData: HomeResponse | null;
  viewMode: ViewMode;
}

function starFill(color: SkyStar['color']): string {
  switch (color) {
    case 'blue':
      return '#93c5fd';
    case 'orange':
      return '#fdba74';
    case 'red':
      return '#fca5a5';
    case 'yellow':
      return '#fde68a';
    default:
      return '#f8fafc';
  }
}

function starDotCls(color: SkyStar['color']): string {
  switch (color) {
    case 'blue':
      return 'bg-blue-300 shadow-[0_0_6px_rgba(147,197,253,0.9)]';
    case 'orange':
      return 'bg-orange-300 shadow-[0_0_6px_rgba(253,186,116,0.9)]';
    case 'red':
      return 'bg-rose-400 shadow-[0_0_6px_rgba(251,113,133,0.9)]';
    case 'yellow':
      return 'bg-amber-200 shadow-[0_0_6px_rgba(253,230,138,0.9)]';
    default:
      return 'bg-white shadow-[0_0_6px_rgba(248,250,252,0.9)]';
  }
}

function starRadius(mag: number): number {
  if (mag <= 0.0) return 4.6;
  if (mag <= 1.0) return 3.8;
  if (mag <= 2.0) return 3.0;
  if (mag <= 3.0) return 2.3;
  return 1.7;
}

export function NightSkyGuide({ homeData, viewMode }: Props) {
  const lat = homeData?.location.lat ?? 34.7465;
  const lon = homeData?.location.lon ?? -92.2896;
  const locationName = homeData
    ? `${homeData.location.name}, ${homeData.location.state}`
    : 'Central Arkansas';

  const [preset, setPreset] = useState<SkyTimePreset>(() =>
    isCurrentlyDarkInArkansas(lat, lon) ? 'now' : 'tonight_9pm'
  );
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [showAllConstellations, setShowAllConstellations] = useState<boolean>(false);
  const [showAllShowers, setShowAllShowers] = useState<boolean>(false);
  const [nowTick, setNowTick] = useState<number>(() => Date.now());

  // Refresh the live sky dome every 60 seconds when viewing "Right Now"
  useEffect(() => {
    if (preset !== 'now') return;
    setNowTick(Date.now());
    const id = window.setInterval(() => setNowTick(Date.now()), 60_000);
    return () => window.clearInterval(id);
  }, [preset]);

  const snapshot = useMemo(
    () => computeNightSkySnapshot(lat, lon, preset, new Date(nowTick)),
    [lat, lon, preset, nowTick]
  );

  const weeklyMoon = useMemo(
    () => computeWeeklyMoonPhases(lat, lon, new Date(nowTick)),
    [lat, lon, nowTick]
  );

  const meteorShowers = useMemo(
    () =>
      computeMeteorShowerForecast(
        lat,
        lon,
        new Date(nowTick),
        homeData?.weekly.map((d) => ({
          date: d.date,
          condition: d.condition,
          precip_chance_pct: d.precip_chance_pct,
        }))
      ),
    [lat, lon, nowTick, homeData?.weekly]
  );

  const selectedConstellation: VisibleConstellation | null = useMemo(() => {
    if (snapshot.constellations.length === 0) return null;
    if (selectedId) {
      const found = snapshot.constellations.find((c) => c.def.id === selectedId);
      if (found) return found;
    }
    return snapshot.constellations[0];
  }, [snapshot.constellations, selectedId]);

  const isPhone = viewMode === 'phone';
  const isDesktop = viewMode === 'desktop';

  // Live sky / cloud visibility check from active Arkansas city (check partly/cloudy BEFORE sunny!)
  const liveCond = homeData?.current.condition ?? '';
  const condLc = liveCond.toLowerCase();
  const isPartlyNow = condLc.includes('partly') || condLc.includes('scattered') || condLc.includes('few');
  const isCloudyNow =
    !isPartlyNow &&
    (condLc.includes('overcast') ||
      condLc.includes('cloudy') ||
      condLc.includes('rain') ||
      condLc.includes('storm') ||
      condLc.includes('fog') ||
      condLc.includes('snow'));
  const isClearNow =
    !isPartlyNow &&
    !isCloudyNow &&
    (condLc.includes('clear') ||
      condLc.includes('fair') ||
      condLc.includes('sunny') ||
      condLc.includes('mostly clear'));

  const presets: { id: SkyTimePreset; label: string }[] = [
    { id: 'now', label: 'Right Now' },
    { id: 'tonight_9pm', label: 'Tonight 9 PM' },
    { id: 'midnight', label: 'Midnight' },
    { id: 'predawn_5am', label: 'Pre-Dawn 5 AM' },
  ];

  // SVG Sky Dome geometry
  const cx = 180;
  const cy = 180;
  const radius = 148;
  const visibleCards = showAllConstellations
    ? snapshot.constellations
    : snapshot.constellations.slice(0, isPhone ? 6 : 8);

  return (
    <section
      aria-label="Tonight's Arkansas Night Sky — Stars and Constellations"
      className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 sm:p-5 shadow-sm space-y-4"
    >
      {/* Header + Viewing Time Presets */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="font-bold text-base sm:text-lg text-slate-900 dark:text-white flex items-center gap-1.5">
              <Telescope className="w-4 h-4 text-amber-500 dark:text-amber-400 shrink-0" />
              <span>Tonight&apos;s Arkansas Night Sky — Stars &amp; Constellations</span>
            </h2>
            <span className="px-2 py-0.5 rounded-full text-[10.5px] font-semibold bg-amber-500/15 text-amber-800 dark:text-amber-300 border border-amber-500/30">
              {locationName}
            </span>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Exact star &amp; constellation positions calculated for your Arkansas sky ·{' '}
            <span className="font-mono font-semibold text-slate-800 dark:text-slate-200">
              {snapshot.timeLabelCt}
            </span>
          </p>
        </div>

        {/* Time-of-Night Selector */}
        <div
          role="group"
          aria-label="Sky viewing time"
          className="flex flex-wrap items-center gap-1 rounded-xl p-1 border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/70"
        >
          {presets.map((p) => {
            const active = preset === p.id;
            return (
              <button
                key={p.id}
                type="button"
                aria-pressed={active}
                onClick={() => setPreset(p.id)}
                className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer ${
                  active
                    ? 'bg-indigo-600 text-white shadow-sm'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Daylight / Civil Twilight Notice when viewing 'Right Now' before dusk */}
      {snapshot.isSunUp && (
        <div className="rounded-xl border border-amber-500/40 bg-amber-50/80 dark:bg-amber-950/30 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-amber-900 dark:text-amber-200">
          <span>
            {snapshot.sunAlt >= 0
              ? `The Sun is above the horizon at this time (${Math.round(snapshot.sunAlt)}° up), so stars are hidden by daylight.`
              : `It is currently twilight (Sun ${Math.abs(Math.round(snapshot.sunAlt))}° just below the horizon), so fainter stars are still washed out by skyglow.`}
          </span>
          <button
            type="button"
            onClick={() => setPreset('tonight_9pm')}
            className="px-2.5 py-1 rounded-lg bg-amber-600 hover:bg-amber-500 text-white font-semibold cursor-pointer transition"
          >
            Preview Tonight 9 PM
          </button>
        </div>
      )}

      {/* Moon Phase + Live Sky Conditions + Beginner Fist Rule Strip */}
      <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-3'} gap-3`}>
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1">
              <Moon className="w-3.5 h-3.5 text-amber-400" />
              Moon &amp; Darkness
            </span>
            <span className="px-2 py-0.5 rounded-full text-[10px] font-bold border bg-indigo-500/15 text-indigo-700 dark:text-indigo-200 border-indigo-500/30">
              {snapshot.moon.skyImpact}
            </span>
          </div>
          <div className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
            <span aria-hidden="true" className="text-base">{snapshot.moon.emoji}</span>
            <span>
              {snapshot.moon.phaseName} ({snapshot.moon.illuminationPct}% lit)
            </span>
          </div>
          <p className="text-[11px] text-slate-600 dark:text-slate-400 leading-relaxed">
            {snapshot.moon.isUp
              ? `Currently ${Math.round(snapshot.moon.alt)}° up in the ${snapshot.moon.compass} sky. `
              : 'Currently below the horizon. '}
            {snapshot.moon.skyImpactDetail}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1">
              <Eye className="w-3.5 h-3.5 text-cyan-500" />
              Arkansas Sky Check {preset !== 'now' ? '(Right Now)' : ''}
            </span>
            <span
              className={`px-2 py-0.5 rounded-full text-[10px] font-bold border ${
                isClearNow
                  ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35'
                  : isCloudyNow
                  ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35'
                  : 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/35'
              }`}
            >
              {liveCond || 'Check Local Clouds'}
            </span>
          </div>
          <div className="text-sm font-bold text-slate-900 dark:text-white">
            {snapshot.constellations.length} Major Constellations Up
          </div>
          <p className="text-[11px] text-slate-600 dark:text-slate-400 leading-relaxed">
            {preset !== 'now'
              ? `Current sky in ${locationName}: ${liveCond || 'see Home tab'} — check Hourly forecast for tonight's clouds.`
              : isClearNow
              ? `Clear skies reported in ${locationName} — step away from porch lights for 10 minutes so your eyes dark-adapt.`
              : isCloudyNow
              ? `${liveCond} reported right now in ${locationName} — watch for cloud breaks or check back on the next clear night.`
              : `Viewing from ${locationName} (${lat.toFixed(2)}°N). Step outside away from streetlights for best views.`}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1">
          <div className="text-[11px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1">
            <Hand className="w-3.5 h-3.5 text-emerald-500" />
            Easy &quot;Fist Rule&quot; to Find Anything
          </div>
          <div className="text-sm font-bold text-slate-900 dark:text-white">
            1 Closed Fist at Arm&apos;s Length ≈ 10°
          </div>
          <p className="text-[11px] text-slate-600 dark:text-slate-400 leading-relaxed">
            Hold your fist out straight at the horizon and stack fists upward: <strong>3 fists = 30°</strong> (above
            most trees), <strong>4.5 fists = halfway up</strong>, and <strong>9 fists = straight overhead</strong>.
          </p>
        </div>
      </div>

      {/* Main Interactive Sky Dome + Selected Constellation "How to Find It" Spotlight */}
      <div className={`grid ${isDesktop ? 'grid-cols-12' : 'grid-cols-1'} gap-4 items-start`}>
        {/* Left: Interactive Circular Zenith Sky Dome */}
        <div
          className={`${
            isDesktop ? 'col-span-5' : ''
          } rounded-2xl border border-slate-800 bg-[#070d1d] p-3.5 flex flex-col items-center gap-2`}
        >
          <div className="w-full flex items-center justify-between text-[11px] text-slate-300">
            <span className="font-semibold flex items-center gap-1.5">
              <Compass className="w-3.5 h-3.5 text-cyan-400" />
              Interactive Arkansas Sky Dome
            </span>
            <span className="text-slate-400">Tap any constellation</span>
          </div>

          <svg
            viewBox="0 0 360 360"
            role="group"
            aria-label={`Interactive star chart for ${locationName} at ${snapshot.timeLabelCt}`}
            className="w-full max-w-[360px] h-auto select-none"
          >
            <defs>
              <radialGradient id="heelerSkyDomeGrad" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stopColor="#0f1b38" />
                <stop offset="70%" stopColor="#081024" />
                <stop offset="100%" stopColor="#040814" />
              </radialGradient>
              <clipPath id="heelerSkyClip">
                <circle cx={cx} cy={cy} r={radius} />
              </clipPath>
            </defs>

            {/* Outer Horizon Ring */}
            <circle
              cx={cx}
              cy={cy}
              r={radius}
              fill="url(#heelerSkyDomeGrad)"
              stroke="#334155"
              strokeWidth="2"
            />

            {/* Altitude Reference Rings (30° and 60°) + Crosshairs */}
            <circle cx={cx} cy={cy} r={radius * (60 / 90)} fill="none" stroke="#1e293b" strokeDasharray="3 4" />
            <circle cx={cx} cy={cy} r={radius * (30 / 90)} fill="none" stroke="#1e293b" strokeDasharray="3 4" />
            <line x1={cx - radius} y1={cy} x2={cx + radius} y2={cy} stroke="#1e293b" strokeWidth="0.8" />
            <line x1={cx} y1={cy - radius} x2={cx} y2={cy + radius} stroke="#1e293b" strokeWidth="0.8" />
            <text x={cx + 4} y={cy - 4} fill="#475569" fontSize="8" fontFamily="monospace">
              Overhead
            </text>

            {/* Constellations Layer */}
            <g clipPath="url(#heelerSkyClip)">
              {snapshot.constellations.map((c) => {
                const isSelected = selectedConstellation?.def.id === c.def.id;
                const pts = c.stars.map((s) => projectToSkyDome(s.alt, s.az, cx, cy, radius));
                const centerPt = projectToSkyDome(c.centerAlt, c.centerAz, cx, cy, radius);
                return (
                  <g
                    key={c.def.id}
                    role="button"
                    tabIndex={0}
                    aria-label={`Select constellation ${c.def.name}`}
                    onClick={() => setSelectedId(c.def.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        setSelectedId(c.def.id);
                      }
                    }}
                    className="cursor-pointer focus:outline-none"
                  >
                    {/* Stick-figure lines */}
                    {c.lines.map(([i, j], idx) => {
                      const s1 = c.stars[i];
                      const s2 = c.stars[j];
                      if (!s1 || !s2 || (!s1.visible && !s2.visible)) return null;
                      return (
                        <line
                          key={idx}
                          x1={pts[i].x}
                          y1={pts[i].y}
                          x2={pts[j].x}
                          y2={pts[j].y}
                          stroke={isSelected ? '#38bdf8' : '#475569'}
                          strokeWidth={isSelected ? 1.8 : 1.0}
                          strokeOpacity={isSelected ? 0.95 : 0.65}
                        />
                      );
                    })}

                    {/* Stars */}
                    {c.stars.map((s, idx) => {
                      if (!s.visible) return null;
                      const p = pts[idx];
                      const r = starRadius(s.mag) * (isSelected ? 1.15 : 0.9);
                      return (
                        <circle
                          key={s.id}
                          cx={p.x}
                          cy={p.y}
                          r={r}
                          fill={starFill(s.color)}
                          stroke={isSelected ? '#38bdf8' : 'none'}
                          strokeWidth={isSelected ? 0.9 : 0}
                        />
                      );
                    })}

                    {/* Constellation Label */}
                    <text
                      x={centerPt.x}
                      y={centerPt.y - 8}
                      textAnchor="middle"
                      fill={isSelected ? '#fde68a' : '#94a3b8'}
                      fontSize={isSelected ? '10.5' : '8.5'}
                      fontWeight={isSelected ? '700' : '600'}
                    >
                      {c.def.name}
                    </text>

                    {/* Invisible wider tap target around center */}
                    <circle cx={centerPt.x} cy={centerPt.y} r="18" fill="transparent" />
                  </g>
                );
              })}

              {/* Moon Marker (when above horizon) */}
              {snapshot.moon.isUp && (() => {
                const mp = projectToSkyDome(snapshot.moon.alt, snapshot.moon.az, cx, cy, radius);
                return (
                  <g>
                    <circle cx={mp.x} cy={mp.y} r="8" fill="#fef08a" fillOpacity="0.22" />
                    <circle cx={mp.x} cy={mp.y} r="4.5" fill="#fde047" stroke="#fef9c3" strokeWidth="1" />
                    <text
                      x={mp.x + 7}
                      y={mp.y + 3}
                      fill="#fde047"
                      fontSize="9"
                      fontWeight="700"
                    >
                      Moon
                    </text>
                  </g>
                );
              })()}
            </g>

            {/* Cardinal Compass Labels (Sky Chart orientation: E on left, W on right when looking up!) */}
            <text x={cx} y={20} textAnchor="middle" fill="#38bdf8" fontSize="13" fontWeight="800">
              N
            </text>
            <text x={cx} y={350} textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="800">
              S
            </text>
            <text x={18} y={cy + 4} textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="800">
              E
            </text>
            <text x={342} y={cy + 4} textAnchor="middle" fill="#f8fafc" fontSize="13" fontWeight="800">
              W
            </text>
          </svg>

          <p className="text-[10.5px] text-slate-400 text-center leading-snug">
            Look-up sky map: center = straight overhead, outer edge = horizon. East is on the left &amp; West on the
            right just like looking up while facing South.
          </p>
        </div>

        {/* Right: Step-by-Step "How to Find It" Guide for Selected Constellation */}
        <div className={`${isDesktop ? 'col-span-7' : ''} space-y-3`}>
          {selectedConstellation && (
            <div className="rounded-2xl border border-indigo-500/35 bg-gradient-to-br from-indigo-50/80 via-white to-sky-50/70 dark:from-indigo-950/40 dark:via-slate-900/90 dark:to-slate-950 p-4 space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[10.5px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full bg-indigo-500/15 text-indigo-700 dark:text-indigo-200 border border-indigo-500/30">
                      How to Find Tonight
                    </span>
                    <span className="text-[10.5px] font-semibold px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                      {selectedConstellation.def.difficulty} to Spot
                    </span>
                    <span className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400">
                      {selectedConstellation.def.bestSeason} Highlight
                    </span>
                  </div>
                  <h3 className="text-lg font-bold text-slate-900 dark:text-white mt-1">
                    {selectedConstellation.def.name}{' '}
                    <span className="text-sm font-medium text-slate-500 dark:text-slate-400">
                      — {selectedConstellation.def.nickname}
                    </span>
                  </h3>
                </div>
                <div className="rounded-xl bg-slate-900 text-white px-3 py-1.5 text-right shrink-0">
                  <div className="text-[10px] uppercase tracking-wider text-slate-400">Look Direction</div>
                  <div className="text-sm font-extrabold font-mono text-amber-300">
                    {selectedConstellation.compass} · {selectedConstellation.fistsUp}{' '}
                    {selectedConstellation.fistsUp === 1 ? 'fist' : 'fists'} up
                  </div>
                </div>
              </div>

              {/* 3 Beginner Steps */}
              <div className="space-y-2 text-xs text-slate-700 dark:text-slate-200">
                <div className="rounded-xl bg-white/80 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 p-2.5">
                  <span className="font-bold text-indigo-700 dark:text-indigo-300">1. Where to look: </span>
                  {selectedConstellation.howToFind}
                </div>
                <div className="rounded-xl bg-white/80 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 p-2.5">
                  <span className="font-bold text-cyan-700 dark:text-cyan-300">2. Star-hopping trick: </span>
                  {selectedConstellation.def.starHopTip}
                </div>
                <div className="rounded-xl bg-white/80 dark:bg-slate-950/60 border border-slate-200/80 dark:border-slate-800 p-2.5">
                  <span className="font-bold text-amber-700 dark:text-amber-300">3. Cool fact: </span>
                  {selectedConstellation.def.funFact}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-600 dark:text-slate-400 pt-0.5">
                <span>
                  Brightest star:{' '}
                  <strong className="text-slate-900 dark:text-white">
                    {selectedConstellation.brightestStarName}
                  </strong>{' '}
                  ({selectedConstellation.brightestStarMag <= 0.5 ? 'Very Bright' : selectedConstellation.brightestStarMag <= 1.8 ? 'Bright' : 'Moderate'} · mag {selectedConstellation.brightestStarMag.toFixed(1)})
                </span>
                <span>·</span>
                <span>
                  Elevation:{' '}
                  <strong className="text-slate-900 dark:text-white">
                    {Math.round(selectedConstellation.centerAlt)}° ({selectedConstellation.heightLabel})
                  </strong>
                </span>
              </div>
            </div>
          )}

          {/* Selectable Constellation Cards Grid */}
          <div className="space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5 text-indigo-500" />
                Visible Constellations Above Arkansas Trees (Tap for Guide)
              </span>
              {snapshot.constellations.length > (isPhone ? 6 : 8) && (
                <button
                  type="button"
                  onClick={() => setShowAllConstellations((v) => !v)}
                  className="text-[11px] font-semibold text-indigo-600 dark:text-indigo-400 hover:underline cursor-pointer"
                >
                  {showAllConstellations
                    ? 'Show Top Picks'
                    : `Show All ${snapshot.constellations.length}`}
                </button>
              )}
            </div>

            <div className={`grid ${isPhone ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-4'} gap-2`}>
              {visibleCards.map((c) => {
                const active = selectedConstellation?.def.id === c.def.id;
                return (
                  <button
                    key={c.def.id}
                    type="button"
                    onClick={() => setSelectedId(c.def.id)}
                    className={`text-left rounded-xl border p-2.5 transition cursor-pointer ${
                      active
                        ? 'border-indigo-500 bg-indigo-500/15 dark:bg-indigo-500/20 shadow-sm'
                        : 'border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 hover:border-indigo-400/60'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-xs font-bold text-slate-900 dark:text-white truncate">
                        {c.def.name}
                      </span>
                      <span className="text-[10px] font-mono font-bold text-indigo-700 dark:text-indigo-300 shrink-0">
                        {c.compass}
                      </span>
                    </div>
                    <div className="text-[10.5px] text-slate-500 dark:text-slate-400 truncate">
                      {c.def.nickname}
                    </div>
                    <div className="text-[10px] font-mono text-slate-600 dark:text-slate-300 mt-1">
                      {c.fistsUp} {c.fistsUp === 1 ? 'fist' : 'fists'} ({Math.round(c.centerAlt)}°)
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* Brightest Guide Stars Visible Tonight */}
      {snapshot.guideStars.length > 0 && (
        <div className="space-y-2 pt-1">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300 flex items-center gap-1.5">
            <Star className="w-3.5 h-3.5 text-amber-500" />
            Brightest Guide Stars Up Tonight (Brightest First · lower mag = brighter)
          </h3>
          <div className={`grid ${isPhone ? 'grid-cols-1' : isDesktop ? 'grid-cols-3' : 'grid-cols-2'} gap-2.5`}>
            {snapshot.guideStars.slice(0, isPhone ? 6 : 9).map((s) => (
              <div
                key={s.name}
                className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3 space-y-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      aria-hidden="true"
                      className={`w-2.5 h-2.5 rounded-full shrink-0 ${starDotCls(s.color)}`}
                    />
                    <span className="text-xs font-bold text-slate-900 dark:text-white truncate">
                      {s.name}
                    </span>
                  </div>
                  <span className="text-[10.5px] font-mono font-semibold text-indigo-700 dark:text-indigo-300 shrink-0">
                    {s.compass} · {s.fistsUp} {s.fistsUp === 1 ? 'fist' : 'fists'} ({Math.round(s.alt)}°)
                  </span>
                </div>
                <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                  {s.constellation} · {s.colorLabel} · {s.mag <= 0.5 ? 'Very Bright' : s.mag <= 1.8 ? 'Bright' : 'Moderate'} (mag {s.mag.toFixed(1)})
                </div>
                <p className="text-[11px] text-slate-600 dark:text-slate-300 leading-snug">
                  {s.tip}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 7-Day Arkansas Moon Phase Calendar */}
      <div className="space-y-2.5 pt-3 border-t border-slate-200 dark:border-slate-800">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300 flex items-center gap-1.5">
            <CalendarDays className="w-3.5 h-3.5 text-amber-500" />
            7-Day Moon Phase Calendar ({locationName})
          </h3>
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-800 dark:text-amber-300 border border-amber-500/30 font-semibold">
              🌕 Next Full: {weeklyMoon.nextFullMoonLabel}
            </span>
            <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 font-semibold">
              🌑 Next New (Darkest): {weeklyMoon.nextNewMoonLabel}
            </span>
          </div>
        </div>

        <div className={`grid ${isPhone ? 'grid-cols-2' : isDesktop ? 'grid-cols-7' : 'grid-cols-4'} gap-2`}>
          {weeklyMoon.days.map((d, idx) => {
            const impactCls =
              d.skyImpact === 'Dark Skies'
                ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                : d.skyImpact === 'Mild Glow'
                ? 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/30'
                : 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/30';
            return (
              <div
                key={d.isoDate}
                className={`rounded-xl border p-2.5 text-center space-y-1.5 ${
                  idx === 0
                    ? 'border-indigo-500/60 bg-indigo-500/10 dark:bg-indigo-950/30 shadow-sm'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60'
                }`}
              >
                <div className="flex items-center justify-between gap-1 text-[11px]">
                  <span className="font-bold text-slate-900 dark:text-white">{d.dayLabel}</span>
                  <span className="font-mono text-[10px] text-slate-500 dark:text-slate-400">{d.dateLabel}</span>
                </div>
                <div className="text-2xl leading-none py-0.5" aria-hidden="true">
                  {d.emoji}
                </div>
                <div className="text-[11px] font-bold text-slate-900 dark:text-white leading-tight">
                  {d.phaseName}
                </div>
                <div className="text-[10.5px] font-mono text-slate-600 dark:text-slate-300">
                  {d.illuminationPct}% lit
                </div>
                <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400 leading-snug pt-0.5 border-t border-slate-200/70 dark:border-slate-800/80">
                  <div>Rise {d.moonriseCt}</div>
                  <div>Set {d.moonsetCt}</div>
                </div>
                <div className={`inline-block px-1.5 py-0.5 rounded-full text-[11px] font-bold border ${impactCls}`}>
                  {d.skyImpact}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Arkansas Meteor Shower Forecast & Best Time to View */}
      <div className="space-y-2.5 pt-3 border-t border-slate-200 dark:border-slate-800">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300 flex items-center gap-1.5">
              <Flame className="w-3.5 h-3.5 text-cyan-500" />
              Arkansas Meteor Shower Forecast &amp; Best Viewing Times
            </h3>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Best Central Time dark-sky windows based on how high each shower rises over Arkansas, moonlight glare, and your forecast
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowAllShowers((v) => !v)}
            className="text-[11px] font-semibold text-indigo-600 dark:text-indigo-400 hover:underline cursor-pointer"
          >
            {showAllShowers ? 'Show Next 4 Showers' : `Show Full Year (${meteorShowers.length})`}
          </button>
        </div>

        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 lg:grid-cols-2'} gap-3`}>
          {(showAllShowers ? meteorShowers : meteorShowers.slice(0, 4)).map((sh) => {
            const statusCls =
              sh.status === 'peaking'
                ? 'bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 border-emerald-500/45'
                : sh.status === 'active'
                ? 'bg-cyan-500/20 text-cyan-700 dark:text-cyan-300 border-cyan-500/45'
                : 'bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/30';
            const moonCls =
              sh.moonInterference === 'Ideal (Dark Moon)' ||
              sh.moonInterference === 'Moon Sets Before Window' ||
              sh.moonInterference === 'Moon Rises After Window'
                ? 'text-emerald-700 dark:text-emerald-300'
                : sh.moonInterference === 'Good (Low Moon)'
                ? 'text-sky-700 dark:text-sky-300'
                : sh.moonInterference === 'Moderate Moon'
                ? 'text-amber-700 dark:text-amber-300'
                : 'text-rose-700 dark:text-rose-300';
            return (
              <div
                key={sh.id}
                className={`rounded-xl border p-3.5 space-y-2 ${
                  sh.status === 'peaking'
                    ? 'border-emerald-500/50 bg-emerald-500/8 dark:bg-emerald-950/20'
                    : sh.status === 'active'
                    ? 'border-cyan-500/45 bg-cyan-500/8 dark:bg-cyan-950/20'
                    : 'border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60'
                }`}
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="text-sm font-bold text-slate-900 dark:text-white flex items-center gap-1.5">
                      <span>{sh.name}</span>
                      <span className="text-[10.5px] font-mono font-normal text-slate-500 dark:text-slate-400">
                        Peak {sh.peakDateLabel}
                      </span>
                    </div>
                    <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                      Active {sh.activeRangeLabel} · {sh.parentBody} · ~{Math.round((sh.speedKms * 2236.936) / 1000).toLocaleString()}k mph
                    </div>
                  </div>
                  <span className={`px-2 py-0.5 rounded-full text-[10px] font-extrabold border shrink-0 ${statusCls}`}>
                    {sh.statusLabel}
                  </span>
                </div>

                {/* Highlighted Best Time to View in Arkansas */}
                <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/10 dark:bg-indigo-950/40 px-2.5 py-2 space-y-1 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 font-bold text-indigo-800 dark:text-indigo-200">
                      <Clock className="w-3.5 h-3.5 text-indigo-500 shrink-0" />
                      Best Time to View: <span className="font-mono">{sh.bestWindowCt}</span>
                    </span>
                    {sh.currentRateAr ? (
                      <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                        {sh.daysUntilPeak === 0 ? 'Current (Peak Tonight): ' : 'Current (Tonight): '}
                        <strong className="font-mono text-cyan-700 dark:text-cyan-300">{sh.currentRateAr}</strong>
                      </span>
                    ) : (
                      <span className="text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                        Expected Peak: <strong className="font-mono">{sh.peakRateAr}</strong>
                      </span>
                    )}
                  </div>
                  {sh.currentRateAr && (
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 dark:text-slate-300 border-t border-indigo-500/20 pt-1">
                      <span>
                        {sh.daysUntilPeak === 0
                          ? 'Peak night rate in Arkansas'
                          : sh.daysUntilPeak > 0
                          ? `Expected Peak (${sh.peakDateLabel})`
                          : `Peak Rate (${sh.peakDateLabel})`}
                      </span>
                      <strong className="font-mono text-indigo-800 dark:text-indigo-200">{sh.peakRateAr}</strong>
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 text-[11px]">
                  <div className="text-slate-600 dark:text-slate-300">
                    <span className="font-semibold text-slate-800 dark:text-slate-100">Where to look:</span>{' '}
                    {sh.radiantDirection} ({sh.radiantConstellation})
                  </div>
                  <div className={`font-semibold ${moonCls}`}>
                    <span aria-hidden="true">{sh.moonEmojiOnPeak}</span> {sh.evalNightLabel}: {sh.moonInterference} ({sh.moonPctOnPeak}% lit)
                  </div>
                </div>

                {sh.weatherNote && (
                  <div className="text-[11px] font-medium text-cyan-800 dark:text-cyan-200 bg-cyan-500/10 border border-cyan-500/25 rounded-lg px-2.5 py-1.5">
                    {sh.weatherNote}
                  </div>
                )}

                <p className="text-[11.5px] text-slate-600 dark:text-slate-300 leading-snug">
                  {sh.viewingTip}
                </p>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
