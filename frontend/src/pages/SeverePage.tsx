import { useState } from 'react';
import L from 'leaflet';
import { resolveApiUrl } from '../api';
import { escapeHtml, safeExternalUrl } from '../utils/sanitize';
import { AlertTriangle, Clock, ExternalLink, Moon, Radio, RotateCw, ShieldAlert, Sparkles, Thermometer, Wind, Zap } from 'lucide-react';
import { ArkansasBaseMap } from '../components/ArkansasBaseMap';
import type { DomainGeoJson, MesoscaleDiscussion, RefsSevereSummary, SevereMapResponse, SeverePoint, ViewMode } from '../types';

interface Props {
  data: SevereMapResponse | null;
  loading: boolean;
  outlookDay: 1 | 2 | 3;
  onChangeOutlookDay: (day: 1 | 2 | 3) => void;
  dark: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint: (lat: number, lon: number) => void;
  selectedPoint: { lat: number; lon: number; label?: string } | null;
}

// Heeler distinct 0%-90% (5% step) severe probability color ramp
function severeProbColor(prob: number): string {
  if (prob === 0) return '#475569';
  if (prob <= 5) return '#06b6d4';
  if (prob <= 15) return '#eab308';
  if (prob <= 30) return '#f97316';
  if (prob <= 45) return '#ef4444';
  if (prob <= 60) return '#d946ef';
  return '#a855f7';
}

function spcLevelMeta(cat: string): { rank: number; short: string; label: string; color: string; badgeCls: string } {
  switch ((cat || '').toUpperCase()) {
    case 'HIGH':
      return { rank: 6, short: '5/5 HIGH', label: 'Level 5/5 — High', color: '#d946ef', badgeCls: 'bg-fuchsia-500/20 text-fuchsia-700 dark:text-fuchsia-300 border-fuchsia-500/40' };
    case 'MDT':
      return { rank: 5, short: '4/5 MDT', label: 'Level 4/5 — Moderate', color: '#ef4444', badgeCls: 'bg-rose-500/20 text-rose-700 dark:text-rose-300 border-rose-500/40' };
    case 'ENH':
      return { rank: 4, short: '3/5 ENH', label: 'Level 3/5 — Enhanced', color: '#f97316', badgeCls: 'bg-orange-500/20 text-orange-700 dark:text-orange-300 border-orange-500/40' };
    case 'SLGT':
      return { rank: 3, short: '2/5 SLGT', label: 'Level 2/5 — Slight', color: '#eab308', badgeCls: 'bg-amber-500/20 text-amber-800 dark:text-amber-300 border-amber-500/40' };
    case 'MRGL':
      return { rank: 2, short: '1/5 MRGL', label: 'Level 1/5 — Marginal', color: '#22c55e', badgeCls: 'bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 border-emerald-500/40' };
    case 'TSTM':
      return { rank: 1, short: 'TSTM', label: 'General Thunder (TSTM)', color: '#38bdf8', badgeCls: 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/35' };
    default:
      return { rank: 0, short: '0/5 NONE', label: 'Level 0/5 — None', color: '#64748b', badgeCls: 'bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/30' };
  }
}

function intensityLabel(i: number): string {
  switch (i) {
    case 3:
      return '3 — Extremely Severe';
    case 2:
      return '2 — Significant';
    case 1:
      return '1 — Marginal';
    default:
      return '0 — Not Happening';
  }
}

function renderSevereHazard(
  points: SeverePoint[],
  hazard: 'tornado' | 'wind' | 'hail',
  spcLayer: any,
  showSpc: boolean,
  mds: MesoscaleDiscussion[],
  refs: RefsSevereSummary | null | undefined,
  showRefs: boolean,
  grp: L.LayerGroup
) {
  if (showRefs && refs?.overlay_url) {
    L.imageOverlay(resolveApiUrl(refs.overlay_url), refs.bounds as L.LatLngBoundsExpression, {
      pane: 'surfacePane',
      opacity: 0.72,
      interactive: false,
    }).addTo(grp);
  }

  if (showSpc && spcLayer?.features?.length) {
    L.geoJSON(spcLayer, {
      interactive: false,
      style: {
        color: '#facc15',
        weight: 1.5,
        dashArray: '4 4',
        fillColor: '#facc15',
        fillOpacity: 0.12,
      },
    }).addTo(grp);
  }

  // Render active SPC Mesoscale Discussion (MD) polygons when present for Arkansas
  for (const md of mds) {
    if (!md.geometry) continue;
    const mdLayer = L.geoJSON(
      { type: 'Feature', properties: { title: md.title }, geometry: md.geometry } as any,
      {
        pane: 'alertPane',
        style: {
          color: '#c084fc',
          weight: 2.2,
          dashArray: '6 4',
          fillColor: '#a855f7',
          fillOpacity: 0.14,
        },
      }
    );
    mdLayer.bindTooltip(
      `<div class="space-y-0.5"><div class="font-bold text-purple-300">${escapeHtml(md.title)}</div><div class="text-[11px] text-slate-200">${escapeHtml(md.concerning)}</div>${md.watch_probability ? `<div class="text-[11px] text-amber-300 font-semibold">Watch Prob: ${escapeHtml(md.watch_probability)}</div>` : ''}</div>`,
      { className: 'heeler-tooltip', sticky: true }
    );
    mdLayer.addTo(grp);
  }

  // Show location dots strictly inside Arkansas only (no out-of-state markers)
  for (const p of points.filter((pt) => pt.in_arkansas)) {
    const prob =
      hazard === 'tornado'
        ? p.tornado_prob_pct
        : hazard === 'wind'
        ? p.wind_prob_pct
        : p.hail_prob_pct;
    const intensity =
      hazard === 'tornado'
        ? p.tornado_intensity
        : hazard === 'wind'
        ? p.wind_intensity
        : p.hail_intensity;
    const color = severeProbColor(prob);
    const radius = prob === 0 ? 7 : Math.min(20, 9 + prob * 0.18);

    const marker = L.circleMarker([p.lat, p.lon], {
      radius,
      color: intensity >= 2 ? '#fef08a' : '#f8fafc',
      weight: intensity >= 2 ? 2.2 : 1.3,
      fillColor: color,
      fillOpacity: prob === 0 ? 0.5 : 0.9,
    });

    const refsLine =
      p.refs_uh25_pct != null
        ? `<div class="text-cyan-300">3km REFS: UH&gt;25 ${p.refs_uh25_pct}% · UH&gt;75 ${p.refs_uh75_pct ?? 0}% · &gt;50dBZ ${p.refs_maxref50_pct ?? 0}%</div>`
        : '';

    const winStr = p.arrival_time
      ? `${escapeHtml(p.arrival_time)} – ${escapeHtml(p.end_time ?? 'TBD')}`
      : 'None projected';
    const capeLine =
      p.peak_cape_jkg > 0 || p.peak_gust_mph > 0
        ? `<div class="text-slate-400">CAPE: ${p.peak_cape_jkg} J/kg · Gusts: ${p.peak_gust_mph} mph</div>`
        : '';

    marker.bindTooltip(
      `<div class="space-y-0.5">
        <div class="font-bold text-white">${escapeHtml(p.name)}, ${escapeHtml(p.state)}</div>
        <div>Official SPC Scale: <strong style="color:${spcLevelMeta(p.spc_category).color}">${spcLevelMeta(p.spc_category).label}</strong></div>
        <div>Probability: <strong class="font-mono text-amber-300">${prob}%</strong> (5% steps)</div>
        <div>Intensity: <strong>${intensityLabel(intensity)}</strong></div>
        <div class="text-slate-300">Window: ${winStr}</div>
        ${capeLine}
        ${refsLine}
      </div>`,
      { className: 'heeler-tooltip', direction: 'top' }
    );
    marker.addTo(grp);
  }
}

export function SeverePage({
  data,
  loading,
  outlookDay,
  onChangeOutlookDay,
  dark,
  viewMode,
  domainGeo,
  onSelectPoint,
  selectedPoint,
}: Props) {
  const [showSpc, setShowSpc] = useState(true);
  const [showRefs, setShowRefs] = useState(true);
  const refs = data?.refs_3km ?? null;
  const isCompact = viewMode !== 'desktop';
  const mapHeight = viewMode === 'phone' ? 'h-[380px]' : viewMode === 'tablet' ? 'h-[460px]' : 'h-[540px]';
  const mapZoom = viewMode === 'phone' ? 6.2 : 7.0;
  const activeMds = data?.mesoscale_discussions ?? [];
  const stormEnv = data?.storm_environment ?? null;
  const effectiveDay = data?.outlook_day ?? outlookDay;
  const maxSpcMeta = (data?.points ?? [])
    .filter((p) => p.in_arkansas)
    .reduce((best, p) => {
      const m = spcLevelMeta(p.spc_category);
      return m.rank > best.rank ? m : best;
    }, spcLevelMeta('NONE'));

  const legend = (
    <div className="flex flex-wrap items-center gap-3 text-[11px]">
      <span className="font-semibold text-slate-600 dark:text-slate-300">Prob (0–90%, 5% step):</span>
      {[
        { l: '0%', c: '#475569' },
        { l: '5%', c: '#06b6d4' },
        { l: '10–15%', c: '#eab308' },
        { l: '20–30%', c: '#f97316' },
        { l: '35–45%', c: '#ef4444' },
        { l: '50–60%', c: '#d946ef' },
        { l: '65–90%', c: '#a855f7' },
      ].map((x) => (
        <span key={x.l} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
          <span className="w-2.5 h-2.5 rounded-full" style={{ background: x.c }} />
          <span className="font-mono">{x.l}</span>
        </span>
      ))}
    </div>
  );

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <ShieldAlert className="w-5 h-5 text-rose-500 shrink-0" />
          <div>
            <h2 className="font-bold text-lg text-slate-900 dark:text-white flex flex-wrap items-center gap-2">
              <span>Severe Weather Probabilistic Maps — Day {outlookDay} Outlook</span>
              {data && (
                <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${maxSpcMeta.badgeCls}`}>
                  Official SPC: {maxSpcMeta.label}
                </span>
              )}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Independent 0%–90% probabilities (5% increments) · Intensity 0–3 · Official SPC Day 1–3 &amp; Live Mesoscale Discussions
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800">
            {(
              [
                { day: 1 as const, label: 'Day 1 (Today)' },
                { day: 2 as const, label: 'Day 2 (Tomorrow)' },
                { day: 3 as const, label: 'Day 3' },
              ]
            ).map((opt) => (
              <button
                key={opt.day}
                type="button"
                onClick={() => onChangeOutlookDay(opt.day)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  outlookDay === opt.day
                    ? 'bg-rose-600 text-white shadow'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-700 dark:text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={showSpc}
              onChange={(e) => setShowSpc(e.target.checked)}
              className="rounded border-slate-400 accent-cyan-500"
            />
            SPC Contours (gold)
          </label>
          {outlookDay <= 2 && (
            <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-700 dark:text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showRefs}
                onChange={(e) => setShowRefs(e.target.checked)}
                className="rounded border-slate-400 accent-fuchsia-500"
              />
              3km REFS Rotation Swath
            </label>
          )}
        </div>
      </div>

      {/* SPC Hatched Significant Severe Alert Banner */}
      {stormEnv?.significant_severe && (
        <div className="rounded-xl border-2 border-rose-500/70 bg-rose-500/15 dark:bg-rose-950/50 px-4 py-3 flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-rose-500 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-bold text-sm text-rose-700 dark:text-rose-200">
              SPC Hatched Significant Severe Risk Active (Day {effectiveDay})
            </p>
            <p className="text-xs text-rose-800 dark:text-rose-100/90">
              Official Storm Prediction Center hatched significant hazards intersecting Arkansas:{' '}
              <strong>{stormEnv.significant_hazards.join(' · ')}</strong>. Have multiple ways to receive warnings and review your shelter plan.
            </p>
          </div>
        </div>
      )}

      {/* Active NOAA SPC Mesoscale Discussions (Day 1 Real-Time Nowcast) */}
      {outlookDay === 1 && activeMds.length > 0 && (
        <div className="rounded-2xl border border-purple-500/40 bg-purple-950/10 dark:bg-purple-950/30 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Radio className="w-4 h-4 text-purple-500 shrink-0" />
              <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                Active NOAA SPC Mesoscale Discussions ({activeMds.length})
              </h3>
            </div>
            <span className="text-[11px] font-medium text-purple-700 dark:text-purple-300">
              Dashed purple outline on maps below
            </span>
          </div>
          <div className="grid grid-cols-1 gap-3">
            {activeMds.map((md) => (
              <div
                key={md.id}
                className="rounded-xl border border-purple-500/30 bg-white/80 dark:bg-slate-900/80 p-3.5 space-y-1.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-bold text-sm text-purple-700 dark:text-purple-300">{md.title}</span>
                    {md.watch_probability && (
                      <span className="px-2 py-0.5 rounded-full text-[11px] font-bold bg-amber-500/20 text-amber-700 dark:text-amber-300 border border-amber-500/35">
                        Watch Probability: {md.watch_probability}
                      </span>
                    )}
                  </div>
                  {safeExternalUrl(md.link) && (
                    <a
                      href={safeExternalUrl(md.link)!}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-xs font-semibold text-cyan-600 dark:text-cyan-400 hover:underline"
                    >
                      Official SPC MD <ExternalLink className="w-3 h-3" />
                    </a>
                  )}
                </div>
                <p className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                  {md.concerning} · <span className="font-normal text-slate-600 dark:text-slate-400">{md.areas_affected}</span>
                </p>
                <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{md.summary}</p>
                {md.valid_window && (
                  <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400">{md.valid_window}</p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Overnight / After-Dark Tornado Readiness Banner (Arkansas/Mid-South Specialty) */}
      {stormEnv?.nocturnal_tornado_risk && (
        <div className="rounded-xl border-2 border-purple-500/60 bg-purple-950/15 dark:bg-purple-950/45 px-4 py-3 flex items-start gap-3">
          <Moon className="w-5 h-5 text-purple-500 dark:text-purple-300 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-bold text-sm text-purple-900 dark:text-purple-100">
              Overnight / After-Dark Tornado Safety Advisory (Arkansas &amp; Mid-South)
            </p>
            <p className="text-xs text-purple-900/90 dark:text-purple-100/85 leading-relaxed">
              Nighttime tornadoes are invisible, often rain-wrapped, and ~2.5× deadlier than daytime storms. Keep a
              NOAA Weather Radio and loud smartphone alerts active before going to sleep, know your lowest-floor
              interior shelter now, and never rely on seeing or hearing a storm before taking cover.
            </p>
          </div>
        </div>
      )}

      {/* Storm Environment Diagnostics Strip */}
      {stormEnv && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-3">
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <Zap className="w-3.5 h-3.5 text-amber-500" /> Instability (CAPE)
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                {effectiveDay === 1 ? `${stormEnv.peak_cape_jkg.toLocaleString()} J/kg` : 'SPC Outlook'}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">{stormEnv.cape_label}</div>
            </div>

            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <RotateCw className={`w-3.5 h-3.5 ${(stormEnv.srh_0_1km ?? 0) >= 200 ? 'text-amber-500' : 'text-emerald-500'}`} /> Low-Level Spin (SRH)
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                {effectiveDay === 1 && stormEnv.srh_0_1km != null
                  ? `${stormEnv.srh_0_1km} m²/s²`
                  : effectiveDay === 1
                  ? 'N/A'
                  : `Day ${effectiveDay}`}
              </div>
              <div className={`text-[11px] ${stormEnv.hslc_risk ? 'text-amber-600 dark:text-amber-300 font-semibold' : 'text-slate-600 dark:text-slate-400'}`}>
                {stormEnv.hslc_risk
                  ? 'HSLC Spin Active!'
                  : stormEnv.srh_0_3km != null && effectiveDay === 1
                  ? `0–1km (0–3km: ${stormEnv.srh_0_3km})`
                  : 'NOAA RAP 13km 0–1km'}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <Wind className="w-3.5 h-3.5 text-cyan-500" /> Peak Gust Ceiling
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                {effectiveDay === 1 ? `${stormEnv.peak_gust_mph} mph` : 'Day ' + effectiveDay}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">
                {effectiveDay === 1 ? 'AR multi-model peak' : 'Regional severe outlook'}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <Thermometer className="w-3.5 h-3.5 text-sky-500" /> Freezing Level
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                {stormEnv.freezing_level_ft != null ? `~${stormEnv.freezing_level_ft.toLocaleString()} ft` : 'N/A'}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">
                {stormEnv.freezing_level_ft != null && stormEnv.freezing_level_ft <= 11500
                  ? 'AGL · Lower = larger hail'
                  : 'AGL · Hail melting zone'}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <Radio className="w-3.5 h-3.5 text-purple-500" /> SPC Hatched &amp; MDs
              </div>
              <div className="mt-1 text-base font-bold text-slate-900 dark:text-white">
                {stormEnv.significant_severe ? 'HATCHED ACTIVE' : 'None Hatched'}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">
                {outlookDay === 1
                  ? activeMds.length > 0
                    ? `${activeMds.length} active SPC MD${activeMds.length > 1 ? 's' : ''}`
                    : 'No active AR MDs'
                  : `Day ${outlookDay} SPC Outlook`}
              </div>
            </div>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">{stormEnv.environment_note}</p>
        </div>
      )}

      {/* Native 3 km NOAA REFS (14-Member Storm-Scale Ensemble — Operational HREF Successor) */}
      {refs && effectiveDay <= 2 && (
        <div className="rounded-2xl border border-fuchsia-500/30 bg-fuchsia-950/10 dark:bg-fuchsia-950/25 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <RotateCw className="w-4 h-4 text-fuchsia-500 shrink-0" />
              <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                Native {refs.resolution_km} km NOAA REFS ({refs.members}-Member Storm-Scale Ensemble · Day {refs.day})
              </h3>
            </div>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono font-semibold bg-fuchsia-500/15 text-fuchsia-700 dark:text-fuchsia-300 border border-fuchsia-500/30">
              Cycle {refs.cycle_label} · GRIB2 Direct
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 text-xs">
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Rotating Storms (UH&gt;25)</div>
              <div className={`mt-0.5 font-mono text-base font-bold ${refs.uh25_peak_pct >= 15 ? 'text-amber-500' : 'text-slate-900 dark:text-white'}`}>
                {refs.uh25_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">AR 2–5 km updraft peak</div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Supercell Tracks (UH&gt;75)</div>
              <div className={`mt-0.5 font-mono text-base font-bold ${refs.uh75_peak_pct >= 10 ? 'text-rose-500' : 'text-slate-900 dark:text-white'}`}>
                {refs.uh75_peak_pct}%{refs.uh150_peak_pct > 0 ? ` (>150: ${refs.uh150_peak_pct}%)` : ''}
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {refs.top_city ? `Peak near ${refs.top_city}` : 'Tornado/hail rotation'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Intense Cores (&gt;50 dBZ)</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                {refs.maxref50_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {refs.day === 1 ? `Lightning prob: ${refs.ltng_peak_pct}%` : 'Simulated 3 km radar'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">3km CAPE &gt;1000</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                {refs.cape1000_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {refs.day === 1 ? `>2000 J/kg: ${refs.cape2000_peak_pct}%` : 'Storm-scale fuel'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">0–3km Shear (&gt;200)</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                {refs.hlcy200_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">Low-level helicity</div>
            </div>
          </div>
          <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
            {refs.status_note}
            {refs.overlay_url && showRefs ? ' Shaded 3 km supercell rotation corridor is overlaid on the maps below.' : ''}
          </p>
        </div>
      )}

      {data && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-950/15 dark:bg-rose-950/30 px-4 py-3 flex items-start gap-2.5 text-sm">
          <Sparkles className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <p className="text-slate-800 dark:text-slate-200 leading-relaxed">{data.ai_discussion}</p>
        </div>
      )}

      {loading && !data ? (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 p-12 text-center text-sm text-slate-400">
          Analyzing convective parameters and SPC/NWP severe probabilities across Arkansas + 50 miles...
        </div>
      ) : (
        data && (
          <>
            {/* Day 1 & Day 2: Three Dedicated Maps (Tornado, Damaging Wind, Hail) · Day 3: Combined Severe Probability Map */}
            {effectiveDay === 3 ? (
              <ArkansasBaseMap
                title="Day 3 Combined Severe Probability Map"
                subtitle="Official NOAA SPC Day 3 Combined Tornado, Wind & Hail Probability (0%–90%)"
                badgeText="SPC DAY 3 SEVERE"
                badgeVariant={data.meta.ai_active ? 'ai' : 'official'}
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[data, showSpc, showRefs]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'wind', data.spc_overlays.wind, showSpc, activeMds, null, false, grp)
                }
                legend={legend}
              />
            ) : (
            <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'} gap-5`}>
              <ArkansasBaseMap
                title={`Day ${effectiveDay} Tornado Risk Map`}
                subtitle="0%–90% probability (5% increments) · Intensity 0–3"
                badgeText={`DAY ${effectiveDay} TORNADO`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[data, showSpc, showRefs]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'tornado', data.spc_overlays.tornado, showSpc, activeMds, refs, showRefs, grp)
                }
                legend={legend}
              />

              <ArkansasBaseMap
                title={`Day ${effectiveDay} Damaging Wind Risk Map`}
                subtitle="0%–90% probability (5% increments) · Intensity 0–3"
                badgeText={`DAY ${effectiveDay} WIND`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[data, showSpc, showRefs]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'wind', data.spc_overlays.wind, showSpc, activeMds, refs, showRefs, grp)
                }
                legend={legend}
              />

              <div className={viewMode === 'desktop' ? 'lg:col-span-2' : ''}>
                <ArkansasBaseMap
                  title={`Day ${effectiveDay} Hail Risk Map`}
                  subtitle="0%–90% probability (5% increments) · Intensity 0–3"
                  badgeText={`DAY ${effectiveDay} HAIL`}
                  badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                  dark={dark}
                  domainGeo={domainGeo}
                  heightClass={mapHeight}
                  initialZoom={mapZoom}
                  onSelectPoint={onSelectPoint}
                  selectedPoint={selectedPoint}
                  deps={[data, showSpc, showRefs]}
                  renderOverlays={(_map, grp) =>
                    renderSevereHazard(data.points, 'hail', data.spc_overlays.hail, showSpc, activeMds, refs, showRefs, grp)
                  }
                  legend={legend}
                />
              </div>
            </div>
            )}

            {/* Projected Town Arrival & End Times Table */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Clock className="w-4 h-4 text-cyan-400 shrink-0" />
                  <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                    Projected Storm Arrival &amp; End Times + Intensity Grades by Town/City
                  </h3>
                </div>
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  Intensity: 0 = None · 1 = Marginal · 2 = Significant · 3 = Extremely Severe
                </span>
              </div>
              {isCompact ? (
                <div className={`p-3 grid ${viewMode === 'tablet' ? 'grid-cols-2' : 'grid-cols-1'} gap-2.5 text-xs`}>
                  {data.points.filter((p) => p.in_arkansas).map((p) => (
                    <div
                      key={p.id}
                      className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5">
                          <span className="font-semibold text-slate-900 dark:text-white">
                            {p.name}, {p.state}
                          </span>
                          <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold border ${spcLevelMeta(p.spc_category).badgeCls}`}>
                            {spcLevelMeta(p.spc_category).short}
                          </span>
                        </div>
                        <span className="font-mono text-[11px] text-cyan-600 dark:text-cyan-400">
                          {p.arrival_time ?? '—'} → {p.end_time ?? '—'}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Tornado</div>
                          <div>
                            {p.tornado_prob_pct}% · <strong>{p.tornado_intensity}/3</strong>
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Wind</div>
                          <div>
                            {p.wind_prob_pct}% · <strong>{p.wind_intensity}/3</strong>
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Hail</div>
                          <div>
                            {p.hail_prob_pct}% · <strong>{p.hail_intensity}/3</strong>
                          </div>
                        </div>
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                        Peak CAPE: {p.peak_cape_jkg} J/kg · Peak Gust: {p.peak_gust_mph} mph
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 dark:bg-slate-950/70 text-slate-500 dark:text-slate-400 uppercase text-[11px]">
                    <tr>
                      <th className="px-4 py-2.5">Town / City</th>
                      <th className="px-4 py-2.5">SPC Level (0–5)</th>
                      <th className="px-4 py-2.5">Projected Arrival</th>
                      <th className="px-4 py-2.5">Projected End</th>
                      <th className="px-4 py-2.5">Tornado (Prob / Int)</th>
                      <th className="px-4 py-2.5">Wind (Prob / Int)</th>
                      <th className="px-4 py-2.5">Hail (Prob / Int)</th>
                      <th className="px-4 py-2.5">Peak CAPE / Gust</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                    {data.points.filter((p) => p.in_arkansas).map((p) => (
                      <tr key={p.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                        <td className="px-4 py-2 font-semibold text-slate-900 dark:text-white">
                          {p.name}, {p.state}
                        </td>
                        <td className="px-4 py-2">
                          <span className={`px-2 py-0.5 rounded text-[10.5px] font-bold border ${spcLevelMeta(p.spc_category).badgeCls}`}>
                            {spcLevelMeta(p.spc_category).short}
                          </span>
                        </td>
                        <td className="px-4 py-2 font-mono text-cyan-600 dark:text-cyan-400">
                          {p.arrival_time ?? '—'}
                        </td>
                        <td className="px-4 py-2 font-mono text-slate-600 dark:text-slate-300">
                          {p.end_time ?? '—'}
                        </td>
                        <td className="px-4 py-2 font-mono">
                          {p.tornado_prob_pct}% · <strong>{p.tornado_intensity}/3</strong>
                        </td>
                        <td className="px-4 py-2 font-mono">
                          {p.wind_prob_pct}% · <strong>{p.wind_intensity}/3</strong>
                        </td>
                        <td className="px-4 py-2 font-mono">
                          {p.hail_prob_pct}% · <strong>{p.hail_intensity}/3</strong>
                        </td>
                        <td className="px-4 py-2 font-mono text-slate-500 dark:text-slate-400">
                          {p.peak_cape_jkg} J/kg · {p.peak_gust_mph} mph
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              )}
            </div>
          </>
        )
      )}
    </div>
  );
}
