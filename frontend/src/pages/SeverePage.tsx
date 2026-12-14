import { useState } from 'react';
import L from 'leaflet';
import { ShieldAlert, Sparkles, Clock } from 'lucide-react';
import { ArkansasBaseMap } from '../components/ArkansasBaseMap';
import type { DomainGeoJson, SevereMapResponse, SeverePoint, ViewMode } from '../types';

interface Props {
  data: SevereMapResponse | null;
  loading: boolean;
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
  grp: L.LayerGroup
) {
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

    marker.bindTooltip(
      `<div class="space-y-0.5">
        <div class="font-bold text-white">${p.name}, ${p.state}</div>
        <div>Probability: <strong class="font-mono text-amber-300">${prob}%</strong> (5% steps)</div>
        <div>Intensity: <strong>${intensityLabel(intensity)}</strong></div>
        <div class="text-slate-300">Window: ${p.arrival_time ? `${p.arrival_time} – ${p.end_time ?? 'TBD'}` : 'None projected'}</div>
        <div class="text-slate-400">CAPE: ${p.peak_cape_jkg} J/kg · Gusts: ${p.peak_gust_mph} mph</div>
      </div>`,
      { className: 'heeler-tooltip', direction: 'top' }
    );
    marker.addTo(grp);
  }
}

export function SeverePage({ data, loading, dark, viewMode, domainGeo, onSelectPoint, selectedPoint }: Props) {
  const [showSpc, setShowSpc] = useState(true);
  const isCompact = viewMode !== 'desktop';
  const mapHeight = viewMode === 'phone' ? 'h-[380px]' : viewMode === 'tablet' ? 'h-[460px]' : 'h-[540px]';
  const mapZoom = viewMode === 'phone' ? 6.2 : 7.0;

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
          <ShieldAlert className="w-5 h-5 text-rose-500" />
          <div>
            <h2 className="font-bold text-lg text-slate-900 dark:text-white">
              Severe Weather Probabilistic Maps — Tornado, Damaging Wind & Hail
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Independent 0%–90% probabilities (5% increments) · Intensity Scale 0 (None) to 3 (Extremely Severe) · Town Arrival & End Times
            </p>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-700 dark:text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={showSpc}
            onChange={(e) => setShowSpc(e.target.checked)}
            className="rounded border-slate-400 accent-cyan-500"
          />
          Overlay Official SPC Reference Contours (dashed gold)
        </label>
      </div>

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
            {/* Three Large Dedicated Maps — Tornado, Damaging Wind, Hail */}
            <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'} gap-5`}>
              <ArkansasBaseMap
                title="Tornado Risk Map"
                subtitle="0%–90% probability (5% increments) · Intensity 0–3"
                badgeText="HEELER TORNADO"
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[data, showSpc]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'tornado', data.spc_overlays.tornado, showSpc, grp)
                }
                legend={legend}
              />

              <ArkansasBaseMap
                title="Damaging Wind Risk Map"
                subtitle="0%–90% probability (5% increments) · Intensity 0–3"
                badgeText="HEELER WIND"
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[data, showSpc]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'wind', data.spc_overlays.wind, showSpc, grp)
                }
                legend={legend}
              />

              <div className={viewMode === 'desktop' ? 'lg:col-span-2' : ''}>
                <ArkansasBaseMap
                  title="Hail Risk Map"
                  subtitle="0%–90% probability (5% increments) · Intensity 0–3"
                  badgeText="HEELER HAIL"
                  badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                  dark={dark}
                  domainGeo={domainGeo}
                  heightClass={mapHeight}
                  initialZoom={mapZoom}
                  onSelectPoint={onSelectPoint}
                  selectedPoint={selectedPoint}
                  deps={[data, showSpc]}
                  renderOverlays={(_map, grp) =>
                    renderSevereHazard(data.points, 'hail', data.spc_overlays.hail, showSpc, grp)
                  }
                  legend={legend}
                />
              </div>
            </div>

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
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-slate-900 dark:text-white">
                          {p.name}, {p.state}
                        </span>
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
