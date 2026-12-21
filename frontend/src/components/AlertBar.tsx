import { useEffect, useState } from 'react';
import { AlertTriangle, ChevronDown, ChevronUp, Info } from 'lucide-react';
import type { AlertItem } from '../types';

interface Props {
  alerts: AlertItem[];
  locationLabel: string;
  countyLabel?: string;
}

const CATEGORY_STYLES: Record<string, { bar: string; badge: string; label: string }> = {
  warning: {
    bar: 'bg-rose-950/90 border-rose-500/50 text-rose-100 dark:bg-rose-950/90',
    badge: 'bg-rose-600 text-white',
    label: 'WARNING',
  },
  watch: {
    bar: 'bg-amber-950/90 border-amber-500/50 text-amber-100',
    badge: 'bg-amber-500 text-slate-950',
    label: 'WATCH',
  },
  advisory: {
    bar: 'bg-sky-950/90 border-sky-500/50 text-sky-100',
    badge: 'bg-sky-500 text-slate-950',
    label: 'ADVISORY',
  },
  statement: {
    bar: 'bg-teal-950/90 border-teal-500/50 text-teal-100',
    badge: 'bg-teal-500 text-slate-950',
    label: 'STATEMENT',
  },
};

function alertPriority(a: AlertItem): number {
  if (a.is_emergency || a.damage_threat === 'CATASTROPHIC') return 0;
  if (a.damage_threat === 'DESTRUCTIVE') return 1;
  if (a.damage_threat === 'CONSIDERABLE') return 2;
  if (a.is_pds) return 3;
  if (a.category === 'warning') return 4;
  if (a.category === 'watch') return 5;
  if (a.category === 'advisory') return 6;
  return 7;
}

function formatTornadoDetection(raw: string): string {
  const u = raw.toUpperCase();
  if (u.includes('OBSERVED')) return 'Tornado Confirmed on Ground';
  if (u.includes('RADAR')) return 'Radar-Detected Rotation';
  return raw;
}

function alertVisualTier(a: AlertItem): { bar: string; badge: string; label: string; urgent: boolean } {
  if (a.is_emergency || a.damage_threat === 'CATASTROPHIC') {
    return {
      bar: 'bg-fuchsia-950 border-fuchsia-400 text-white shadow-lg shadow-fuchsia-950/50',
      badge: 'bg-fuchsia-500 text-white animate-pulse',
      label: 'EMERGENCY',
      urgent: true,
    };
  }
  if (a.damage_threat === 'DESTRUCTIVE') {
    return {
      bar: 'bg-rose-950 border-rose-400 text-rose-50 shadow-md',
      badge: 'bg-rose-500 text-white',
      label: 'DESTRUCTIVE WARNING',
      urgent: true,
    };
  }
  if (a.damage_threat === 'CONSIDERABLE') {
    return {
      bar: 'bg-rose-950/95 border-amber-400/70 text-rose-50 shadow-sm',
      badge: 'bg-amber-500 text-slate-950',
      label: 'CONSIDERABLE WARNING',
      urgent: true,
    };
  }
  if (a.is_pds) {
    return {
      bar: 'bg-orange-950 border-orange-400 text-orange-50 shadow-md',
      badge: 'bg-orange-500 text-slate-950',
      label: a.category === 'warning' ? 'DANGEROUS WARNING (PDS)' : 'DANGEROUS WATCH (PDS)',
      urgent: true,
    };
  }
  const base = CATEGORY_STYLES[a.category] ?? CATEGORY_STYLES.statement;
  return { ...base, urgent: false };
}

export function AlertBar({ alerts, locationLabel, countyLabel }: Props) {
  const [expanded, setExpanded] = useState(false);

  const localAlerts = alerts
    .filter((a) => a.local_match)
    .sort((a, b) => alertPriority(a) - alertPriority(b));

  useEffect(() => {
    if (localAlerts.length === 0 && expanded) {
      setExpanded(false);
    }
  }, [localAlerts.length, expanded]);

  // Only show the top warnings bar when the user's selected county is included in an active alert.
  if (localAlerts.length === 0) {
    return null;
  }

  const top = localAlerts[0];
  const style = alertVisualTier(top);
  const scopeLabel = countyLabel || locationLabel;

  return (
    <div className={`w-full border-b ${style.bar} transition-colors`}>
      <div className="max-w-[1520px] mx-auto px-4 py-2.5">
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((e) => !e)}
          className="w-full flex items-center justify-between gap-3 text-left cursor-pointer"
        >
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <AlertTriangle className={`w-4 h-4 shrink-0 ${style.urgent ? 'text-yellow-300' : 'text-amber-400'}`} />
            <span className={`px-2 py-0.5 rounded text-[11px] font-bold tracking-wider uppercase shrink-0 ${style.badge}`}>
              {style.label}
            </span>
            <span className="font-semibold text-sm truncate">
              {top.event} — {scopeLabel}
            </span>
            {top.expires && !Number.isNaN(Date.parse(top.expires)) && (
              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold bg-white/15 text-white/95 shrink-0">
                Until{' '}
                {new Date(top.expires).toLocaleTimeString('en-US', {
                  timeZone: 'America/Chicago',
                  hour: 'numeric',
                  minute: '2-digit',
                  timeZoneName: 'short',
                })}
              </span>
            )}
            {top.tornado_detection && (
              <span
                className={`px-1.5 py-0.5 rounded text-[10px] font-bold uppercase shrink-0 ${
                  top.tornado_detection.toUpperCase().includes('OBSERVED')
                    ? 'bg-red-500 text-white'
                    : 'bg-white/15 text-amber-200'
                }`}
              >
                {formatTornadoDetection(top.tornado_detection)}
              </span>
            )}
            {top.max_wind_gust && (
              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-white/15 text-amber-100 shrink-0">
                Wind {top.max_wind_gust}
              </span>
            )}
            {top.max_hail_size && (
              <span className="px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-white/15 text-cyan-100 shrink-0">
                Hail {top.max_hail_size}
              </span>
            )}
            {top.storm_motion && (
              <span className="hidden md:inline text-xs font-mono text-amber-200/95 shrink-0">
                · Moving {top.storm_motion}
              </span>
            )}
            <span className="hidden xl:inline text-xs opacity-80 truncate">
              {top.area_desc}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0 text-xs font-medium">
            <span className="px-2 py-0.5 rounded-full bg-white/10 whitespace-nowrap">
              {localAlerts.length} Active · {expanded ? 'Hide' : 'Tap for details'}
            </span>
            {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </div>
        </button>

        {expanded && (
          <div className="mt-3 pt-3 border-t border-white/15 space-y-3 max-h-96 overflow-y-auto pr-1">
            {localAlerts.map((a) => {
              const s = alertVisualTier(a);
              return (
                <div
                  key={a.id || `${a.event}-${a.area_desc}`}
                  className={`rounded-lg bg-slate-950/70 border p-3 text-xs space-y-1.5 ${
                    s.urgent ? 'border-fuchsia-400/60' : 'border-white/10'
                  }`}
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold uppercase ${s.badge}`}>
                      {s.label}
                    </span>
                    <span className="font-bold text-sm text-white">{a.event}</span>
                    <span className="px-1.5 py-0.5 rounded bg-cyan-500/25 text-cyan-200 font-semibold">
                      Includes {scopeLabel}
                    </span>
                    {a.damage_threat && (
                      <span className="px-1.5 py-0.5 rounded bg-fuchsia-500/30 text-fuchsia-200 font-bold uppercase text-[10px]">
                        Threat: {a.damage_threat}
                      </span>
                    )}
                    {a.tornado_detection && (
                      <span className="px-1.5 py-0.5 rounded bg-rose-500/30 text-rose-100 font-bold uppercase text-[10px]">
                        {formatTornadoDetection(a.tornado_detection)}
                      </span>
                    )}
                    {a.max_wind_gust && (
                      <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-200 font-mono text-[10px]">
                        Max Wind: {a.max_wind_gust}
                      </span>
                    )}
                    {a.max_hail_size && (
                      <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-200 font-mono text-[10px]">
                        Max Hail: {a.max_hail_size}
                      </span>
                    )}
                    {a.storm_motion && (
                      <span className="px-1.5 py-0.5 rounded bg-white/10 text-slate-100 font-mono text-[10px]">
                        Moving {a.storm_motion}
                      </span>
                    )}
                    <span className="text-slate-400 ml-auto">{a.sender_name}</span>
                  </div>
                  {a.is_pds && (
                    <p className="text-[11px] font-semibold text-orange-200">
                      PDS = Particularly Dangerous Situation — life-threatening severe storms are likely.
                    </p>
                  )}
                  {a.headline && <p className="font-medium text-slate-200">{a.headline}</p>}
                  {a.instruction && (
                    <div className="rounded-md border border-amber-400/40 bg-amber-500/15 px-2.5 py-2 text-amber-100 flex items-start gap-1.5">
                      <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-300" />
                      <div>
                        <span className="font-bold uppercase tracking-wide text-[10px] text-amber-300 block mb-0.5">
                          What to do now
                        </span>
                        <span className="leading-relaxed">{a.instruction}</span>
                      </div>
                    </div>
                  )}
                  <p className="text-slate-300">
                    <span className="font-semibold text-slate-200">Areas:</span> {a.area_desc}
                  </p>
                  <p className="text-slate-300 whitespace-pre-line leading-relaxed max-h-36 overflow-y-auto">
                    {a.description}
                  </p>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
