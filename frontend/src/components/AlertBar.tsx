import { useState } from 'react';
import { AlertTriangle, ChevronDown, ChevronUp, ShieldCheck, Info } from 'lucide-react';
import type { AlertItem } from '../types';

interface Props {
  alerts: AlertItem[];
  locationLabel: string;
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
      label: 'DESTRUCTIVE',
      urgent: true,
    };
  }
  if (a.damage_threat === 'CONSIDERABLE') {
    return {
      bar: 'bg-rose-950/95 border-amber-400/70 text-rose-50 shadow-sm',
      badge: 'bg-amber-500 text-slate-950',
      label: 'CONSIDERABLE',
      urgent: true,
    };
  }
  if (a.is_pds) {
    return {
      bar: 'bg-orange-950 border-orange-400 text-orange-50 shadow-md',
      badge: 'bg-orange-500 text-slate-950',
      label: 'PDS WATCH',
      urgent: true,
    };
  }
  const base = CATEGORY_STYLES[a.category] ?? CATEGORY_STYLES.statement;
  return { ...base, urgent: false };
}

export function AlertBar({ alerts, locationLabel }: Props) {
  const [expanded, setExpanded] = useState(false);

  if (alerts.length === 0) {
    return (
      <div className="w-full border-b border-emerald-500/25 bg-emerald-50/95 dark:bg-emerald-950/95 text-emerald-900 dark:text-emerald-200 px-4 py-2 text-xs sm:text-sm">
        <div className="max-w-[1520px] mx-auto flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-medium">
            <ShieldCheck className="w-4 h-4 text-emerald-500 shrink-0" />
            <span>
              No active NWS Advisories, Watches, Warnings, or Special Weather Statements for Arkansas + 50-mile buffer.
            </span>
          </div>
          <span className="hidden md:inline text-xs opacity-75">NWS Live Feed</span>
        </div>
      </div>
    );
  }

  const top = alerts[0];
  const style = alertVisualTier(top);
  const localCount = alerts.filter((a) => a.local_match).length;

  return (
    <div className={`w-full border-b ${style.bar} transition-colors`}>
      <div className="max-w-[1520px] mx-auto px-4 py-2.5">
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="w-full flex items-center justify-between gap-3 text-left cursor-pointer"
        >
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            <AlertTriangle className={`w-4 h-4 shrink-0 ${style.urgent ? 'text-yellow-300' : 'text-amber-400'}`} />
            <span className={`px-2 py-0.5 rounded text-[11px] font-bold tracking-wider uppercase shrink-0 ${style.badge}`}>
              {style.label}
            </span>
            <span className="font-semibold text-sm truncate">
              {top.event}
              {top.local_match ? ` — ${locationLabel}` : ''}
            </span>
            {top.tornado_detection && (
              <span
                className={`px-1.5 py-0.5 rounded text-[10px] font-bold uppercase shrink-0 ${
                  top.tornado_detection.toUpperCase().includes('OBSERVED')
                    ? 'bg-red-500 text-white'
                    : 'bg-white/15 text-amber-200'
                }`}
              >
                {top.tornado_detection}
              </span>
            )}
            {top.max_wind_gust && (
              <span className="hidden sm:inline px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-white/15 text-amber-100 shrink-0">
                Wind {top.max_wind_gust}
              </span>
            )}
            {top.max_hail_size && (
              <span className="hidden sm:inline px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-white/15 text-cyan-100 shrink-0">
                Hail {top.max_hail_size}
              </span>
            )}
            {top.storm_motion && (
              <span className="hidden lg:inline text-xs font-mono text-amber-200/95 shrink-0">
                · {top.storm_motion}
              </span>
            )}
            <span className="hidden xl:inline text-xs opacity-80 truncate">
              {top.area_desc}
            </span>
          </div>
          <div className="flex items-center gap-2 shrink-0 text-xs font-medium">
            <span className="px-2 py-0.5 rounded-full bg-white/10">
              {alerts.length} Active{localCount > 0 ? ` (${localCount} Local)` : ''}
            </span>
            {expanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </div>
        </button>

        {expanded && (
          <div className="mt-3 pt-3 border-t border-white/15 space-y-3 max-h-96 overflow-y-auto pr-1">
            {alerts.map((a) => {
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
                    {a.local_match && (
                      <span className="px-1.5 py-0.5 rounded bg-cyan-500/25 text-cyan-200 font-semibold">
                        Affects {locationLabel}
                      </span>
                    )}
                    {a.damage_threat && (
                      <span className="px-1.5 py-0.5 rounded bg-fuchsia-500/30 text-fuchsia-200 font-bold uppercase text-[10px]">
                        Threat: {a.damage_threat}
                      </span>
                    )}
                    {a.tornado_detection && (
                      <span className="px-1.5 py-0.5 rounded bg-rose-500/30 text-rose-100 font-bold uppercase text-[10px]">
                        Tornado: {a.tornado_detection}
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
                        {a.storm_motion}
                      </span>
                    )}
                    <span className="text-slate-400 ml-auto">{a.sender_name}</span>
                  </div>
                  {a.headline && <p className="font-medium text-slate-200">{a.headline}</p>}
                  <p className="text-slate-300">
                    <span className="font-semibold text-slate-200">Areas:</span> {a.area_desc}
                  </p>
                  <p className="text-slate-300 whitespace-pre-line leading-relaxed max-h-32 overflow-y-auto">
                    {a.description}
                  </p>
                  {a.instruction && (
                    <p className="text-amber-200/90 flex items-start gap-1.5 pt-1">
                      <Info className="w-3.5 h-3.5 shrink-0 mt-0.5" />
                      <span>{a.instruction}</span>
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
