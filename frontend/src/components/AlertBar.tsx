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
  const style = CATEGORY_STYLES[top.category] ?? CATEGORY_STYLES.statement;
  const localCount = alerts.filter((a) => a.local_match).length;

  return (
    <div className={`w-full border-b ${style.bar} transition-colors`}>
      <div className="max-w-[1520px] mx-auto px-4 py-2.5">
        <button
          type="button"
          onClick={() => setExpanded((e) => !e)}
          className="w-full flex items-center justify-between gap-3 text-left cursor-pointer"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
            <span className={`px-2 py-0.5 rounded text-[11px] font-bold tracking-wider uppercase shrink-0 ${style.badge}`}>
              {style.label}
            </span>
            <span className="font-semibold text-sm truncate">
              {top.event}
              {top.local_match ? ` — ${locationLabel}` : ''}
            </span>
            <span className="hidden md:inline text-xs opacity-80 truncate">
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
              const s = CATEGORY_STYLES[a.category] ?? CATEGORY_STYLES.statement;
              return (
                <div
                  key={a.id || `${a.event}-${a.area_desc}`}
                  className="rounded-lg bg-slate-950/60 border border-white/10 p-3 text-xs space-y-1.5"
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
