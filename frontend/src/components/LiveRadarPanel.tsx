import { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import {
  Radio,
  Play,
  Pause,
  SkipBack,
  SkipForward,
  RefreshCw,
  Layers,
  Compass,
  Clock,
  Film,
  Columns2,
  Square,
  Link2,
  Unlink2,
  Maximize2,
  Minimize2,
  Monitor,
  ShieldAlert,
  Target,
  Volume2,
  VolumeX,
  X,
  Zap,
  Sparkles,
  Satellite,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { api, resolveApiUrl } from '../api';
import { escapeHtml } from '../utils/sanitize';
import { usePageWake } from '../utils/pageWake';
import { AiFutureRadarPanel } from './AiFutureRadarPanel';
import {
  ArkansasBaseMap,
  getAlertSvgRenderer,
  getPinSvgRenderer,
  type MapSyncState,
} from './ArkansasBaseMap';
import type {
  AlertItem,
  DomainGeoJson,
  GoesResponse,
  GoesTimelineFrame,
  GroundStormReport,
  LocationSpec,
  ProbSevereCell,
  RadarMetaResponse,
  RadarScanEntry,
  RadarSweepResponse,
  StormReport,
  ViewMode,
} from '../types';

interface Props {
  location: LocationSpec;
  alerts: AlertItem[];
  dark: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint: (lat: number, lon: number) => void;
  currentTempF?: number | null;
}

function alertPolygonStyle(alert: AlertItem): { color: string; fillColor: string; fillOpacity: number; weight: number; dashArray?: string } {
  const ev = alert.event.toLowerCase();
  if (ev.includes('tornado warning') || ev.includes('tornado emergency')) {
    const observed = (alert.tornado_detection || '').toUpperCase().includes('OBSERVED');
    return {
      color: '#ff2e4c',
      fillColor: '#ef4444',
      fillOpacity: observed ? 0.28 : 0.18,
      weight: observed ? 3.5 : 2.8,
    };
  }
  if (ev.includes('severe thunderstorm warning')) {
    return { color: '#facc15', fillColor: '#eab308', fillOpacity: 0.14, weight: 2.5 };
  }
  if (ev.includes('flash flood warning')) {
    return { color: '#22c55e', fillColor: '#16a34a', fillOpacity: 0.16, weight: 2.5 };
  }
  if (ev.includes('winter storm warning') || ev.includes('ice storm warning') || ev.includes('blizzard')) {
    return { color: '#ec4899', fillColor: '#db2777', fillOpacity: 0.13, weight: 2.2 };
  }
  if (ev.includes('watch')) {
    return { color: '#f97316', fillColor: '#ea580c', fillOpacity: 0.08, weight: 1.8, dashArray: '6 4' };
  }
  return { color: '#38bdf8', fillColor: '#0284c7', fillOpacity: 0.10, weight: 1.8 };
}

function playWeatherAlertChime(kind: 'confirm' | 'severe' | 'tornado') {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    const notes: [number, number, number][] =
      kind === 'tornado'
        ? [
            [880, 0, 0.18],
            [1175, 0.2, 0.18],
            [880, 0.42, 0.18],
            [1175, 0.62, 0.24],
          ]
        : kind === 'severe'
        ? [
            [660, 0, 0.16],
            [880, 0.18, 0.22],
          ]
        : [
            [523.25, 0, 0.09],
            [659.25, 0.1, 0.12],
          ];
    for (const [freq, start, dur] of notes) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = kind === 'tornado' ? 'triangle' : 'sine';
      osc.frequency.setValueAtTime(freq, now + start);
      gain.gain.setValueAtTime(0.001, now + start);
      gain.gain.exponentialRampToValueAtTime(kind === 'confirm' ? 0.08 : 0.18, now + start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + start + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + start);
      osc.stop(now + start + dur + 0.02);
    }
    window.setTimeout(() => ctx.close().catch(() => {}), 1400);
  } catch {
    // Ignore if browser blocks audio playback
  }
}

interface PaneConfig {
  site: string;
  product: string;
  tilt: number;
}

const FRAME_COUNTS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

function pickSyncedGoesFrame(
  goesData: GoesResponse | null,
  activeFrameIso: string
): GoesTimelineFrame | null {
  const frames = goesData?.frames;
  if (!goesData || !frames || frames.length === 0) return null;
  const targetMs = activeFrameIso ? Date.parse(activeFrameIso) : Number.NaN;
  if (Number.isNaN(targetMs)) {
    return frames[frames.length - 1];
  }
  let best = frames[frames.length - 1];
  let bestDiff = Infinity;
  for (const fr of frames) {
    const ms = Date.parse(fr.scan_time_utc);
    if (Number.isNaN(ms)) continue;
    const diff = Math.abs(ms - targetMs);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = fr;
    }
  }
  return best;
}

function formatFrameFullTime(iso: string): string {
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const datePart = d.toLocaleDateString('en-US', {
      timeZone: 'America/Chicago',
      weekday: 'short',
      month: 'short',
      day: 'numeric',
    });
    const localTime = d.toLocaleTimeString('en-US', {
      timeZone: 'America/Chicago',
      hour: 'numeric',
      minute: '2-digit',
      timeZoneName: 'short',
    });
    return `${datePart} · ${localTime}`;
  } catch {
    return iso;
  }
}

function formatReportCentralTime(rawUtc: string): string {
  const s = (rawUtc || '').trim();
  if (!s) return '';
  try {
    const parsed = Date.parse(s);
    if (!Number.isNaN(parsed)) {
      return new Date(parsed).toLocaleTimeString('en-US', {
        timeZone: 'America/Chicago',
        hour: 'numeric',
        minute: '2-digit',
        timeZoneName: 'short',
      });
    }
    // Handle SPC CSV formats like "2315Z", "2315 UTC", "23:15Z", "2315"
    const m = s.match(/^(\d{2}):?(\d{2})\s*(Z|UTC)?$/i);
    if (m) {
      const hh = Number(m[1]);
      const mm = Number(m[2]);
      if (hh >= 0 && hh <= 23 && mm >= 0 && mm <= 59) {
        const now = new Date();
        const candidate = new Date(
          Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate(), hh, mm)
        );
        // If UTC clock rolled past midnight relative to the report, adjust by 1 day
        if (candidate.getTime() - now.getTime() > 6 * 3600_000) {
          candidate.setUTCDate(candidate.getUTCDate() - 1);
        }
        return candidate.toLocaleTimeString('en-US', {
          timeZone: 'America/Chicago',
          hour: 'numeric',
          minute: '2-digit',
          timeZoneName: 'short',
        });
      }
    }
  } catch {
    // Fall back to raw string
  }
  return s;
}

function friendlyProductLabel(id: string, fallback: string): string {
  switch ((id || '').toLowerCase()) {
    case 'ref':
    case 'reflectivity':
      return 'Rain & Hail';
    case 'vel':
    case 'velocity':
      return 'Wind Speed';
    case 'srv':
      return 'Rotation (SRV)';
    case 'cc':
      return 'Debris (CC)';
    case 'zdr':
      return 'Hail Check (ZDR)';
    case 'zdr_col':
      return '3D Updraft (ZDR Col)';
    case 'qpe_ra':
      return 'Rain Rate R(A)/KDP';
    case 'kdp':
      return 'Liquid Core (KDP)';
    case 'sw':
      return 'Turbulence';
    default:
      return fallback;
  }
}

function formatFrameShortTime(iso: string): string {
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  } catch {
    return iso;
  }
}

function formatFrameAge(iso: string): string {
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return '';
    const diffMin = Math.max(0, Math.round((Date.now() - d.getTime()) / 60000));
    if (diffMin <= 1) return 'just now';
    if (diffMin < 60) return `${diffMin}m ago`;
    const hrs = Math.floor(diffMin / 60);
    const rem = diffMin % 60;
    return rem > 0 ? `${hrs}h ${rem}m ago` : `${hrs}h ago`;
  } catch {
    return '';
  }
}

interface RadarPaneData {
  isMosaic: boolean;
  scans: RadarScanEntry[];
  mosaicSlice: { label: string; layer: string; scan_time: string }[];
  renderedFrames: Record<string, RadarSweepResponse>;
  totalFrames: number;
  loadedFrameCount: number;
  isBusy: boolean;
  error: string | null;
}

/**
 * Progressive Level II + Mosaic frame loader for one radar pane.
 * Only fetches when `enabled` is true (so Dual Radar Pane B costs zero work in Single mode).
 */
function useRadarPaneData(
  enabled: boolean,
  cfg: PaneConfig,
  frameCount: number,
  refreshNonce: number,
  meta: RadarMetaResponse | null,
  sweepCacheRef: React.MutableRefObject<Map<string, RadarSweepResponse>>
): RadarPaneData {
  const [scans, setScans] = useState<RadarScanEntry[]>([]);
  const [renderedFrames, setRenderedFrames] = useState<Record<string, RadarSweepResponse>>({});
  const [loadingCount, setLoadingCount] = useState<number>(0);
  const [listLoading, setListLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const loadGenRef = useRef<number>(0);

  const isMosaic = cfg.site === 'MOSAIC';

  const mosaicSlice = useMemo(() => {
    const all = meta?.mosaic_frames ?? [];
    if (!all.length) return [];
    return all.slice(-Math.min(frameCount, all.length));
  }, [meta, frameCount]);

  useEffect(() => {
    if (!enabled || isMosaic) {
      setScans([]);
      setRenderedFrames({});
      setError(null);
      setListLoading(false);
      setLoadingCount(0);
      return;
    }

    const gen = ++loadGenRef.current;
    let cancelled = false;
    setListLoading(true);
    setError(null);
    // Clear previous site/product sweeps immediately so stale imagery or TDS alerts never leak across switches
    setRenderedFrames({});
    setScans((prev) => (prev.length && prev[0]?.scan_key?.startsWith(cfg.site) ? prev : []));

    api
      .radarScans(cfg.site, frameCount)
      .then(async (listRes) => {
        if (cancelled || gen !== loadGenRef.current) return;
        const scanList = listRes.scans ?? [];
        setScans(scanList);
        setListLoading(false);

        if (!scanList.length) {
          setError(`No recent NEXRAD scans found for ${cfg.site}`);
          return;
        }

        const initialRendered: Record<string, RadarSweepResponse> = {};
        const toFetch: RadarScanEntry[] = [];
        for (const s of scanList) {
          const ck = `${cfg.site}|${cfg.product}|${cfg.tilt}|${s.scan_key}`;
          const hit = sweepCacheRef.current.get(ck);
          if (hit) {
            initialRendered[s.scan_key] = hit;
          } else {
            toFetch.push(s);
          }
        }
        setRenderedFrames(initialRendered);

        if (!toFetch.length) {
          setLoadingCount(0);
          return;
        }

        const orderedQueue = [...toFetch].reverse();
        setLoadingCount(orderedQueue.length);

        const fetchOne = async (entry: RadarScanEntry) => {
          try {
            const res = await api.radarSweep(cfg.site, cfg.product, cfg.tilt, entry.scan_key);
            if (cancelled || gen !== loadGenRef.current) return;
            const ck = `${cfg.site}|${cfg.product}|${cfg.tilt}|${entry.scan_key}`;
            sweepCacheRef.current.set(ck, res);
            if (sweepCacheRef.current.size > 48) {
              const oldestKey = sweepCacheRef.current.keys().next().value;
              if (oldestKey) sweepCacheRef.current.delete(oldestKey);
            }

            const img = new Image();
            img.src = resolveApiUrl(res.image_url);

            setRenderedFrames((prev) => ({ ...prev, [entry.scan_key]: res }));
          } catch (e) {
            if (!cancelled && gen === loadGenRef.current) {
              setError(e instanceof Error ? e.message : String(e));
            }
          } finally {
            if (!cancelled && gen === loadGenRef.current) {
              setLoadingCount((c) => Math.max(0, c - 1));
            }
          }
        };

        // Load the newest frame first so radar appears immediately
        const newestEntry = orderedQueue[0];
        const restQueue = orderedQueue.slice(1);
        if (newestEntry) {
          await fetchOne(newestEntry);
        }
        if (cancelled || gen !== loadGenRef.current) return;

        let cursor = 0;
        const workers = Array.from({ length: Math.min(3, restQueue.length) }, async () => {
          while (cursor < restQueue.length && !cancelled && gen === loadGenRef.current) {
            const next = restQueue[cursor++];
            await fetchOne(next);
          }
        });
        await Promise.all(workers);
      })
      .catch((e) => {
        if (!cancelled && gen === loadGenRef.current) {
          setScans([]);
          setRenderedFrames({});
          setListLoading(false);
          setLoadingCount(0);
          setError(e instanceof Error ? e.message : String(e));
        }
      });

    return () => {
      cancelled = true;
    };
  }, [enabled, isMosaic, cfg.site, cfg.product, cfg.tilt, frameCount, refreshNonce, sweepCacheRef]);

  const totalFrames = isMosaic ? mosaicSlice.length : scans.length;
  const loadedFrameCount = isMosaic
    ? mosaicSlice.length
    : scans.filter((s) => Boolean(renderedFrames[s.scan_key])).length;

  return {
    isMosaic,
    scans,
    mosaicSlice,
    renderedFrames,
    totalFrames,
    loadedFrameCount,
    isBusy: listLoading || loadingCount > 0,
    error,
  };
}

interface RadarPaneViewProps {
  paneId: 'A' | 'B';
  dualMode: boolean;
  expandedMode: boolean;
  viewMode: ViewMode;
  cfg: PaneConfig;
  onChangeCfg: (next: PaneConfig) => void;
  paneData: RadarPaneData;
  activeIdx: number;
  isPlaying: boolean;
  opacity: number;
  dark: boolean;
  meta: RadarMetaResponse | null;
  location: LocationSpec;
  domainGeo: DomainGeoJson | null;
  alerts: AlertItem[];
  showWarnings: boolean;
  stormReports: StormReport[];
  groundReports: GroundStormReport[];
  showReports: boolean;
  probSevereCells: ProbSevereCell[];
  showProbSevere: boolean;
  showRangeRings: boolean;
  goesData: GoesResponse | null;
  goesLayer: 'off' | 'ir' | 'vis' | 'fog' | 'ci';
  showGlmLightning: boolean;
  onSelectPoint: (lat: number, lon: number) => void;
  syncView: MapSyncState | null;
  onViewChange?: (center: [number, number], zoom: number, sourceId: string) => void;
}

function RadarPaneView({
  paneId,
  dualMode,
  expandedMode,
  viewMode,
  cfg,
  onChangeCfg,
  paneData,
  activeIdx,
  isPlaying,
  opacity,
  dark,
  meta,
  location,
  domainGeo,
  alerts,
  showWarnings,
  stormReports,
  groundReports,
  showReports,
  probSevereCells,
  showProbSevere,
  showRangeRings,
  goesData,
  goesLayer,
  showGlmLightning,
  onSelectPoint,
  syncView,
  onViewChange,
}: RadarPaneViewProps) {
  const { isMosaic, scans, mosaicSlice, renderedFrames, totalFrames, loadedFrameCount, isBusy, error } =
    paneData;

  const clampedIdx = totalFrames > 0 ? Math.min(activeIdx, totalFrames - 1) : 0;
  const activeScan = !isMosaic ? scans[clampedIdx] ?? scans[scans.length - 1] ?? null : null;

  const activeSweep: RadarSweepResponse | null = useMemo(() => {
    if (isMosaic) return null;
    const matchesCfg = (hit: RadarSweepResponse | undefined): hit is RadarSweepResponse =>
      !!hit && hit.site === cfg.site && hit.product === cfg.product;
    if (activeScan && matchesCfg(renderedFrames[activeScan.scan_key])) {
      return renderedFrames[activeScan.scan_key];
    }
    for (let i = scans.length - 1; i >= 0; i--) {
      const hit = renderedFrames[scans[i].scan_key];
      if (matchesCfg(hit)) return hit;
    }
    return null;
  }, [isMosaic, activeScan, renderedFrames, scans, cfg.site, cfg.product]);

  const activeMosaicFrame = isMosaic
    ? mosaicSlice[clampedIdx] ?? mosaicSlice[mosaicSlice.length - 1] ?? null
    : null;

  const activeFrameIso = isMosaic
    ? activeMosaicFrame?.scan_time ?? ''
    : activeSweep?.scan_time ?? activeScan?.scan_time ?? '';

  const syncedGoesFrame = useMemo(
    () => pickSyncedGoesFrame(goesData, activeFrameIso),
    [goesData, activeFrameIso]
  );

  const syncedGoesUrl = useMemo(() => {
    if (!goesData || goesLayer === 'off') return null;
    if (goesLayer === 'ci') {
      return goesData.overlays.ci_url ?? null;
    }
    if (goesLayer === 'vis' && !goesData.is_daytime) {
      return null;
    }
    if (syncedGoesFrame) {
      return goesLayer === 'ir'
        ? syncedGoesFrame.ir_url
        : goesLayer === 'fog'
        ? syncedGoesFrame.fog_url ?? syncedGoesFrame.ir_url
        : syncedGoesFrame.vis_url ?? goesData.overlays.vis_url ?? null;
    }
    return goesLayer === 'ir'
      ? goesData.overlays.ir_url
      : goesLayer === 'fog'
      ? goesData.overlays.fog_url ?? goesData.overlays.ir_url
      : goesData.overlays.vis_url ?? null;
  }, [goesData, goesLayer, syncedGoesFrame]);

  const syncedGlmPoints = useMemo(() => {
    if (!showGlmLightning || !goesData) return [];
    if (syncedGoesFrame) return syncedGoesFrame.lightning_points ?? [];
    return goesData.lightning_points ?? [];
  }, [showGlmLightning, goesData, syncedGoesFrame]);

  const activeProductSpec =
    meta?.products.find((p) => p.id === (isMosaic ? 'reflectivity' : cfg.product)) ?? null;
  const activeSiteObj = meta?.sites.find((s) => s.id === cfg.site);

  const mapHeightClass = expandedMode
    ? dualMode
      ? viewMode === 'phone'
        ? 'h-[360px]'
        : 'h-[calc(100vh-425px)] min-h-[360px]'
      : 'h-[calc(100vh-415px)] min-h-[380px]'
    : dualMode
    ? viewMode === 'phone'
      ? 'h-[340px]'
      : viewMode === 'tablet'
      ? 'h-[410px]'
      : 'h-[520px]'
    : viewMode === 'phone'
    ? 'h-[380px]'
    : viewMode === 'tablet'
    ? 'h-[480px]'
    : 'h-[580px]';

  const initialZoom = dualMode
    ? viewMode === 'tablet'
      ? 6.0
      : viewMode === 'phone'
      ? 6.1
      : 6.5
    : viewMode === 'phone'
    ? 6.2
    : 7.0;

  const legend = (
    <div className={`flex flex-wrap items-center justify-between gap-1.5 ${expandedMode ? 'text-[10.5px]' : 'text-xs'}`}>
      <div className={`flex flex-wrap items-center ${expandedMode ? 'gap-1.5' : 'gap-2.5'}`}>
        <span className="font-semibold text-slate-700 dark:text-slate-200">
          {isMosaic
            ? 'Rain & Hail (dBZ):'
            : `${friendlyProductLabel(activeProductSpec?.id ?? '', activeProductSpec?.short_label ?? 'Radar')}${
                activeProductSpec?.unit ? ` (${activeProductSpec.unit === 'kt' ? 'wind speed' : activeProductSpec.unit})` : ''
              }:`}
        </span>
        {(activeProductSpec?.legend ?? []).map(([lbl, color]) => (
          <span key={lbl} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
            <span className="w-2 h-2 rounded-sm border border-white/30" style={{ background: color }} />
            <span className="font-mono text-[10px]">{lbl}</span>
          </span>
        ))}
        {showReports &&
          (stormReports.length > 0 ||
            groundReports.some((r) => r.category === 'winter' || r.category === 'flood')) && (
          <span className="inline-flex items-center gap-1.5 pl-1.5 ml-1 border-l border-slate-300 dark:border-slate-700 text-[10.5px] text-slate-600 dark:text-slate-300">
            <span className="font-semibold text-slate-700 dark:text-slate-200">Reports:</span>
            <span className="text-rose-600 dark:text-rose-400 font-bold">T</span>=Tornado
            <span className="text-emerald-600 dark:text-emerald-400 font-bold">H</span>=Hail
            <span className="text-sky-600 dark:text-sky-400 font-bold">W</span>=Wind
            {groundReports.some(
              (r) =>
                r.category === 'winter' &&
                /(freezing|ice|sleet)/i.test(r.event)
            ) && (
              <>
                <span className="text-fuchsia-500 dark:text-fuchsia-400 font-bold">I</span>=Ice/Sleet
              </>
            )}
            {groundReports.some(
              (r) =>
                r.category === 'winter' &&
                !/(freezing|ice|sleet)/i.test(r.event)
            ) && (
              <>
                <span className="text-violet-600 dark:text-violet-400 font-bold">S</span>=Winter
              </>
            )}
            {groundReports.some((r) => r.category === 'flood') && (
              <>
                <span className="text-amber-600 dark:text-amber-400 font-bold">F</span>=Flood
              </>
            )}
          </span>
        )}
      </div>
      {activeProductSpec && (
        <span className="text-[11px] text-slate-500 dark:text-slate-400">
          {activeProductSpec.description}
        </span>
      )}
    </div>
  );

  const frameTimestampHud = activeFrameIso ? (
    <div
      className={`max-w-[265px] sm:max-w-xs rounded-lg bg-slate-950/88 backdrop-blur border border-cyan-500/35 shadow-lg tabular-nums ${
        expandedMode ? 'px-2 py-1' : 'px-2.5 py-1.5'
      }`}
    >
      <div className={`flex items-center gap-1.5 font-bold text-cyan-300 ${expandedMode ? 'text-[10.5px]' : 'text-[11px]'}`}>
        <Clock className="w-3 h-3 text-cyan-400 shrink-0" />
        <span>{formatFrameFullTime(activeFrameIso)}</span>
      </div>
      <div className="mt-0.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[10px] font-mono text-slate-300">
        <span className="px-1 py-0.2 rounded bg-cyan-500/20 text-cyan-200 font-semibold">
          {totalFrames > 0 ? clampedIdx + 1 : 0}/{totalFrames}
        </span>
        <span>{formatFrameAge(activeFrameIso)}</span>
        <span className="text-slate-500">·</span>
        <span>
          {isMosaic
            ? 'Regional Mosaic'
            : `${cfg.site} ${activeProductSpec?.short_label ?? ''} ${activeSweep?.tilt_label ?? `T${cfg.tilt}`}`}
        </span>
        {goesData && (goesLayer !== 'off' || (showGlmLightning && syncedGlmPoints.length > 0)) && (
          <>
            <span className="text-slate-500">·</span>
            <span className="text-indigo-300">
              GOES{' '}
              {(goesLayer === 'ci'
                ? goesData.scan_label_ct
                : syncedGoesFrame?.scan_label_ct ?? goesData.scan_label_ct
              ).replace(/\s+(CST|CDT)$/, '')}
            </span>
          </>
        )}
      </div>
      {!isMosaic && (activeSweep?.tds_detections?.length ?? 0) > 0 && (
        <div className="mt-1 inline-flex items-center gap-1.5 px-1.5 py-0.5 rounded bg-fuchsia-600/30 border border-fuchsia-400/70 text-[10px] font-bold text-fuchsia-200 animate-pulse">
          <ShieldAlert className="w-3 h-3 text-fuchsia-300 shrink-0" />
          <span>
            Possible TDS ({activeSweep!.tds_detections!.length}) · Verify NWS Warnings
          </span>
        </div>
      )}
      {!isMosaic && activeSweep?.qvp?.bright_band_detected && (
        <div
          className={`mt-1 flex flex-wrap items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] font-mono ${
            activeSweep.qvp.rapid_collapse
              ? 'bg-amber-500/25 border-amber-400/70 text-amber-200 font-bold'
              : 'bg-sky-500/18 border-sky-400/45 text-sky-200'
          }`}
          title="360° Azimuthal Quasi-Vertical Profile (QVP; Ryzhkov et al. 2016) dual-pol melting-layer bright band height & rolling 12-scan descent rate"
        >
          <span>
            QVP Melting Layer:{' '}
            {activeSweep.qvp.bright_band_agl_ft != null
              ? `${activeSweep.qvp.bright_band_agl_ft.toLocaleString()} ft AGL`
              : `${(activeSweep.qvp.bright_band_km ?? 0).toFixed(2)} km`}
            {activeSweep.qvp.descent_rate_ft_hr != null &&
              Math.abs(activeSweep.qvp.descent_rate_ft_hr) >= 150 && (
                <>
                  {' '}
                  ({activeSweep.qvp.descent_rate_ft_hr > 0 ? '+' : ''}
                  {activeSweep.qvp.descent_rate_ft_hr} ft/hr)
                </>
              )}
            {activeSweep.qvp.rapid_collapse ? ' · RAPID DESCENT' : ''}
          </span>
        </div>
      )}
      {!isMosaic &&
        cfg.product === 'zdr_col' &&
        (activeSweep?.zdr_column_meta?.max_above_minus10_km ?? 0) >= 0.4 && (
          <div
            className="mt-1 inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-pink-500/20 border border-pink-400/50 text-[10px] font-mono font-semibold text-pink-200"
            title="Supercooled liquid updraft penetration above the live -10°C wet-bulb hail-growth isotherm (Snyder et al. 2015; Kuster et al. 2019)"
          >
            ZDR Col &gt;-10°C: +{(activeSweep!.zdr_column_meta!.max_above_minus10_km ?? 0).toFixed(1)} km
            {(activeSweep?.zdr_column_meta?.active_updraft_gates ?? 0) > 0
              ? ` (${activeSweep!.zdr_column_meta!.active_updraft_gates!.toLocaleString()} updraft gates)`
              : ''}
          </div>
        )}
    </div>
  ) : null;

  const stableTiltsRef = useRef<{ site: string; tilts: RadarSweepResponse['tilts'] }>({
    site: cfg.site,
    tilts: [],
  });

  const tiltOptions = useMemo(() => {
    // Use the most complete tilt list across all loaded frames in the loop (newest full-volume scan wins ties)
    // so partial SAILS/low-level frames (1 tilt) never collapse the tilt bar and shift the radar map vertically.
    let best: RadarSweepResponse['tilts'] = [];
    for (let i = scans.length - 1; i >= 0; i--) {
      const t = renderedFrames[scans[i].scan_key]?.tilts;
      if (t && t.length > best.length) {
        best = t;
      }
    }
    if (!best.length && activeSweep?.tilts?.length) {
      best = activeSweep.tilts;
    }

    if (stableTiltsRef.current.site !== cfg.site) {
      stableTiltsRef.current = { site: cfg.site, tilts: best };
    } else if (best.length >= stableTiltsRef.current.tilts.length && best.length > 0) {
      stableTiltsRef.current = { site: cfg.site, tilts: best };
    } else if (stableTiltsRef.current.tilts.length > 0) {
      best = stableTiltsRef.current.tilts;
    }

    if (best.length > 0) return best;
    return [
      { tilt: 1, sweep_index: 0, angle_deg: 0.5, label: 'Tilt 1 (0.5°)' },
      { tilt: 2, sweep_index: 2, angle_deg: 0.9, label: 'Tilt 2 (0.9°)' },
      { tilt: 3, sweep_index: 4, angle_deg: 1.3, label: 'Tilt 3 (1.3°)' },
      { tilt: 4, sweep_index: 6, angle_deg: 1.8, label: 'Tilt 4 (1.8°)' },
    ];
  }, [cfg.site, scans, renderedFrames, activeSweep]);

  return (
    <div
      className={
        expandedMode
          ? 'flex flex-col min-h-0 min-w-0 gap-1'
          : 'space-y-2.5 min-w-0'
      }
    >
      {/* Per-Pane Site / View / Tilt Controls — Ultra-slim single-line bar in Full Window / Full Screen */}
      {expandedMode ? (
        <div className="shrink-0 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 px-2 py-1 shadow-sm flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            {dualMode && (
              <span
                className={`px-1.5 py-0.5 rounded text-[10px] font-extrabold uppercase tracking-wider ${
                  paneId === 'A'
                    ? 'bg-cyan-500/15 text-cyan-800 dark:text-cyan-300 border border-cyan-500/40'
                    : 'bg-violet-500/15 text-violet-800 dark:text-violet-300 border border-violet-500/40'
                }`}
              >
                {paneId}
              </span>
            )}
            <select
              aria-label={`Select radar site for Radar ${paneId}`}
              value={cfg.site}
              onChange={(e) => onChangeCfg({ ...cfg, site: e.target.value, tilt: 1 })}
              className="px-1.5 py-0.5 rounded-md bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px] font-semibold text-slate-900 dark:text-white focus:outline-none focus:border-cyan-500 cursor-pointer max-w-[165px]"
            >
              <optgroup label="Local Arkansas Radars">
                {(meta?.sites ?? [
                  { id: 'KLZK', name: 'Little Rock, AR', region: 'Central AR', lat: 34.8364, lon: -92.2622 },
                ]).map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name} ({s.id})
                  </option>
                ))}
              </optgroup>
              <optgroup label="Regional Overview">
                <option value="MOSAIC">Regional Mosaic</option>
              </optgroup>
            </select>

            {!isMosaic && (
              <select
                aria-label={`Select radar beam height for Radar ${paneId}`}
                value={cfg.tilt}
                onChange={(e) => onChangeCfg({ ...cfg, tilt: Number(e.target.value) })}
                className="px-1.5 py-0.5 rounded-md bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px] font-mono font-semibold text-slate-800 dark:text-slate-200 focus:outline-none focus:border-violet-500 cursor-pointer"
              >
                {tiltOptions.map((t) => (
                  <option key={t.tilt} value={t.tilt}>
                    {t.label}
                  </option>
                ))}
              </select>
            )}
          </div>

          {!isMosaic && (
            <div className="flex flex-wrap items-center gap-0.5">
              {(meta?.products ?? []).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  title={p.description}
                  onClick={() => onChangeCfg({ ...cfg, product: p.id })}
                  className={`px-1.5 py-0.5 rounded text-[10.5px] font-semibold transition cursor-pointer ${
                    cfg.product === p.id
                      ? 'bg-cyan-600 text-white'
                      : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-800 hover:border-cyan-500/60'
                  }`}
                >
                  {friendlyProductLabel(p.id, p.short_label)}
                </button>
              ))}
            </div>
          )}

          {error && (
            <span className="text-[10.5px] text-amber-700 dark:text-amber-300 truncate max-w-full">
              Warning: {error}
            </span>
          )}
        </div>
      ) : (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-3 shadow-sm space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              {dualMode && (
                <span
                  className={`px-2 py-0.5 rounded-md text-[10px] font-extrabold uppercase tracking-wider ${
                    paneId === 'A'
                      ? 'bg-cyan-500/15 text-cyan-800 dark:text-cyan-300 border border-cyan-500/40'
                      : 'bg-violet-500/15 text-violet-800 dark:text-violet-300 border border-violet-500/40'
                  }`}
                >
                  Radar {paneId}
                </span>
              )}
              <Compass className="w-4 h-4 text-cyan-500 shrink-0" />
              <select
                aria-label={`Select radar site for Radar ${paneId}`}
                value={cfg.site}
                onChange={(e) => onChangeCfg({ ...cfg, site: e.target.value, tilt: 1 })}
                className="px-2.5 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-900 dark:text-white focus:outline-none focus:border-cyan-500 cursor-pointer max-w-[260px]"
              >
                <optgroup label="Local Arkansas Radars (High-Detail Live)">
                  {(meta?.sites ?? [
                    { id: 'KLZK', name: 'Little Rock, AR', region: 'Central AR', lat: 34.8364, lon: -92.2622 },
                  ]).map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.name} ({s.id} · {s.region})
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Statewide Overview">
                  <option value="MOSAIC">Regional Mosaic (Full-State View)</option>
                </optgroup>
              </select>
            </div>

            {!isMosaic && (
              <div className="flex flex-wrap items-center gap-1">
                <span className="text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mr-0.5 inline-flex items-center gap-1">
                  <Layers className="w-3 h-3 text-cyan-500" /> View:
                </span>
                {(meta?.products ?? []).map((p) => (
                  <button
                    key={p.id}
                    type="button"
                    title={p.description}
                    onClick={() => onChangeCfg({ ...cfg, product: p.id })}
                    className={`px-2 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer ${
                      cfg.product === p.id
                        ? 'bg-cyan-600 text-white shadow'
                        : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-800 hover:border-cyan-500/60'
                    }`}
                  >
                    {friendlyProductLabel(p.id, p.short_label)}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Elevation Tilts Row */}
          {!isMosaic && (
            <div className="flex flex-wrap items-center gap-1 pt-2 border-t border-slate-200/80 dark:border-slate-800/80">
              <span
                title="Radar beam height — Tilt 1 (0.5°) looks closest to the ground; higher tilts look higher into storms."
                className="text-[10px] font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mr-1"
              >
                Beam Height:
              </span>
              {tiltOptions.map((t) => (
                <button
                  key={t.tilt}
                  type="button"
                  onClick={() => onChangeCfg({ ...cfg, tilt: t.tilt })}
                  className={`px-2 py-0.5 rounded-lg text-[11px] font-mono font-semibold transition cursor-pointer ${
                    cfg.tilt === t.tilt
                      ? 'bg-violet-600 text-white shadow'
                      : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-800 hover:border-violet-500/60'
                  }`}
                >
                  {t.label}
                </button>
              ))}
              <span className="hidden sm:inline text-[10px] text-slate-400 ml-1">
                (Lowest = closest to ground)
              </span>
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-300">
              Radar {paneId} warning: {error}
            </div>
          )}
        </div>
      )}

      {/* Radar Map Canvas */}
      <ArkansasBaseMap
        mapId={`radar-${paneId}`}
        syncView={syncView}
        onViewChange={onViewChange}
        title={
          isMosaic
            ? `${dualMode ? `Radar ${paneId}: ` : ''}Regional NEXRAD Mosaic — ${
                activeMosaicFrame ? formatFrameShortTime(activeMosaicFrame.scan_time) : 'Loading'
              }`
            : `${dualMode ? `Radar ${paneId}: ` : ''}${cfg.site} (${activeSiteObj?.name ?? 'NEXRAD'}) — ${
                activeSweep?.product_label ?? activeProductSpec?.label ?? 'Base Reflectivity'
              } · ${activeSweep?.tilt_label ?? `Tilt ${cfg.tilt}`}`
        }
        subtitle={
          activeFrameIso
            ? `Frame ${clampedIdx + 1}/${totalFrames} from ${formatFrameFullTime(activeFrameIso)}`
            : `Forecast Pin: ${location.name}, ${location.state}`
        }
        badgeText={
          isBusy
            ? `LOADING ${loadedFrameCount}/${totalFrames || '...'}`
            : isPlaying
            ? `LOOPING ${clampedIdx + 1}/${totalFrames}`
            : `PAUSED ${clampedIdx + 1}/${totalFrames}`
        }
        badgeVariant={paneId === 'B' && dualMode ? 'official' : 'ai'}
        dark={dark}
        domainGeo={domainGeo}
        heightClass={mapHeightClass}
        initialZoom={initialZoom}
        scrollWheelZoom={expandedMode}
        compact={expandedMode}
        showCursorRange={true}
        radarBeamContext={
          !isMosaic && (activeSweep || activeSiteObj)
            ? {
                siteId: cfg.site,
                siteLat: activeSweep?.site_lat ?? activeSiteObj!.lat,
                siteLon: activeSweep?.site_lon ?? activeSiteObj!.lon,
                elevationDeg:
                  activeSweep?.tilt_deg ??
                  (cfg.tilt === 1 ? 0.5 : cfg.tilt === 2 ? 0.9 : cfg.tilt === 3 ? 1.5 : cfg.tilt === 4 ? 2.4 : 3.4),
              }
            : null
        }
        onSelectPoint={onSelectPoint}
        selectedPoint={{
          lat: location.lat,
          lon: location.lon,
          label: `${location.name}, ${location.state}`,
        }}
        bottomLeftOverlay={frameTimestampHud}
        deps={[
          isMosaic,
          activeSweep?.image_url,
          activeSweep?.tds_detections,
          opacity,
          activeMosaicFrame?.layer,
          cfg.site,
          clampedIdx,
          goesData,
          goesLayer,
          syncedGoesUrl,
          syncedGlmPoints,
          showGlmLightning,
        ]}
        renderOverlays={(map, grp) => {
          // Time-synced NOAA GOES-19 Satellite underlay (moves in lockstep with each radar frame)
          if (goesData && goesLayer !== 'off' && syncedGoesUrl) {
            L.imageOverlay(resolveApiUrl(syncedGoesUrl), goesData.bounds, {
              opacity: goesLayer === 'vis' ? 0.62 : 0.68,
              interactive: false,
              pane: 'surfacePane',
            }).addTo(grp);
          }

          if (isMosaic) {
            const rawLayer = activeMosaicFrame?.layer ?? 'nexrad-n0q-900913';
            const layerName = /^(?:nexrad-n0q-900913(?:-m\d{2}m)?|ridge::USCOMP-N0Q-\d{12})$/.test(rawLayer)
              ? rawLayer
              : 'nexrad-n0q-900913';
            L.tileLayer(
              `https://mesonet.agron.iastate.edu/cache/tile.py/1.0.0/${layerName}/{z}/{x}/{y}.png`,
              {
                opacity,
                maxZoom: 13,
                maxNativeZoom: 10,
                pane: 'surfacePane',
                className: 'heeler-radar-crisp',
                attribution: 'Radar &copy; NOAA/IEM',
              }
            ).addTo(grp);
          } else if (activeSweep?.image_url && activeSweep.bounds) {
            L.imageOverlay(resolveApiUrl(activeSweep.image_url), activeSweep.bounds, {
              opacity,
              interactive: false,
              pane: 'surfacePane',
              className: 'heeler-radar-crisp',
            }).addTo(grp);

            const tower = L.circleMarker([activeSweep.site_lat, activeSweep.site_lon], {
              pane: 'pinPane',
              renderer: getPinSvgRenderer(map),
              radius: 5,
              color: '#facc15',
              weight: 2,
              fillColor: '#0f172a',
              fillOpacity: 0.95,
            });
            tower.bindTooltip(
              `<div class="font-bold text-amber-300">${escapeHtml(activeSweep.site)} NEXRAD Dome</div><div class="text-slate-200">${escapeHtml(activeSweep.site_name)}</div><div class="text-[11px] text-slate-400">Scan: ${escapeHtml(formatFrameFullTime(activeSweep.scan_time))}</div>`,
              { className: 'heeler-tooltip', direction: 'top' }
            );
            tower.addTo(grp);

            // Automated Dual-Pol Tornado Debris Signature (TDS) detections (Ryzhkov/Schultz CC + dBZ + freezing-level screen)
            if (activeSweep.tds_detections?.length) {
              const pinRenderer = getPinSvgRenderer(map);
              for (const tds of activeSweep.tds_detections) {
                if (!Number.isFinite(tds.lat) || !Number.isFinite(tds.lon)) continue;
                const minCc = Number.isFinite(tds.min_cc) ? tds.min_cc : 0;
                const maxDbz = Number.isFinite(tds.max_dbz) ? tds.max_dbz : 0;
                const htKm = Number.isFinite(tds.height_km) ? tds.height_km : 0;
                L.circleMarker([tds.lat, tds.lon], {
                  pane: 'pinPane',
                  renderer: pinRenderer,
                  interactive: false,
                  radius: 13,
                  color: '#e879f9',
                  weight: 2.5,
                  dashArray: '4 3',
                  fillColor: '#d946ef',
                  fillOpacity: 0.22,
                }).addTo(grp);

                const tdsDot = L.circleMarker([tds.lat, tds.lon], {
                  pane: 'pinPane',
                  renderer: pinRenderer,
                  radius: 6,
                  color: '#ffffff',
                  weight: 2,
                  fillColor: '#c026d3',
                  fillOpacity: 0.96,
                });
                const tdsHtml = `<div class="space-y-0.5">
                  <div class="font-bold text-fuchsia-300">⚠️ Possible Tornado Debris Signature (TDS)</div>
                  <div class="text-[11px] text-slate-100">Min CC: <strong>${minCc.toFixed(2)}</strong> · Max Ref: <strong>${maxDbz.toFixed(0)} dBZ</strong> · Beam Ht: ${htKm.toFixed(1)} km</div>
                  <div class="text-[10px] text-amber-200">Automated dual-pol radar check — follow official NWS Tornado Warnings</div>
                </div>`;
                tdsDot.bindTooltip(tdsHtml, { className: 'heeler-tooltip', direction: 'top' });
                tdsDot.bindPopup(tdsHtml, { className: 'heeler-tooltip' });
                tdsDot.addTo(grp);
              }
            }
          }

          // Time-synced NOAA GOES-19 GLM Total Lightning flashes (5-min bucket matched to active radar frame)
          if (showGlmLightning && syncedGlmPoints.length > 0) {
            const alertRenderer = getAlertSvgRenderer(map);
            for (const fl of syncedGlmPoints) {
              const fresh = fl.age_min <= 1.5;
              const marker = L.circleMarker([fl.lat, fl.lon], {
                pane: 'alertPane',
                renderer: alertRenderer,
                radius: fresh ? 4.2 : 3.0,
                color: fresh ? '#fef08a' : '#38bdf8',
                weight: fresh ? 1.5 : 1.0,
                fillColor: fresh ? '#facc15' : '#0ea5e9',
                fillOpacity: fresh ? 0.92 : 0.65,
              });
              marker.bindTooltip(
                `<div class="text-[11px]"><strong class="text-yellow-300">⚡ Lightning Flash</strong><div class="text-slate-200">${fl.age_min <= 0.4 ? 'Just now' : `${fl.age_min.toFixed(1)} min ago`}</div></div>`,
                { className: 'heeler-tooltip', direction: 'top' }
              );
              marker.addTo(grp);
            }
          }

          // NOAA GOES-19 Schultz 2σ Lightning Jump rapid-intensification cell halos
          if (showGlmLightning && goesData?.summary?.lightning_jump_cells?.length) {
            const alertRenderer = getAlertSvgRenderer(map);
            for (const cell of goesData.summary.lightning_jump_cells) {
              if (!Number.isFinite(cell.lat) || !Number.isFinite(cell.lon)) continue;
              const sigma = Number.isFinite(cell.sigma) ? cell.sigma : 2.0;
              const rateFpm = Number.isFinite(cell.rate_fpm) ? cell.rate_fpm : 0;
              const jumpHalo = L.circleMarker([cell.lat, cell.lon], {
                pane: 'alertPane',
                renderer: alertRenderer,
                radius: 13,
                color: '#f59e0b',
                weight: 2.5,
                dashArray: '4 3',
                fillColor: '#fbbf24',
                fillOpacity: 0.18,
              });
              jumpHalo.bindTooltip(
                `<div class="space-y-0.5"><div class="font-bold text-amber-300">⚡ Lightning Jump (+${sigma.toFixed(1)}σ · ${rateFpm.toFixed(0)} fl/min)</div><div class="text-[11px] text-slate-200">Rapid updraft intensification near ${escapeHtml(cell.nearest_hub)}</div></div>`,
                { className: 'heeler-tooltip', direction: 'top' }
              );
              jumpHalo.addTo(grp);
            }
          }

          // Calibrated GOES-19 Pre-Radar Convective Initiation (15–60m storm birth ahead of >=35 dBZ echoes)
          if ((showProbSevere || goesLayer === 'ci') && goesData?.summary?.ci_hotspots?.length) {
            const alertRenderer = getAlertSvgRenderer(map);
            for (const ci of goesData.summary.ci_hotspots) {
              if (!Number.isFinite(ci.lat) || !Number.isFinite(ci.lon) || ci.prob_pct < 25) continue;
              const ciHalo = L.circleMarker([ci.lat, ci.lon], {
                pane: 'alertPane',
                renderer: alertRenderer,
                radius: ci.prob_pct >= 50 ? 10 : 8,
                color: '#22d3ee',
                weight: 2.0,
                dashArray: '3 3',
                fillColor: '#06b6d4',
                fillOpacity: 0.20,
              });
              ciHalo.bindTooltip(
                `<div class="space-y-0.5"><div class="font-bold text-cyan-300">🛰️ Pre-Radar Storm Initiation (${Math.round(ci.prob_pct)}%)</div><div class="text-[11px] text-slate-200">15–60m convective birth near ${escapeHtml(ci.nearest_hub)}</div><div class="text-[10.5px] text-slate-300">Cloud Top: ${(Number(ci.tb13_c) || 0).toFixed(1)}°C · 15m Cooling: ${(Number(ci.cooling_15m_c) || 0).toFixed(1)}°C</div></div>`,
                { className: 'heeler-tooltip', direction: 'top' }
              );
              ciHalo.addTo(grp);
            }
          }
        }}
        staticDeps={[
          showWarnings,
          alerts,
          showReports,
          stormReports,
          groundReports,
          showProbSevere,
          probSevereCells,
          showRangeRings,
          showRangeRings ? location.lat : 0,
          showRangeRings ? location.lon : 0,
        ]}
        renderStaticOverlays={(map, grp) => {
          const alertRenderer = getAlertSvgRenderer(map);
          // Live NWS Storm-Based Warning Polygons (persistent across radar frame animation so popups never auto-close!)
          if (showWarnings && alerts.length > 0) {
            for (const al of alerts) {
              if (!al.geometry || !al.geometry.coordinates) continue;
              const style = alertPolygonStyle(al);
              const tags: string[] = [];
              if (al.tornado_detection) tags.push(`Tornado: ${al.tornado_detection}`);
              if (al.max_wind_gust) tags.push(`Max Wind: ${al.max_wind_gust}`);
              if (al.max_hail_size) tags.push(`Max Hail: ${al.max_hail_size}`);
              if (al.storm_motion) tags.push(al.storm_motion);
              const expTxt = al.expires && !Number.isNaN(Date.parse(al.expires))
                ? new Date(al.expires).toLocaleTimeString('en-US', {
                    timeZone: 'America/Chicago',
                    hour: 'numeric',
                    minute: '2-digit',
                    timeZoneName: 'short',
                  })
                : '';

              const poly = L.geoJSON(al.geometry, {
                pane: 'alertPane',
                renderer: alertRenderer,
                bubblingMouseEvents: false,
                style,
              } as L.GeoJSONOptions);
              poly.bindPopup(
                `<div style="min-width:210px;max-width:280px;font-family:system-ui,sans-serif;font-size:12px;line-height:1.4;">
                  <div style="font-weight:800;color:${style.color};font-size:13px;margin-bottom:3px;">${escapeHtml(al.event)}</div>
                  ${
                    tags.length
                      ? `<div style="font-size:11px;font-weight:700;color:#fde047;margin-bottom:4px;">${escapeHtml(tags.join(' · '))}</div>`
                      : ''
                  }
                  <div style="font-size:11px;color:#cbd5e1;margin-bottom:4px;"><strong>Areas:</strong> ${escapeHtml(al.area_desc.slice(0, 140))}</div>
                  ${expTxt ? `<div style="font-size:11px;color:#94a3b8;"><strong>Until:</strong> ${escapeHtml(expTxt)}</div>` : ''}
                  ${
                    al.instruction
                      ? `<div style="font-size:10.5px;color:#e2e8f0;margin-top:5px;border-top:1px solid #334155;padding-top:4px;">${escapeHtml(al.instruction.slice(0, 180))}</div>`
                      : ''
                  }
                </div>`,
                { className: 'heeler-tooltip' }
              );
              poly.bindTooltip(
                `<div class="font-bold" style="color:${style.color}">${escapeHtml(al.event)}</div>${
                  tags.length ? `<div class="text-[11px] text-amber-200">${escapeHtml(tags[0])}</div>` : ''
                }`,
                { sticky: true, className: 'heeler-tooltip' }
              );
              poly.addTo(grp);
            }
          }

          // Optional 25 / 50 / 100-mile Range Rings centered on active town
          if (showRangeRings) {
            for (const miles of [25, 50, 100]) {
              const meters = miles * 1609.344;
              L.circle([location.lat, location.lon], {
                radius: meters,
                color: dark ? '#38bdf8' : '#0284c7',
                weight: 1.2,
                opacity: 0.55,
                dashArray: '5 5',
                fill: false,
                interactive: false,
              }).addTo(grp);
              const northLat = location.lat + miles / 69.0;
              L.marker([northLat, location.lon], {
                interactive: false,
                icon: L.divIcon({
                  className: '',
                  html: `<div style="font:700 10px ui-monospace,monospace;color:${dark ? '#7dd3fc' : '#0369a1'};background:${dark ? 'rgba(15,23,42,0.82)' : 'rgba(255,255,255,0.88)'};padding:1px 4px;border-radius:4px;border:1px solid rgba(56,189,248,0.4);white-space:nowrap;transform:translate(-50%,-50%);">${miles} mi</div>`,
                  iconSize: [0, 0],
                }),
              }).addTo(grp);
            }
          }

          // Live Confirmed NOAA SPC Storm Reports (Tornado / Hail / Wind)
          if (showReports && stormReports.length > 0) {
            for (const rpt of stormReports) {
              const isTor = rpt.report_type === 'tornado';
              const isHail = rpt.report_type === 'hail';
              const fill = isTor ? '#ef4444' : isHail ? '#22c55e' : '#38bdf8';
              const badge = isTor ? 'T' : isHail ? 'H' : 'W';
              const m = L.marker([rpt.lat, rpt.lon], {
                pane: 'markerPane',
                icon: L.divIcon({
                  className: '',
                  html: `<div style="width:18px;height:18px;border-radius:${isTor ? '3px' : '9999px'};background:${fill};color:#020617;font:800 10px system-ui,sans-serif;display:flex;align-items:center;justify-content:center;border:1.5px solid #ffffff;box-shadow:0 1px 4px rgba(0,0,0,0.65);transform:translate(-50%,-50%);">${badge}</div>`,
                  iconSize: [0, 0],
                }),
              });
              const rptTimeCt = formatReportCentralTime(rpt.time_utc);
              const rptKind = isTor ? 'Tornado Report' : isHail ? 'Hail Report' : 'Wind Damage Report';
              m.bindPopup(
                `<div style="min-width:190px;max-width:260px;font-family:system-ui,sans-serif;font-size:12px;line-height:1.4;">
                  <div style="font-weight:800;color:${fill};margin-bottom:2px;">${rptKind}: ${escapeHtml(rpt.magnitude)}</div>
                  <div style="font-size:11px;color:#e2e8f0;">${escapeHtml(rpt.location)} (${escapeHtml(rpt.county)} Co., ${escapeHtml(rpt.state)})</div>
                  <div style="font-size:10.5px;color:#94a3b8;margin-bottom:4px;">Reported: ${escapeHtml(rptTimeCt)}</div>
                  ${rpt.comments ? `<div style="font-size:11px;color:#cbd5e1;border-top:1px solid #334155;padding-top:4px;">${escapeHtml(rpt.comments)}</div>` : ''}
                </div>`,
                { className: 'heeler-tooltip' }
              );
              m.bindTooltip(
                `<div class="font-bold" style="color:${fill}">${rptKind}: ${escapeHtml(rpt.magnitude)}</div><div class="text-[11px] text-slate-200">${escapeHtml(rpt.location)}, ${escapeHtml(rpt.state)} · ${escapeHtml(rptTimeCt)}</div>`,
                { direction: 'top', className: 'heeler-tooltip' }
              );
              m.addTo(grp);
            }
          }

          // Live Official NWS Local Storm Reports & CoCoRaHS/mPING Winter + Flood Ground Truth
          if (showReports && groundReports.length > 0) {
            for (const gr of groundReports) {
              if (gr.category !== 'winter' && gr.category !== 'flood') continue;
              const isWinter = gr.category === 'winter';
              const isIce = gr.event.toLowerCase().includes('freezing') || gr.event.toLowerCase().includes('ice') || gr.event.toLowerCase().includes('sleet');
              const fill = isIce ? '#e879f9' : isWinter ? '#a78bfa' : '#f59e0b';
              const badge = isIce ? 'I' : isWinter ? 'S' : 'F';
              const m = L.marker([gr.lat, gr.lon], {
                pane: 'markerPane',
                icon: L.divIcon({
                  className: '',
                  html: `<div style="width:18px;height:18px;border-radius:9999px;background:${fill};color:#020617;font:800 10px system-ui,sans-serif;display:flex;align-items:center;justify-content:center;border:1.5px solid #ffffff;box-shadow:0 1px 4px rgba(0,0,0,0.65);transform:translate(-50%,-50%);">${badge}</div>`,
                  iconSize: [0, 0],
                }),
              });
              m.bindPopup(
                `<div style="min-width:190px;max-width:260px;font-family:system-ui,sans-serif;font-size:12px;line-height:1.4;">
                  <div style="font-weight:800;color:${fill};margin-bottom:2px;">${escapeHtml(gr.event)}${gr.magnitude ? `: ${escapeHtml(gr.magnitude)}` : ''}</div>
                  <div style="font-size:11px;color:#e2e8f0;">${escapeHtml(gr.location)}${gr.county ? ` (${escapeHtml(gr.county)} Co., ${escapeHtml(gr.state)})` : ''}</div>
                  <div style="font-size:10.5px;color:#94a3b8;margin-bottom:4px;">${escapeHtml(gr.date_label)} ${escapeHtml(gr.time_label)} · ${escapeHtml(gr.source)}</div>
                  ${gr.remarks ? `<div style="font-size:11px;color:#cbd5e1;border-top:1px solid #334155;padding-top:4px;">${escapeHtml(gr.remarks)}</div>` : ''}
                </div>`,
                { className: 'heeler-tooltip' }
              );
              m.bindTooltip(
                `<div class="font-bold" style="color:${fill}">${escapeHtml(gr.event)}${gr.magnitude ? ` (${escapeHtml(gr.magnitude)})` : ''}</div><div class="text-[11px] text-slate-200">${escapeHtml(gr.location)} · ${escapeHtml(gr.source)}</div>`,
                { direction: 'top', className: 'heeler-tooltip' }
              );
              m.addTo(grp);
            }
          }

          // Live 2-Minute NOAA/CIMSS ProbSevere v3 Storm-Cell Polygons
          if (showProbSevere && probSevereCells.length > 0) {
            for (const cell of probSevereCells) {
              if (!cell.geometry || cell.prob_severe < 15) continue;
              const col =
                cell.prob_severe >= 90
                  ? '#d946ef'
                  : cell.prob_severe >= 70
                  ? '#ef4444'
                  : cell.prob_severe >= 50
                  ? '#f97316'
                  : '#facc15';
              const poly = L.geoJSON(cell.geometry, {
                pane: 'alertPane',
                renderer: alertRenderer,
                bubblingMouseEvents: false,
                style: {
                  color: col,
                  weight: cell.prob_severe >= 70 ? 2.4 : 1.8,
                  fillColor: col,
                  fillOpacity: 0.16,
                  dashArray: cell.prob_severe >= 50 ? undefined : '4 3',
                },
              } as L.GeoJSONOptions);
              const pSev = Math.round(Number(cell.prob_severe) || 0);
              const pTor = Math.round(Number(cell.prob_tor) || 0);
              const pWind = Math.round(Number(cell.prob_wind) || 0);
              const pHail = Math.round(Number(cell.prob_hail) || 0);
              const cRef = Math.round(Number(cell.comp_ref_dbz) || 0);
              const hailTxt = Number(cell.mesh_in) >= 0.5 ? ` · Est. Hail: ${Number(cell.mesh_in).toFixed(2)}"` : '';
              const ljTxt = cell.lightning_jump ? ' · Lightning Surging' : '';
              poly.bindPopup(
                `<div style="min-width:195px;max-width:255px;font-family:system-ui,sans-serif;font-size:12px;line-height:1.4;">
                  <div style="font-weight:800;color:${col};margin-bottom:3px;">Live Storm Cell — ${pSev}% Severe</div>
                  <div style="font-size:11px;color:#e2e8f0;">Tornado: <strong>${pTor}%</strong> · Wind: <strong>${pWind}%</strong> · Hail: <strong>${pHail}%</strong></div>
                  <div style="font-size:10.5px;color:#cbd5e1;margin-top:2px;">Peak Reflectivity: ${cRef} dBZ${escapeHtml(hailTxt)}${escapeHtml(ljTxt)}</div>
                  <div style="font-size:10px;color:#94a3b8;margin-top:3px;">NOAA / CIMSS ProbSevere v3 (2-min storm track)</div>
                </div>`,
                { className: 'heeler-tooltip' }
              );
              poly.bindTooltip(
                `<div class="font-bold" style="color:${col}">Storm Cell: ${pSev}% Severe</div><div class="text-[11px] text-slate-200">Tor ${pTor}% · Wind ${pWind}% · Hail ${pHail}%${escapeHtml(hailTxt)}</div>`,
                { sticky: true, className: 'heeler-tooltip' }
              );
              poly.addTo(grp);
            }
          }
        }}
        legend={legend}
      />
    </div>
  );
}

export function LiveRadarPanel({ location, alerts, dark, viewMode, domainGeo, onSelectPoint, currentTempF }: Props) {
  const [meta, setMeta] = useState<RadarMetaResponse | null>(null);
  const [liveAlerts, setLiveAlerts] = useState<AlertItem[]>(alerts);
  const [showWarnings, setShowWarnings] = useState<boolean>(true);
  const [stormReports, setStormReports] = useState<StormReport[]>([]);
  const [groundReports, setGroundReports] = useState<GroundStormReport[]>([]);
  const [showReports, setShowReports] = useState<boolean>(true);
  const [probSevereCells, setProbSevereCells] = useState<ProbSevereCell[]>([]);
  const [showProbSevere, setShowProbSevere] = useState<boolean>(true);
  const [showRangeRings, setShowRangeRings] = useState<boolean>(false);
  const [goesData, setGoesData] = useState<GoesResponse | null>(null);
  const [goesLayer, setGoesLayer] = useState<'off' | 'ir' | 'vis' | 'fog' | 'ci'>('off');
  const [showGlmLightning, setShowGlmLightning] = useState<boolean>(false);
  const [chimeEnabled, setChimeEnabled] = useState<boolean>(false);
  const [newAlertBanner, setNewAlertBanner] = useState<string | null>(null);
  const seenAlertIdsRef = useRef<Set<string>>(new Set(alerts.map((a) => a.id)));
  const [dualMode, setDualMode] = useState<boolean>(false);
  const [aiFutureMode, setAiFutureMode] = useState<boolean>(false);
  const [syncPanZoom, setSyncPanZoom] = useState<boolean>(true);
  const [syncView, setSyncView] = useState<MapSyncState | null>(null);

  const [paneACfg, setPaneACfg] = useState<PaneConfig>({
    site: 'KLZK',
    product: 'reflectivity',
    tilt: 1,
  });
  const [paneBCfg, setPaneBCfg] = useState<PaneConfig>({
    site: 'KLZK',
    product: 'velocity',
    tilt: 1,
  });

  const [opacity, setOpacity] = useState<number>(0.85);
  const [frameCount, setFrameCount] = useState<number>(6); // User-selectable 3..16
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [speedMs, setSpeedMs] = useState<number>(650);
  const [activeIdx, setActiveIdx] = useState<number>(5);
  const [refreshNonce, setRefreshNonce] = useState<number>(0);
  const [expandedMode, setExpandedMode] = useState<boolean>(false);
  const [isNativeFullscreen, setIsNativeFullscreen] = useState<boolean>(false);
  const [showPhoneLayers, setShowPhoneLayers] = useState<boolean>(false);
  const isPhoneView = viewMode === 'phone';
  const panelRef = useRef<HTMLElement | null>(null);
  const { tabVisible, resumeTick } = usePageWake();
  const lastScanRefreshRef = useRef<number>(Date.now());
  const lastReportsFetchRef = useRef<number>(0);
  const lastProbSevereFetchRef = useRef<number>(0);
  const lastGoesFetchRef = useRef<number>(0);

  // Load live NOAA SPC confirmed storm reports (auto-refreshed every 3 min + wake catch-up)
  useEffect(() => {
    if (!tabVisible) return;
    let cancelled = false;
    const loadReports = () => {
      lastReportsFetchRef.current = Date.now();
      api
        .stormReports()
        .then((r) => {
          if (!cancelled) setStormReports(r.reports ?? []);
        })
        .catch(() => {});
      api
        .groundReports()
        .then((g) => {
          if (!cancelled) setGroundReports(g.reports ?? []);
        })
        .catch(() => {});
    };
    if (lastReportsFetchRef.current === 0 || Date.now() - lastReportsFetchRef.current >= 180_000) {
      loadReports();
    }
    const id = window.setInterval(loadReports, 180_000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [tabVisible, resumeTick]);

  // Load live 2-minute NOAA/CIMSS ProbSevere v3 storm-cell tracks (+ wake catch-up)
  useEffect(() => {
    if (!tabVisible) return;
    let cancelled = false;
    const loadProbSevere = () => {
      lastProbSevereFetchRef.current = Date.now();
      api
        .probSevere()
        .then((r) => {
          if (!cancelled) setProbSevereCells(r.domain_cells ?? []);
        })
        .catch(() => {});
    };
    if (lastProbSevereFetchRef.current === 0 || Date.now() - lastProbSevereFetchRef.current >= 120_000) {
      loadProbSevere();
    }
    const id = window.setInterval(loadProbSevere, 120_000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [tabVisible, resumeTick]);

  // Load live NOAA GOES-19 Satellite + GLM Total Lightning (auto-refreshed every 5 min + wake catch-up)
  useEffect(() => {
    if (!tabVisible) return;
    let cancelled = false;
    const loadGoes = () => {
      lastGoesFetchRef.current = Date.now();
      api
        .goes()
        .then((g) => {
          if (!cancelled) setGoesData(g);
        })
        .catch(() => {});
    };
    if (lastGoesFetchRef.current === 0 || Date.now() - lastGoesFetchRef.current >= 180_000) {
      loadGoes();
    }
    const id = window.setInterval(loadGoes, 300_000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [tabVisible, resumeTick]);

  // Keep active GOES layer synchronized with live day/night & pre-storm CI overlay availability
  useEffect(() => {
    if (!goesData) return;
    if (goesLayer === 'ci' && !goesData.overlays?.ci_url) {
      setGoesLayer('off');
    } else if (goesLayer === 'vis' && !goesData.is_daytime) {
      setGoesLayer('ir');
    }
  }, [goesData, goesLayer]);

  // Preload active GOES-19 timeline frame PNGs into browser cache for flicker-free synced radar playback
  useEffect(() => {
    if (!goesData || goesLayer === 'off') return;
    if (goesLayer === 'ci') {
      if (goesData.overlays.ci_url) {
        const img = new Image();
        img.src = resolveApiUrl(goesData.overlays.ci_url);
      }
      return;
    }
    if (!goesData.frames?.length) return;
    for (const fr of goesData.frames) {
      const url =
        goesLayer === 'ir'
          ? fr.ir_url
          : goesLayer === 'fog'
          ? fr.fog_url ?? fr.ir_url
          : fr.vis_url ?? fr.ir_url;
      if (url) {
        const img = new Image();
        img.src = resolveApiUrl(url);
      }
    }
  }, [goesData, goesLayer]);

  const alertsInitRef = useRef<boolean>(false);

  // Sync liveAlerts from App's single global 2-minute /api/alerts poller (no duplicate network polling!)
  // and trigger the optional audio chime + banner whenever a new Tornado/Severe/Flash Flood warning arrives.
  useEffect(() => {
    setLiveAlerts(alerts);
    if (!alertsInitRef.current) {
      alertsInitRef.current = true;
      for (const a of alerts) seenAlertIdsRef.current.add(a.id);
      return;
    }
    if (chimeEnabled) {
      for (const al of alerts) {
        if (!seenAlertIdsRef.current.has(al.id)) {
          seenAlertIdsRef.current.add(al.id);
          const ev = al.event.toLowerCase();
          if (ev.includes('tornado warning') || ev.includes('tornado emergency')) {
            playWeatherAlertChime('tornado');
            setNewAlertBanner(`NEW ${al.event}: ${al.area_desc}`);
          } else if (
            ev.includes('severe thunderstorm warning') ||
            ev.includes('flash flood warning')
          ) {
            playWeatherAlertChime('severe');
            setNewAlertBanner(`NEW ${al.event}: ${al.area_desc}`);
          }
        }
      }
    } else {
      for (const al of alerts) seenAlertIdsRef.current.add(al.id);
    }
  }, [alerts, chimeEnabled]);

  const toggleAlertChime = () => {
    setChimeEnabled((prev) => {
      const next = !prev;
      if (next) {
        playWeatherAlertChime('confirm');
      }
      return next;
    });
  };

  const polygonAlertCount = useMemo(
    () => liveAlerts.filter((a) => Boolean(a.geometry && a.geometry.coordinates)).length,
    [liveAlerts]
  );

  const totalReportCount = useMemo(
    () =>
      stormReports.length +
      groundReports.filter((r) => r.category === 'winter' || r.category === 'flood').length,
    [stormReports, groundReports]
  );

  // Sync native browser Fullscreen state & Escape key cleanly
  useEffect(() => {
    const onFsChange = () => {
      const fsActive = Boolean(document.fullscreenElement);
      setIsNativeFullscreen(fsActive);
      if (!fsActive) {
        // When exiting native fullscreen via Esc, also exit full-window mode cleanly
        setExpandedMode(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && expandedMode && !document.fullscreenElement) {
        setExpandedMode(false);
      }
    };
    document.addEventListener('fullscreenchange', onFsChange);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('fullscreenchange', onFsChange);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [expandedMode]);

  // Lock background page scroll while in Full Window / Full Screen monitor mode
  useEffect(() => {
    if (!expandedMode) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = prevOverflow;
    };
  }, [expandedMode]);

  // Automatic live radar scan refresh every 5 minutes (+ immediate wake catch-up if >= 3m old)
  useEffect(() => {
    if (!tabVisible) return;
    if (Date.now() - lastScanRefreshRef.current >= 180_000) {
      lastScanRefreshRef.current = Date.now();
      setRefreshNonce((n) => n + 1);
    }
    const interval = window.setInterval(() => {
      lastScanRefreshRef.current = Date.now();
      setRefreshNonce((n) => n + 1);
    }, 300_000);
    return () => window.clearInterval(interval);
  }, [tabVisible, resumeTick]);

  const toggleFullWindow = () => {
    if (expandedMode) {
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      }
      setExpandedMode(false);
    } else {
      setExpandedMode(true);
    }
  };

  const toggleFullScreen = async () => {
    if (document.fullscreenElement) {
      await document.exitFullscreen().catch(() => {});
      setExpandedMode(false);
      return;
    }
    setExpandedMode(true);
    if (panelRef.current?.requestFullscreen) {
      try {
        await panelRef.current.requestFullscreen();
      } catch {
        // Gracefully remain in Full Window mode if browser blocks native fullscreen
      }
    }
  };

  // Shared sweep cache across Radar A and Radar B
  const sweepCacheRef = useRef<Map<string, RadarSweepResponse>>(new Map());
  const syncSeqRef = useRef<number>(0);
  const preFailoverSitesRef = useRef<{ a: string; b: string } | null>(null);
  const paneASiteRef = useRef<string>(paneACfg.site);
  const paneBSiteRef = useRef<string>(paneBCfg.site);
  paneASiteRef.current = paneACfg.site;
  paneBSiteRef.current = paneBCfg.site;

  useEffect(() => {
    api
      .radarMeta()
      .then((m) => {
        setMeta(m);
        // During Cloudflare Edge failover (home PC offline), seamlessly switch to live Regional NEXRAD Mosaic,
        // remembering pre-failover sites so we automatically restore native NEXRAD once Primary/K1 recovers.
        if (m.sites?.length === 1 && m.sites[0].id === 'MOSAIC') {
          if (
            !preFailoverSitesRef.current &&
            (paneASiteRef.current !== 'MOSAIC' || paneBSiteRef.current !== 'MOSAIC')
          ) {
            preFailoverSitesRef.current = { a: paneASiteRef.current, b: paneBSiteRef.current };
          }
          setPaneACfg((prev) => (prev.site === 'MOSAIC' ? prev : { ...prev, site: 'MOSAIC' }));
          setPaneBCfg((prev) => (prev.site === 'MOSAIC' ? prev : { ...prev, site: 'MOSAIC' }));
        } else if (m.sites && m.sites.length > 1 && preFailoverSitesRef.current) {
          const saved = preFailoverSitesRef.current;
          preFailoverSitesRef.current = null;
          const validIds = new Set([...m.sites.map((s) => s.id), 'MOSAIC']);
          const fallbackSite = m.sites[0].id;
          setPaneACfg((prev) =>
            prev.site === 'MOSAIC' ? { ...prev, site: validIds.has(saved.a) ? saved.a : fallbackSite } : prev
          );
          setPaneBCfg((prev) =>
            prev.site === 'MOSAIC' ? { ...prev, site: validIds.has(saved.b) ? saved.b : fallbackSite } : prev
          );
        }
      })
      .catch(console.error);
  }, [refreshNonce]);

  const paneAData = useRadarPaneData(!aiFutureMode, paneACfg, frameCount, refreshNonce, meta, sweepCacheRef);
  const paneBData = useRadarPaneData(
    dualMode && !aiFutureMode,
    paneBCfg,
    frameCount,
    refreshNonce,
    meta,
    sweepCacheRef
  );

  // Keep activeIdx clamped to valid range of Radar A timeline
  const totalFrames = paneAData.totalFrames;
  useEffect(() => {
    if (totalFrames > 0 && activeIdx >= totalFrames) {
      setActiveIdx(totalFrames - 1);
    }
  }, [totalFrames, activeIdx]);

  // Unified playback timer driving Radar A (and Radar B in lockstep!), paused automatically in background tabs or AI Future mode
  useEffect(() => {
    if (aiFutureMode || !isPlaying || !tabVisible || totalFrames <= 1) return;

    const readyIndices = paneAData.isMosaic
      ? Array.from({ length: totalFrames }, (_, i) => i)
      : paneAData.scans.reduce<number[]>((acc, s, i) => {
          if (paneAData.renderedFrames[s.scan_key]) acc.push(i);
          return acc;
        }, []);

    if (readyIndices.length <= 1) return;

    const isOnNewest = activeIdx === readyIndices[readyIndices.length - 1];
    const delay = isOnNewest ? Math.round(speedMs * 1.85) : speedMs;

    const timer = window.setTimeout(() => {
      setActiveIdx((prev) => {
        const pos = readyIndices.indexOf(prev);
        if (pos === -1 || pos >= readyIndices.length - 1) {
          return readyIndices[0];
        }
        return readyIndices[pos + 1];
      });
    }, delay);

    return () => window.clearTimeout(timer);
  }, [
    aiFutureMode,
    isPlaying,
    tabVisible,
    totalFrames,
    activeIdx,
    speedMs,
    paneAData.isMosaic,
    paneAData.scans,
    paneAData.renderedFrames,
  ]);

  const stepFrame = (delta: number) => {
    if (totalFrames <= 0) return;
    setIsPlaying(false);
    setActiveIdx((prev) => (prev + delta + totalFrames) % totalFrames);
  };

  const handleMapViewChange = (center: [number, number], zoom: number, sourceId: string) => {
    if (!dualMode || !syncPanZoom) return;
    syncSeqRef.current += 1;
    setSyncView({ center, zoom, sourceId, seq: syncSeqRef.current });
  };

  const activeFrameIsoA = paneAData.isMosaic
    ? paneAData.mosaicSlice[Math.min(activeIdx, Math.max(0, paneAData.mosaicSlice.length - 1))]?.scan_time ?? ''
    : paneAData.scans[Math.min(activeIdx, Math.max(0, paneAData.scans.length - 1))]?.scan_time ?? '';

  const anyBusy = paneAData.isBusy || (dualMode && paneBData.isBusy);

  const timelineItems = paneAData.isMosaic
    ? paneAData.mosaicSlice.map((f, idx) => ({
        key: f.layer,
        iso: f.scan_time,
        ready: true,
        idx,
      }))
    : paneAData.scans.map((s, idx) => ({
        key: s.scan_key,
        iso: s.scan_time,
        ready: Boolean(paneAData.renderedFrames[s.scan_key]),
        idx,
      }));

  return (
    <section
      ref={panelRef}
      className={
        expandedMode
          ? 'fixed inset-0 z-[1200] flex flex-col overflow-hidden p-1.5 gap-1 bg-[#f5f2eb] dark:bg-[#141517]'
          : 'space-y-3'
      }
    >
      {/* Master Radar Header & Unified Playback Bar — Ultra-thin single-bar HUD in Full Window / Full Screen */}
      {expandedMode ? (
        <div className="shrink-0 rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 px-2.5 py-1.5 shadow-sm flex flex-wrap items-center justify-between gap-x-2.5 gap-y-1">
          {/* Left: Play/Pause, Step, Frames, Speed + Compact Frame Pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded-full text-[9.5px] font-bold bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border border-emerald-500/30">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
              LIVE · 5m
            </span>

            <button
              type="button"
              onClick={() => setIsPlaying((p) => !p)}
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-bold bg-cyan-600 hover:bg-cyan-500 text-white transition cursor-pointer"
            >
              {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
              {isPlaying ? 'Pause' : 'Play'}
            </button>

            <div className="inline-flex items-center rounded-md border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-950 overflow-hidden">
              <button
                type="button"
                aria-label="Previous radar frame"
                title="Previous frame"
                onClick={() => stepFrame(-1)}
                className="px-1.5 py-0.5 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-800 transition cursor-pointer"
              >
                <SkipBack className="w-3 h-3" />
              </button>
              <button
                type="button"
                aria-label="Next radar frame"
                title="Next frame"
                onClick={() => stepFrame(1)}
                className="px-1.5 py-0.5 border-l border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-800 transition cursor-pointer"
              >
                <SkipForward className="w-3 h-3" />
              </button>
            </div>

            <select
              aria-label="Number of radar loop frames"
              value={frameCount}
              onChange={(e) => setFrameCount(Number(e.target.value))}
              className="px-1.5 py-0.5 rounded-md bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px] font-mono font-bold text-slate-900 dark:text-white focus:outline-none focus:border-cyan-500 cursor-pointer"
            >
              {FRAME_COUNTS.map((n) => (
                <option key={n} value={n}>
                  {n}f
                </option>
              ))}
            </select>

            <select
              aria-label="Radar playback speed"
              value={speedMs}
              onChange={(e) => setSpeedMs(Number(e.target.value))}
              className="px-1.5 py-0.5 rounded-md bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-[11px] font-semibold text-slate-800 dark:text-slate-200 focus:outline-none focus:border-cyan-500 cursor-pointer"
            >
              <option value={1050}>Slow</option>
              <option value={650}>Normal</option>
              <option value={360}>Fast</option>
            </select>

            {totalFrames > 0 && (
              <div className="hidden xl:flex items-center gap-0.5 tabular-nums pl-1 border-l border-slate-200 dark:border-slate-800">
                {timelineItems.map((item) => {
                  const isActive = item.idx === activeIdx;
                  return (
                    <button
                      key={item.key}
                      type="button"
                      title={formatFrameFullTime(item.iso)}
                      onClick={() => {
                        setIsPlaying(false);
                        setActiveIdx(item.idx);
                      }}
                      className={`px-1.5 py-0.5 rounded text-[10px] font-mono transition-colors duration-200 cursor-pointer ${
                        isActive
                          ? 'bg-[#2c6e91]/20 dark:bg-[#82b8d9]/20 text-[#1f1d1a] dark:text-[#f5f2eb] font-semibold border border-[#2c6e91]/45 dark:border-[#82b8d9]/45'
                          : item.ready
                          ? 'text-slate-500 dark:text-slate-400 border border-transparent hover:text-slate-800 dark:hover:text-slate-200'
                          : 'text-slate-400/60 dark:text-slate-500/60 border border-dashed border-slate-300/50 dark:border-slate-800'
                      }`}
                    >
                      {formatFrameShortTime(item.iso)}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Right: 1/2 Radar Toggle, Sync, Opacity, Refresh, Exit / Full Screen */}
          <div className="flex flex-wrap items-center gap-1.5">
            <div
              role="group"
              aria-label="Single or Dual Radar View"
              className="inline-flex items-center rounded-md bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 p-0.5"
            >
              <button
                type="button"
                aria-pressed={!dualMode}
                onClick={() => setDualMode(false)}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-semibold transition cursor-pointer ${
                  !dualMode
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <Square className="w-3 h-3" />
                Single
              </button>
              <button
                type="button"
                aria-pressed={dualMode}
                onClick={() => setDualMode(true)}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-semibold transition cursor-pointer ${
                  dualMode
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <Columns2 className="w-3 h-3" />
                Dual
              </button>
            </div>

            {dualMode && (
              <button
                type="button"
                aria-pressed={syncPanZoom}
                onClick={() => setSyncPanZoom((v) => !v)}
                title="Synchronize pan & zoom between Radar A and Radar B"
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                  syncPanZoom
                    ? 'bg-violet-600/20 text-violet-700 dark:text-violet-300 border-violet-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                {syncPanZoom ? <Link2 className="w-3 h-3" /> : <Unlink2 className="w-3 h-3" />}
                {syncPanZoom ? 'Synced' : 'Free'}
              </button>
            )}

            <button
              type="button"
              aria-pressed={showWarnings}
              onClick={() => setShowWarnings((v) => !v)}
              title="Toggle live NWS storm-based Warning Polygons on radar"
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                showWarnings
                  ? 'bg-rose-600/20 text-rose-700 dark:text-rose-300 border-rose-500/40'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
              }`}
            >
              <ShieldAlert className="w-3 h-3" />
              Warnings{polygonAlertCount > 0 ? ` (${polygonAlertCount})` : ''}
            </button>

            <button
              type="button"
              aria-pressed={showReports}
              onClick={() => setShowReports((v) => !v)}
              title="Toggle live NOAA SPC confirmed Tornado, Hail & Wind Storm Reports"
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                showReports
                  ? 'bg-emerald-600/20 text-emerald-700 dark:text-emerald-300 border-emerald-500/40'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
              }`}
            >
              <Zap className="w-3 h-3" />
              Reports{totalReportCount > 0 ? ` (${totalReportCount})` : ''}
            </button>

            <button
              type="button"
              aria-pressed={showProbSevere}
              onClick={() => setShowProbSevere((v) => !v)}
              title="Toggle live 2-minute NOAA ProbSevere v3 severe storm cell tracks"
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                showProbSevere
                  ? 'bg-amber-600/20 text-amber-800 dark:text-amber-300 border-amber-500/40'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
              }`}
            >
              <Sparkles className="w-3 h-3" />
              Storm Cells{probSevereCells.filter((c) => c.prob_severe >= 15).length > 0 ? ` (${probSevereCells.filter((c) => c.prob_severe >= 15).length})` : ''}
            </button>

            <button
              type="button"
              aria-pressed={showRangeRings}
              onClick={() => setShowRangeRings((v) => !v)}
              title="Toggle 25 / 50 / 100-mile Range Rings centered on active town"
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                showRangeRings
                  ? 'bg-sky-600/20 text-sky-700 dark:text-sky-300 border-sky-500/40'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
              }`}
            >
              <Target className="w-3 h-3" />
              Rings
            </button>

            <button
              type="button"
              aria-pressed={showGlmLightning}
              onClick={() => setShowGlmLightning((v) => !v)}
              title="Toggle live NOAA GOES-19 GLM 20-second Total Lightning flashes (last 5 min)"
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                showGlmLightning
                  ? goesData?.summary.lightning_jump
                    ? 'bg-amber-500/25 text-amber-900 dark:text-amber-200 border-amber-500/70 animate-pulse'
                    : 'bg-yellow-500/20 text-yellow-700 dark:text-yellow-300 border-yellow-500/45'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
              }`}
            >
              <Zap className="w-3 h-3" />
              GLM{goesData && goesData.summary.glm_flashes_5m > 0 ? ` (${goesData.summary.glm_flashes_5m})` : ''}
            </button>

            <button
              type="button"
              onClick={() =>
                setGoesLayer((cur) => {
                  const hasCi = Boolean(goesData?.overlays?.ci_url);
                  if (cur === 'off') return 'ir';
                  if (cur === 'ir') return 'fog';
                  if (cur === 'fog') return goesData?.is_daytime ? 'vis' : hasCi ? 'ci' : 'off';
                  if (cur === 'vis') return hasCi ? 'ci' : 'off';
                  return 'off';
                })
              }
              title={
                currentTempF != null && currentTempF <= 32.5
                  ? `Cycle NOAA GOES-19 Satellite overlay: Off → IR Cloud Tops → Sub-Freezing Fog/Stratus (${Math.round(currentTempF)}°F) → Daytime Visible${goesData?.overlays?.ci_url ? ' → Pre-Storm CI' : ''}`
                  : `Cycle NOAA GOES-19 Satellite overlay: Off → IR Cloud Tops → Fog/Stratus → Daytime Visible${goesData?.overlays?.ci_url ? ' → Pre-Storm CI' : ''}`
              }
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer whitespace-nowrap ${
                goesLayer !== 'off'
                  ? 'bg-indigo-600/20 text-indigo-700 dark:text-indigo-300 border-indigo-500/45'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
              }`}
            >
              <Satellite className="w-3 h-3" />
              {goesLayer === 'off'
                ? 'GOES Sat'
                : goesLayer === 'ir'
                ? 'GOES IR'
                : goesLayer === 'fog'
                ? currentTempF != null && currentTempF <= 32.5
                  ? 'GOES Fz Fog'
                  : 'GOES Fog'
                : goesLayer === 'ci'
                ? 'GOES CI'
                : 'GOES Vis'}
            </button>

            <button
              type="button"
              aria-pressed={chimeEnabled}
              onClick={toggleAlertChime}
              title={
                chimeEnabled
                  ? 'Alert Chime ON: plays an audio chime when a new Tornado, Severe Thunderstorm, or Flash Flood Warning is issued'
                  : 'Enable optional audio chime for new Arkansas Severe/Tornado Warnings'
              }
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold border transition cursor-pointer ${
                chimeEnabled
                  ? 'bg-amber-500/20 text-amber-700 dark:text-amber-300 border-amber-500/45'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
              }`}
            >
              {chimeEnabled ? <Volume2 className="w-3 h-3" /> : <VolumeX className="w-3 h-3" />}
              {chimeEnabled ? 'Chime On' : 'Chime'}
            </button>

            <label className="inline-flex items-center gap-1 text-[11px] text-slate-600 dark:text-slate-300">
              <span className="hidden sm:inline">Opacity</span>
              <input
                type="range"
                min={0.3}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-14 accent-cyan-500 cursor-pointer"
              />
            </label>

            <button
              type="button"
              onClick={() => setRefreshNonce((n) => n + 1)}
              disabled={anyBusy}
              title="Refresh live NEXRAD scans"
              className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-semibold bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 hover:border-cyan-500 text-slate-700 dark:text-slate-200 transition cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3 h-3 ${anyBusy ? 'animate-spin text-cyan-400' : ''}`} />
              {anyBusy ? `${paneAData.loadedFrameCount}/${paneAData.totalFrames || frameCount}` : 'Refresh'}
            </button>

            <div
              role="group"
              aria-label="Full Window and Full Screen Radar Monitor"
              className="inline-flex items-center rounded-md bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 p-0.5"
            >
              <button
                type="button"
                aria-pressed={expandedMode && !isNativeFullscreen}
                onClick={toggleFullWindow}
                title="Exit expanded radar view (Esc)"
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-semibold bg-cyan-600 text-white transition cursor-pointer"
              >
                <Minimize2 className="w-3 h-3" />
                Exit
              </button>
              <button
                type="button"
                aria-pressed={isNativeFullscreen}
                onClick={toggleFullScreen}
                title={isNativeFullscreen ? 'Exit full screen (Esc)' : 'Enter full-screen 24/7 radar monitor mode'}
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-semibold transition cursor-pointer ${
                  isNativeFullscreen
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <Monitor className="w-3 h-3" />
                {isNativeFullscreen ? 'Exit Full Screen' : 'Full Screen'}
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 shadow-sm space-y-3">
          {/* Row 1: Title, Single/Dual Radar Toggle, Sync Pan/Zoom, Opacity, Refresh, Full Window/Screen */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Radio className="w-5 h-5 text-cyan-500 shrink-0" />
              <div>
                <h3 className="font-bold text-base text-slate-900 dark:text-white flex items-center gap-2 flex-wrap">
                  Live Arkansas Weather Radar &amp; Forecast Map
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-bold bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 border border-emerald-500/30">
                    <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                    LIVE RADAR
                  </span>
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Watch live radar, compare 2 radars at once, see AI Future Radar (+2 hrs), or tap anywhere for a local forecast
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {/* 1 Radar / 2 Radars Side-by-Side Toggle */}
              <div
                role="group"
                aria-label="Single or Dual Radar View"
                className="inline-flex items-center rounded-xl bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 p-0.5"
              >
                <button
                  type="button"
                  aria-pressed={!dualMode && !aiFutureMode}
                  onClick={() => {
                    setAiFutureMode(false);
                    setDualMode(false);
                  }}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    !dualMode && !aiFutureMode
                      ? 'bg-cyan-600 text-white shadow-sm'
                      : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  <Square className="w-3.5 h-3.5" />
                  Single Radar
                </button>
                <button
                  type="button"
                  aria-pressed={dualMode && !aiFutureMode}
                  onClick={() => {
                    setAiFutureMode(false);
                    setDualMode(true);
                  }}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    dualMode && !aiFutureMode
                      ? 'bg-cyan-600 text-white shadow-sm'
                      : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  <Columns2 className="w-3.5 h-3.5" />
                  Dual Radar (2)
                </button>
                <button
                  type="button"
                  aria-pressed={aiFutureMode}
                  onClick={() => {
                    setDualMode(false);
                    setAiFutureMode(true);
                  }}
                  title="Heeler AI 0–2 Hour NEXRAD Storm Nowcaster (+15m to +120m)"
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    aiFutureMode
                      ? 'bg-violet-600 text-white shadow-sm'
                      : 'text-violet-700 dark:text-violet-300 hover:bg-violet-500/10'
                  }`}
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  AI Future (+2 hr)
                </button>
              </div>

              {!aiFutureMode && (
                <>
              {isPhoneView && (
                <button
                  type="button"
                  aria-expanded={showPhoneLayers}
                  onClick={() => setShowPhoneLayers((v) => !v)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                    showPhoneLayers
                      ? 'bg-cyan-600 text-white border-cyan-600 shadow-sm'
                      : 'bg-slate-100 dark:bg-slate-950 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700'
                  }`}
                >
                  <SlidersHorizontal className="w-3.5 h-3.5" />
                  <span>Layers &amp; Tools</span>
                  {polygonAlertCount > 0 && (
                    <span className="px-1.5 py-0.2 rounded-full text-[10px] font-bold bg-rose-500 text-white">
                      {polygonAlertCount}
                    </span>
                  )}
                  {showPhoneLayers ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </button>
              )}

              {(!isPhoneView || showPhoneLayers) && (
                <>
              {dualMode && (
                <button
                  type="button"
                  aria-pressed={syncPanZoom}
                  onClick={() => setSyncPanZoom((v) => !v)}
                  title="Synchronize pan & zoom between Radar A and Radar B"
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                    syncPanZoom
                      ? 'bg-violet-600/20 text-violet-700 dark:text-violet-300 border-violet-500/40'
                      : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                  }`}
                >
                  {syncPanZoom ? <Link2 className="w-3.5 h-3.5" /> : <Unlink2 className="w-3.5 h-3.5" />}
                  {syncPanZoom ? 'Synced Pan/Zoom' : 'Independent Pan'}
                </button>
              )}

              <button
                type="button"
                aria-pressed={showWarnings}
                onClick={() => setShowWarnings((v) => !v)}
                title="Toggle live NWS storm-based Warning Polygons on radar"
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showWarnings
                    ? 'bg-rose-600/15 text-rose-700 dark:text-rose-300 border-rose-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                <ShieldAlert className="w-3.5 h-3.5" />
                Warnings{polygonAlertCount > 0 ? ` (${polygonAlertCount})` : ''}
              </button>

              <button
                type="button"
                aria-pressed={showReports}
                onClick={() => setShowReports((v) => !v)}
                title="Toggle live NOAA SPC confirmed Tornado, Hail & Wind Storm Reports"
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showReports
                    ? 'bg-emerald-600/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                <Zap className="w-3.5 h-3.5" />
                Reports{totalReportCount > 0 ? ` (${totalReportCount})` : ''}
              </button>

              <button
                type="button"
                aria-pressed={showProbSevere}
                onClick={() => setShowProbSevere((v) => !v)}
                title="Toggle live 2-minute NOAA ProbSevere v3 severe storm cell tracks"
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showProbSevere
                    ? 'bg-amber-600/15 text-amber-800 dark:text-amber-300 border-amber-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                <Sparkles className="w-3.5 h-3.5" />
                Storm Cells{probSevereCells.filter((c) => c.prob_severe >= 15).length > 0 ? ` (${probSevereCells.filter((c) => c.prob_severe >= 15).length})` : ''}
              </button>

              <button
                type="button"
                aria-pressed={showRangeRings}
                onClick={() => setShowRangeRings((v) => !v)}
                title="Toggle 25 / 50 / 100-mile Range Rings centered on selected town"
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showRangeRings
                    ? 'bg-sky-600/15 text-sky-700 dark:text-sky-300 border-sky-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                <Target className="w-3.5 h-3.5" />
                Range Rings
              </button>

              <button
                type="button"
                aria-pressed={showGlmLightning}
                onClick={() => setShowGlmLightning((v) => !v)}
                title={
                  goesData?.summary.lightning_jump
                    ? 'Lightning Surging: rapid spike in strikes often signals a strengthening storm'
                    : 'Toggle live satellite lightning strikes (last 5 minutes)'
                }
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showGlmLightning
                    ? goesData?.summary.lightning_jump
                      ? 'bg-amber-500/25 text-amber-900 dark:text-amber-200 border-amber-500/70 animate-pulse'
                      : 'bg-yellow-500/15 text-yellow-700 dark:text-yellow-300 border-yellow-500/45'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                <Zap className="w-3.5 h-3.5" />
                Lightning{goesData && goesData.summary.glm_flashes_5m > 0 ? ` (${goesData.summary.glm_flashes_5m})` : ''}
                {goesData?.summary.lightning_jump ? ' · SURGING' : ''}
              </button>

              <div
                role="group"
                aria-label="Satellite clouds overlay"
                className="inline-flex items-center rounded-xl bg-slate-100 dark:bg-slate-950 p-0.5 border border-slate-200 dark:border-slate-700 text-xs"
              >
                {(
                  [
                    { id: 'off', label: 'Clouds Off' },
                    { id: 'ir', label: 'Storm Tops' },
                    { id: 'fog', label: 'Fog' },
                    { id: 'vis', label: 'Daytime' },
                    ...(goesData?.overlays?.ci_url ? ([{ id: 'ci', label: 'Pre-Storm CI' }] as const) : []),
                  ] as const
                ).map((opt) => {
                  const disabledVis = opt.id === 'vis' && goesData !== null && !goesData.is_daytime;
                  const active = goesLayer === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      disabled={disabledVis}
                      onClick={() => setGoesLayer(opt.id)}
                      title={
                        disabledVis
                          ? 'Daytime satellite view is available after sunrise (use Fog or Storm Tops at night)'
                          : opt.id === 'fog' && currentTempF != null && currentTempF <= 32.5
                          ? `Sub-Freezing GOES-19 Fog/Stratus (${Math.round(currentTempF)}°F — rime frost / freezing fog risk on bridges)${goesData ? ` · ${goesData.scan_label_ct}` : ''}`
                          : `Satellite ${opt.label}${goesData ? ` · ${goesData.scan_label_ct}` : ''}`
                      }
                      className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg font-semibold transition whitespace-nowrap ${
                        disabledVis
                          ? 'opacity-40 cursor-not-allowed text-slate-500'
                          : active
                          ? 'bg-indigo-600 text-white shadow-sm cursor-pointer'
                          : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white cursor-pointer'
                      }`}
                    >
                      {opt.id === 'ir' && <Satellite className="w-3 h-3" />}
                      <span>{opt.id === 'fog' && currentTempF != null && currentTempF <= 32.5 ? 'Fz Fog' : opt.label}</span>
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                aria-pressed={chimeEnabled}
                onClick={toggleAlertChime}
                title={
                  chimeEnabled
                    ? 'Alert Chime ON: chimes when a new Tornado, Severe Thunderstorm, or Flash Flood Warning is issued'
                    : 'Enable optional audio alert chime for 24/7 severe monitoring'
                }
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  chimeEnabled
                    ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300 border-amber-500/45'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-700'
                }`}
              >
                {chimeEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
                {chimeEnabled ? 'Chime On' : 'Alert Chime'}
              </button>

              {/* Opacity Slider */}
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-300">
                <span>Opacity</span>
                <input
                  type="range"
                  min={0.3}
                  max={1}
                  step={0.05}
                  value={opacity}
                  onChange={(e) => setOpacity(Number(e.target.value))}
                  className="w-20 accent-cyan-500 cursor-pointer"
                />
              </label>

              <button
                type="button"
                onClick={() => setRefreshNonce((n) => n + 1)}
                disabled={anyBusy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 hover:border-cyan-500 text-slate-700 dark:text-slate-200 transition cursor-pointer disabled:opacity-50"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${anyBusy ? 'animate-spin text-cyan-400' : ''}`} />
                {anyBusy
                  ? `Loading ${paneAData.loadedFrameCount}/${paneAData.totalFrames || frameCount}`
                  : 'Refresh'}
              </button>

              {/* 24/7 Monitor Full Window / Full Screen Toggle */}
              <div
                role="group"
                aria-label="Full Window and Full Screen Radar Monitor"
                className="inline-flex items-center rounded-xl bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 p-0.5"
              >
                <button
                  type="button"
                  aria-pressed={expandedMode && !isNativeFullscreen}
                  onClick={toggleFullWindow}
                  title="Expand radar to fill the browser window for 24/7 monitoring"
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white transition cursor-pointer"
                >
                  <Maximize2 className="w-3.5 h-3.5" />
                  Full Window
                </button>
                <button
                  type="button"
                  aria-pressed={isNativeFullscreen}
                  onClick={toggleFullScreen}
                  title="Enter full-screen 24/7 radar monitor mode"
                  className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white transition cursor-pointer"
                >
                  <Monitor className="w-3.5 h-3.5" />
                  Full Screen
                </button>
              </div>
                </>
              )}
                </>
              )}
            </div>
          </div>

          {/* Row 2: Unified Playback Controls — Play/Pause, Step, 3-16 Frame Picker, Speed & Active Frame Time */}
          {!aiFutureMode && (
          <div className="pt-2.5 border-t border-slate-200 dark:border-slate-800 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setIsPlaying((p) => !p)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl text-xs font-bold bg-cyan-600 hover:bg-cyan-500 text-white shadow-sm transition cursor-pointer"
                >
                  {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  {isPlaying ? 'Pause' : 'Play'}
                </button>

                <div className="inline-flex items-center rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-950 overflow-hidden">
                  <button
                    type="button"
                    aria-label="Previous radar frame"
                    title="Previous frame"
                    onClick={() => stepFrame(-1)}
                    className="px-2.5 py-1.5 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-800 transition cursor-pointer"
                  >
                    <SkipBack className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    aria-label="Next radar frame"
                    title="Next frame"
                    onClick={() => stepFrame(1)}
                    className="px-2.5 py-1.5 border-l border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-800 transition cursor-pointer"
                  >
                    <SkipForward className="w-3.5 h-3.5" />
                  </button>
                </div>

                <label className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-700 dark:text-slate-200">
                  <Film className="w-3.5 h-3.5 text-cyan-500" />
                  <span>Frames:</span>
                  <select
                    aria-label="Number of radar loop frames"
                    value={frameCount}
                    onChange={(e) => setFrameCount(Number(e.target.value))}
                    className="px-2.5 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs font-mono font-bold text-slate-900 dark:text-white focus:outline-none focus:border-cyan-500 cursor-pointer"
                  >
                    {FRAME_COUNTS.map((n) => (
                      <option key={n} value={n}>
                        {n} frames
                      </option>
                    ))}
                  </select>
                </label>

                <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-300">
                  <span>Speed:</span>
                  <select
                    aria-label="Radar playback speed"
                    value={speedMs}
                    onChange={(e) => setSpeedMs(Number(e.target.value))}
                    className="px-2 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-800 dark:text-slate-200 focus:outline-none focus:border-cyan-500 cursor-pointer"
                  >
                    <option value={1050}>Slow</option>
                    <option value={650}>Normal</option>
                    <option value={360}>Fast</option>
                  </select>
                </label>
              </div>

              <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-800 text-xs tabular-nums">
                <Clock className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                <span className="font-mono font-semibold text-slate-800 dark:text-slate-200">
                  {activeFrameIsoA ? formatFrameFullTime(activeFrameIsoA) : 'Loading scan timestamps...'}
                </span>
                {totalFrames > 0 && (
                  <span className="text-slate-500 dark:text-slate-400 font-mono text-[11px]">
                    {Math.min(activeIdx + 1, totalFrames)}/{totalFrames}
                  </span>
                )}
              </div>
            </div>

            {/* Clickable Timestamped Timeline Pills — subtle active highlight so looping isn't distracting */}
            {totalFrames > 0 && (
              <div className="flex flex-wrap items-center gap-1 tabular-nums">
                {timelineItems.map((item) => {
                  const isActive = item.idx === activeIdx;
                  return (
                    <button
                      key={item.key}
                      type="button"
                      title={formatFrameFullTime(item.iso)}
                      onClick={() => {
                        setIsPlaying(false);
                        setActiveIdx(item.idx);
                      }}
                      className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-mono transition-colors duration-200 cursor-pointer ${
                        isActive
                          ? 'bg-[#2c6e91]/15 dark:bg-[#82b8d9]/15 text-[#1f1d1a] dark:text-[#f5f2eb] font-semibold border border-[#2c6e91]/45 dark:border-[#82b8d9]/45'
                          : item.ready
                          ? 'bg-transparent text-slate-500 dark:text-slate-400 border border-transparent hover:border-slate-300 dark:hover:border-slate-700 hover:text-slate-800 dark:hover:text-slate-200'
                          : 'bg-transparent text-slate-400/70 dark:text-slate-500/70 border border-dashed border-slate-300/60 dark:border-slate-800'
                      }`}
                    >
                      <span
                        className={`w-1.5 h-1.5 rounded-full transition-opacity duration-200 ${
                          isActive
                            ? 'bg-[#2c6e91] dark:bg-[#82b8d9] opacity-100'
                            : item.ready
                            ? 'bg-emerald-500/45 opacity-60'
                            : 'bg-amber-400/60 animate-pulse'
                        }`}
                      />
                      {formatFrameShortTime(item.iso)}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
          )}
        </div>
      )}

      {/* Dismissible Live Severe Warning Toast when Alert Chime triggers */}
      {newAlertBanner && (
        <div className="shrink-0 rounded-lg border border-rose-500/50 bg-rose-950/90 text-rose-100 px-3 py-1.5 text-xs flex items-center justify-between gap-2">
          <span className="font-bold truncate">{newAlertBanner}</span>
          <button
            type="button"
            onClick={() => setNewAlertBanner(null)}
            className="shrink-0 p-0.5 rounded hover:bg-rose-800/60 cursor-pointer"
            aria-label="Dismiss alert notification"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Radar Panes OR Heeler AI 0–2 Hr Future Radar Nowcaster */}
      {aiFutureMode ? (
        <AiFutureRadarPanel
          selectedLocation={location}
          darkMode={dark}
          viewMode={viewMode}
          domainGeo={domainGeo}
          onSelectPoint={onSelectPoint}
        />
      ) : (
      <div
        className={`grid ${expandedMode ? 'flex-1 min-h-0' : ''} ${
          dualMode && viewMode !== 'phone'
            ? expandedMode
              ? 'grid-cols-2 gap-1'
              : 'grid-cols-1 md:grid-cols-2 gap-4'
            : expandedMode
            ? 'grid-cols-1 gap-1'
            : 'grid-cols-1 gap-4'
        }`}
      >
        <RadarPaneView
          paneId="A"
          dualMode={dualMode}
          expandedMode={expandedMode}
          viewMode={viewMode}
          cfg={paneACfg}
          onChangeCfg={setPaneACfg}
          paneData={paneAData}
          activeIdx={activeIdx}
          isPlaying={isPlaying}
          opacity={opacity}
          dark={dark}
          meta={meta}
          location={location}
          domainGeo={domainGeo}
          alerts={liveAlerts}
          showWarnings={showWarnings}
          stormReports={stormReports}
          groundReports={groundReports}
          showReports={showReports}
          probSevereCells={probSevereCells}
          showProbSevere={showProbSevere}
          showRangeRings={showRangeRings}
          goesData={goesData}
          goesLayer={goesLayer}
          showGlmLightning={showGlmLightning}
          onSelectPoint={onSelectPoint}
          syncView={dualMode && syncPanZoom ? syncView : null}
          onViewChange={handleMapViewChange}
        />

        {dualMode && (
          <RadarPaneView
            paneId="B"
            dualMode={dualMode}
            expandedMode={expandedMode}
            viewMode={viewMode}
            cfg={paneBCfg}
            onChangeCfg={setPaneBCfg}
            paneData={paneBData}
            activeIdx={activeIdx}
            isPlaying={isPlaying}
            opacity={opacity}
            dark={dark}
            meta={meta}
            location={location}
            domainGeo={domainGeo}
            alerts={liveAlerts}
            showWarnings={showWarnings}
            stormReports={stormReports}
            groundReports={groundReports}
            showReports={showReports}
            probSevereCells={probSevereCells}
            showProbSevere={showProbSevere}
            showRangeRings={showRangeRings}
            goesData={goesData}
            goesLayer={goesLayer}
            showGlmLightning={showGlmLightning}
            onSelectPoint={onSelectPoint}
            syncView={syncPanZoom ? syncView : null}
            onViewChange={handleMapViewChange}
          />
        )}
      </div>
      )}
    </section>
  );
}
