import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import {
  CloudLightning,
  Compass,
  Droplets,
  Pause,
  Play,
  RefreshCw,
  SkipBack,
  SkipForward,
  Sparkles,
} from 'lucide-react';
import { api, resolveApiUrl } from '../api';
import { escapeHtml } from '../utils/sanitize';
import type { DomainGeoJson, LocationSpec, RadarNowcastResponse, ViewMode } from '../types';

interface AiFutureRadarPanelProps {
  selectedLocation: LocationSpec;
  darkMode: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint?: (lat: number, lon: number) => void;
}

const NWS_LEGEND: [string, string][] = [
  ['15', '#00ecec'],
  ['20', '#01a0f6'],
  ['25', '#0000f6'],
  ['30', '#00ff00'],
  ['35', '#00c800'],
  ['40', '#009000'],
  ['45', '#ffff00'],
  ['50', '#e7c000'],
  ['55', '#ff9000'],
  ['60', '#ff0000'],
  ['65+', '#ff00ff'],
];

export function AiFutureRadarPanel({
  selectedLocation,
  darkMode,
  viewMode,
  domainGeo,
  onSelectPoint,
}: AiFutureRadarPanelProps) {
  const [data, setData] = useState<RadarNowcastResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [activeIdx, setActiveIdx] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [speedMs, setSpeedMs] = useState<number>(750);
  const [opacity, setOpacity] = useState<number>(0.82);
  const [tabVisible, setTabVisible] = useState<boolean>(
    typeof document !== 'undefined' ? !document.hidden : true
  );

  useEffect(() => {
    const onVis = () => setTabVisible(!document.hidden);
    document.addEventListener('visibilitychange', onVis);
    return () => document.removeEventListener('visibilitychange', onVis);
  }, []);

  const mapDivRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const tileRef = useRef<L.TileLayer | null>(null);
  const overlayRef = useRef<L.ImageOverlay | null>(null);
  const countiesRef = useRef<L.LayerGroup | null>(null);
  const pinRef = useRef<L.CircleMarker | null>(null);
  const onSelectPointRef = useRef(onSelectPoint);
  onSelectPointRef.current = onSelectPoint;

  const loadNowcast = async (bypassCache = false) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.radarNowcast(bypassCache);
      setData(res);
      // Preload all 9 nowcast PNGs in browser memory so loop transitions are instant
      res.frames.forEach((f) => {
        const img = new Image();
        img.src = resolveApiUrl(f.image_url);
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unable to load AI Future Radar.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!tabVisible) return;
    loadNowcast(false);
    const iv = window.setInterval(() => loadNowcast(false), 5 * 60 * 1000);
    return () => window.clearInterval(iv);
  }, [tabVisible]);

  // Playback timer (paused when tab is hidden)
  const totalFrames = data?.frames.length ?? 0;
  useEffect(() => {
    if (!isPlaying || !tabVisible || totalFrames <= 1) return;
    const isLast = activeIdx === totalFrames - 1;
    const t = window.setTimeout(
      () => setActiveIdx((prev) => (prev + 1) % totalFrames),
      isLast ? speedMs * 2.1 : speedMs
    );
    return () => window.clearTimeout(t);
  }, [isPlaying, tabVisible, totalFrames, activeIdx, speedMs]);

  // Initialize Leaflet map once
  useEffect(() => {
    if (!mapDivRef.current || mapRef.current) return;
    const container = mapDivRef.current;
    const map = L.map(container, {
      center: [34.82, -92.35],
      zoom: viewMode === 'phone' ? 6.2 : 7.0,
      minZoom: 5,
      maxZoom: 12,
      zoomSnap: 0.25,
      scrollWheelZoom: false,
    });
    const surfacePane = map.createPane('surfacePane');
    surfacePane.style.zIndex = '320';
    surfacePane.style.pointerEvents = 'none';
    map.on('click', (e: L.LeafletMouseEvent) => {
      const cb = onSelectPointRef.current;
      if (!cb) return;
      const { lat, lng } = e.latlng;
      if (lat >= 32.29 && lat <= 37.21 && lng >= -95.52 && lng <= -88.79) {
        cb(lat, lng);
      }
    });
    const ro = new ResizeObserver(() => {
      map.invalidateSize({ animate: false });
    });
    ro.observe(container);
    mapRef.current = map;
    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
      tileRef.current = null;
      overlayRef.current = null;
      countiesRef.current = null;
      pinRef.current = null;
    };
  }, []);

  // 100% FOSS OpenStreetMap (ODbL) basemap with meteorological dark/light CSS styling (no API key watermarks)
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (tileRef.current) {
      map.removeLayer(tileRef.current);
    }
    tileRef.current = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> (ODbL) · Heeler Weather Network',
      maxZoom: 18,
      detectRetina: true,
      className: darkMode ? 'heeler-osm-dark' : 'heeler-osm-light',
    }).addTo(map);
    tileRef.current.bringToBack();
  }, [darkMode]);

  // Arkansas counties + crisp state border outline
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !domainGeo) return;
    if (countiesRef.current) {
      map.removeLayer(countiesRef.current);
      countiesRef.current = null;
    }
    const group = L.layerGroup();
    if (domainGeo.ar_counties?.features?.length) {
      L.geoJSON(domainGeo.ar_counties as GeoJSON.GeoJsonObject, {
        style: {
          color: darkMode ? '#64748b' : '#475569',
          weight: 1.25,
          opacity: darkMode ? 0.85 : 0.78,
          fillOpacity: 0,
        },
        interactive: false,
      }).addTo(group);
    }
    if (domainGeo.domain?.features?.length) {
      L.geoJSON(domainGeo.domain as GeoJSON.GeoJsonObject, {
        style: (feat) => {
          const isBuffer = feat?.properties?.id === 'ar_50mi_buffer';
          if (isBuffer) {
            return {
              color: darkMode ? '#38bdf8' : '#0284c7',
              weight: 1.6,
              dashArray: '6 5',
              opacity: 0.7,
              fillOpacity: 0,
            };
          }
          return {
            color: darkMode ? '#f8fafc' : '#0f172a',
            weight: 2.4,
            fillOpacity: 0,
          };
        },
        interactive: false,
      }).addTo(group);
    }
    group.addTo(map);
    countiesRef.current = group;
  }, [domainGeo, darkMode]);

  // Active selected town marker
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (pinRef.current) {
      map.removeLayer(pinRef.current);
    }
    pinRef.current = L.circleMarker([selectedLocation.lat, selectedLocation.lon], {
      radius: 6,
      color: '#ffffff',
      weight: 2,
      fillColor: '#06b6d4',
      fillOpacity: 0.95,
    })
      .bindTooltip(escapeHtml(selectedLocation.name), { direction: 'top', offset: [0, -6] })
      .addTo(map);
  }, [selectedLocation]);

  // Swap active AI Nowcast image overlay smoothly
  const activeFrame = data?.frames[Math.min(activeIdx, Math.max(0, totalFrames - 1))] ?? null;
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !data || !activeFrame) return;
    const url = resolveApiUrl(activeFrame.image_url);
    if (!overlayRef.current) {
      overlayRef.current = L.imageOverlay(url, data.bounds, {
        pane: 'surfacePane',
        opacity,
        interactive: false,
        className: 'heeler-radar-crisp',
      }).addTo(map);
    } else {
      overlayRef.current.setUrl(url);
      overlayRef.current.setBounds(L.latLngBounds(data.bounds));
      overlayRef.current.setOpacity(opacity);
    }
  }, [data, activeFrame, opacity]);

  const stepFrame = (delta: number) => {
    if (totalFrames <= 0) return;
    setIsPlaying(false);
    setActiveIdx((prev) => (prev + delta + totalFrames) % totalFrames);
  };

  return (
    <div className="space-y-3">
      {/* AI Storm Intelligence Summary Bar */}
      <div className="rounded-2xl border border-violet-500/30 bg-white dark:bg-slate-900/85 p-3.5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-bold bg-violet-600/15 text-violet-700 dark:text-violet-300 border border-violet-500/35">
              <Sparkles className="w-3 h-3" />
              HEELER AI NOWCAST · 0–2 HR
            </span>
            {data?.goes_fused && (
              <span
                title="Phase 3 v3 3-model diverse multi-sensor ensemble fusing 1 km NOAA MRMS radar with GOES-19 Band 13 IR cloud-top cooling and GLM total lightning"
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10.5px] font-bold bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border border-indigo-500/35"
              >
                GOES-19 IR + GLM Fused
              </span>
            )}
            {data && (
              <span className="text-xs text-slate-500 dark:text-slate-400">
                Base: <strong className="text-slate-800 dark:text-slate-200">{data.base_label_ct}</strong> · {data.source}
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            {data?.verified_metrics?.unseen_csi_20 && (
              <span
                title="Verified on 6 completely unseen 2025–2026 Arkansas storm outbreaks vs Classical Optical-Flow Advection"
                className="hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10.5px] font-mono bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25"
              >
                Unseen CSI {data.verified_metrics.unseen_csi_20.toFixed(2)} vs {data.verified_metrics.optical_flow_csi_20?.toFixed(2)} Flow
              </span>
            )}
            <button
              type="button"
              onClick={() => loadNowcast(true)}
              disabled={loading}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 hover:border-violet-500 text-slate-700 dark:text-slate-200 transition cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-violet-400' : ''}`} />
              Refresh
            </button>
          </div>
        </div>

        {/* 3 Live AI Metrics */}
        {data && (
          <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-3'} gap-2`}>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 px-3 py-2">
              <div className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400 font-semibold">
                <Compass className="w-3.5 h-3.5 text-cyan-500" /> AI Storm Motion
              </div>
              <div className="text-sm font-bold text-slate-900 dark:text-white mt-0.5">
                {data.summary.storm_motion}
              </div>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 px-3 py-2">
              <div className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400 font-semibold">
                <CloudLightning className="w-3.5 h-3.5 text-amber-500" /> Peak AR Reflectivity (0–2h)
              </div>
              <div className="text-sm font-bold text-slate-900 dark:text-white mt-0.5">
                {data.summary.current_max_dbz_ar.toFixed(0)} → {data.summary.forecast_max_dbz_ar.toFixed(0)} dBZ
                <span className="ml-1.5 text-[11px] font-normal text-slate-500 dark:text-slate-400">
                  ({data.summary.rain_coverage_2h_pct}% AR rain swath)
                </span>
              </div>
            </div>
            <div className="rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 px-3 py-2">
              <div className="flex items-center gap-1.5 text-[11px] text-slate-500 dark:text-slate-400 font-semibold">
                <Droplets className="w-3.5 h-3.5 text-sky-500" /> Est. Localized 2-Hr Max Rain
              </div>
              <div className="text-sm font-bold text-slate-900 dark:text-white mt-0.5">
                {data.summary.peak_2h_rain_in.toFixed(2)}&quot;
                <span className="ml-1.5 text-[11px] font-normal text-slate-500 dark:text-slate-400">
                  ({data.inference_ms} ms AI inference)
                </span>
              </div>
            </div>
          </div>
        )}

        {/* Playback Controls + +15m .. +120m Scrubber Pills */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slate-200/80 dark:border-slate-800">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setIsPlaying((p) => !p)}
              className="inline-flex items-center gap-1 px-3 py-1 rounded-lg text-xs font-bold bg-violet-600 hover:bg-violet-500 text-white transition cursor-pointer"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              {isPlaying ? 'Pause' : 'Play'}
            </button>
            <div className="inline-flex items-center rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-950 overflow-hidden">
              <button
                type="button"
                aria-label="Previous nowcast frame"
                onClick={() => stepFrame(-1)}
                className="px-2 py-1 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-800 cursor-pointer"
              >
                <SkipBack className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                aria-label="Next nowcast frame"
                onClick={() => stepFrame(1)}
                className="px-2 py-1 border-l border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-800 cursor-pointer"
              >
                <SkipForward className="w-3.5 h-3.5" />
              </button>
            </div>
            <select
              aria-label="Future radar playback speed"
              value={speedMs}
              onChange={(e) => setSpeedMs(Number(e.target.value))}
              className="px-2 py-1 rounded-lg bg-slate-100 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs font-semibold text-slate-800 dark:text-slate-200 cursor-pointer"
            >
              <option value={1100}>Slow</option>
              <option value={750}>Normal</option>
              <option value={420}>Fast</option>
            </select>
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 dark:text-slate-300 ml-1">
              <span>Opacity</span>
              <input
                type="range"
                min={0.35}
                max={1}
                step={0.05}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-16 accent-violet-500 cursor-pointer"
              />
            </label>
          </div>

          {data && (
            <div className="flex flex-wrap items-center gap-1">
              {data.frames.map((f, idx) => (
                <button
                  key={f.offset_min}
                  type="button"
                  onClick={() => {
                    setIsPlaying(false);
                    setActiveIdx(idx);
                  }}
                  title={`${f.label} · ${f.valid_label_ct} (Peak ${f.max_dbz} dBZ)`}
                  className={`px-2 py-1 rounded-md text-[11px] font-mono font-bold transition cursor-pointer ${
                    idx === activeIdx
                      ? 'bg-violet-600 text-white shadow-sm'
                      : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-800 hover:border-violet-500/60'
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Interactive Future Radar Map */}
      <div className="relative isolate rounded-2xl overflow-hidden border border-slate-200 dark:border-slate-800 bg-slate-950 shadow-sm">
        <div className={viewMode === 'phone' ? 'h-[390px] w-full' : 'h-[560px] w-full'}>
          {/* Keep Leaflet mount container class static so React never wipes .leaflet-container classes on viewMode change */}
          <div ref={mapDivRef} style={{ width: '100%', height: '100%' }} />
        </div>

        {/* Top-Right Active Forecast Timestamp HUD */}
        {activeFrame && (
          <div className="pointer-events-none absolute top-3 right-3 z-[500] rounded-xl bg-slate-950/90 backdrop-blur border border-violet-500/45 px-3 py-2 shadow-lg text-right">
            <div className="text-[10px] font-bold uppercase tracking-wider text-violet-300">
              {activeFrame.offset_min === 0 ? 'LIVE MRMS BASE' : `AI FUTURE RADAR ${activeFrame.label}`}
            </div>
            <div className="text-sm font-extrabold font-mono text-white">
              {activeFrame.valid_label_ct}
            </div>
            <div className="text-[10.5px] font-mono text-slate-300">
              AR Peak: {activeFrame.max_dbz.toFixed(0)} dBZ
            </div>
          </div>
        )}

        {loading && !data && (
          <div className="absolute inset-0 z-[500] flex items-center justify-center bg-slate-950/75 text-white text-sm font-semibold">
            Running Heeler AI 0–2 Hr Arkansas Storm Nowcaster…
          </div>
        )}
        {error && (
          <div className="absolute bottom-3 left-3 right-3 z-[500] rounded-xl bg-rose-950/95 border border-rose-500/50 px-3 py-2 text-xs text-rose-100">
            {error}
          </div>
        )}
      </div>

      {/* NWS dBZ Legend + Life-Safety Note */}
      <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/75 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-slate-700 dark:text-slate-200">Reflectivity (dBZ):</span>
          {NWS_LEGEND.map(([lbl, color]) => (
            <span key={lbl} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
              <span className="w-2.5 h-2.5 rounded-sm border border-white/25" style={{ background: color }} />
              <span className="font-mono text-[10.5px]">{lbl}</span>
            </span>
          ))}
        </div>
        <span className="text-[11px] text-slate-500 dark:text-slate-400">
          AI projection trained on 42 AR outbreaks — always follow official NWS warnings for life-safety decisions.
        </span>
      </div>
    </div>
  );
}
