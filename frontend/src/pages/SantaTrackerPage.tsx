import { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { escapeHtml } from '../utils/sanitize';
import {
  Compass,
  ExternalLink,
  Gift,
  Globe2,
  MapPin,
  Pause,
  Play,
  Radio,
  Rewind,
  RotateCcw,
  Snowflake,
  Sparkles,
} from 'lucide-react';
import {
  getSantaTakeoffUtcMs,
  isSantaTrackerSeason,
  SANTA_ROUTE,
  type SantaStop,
} from '../data/santaRoute';
import type { HomeResponse, ViewMode } from '../types';

interface Props {
  dark: boolean;
  viewMode: ViewMode;
  homeData: HomeResponse | null;
}

interface SantaLiveState {
  phase: 'prelaunch' | 'inflight' | 'completed';
  lat: number;
  lon: number;
  presents: number;
  currentStop: SantaStop;
  nextStop: SantaStop | null;
  lastVisitedIdx: number;
  etaNextSec: number;
  etaTakeoffSec: number;
  etaArkansasSec: number | null;
  arkansasVisited: boolean;
  progressPct: number;
  headingDeg: number;
  speedMph: number;
}

function haversineMiles(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 3958.8;
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos((lat1 * Math.PI) / 180) *
      Math.cos((lat2 * Math.PI) / 180) *
      Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function lerpLon(lon1: number, lon2: number, t: number): number {
  let d = lon2 - lon1;
  if (d > 180) d -= 360;
  if (d < -180) d += 360;
  let out = lon1 + d * t;
  if (out > 180) out -= 360;
  if (out < -180) out += 360;
  return out;
}

function splitAtAntimeridian(coords: [number, number][]): [number, number][][] {
  if (coords.length < 2) return [];
  const segs: [number, number][][] = [];
  let cur: [number, number][] = [coords[0]];
  for (let i = 1; i < coords.length; i++) {
    const prev = coords[i - 1];
    const next = coords[i];
    if (Math.abs(next[1] - prev[1]) > 170) {
      // Interpolate exact latitude where shortest-path geodesic crosses ±180° so opening & return legs remain visible
      const unwrappedNextLon = next[1] < prev[1] ? next[1] + 360 : next[1] - 360;
      const boundary = unwrappedNextLon > 180 ? 180 : -180;
      const frac = Math.max(0, Math.min(1, (boundary - prev[1]) / (unwrappedNextLon - prev[1] || 1e-6)));
      const crossLat = prev[0] + (next[0] - prev[0]) * frac;
      cur.push([crossLat, boundary]);
      if (cur.length >= 2) segs.push(cur);
      cur = [[crossLat, -boundary], next];
    } else {
      cur.push(next);
    }
  }
  if (cur.length >= 2) segs.push(cur);
  return segs;
}

function formatCountdown(totalSec: number): string {
  const s = Math.max(0, Math.floor(totalSec));
  const d = Math.floor(s / 86400);
  const h = Math.floor((s % 86400) / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (d > 0) return `${d}d ${h}h ${String(m).padStart(2, '0')}m ${String(sec).padStart(2, '0')}s`;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m ${String(sec).padStart(2, '0')}s`;
  return `${m}m ${String(sec).padStart(2, '0')}s`;
}

function formatCentralTime(utcMs: number): string {
  try {
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      weekday: 'short',
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      timeZoneName: 'short',
    }).format(new Date(utcMs));
  } catch {
    return new Date(utcMs).toUTCString();
  }
}

function formatCentralShortTime(utcMs: number): string {
  try {
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      hour: 'numeric',
      minute: '2-digit',
      timeZoneName: 'short',
    }).format(new Date(utcMs));
  } catch {
    return new Date(utcMs).toUTCString();
  }
}

function formatCentralDateShortTime(utcMs: number): string {
  try {
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      timeZoneName: 'short',
    }).format(new Date(utcMs));
  } catch {
    return new Date(utcMs).toUTCString();
  }
}

const FLIGHT_DURATION_SEC = SANTA_ROUTE[SANTA_ROUTE.length - 1].arr;
const ARKANSAS_STOP =
  SANTA_ROUTE.find((s) => s.city === 'Little Rock' && s.region.includes('Arkansas')) ??
  SANTA_ROUTE.find((s) => s.region.includes('Arkansas')) ??
  null;

function computeSantaState(elapsedSec: number): SantaLiveState {
  const first = SANTA_ROUTE[0];
  const last = SANTA_ROUTE[SANTA_ROUTE.length - 1];
  const arArr = ARKANSAS_STOP ? ARKANSAS_STOP.arr : null;

  if (elapsedSec < 0) {
    return {
      phase: 'prelaunch',
      lat: first.lat,
      lon: first.lon,
      presents: 0,
      currentStop: first,
      nextStop: SANTA_ROUTE[1] ?? null,
      lastVisitedIdx: 0,
      etaNextSec: Math.abs(elapsedSec) + (SANTA_ROUTE[1]?.arr ?? 0),
      etaTakeoffSec: Math.abs(elapsedSec),
      etaArkansasSec: arArr != null ? Math.abs(elapsedSec) + arArr : null,
      arkansasVisited: false,
      progressPct: 0,
      headingDeg: 180,
      speedMph: 0,
    };
  }

  if (elapsedSec >= last.arr) {
    return {
      phase: 'completed',
      lat: last.lat,
      lon: last.lon,
      presents: last.presents,
      currentStop: last,
      nextStop: null,
      lastVisitedIdx: SANTA_ROUTE.length - 1,
      etaNextSec: 0,
      etaTakeoffSec: 0,
      etaArkansasSec: 0,
      arkansasVisited: true,
      progressPct: 100,
      headingDeg: 0,
      speedMph: 0,
    };
  }

  // Find active stop or leg
  let idx = 0;
  for (let i = 0; i < SANTA_ROUTE.length - 1; i++) {
    if (elapsedSec >= SANTA_ROUTE[i].arr) idx = i;
    else break;
  }

  const cur = SANTA_ROUTE[idx];
  const nxt = SANTA_ROUTE[idx + 1] ?? null;

  let lat = cur.lat;
  let lon = cur.lon;
  let presents = cur.presents;
  let etaNextSec = 0;
  let speedMph = 1850;
  let headingDeg = 270;

  if (nxt) {
    if (elapsedSec <= cur.dep) {
      // Delivering presents at cur stop
      lat = cur.lat;
      lon = cur.lon;
      presents = cur.presents;
      etaNextSec = Math.max(0, nxt.arr - elapsedSec);
      speedMph = 0;
    } else {
      const span = Math.max(1, nxt.arr - cur.dep);
      const t = Math.max(0, Math.min(1, (elapsedSec - cur.dep) / span));
      lat = cur.lat + (nxt.lat - cur.lat) * t;
      lon = lerpLon(cur.lon, nxt.lon, t);
      presents = Math.round(cur.presents + (nxt.presents - cur.presents) * t);
      etaNextSec = Math.max(0, nxt.arr - elapsedSec);
      const dist = haversineMiles(cur.lat, cur.lon, nxt.lat, nxt.lon);
      speedMph = Math.min(4800, Math.max(650, Math.round((dist / span) * 3600)));
      headingDeg = Math.round((Math.atan2(nxt.lon - cur.lon, nxt.lat - cur.lat) * 180) / Math.PI);
    }
  }

  const arkansasVisited = arArr != null ? elapsedSec >= arArr : false;
  const etaArkansasSec = arArr != null ? Math.max(0, arArr - elapsedSec) : null;

  return {
    phase: 'inflight',
    lat,
    lon,
    presents,
    currentStop: cur,
    nextStop: nxt,
    lastVisitedIdx: idx,
    etaNextSec,
    etaTakeoffSec: 0,
    etaArkansasSec,
    arkansasVisited,
    progressPct: Math.min(100, Math.max(0, (elapsedSec / FLIGHT_DURATION_SEC) * 100)),
    headingDeg,
    speedMph,
  };
}

export function SantaTrackerPage({ dark, viewMode, homeData }: Props) {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [replayElapsedSec, setReplayElapsedSec] = useState<number | null>(null);
  const [replayPlaying, setReplayPlaying] = useState<boolean>(false);
  const [followSanta, setFollowSanta] = useState<boolean>(() => Date.now() >= getSantaTakeoffUtcMs());
  const fullWorldZoom = viewMode === 'phone' ? 1.25 : viewMode === 'tablet' ? 1.5 : 1.75;
  const followZoom = viewMode === 'phone' ? 5 : 6;

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const tileRef = useRef<L.TileLayer | null>(null);
  const routeGroupRef = useRef<L.LayerGroup | null>(null);
  const trailGroupRef = useRef<L.LayerGroup | null>(null);
  const santaMarkerRef = useRef<L.Marker | null>(null);
  const needsFollowZoomRef = useRef<boolean>(false);

  const inSeason = useMemo(() => isSantaTrackerSeason(new Date(nowMs)), [nowMs]);
  const takeoffUtcMs = useMemo(() => getSantaTakeoffUtcMs(new Date(nowMs)), [nowMs]);
  const liveElapsedSec = (nowMs - takeoffUtcMs) / 1000;
  const hasLaunched = liveElapsedSec > 0;
  const maxReplaySec = hasLaunched ? Math.min(FLIGHT_DURATION_SEC, liveElapsedSec) : 0;
  const maxReplaySecRef = useRef<number>(maxReplaySec);
  maxReplaySecRef.current = maxReplaySec;
  const isLiveInFlightRef = useRef<boolean>(liveElapsedSec > 0 && liveElapsedSec < FLIGHT_DURATION_SEC);
  isLiveInFlightRef.current = liveElapsedSec > 0 && liveElapsedSec < FLIGHT_DURATION_SEC;

  const boundedReplaySec =
    hasLaunched && replayElapsedSec !== null
      ? Math.max(0, Math.min(maxReplaySec, replayElapsedSec))
      : null;
  const activeElapsedSec = boundedReplaySec !== null ? boundedReplaySec : liveElapsedSec;
  const isReplaying = boundedReplaySec !== null;

  const santa = useMemo(() => computeSantaState(activeElapsedSec), [activeElapsedSec]);
  const prevHasLaunchedRef = useRef<boolean>(hasLaunched);
  const initialMapViewRef = useRef<{ center: [number, number]; zoom: number }>({
    center: hasLaunched ? [santa.lat, santa.lon] : [25, 0],
    zoom: hasLaunched ? followZoom : fullWorldZoom,
  });

  // 1-second real-time clock tick
  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  // Auto-zoom onto Santa the moment liftoff occurs while watching pre-launch countdown
  useEffect(() => {
    if (!prevHasLaunchedRef.current && hasLaunched) {
      needsFollowZoomRef.current = true;
      setFollowSanta(true);
    }
    prevHasLaunchedRef.current = hasLaunched;
  }, [hasLaunched]);

  // Ensure replay cannot remain active before takeoff
  useEffect(() => {
    if (!hasLaunched && (replayPlaying || replayElapsedSec !== null)) {
      setReplayPlaying(false);
      setReplayElapsedSec(null);
    }
  }, [hasLaunched, replayPlaying, replayElapsedSec]);

  // Post-takeoff replay playback strictly bounded to Santa's already-flown live track (0 .. maxReplaySec)
  useEffect(() => {
    if (!replayPlaying || !hasLaunched) return;
    const id = window.setInterval(() => {
      const cap = maxReplaySecRef.current;
      const tickStep = Math.max(5, Math.min(240, Math.round(cap / 200)));
      setReplayElapsedSec((prev) => {
        const cur = prev ?? 0;
        const next = cur + tickStep;
        if (next >= cap) {
          setReplayPlaying(false);
          // Snap seamlessly back to Live if Santa is still airborne; hold at completion once finished
          return isLiveInFlightRef.current ? null : cap;
        }
        return next;
      });
    }, 120);
    return () => window.clearInterval(id);
  }, [replayPlaying, hasLaunched]);

  // Initialize global Leaflet map (100% FOSS OpenStreetMap) — opens zoomed in on Santa once launched
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;
    const map = L.map(mapContainerRef.current, {
      center: initialMapViewRef.current.center,
      zoom: initialMapViewRef.current.zoom,
      minZoom: 1,
      maxZoom: 11,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      worldCopyJump: true,
      zoomControl: true,
    });
    const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors · Global Santa Radar',
      maxZoom: 18,
      className: dark ? 'heeler-osm-dark' : '',
    }).addTo(map);
    const routeGrp = L.layerGroup().addTo(map);
    const trailGrp = L.layerGroup().addTo(map);

    // Release follow lock gracefully if the user manually drags the map
    map.on('dragstart', () => setFollowSanta(false));

    mapRef.current = map;
    tileRef.current = tiles;
    routeGroupRef.current = routeGrp;
    trailGroupRef.current = trailGrp;

    const ro = new ResizeObserver(() => {
      map.invalidateSize({ pan: false });
    });
    ro.observe(mapContainerRef.current);

    return () => {
      ro.disconnect();
      map.remove();
      mapRef.current = null;
      tileRef.current = null;
      routeGroupRef.current = null;
      trailGroupRef.current = null;
      santaMarkerRef.current = null;
    };
  }, []);

  // Sync dark/light tile class
  useEffect(() => {
    if (!tileRef.current) return;
    const el = tileRef.current.getContainer();
    if (el) {
      el.classList.toggle('heeler-osm-dark', dark);
    }
  }, [dark]);

  // Render static worldwide dashed route & stop pins ONLY when phase/stop/theme changes (not every 1s!)
  useEffect(() => {
    const grp = routeGroupRef.current;
    if (!grp) return;
    grp.clearLayers();

    const allCoords: [number, number][] = SANTA_ROUTE.map((s) => [s.lat, s.lon]);
    for (const seg of splitAtAntimeridian(allCoords)) {
      L.polyline(seg, {
        color: dark ? '#38bdf8' : '#0284c7',
        weight: 2,
        opacity: 0.38,
        dashArray: '5 6',
      }).addTo(grp);
    }

    SANTA_ROUTE.forEach((stop, i) => {
      const isAr = stop.region.includes('Arkansas');
      const visited = i <= santa.lastVisitedIdx && santa.phase !== 'prelaunch';
      if (!isAr && stop.city !== 'Stanley' && i % 2 !== 0 && i !== 0 && i !== SANTA_ROUTE.length - 1) return;

      const dot = L.circleMarker([stop.lat, stop.lon], {
        radius: isAr ? 6.5 : visited ? 4 : 3.2,
        color: isAr ? '#38bdf8' : visited ? '#fef08a' : '#94a3b8',
        weight: isAr ? 2.4 : 1.2,
        fillColor: isAr ? '#ef4444' : visited ? '#f59e0b' : '#334155',
        fillOpacity: isAr ? 0.95 : visited ? 0.9 : 0.65,
      });

      const stopUtcMs = takeoffUtcMs + stop.arr * 1000;
      dot.bindTooltip(
        `<div class="space-y-0.5">
          <div class="font-bold text-white">${escapeHtml(stop.city)}, ${escapeHtml(stop.region)}</div>
          <div class="text-amber-300 text-[11px]">${visited ? 'Visited' : 'Scheduled'}: ${escapeHtml(formatCentralTime(stopUtcMs))}</div>
          <div class="text-slate-300 text-[11px]">Presents Delivered: ${stop.presents.toLocaleString()}</div>
        </div>`,
        { className: 'heeler-tooltip', direction: 'top' }
      );
      dot.addTo(grp);
    });
  }, [santa.lastVisitedIdx, santa.phase, dark, takeoffUtcMs]);

  // Smoothly update completed gold trail & move Santa sleigh marker without tearing down route pins
  useEffect(() => {
    const map = mapRef.current;
    const trailGrp = trailGroupRef.current;
    if (!map || !trailGrp) return;
    trailGrp.clearLayers();

    if (santa.lastVisitedIdx > 0) {
      const doneCoords: [number, number][] = SANTA_ROUTE.slice(0, santa.lastVisitedIdx + 1).map(
        (s) => [s.lat, s.lon]
      );
      doneCoords.push([santa.lat, santa.lon]);
      for (const seg of splitAtAntimeridian(doneCoords)) {
        L.polyline(seg, {
          color: '#f59e0b',
          weight: 3.5,
          opacity: 0.88,
        }).addTo(trailGrp);
      }
    }

    const tooltipHtml = `<div class="space-y-0.5">
      <div class="font-bold text-amber-300">Santa's Sleigh · ${
        santa.phase === 'prelaunch'
          ? 'North Pole Launch Prep'
          : santa.phase === 'completed'
          ? 'Back at North Pole'
          : `Near ${escapeHtml(santa.currentStop.city)}, ${escapeHtml(santa.currentStop.region)}`
      }</div>
      <div class="text-white text-[11px]">Presents: ${santa.presents.toLocaleString()}</div>
      ${
        santa.nextStop
          ? `<div class="text-cyan-300 text-[11px]">Next: ${escapeHtml(santa.nextStop.city)}, ${escapeHtml(santa.nextStop.region)}</div>`
          : ''
      }
    </div>`;

    if (!santaMarkerRef.current) {
      const sleighIcon = L.divIcon({
        className: 'heeler-santa-marker',
        html: `<div style="position:relative;width:44px;height:44px;display:flex;align-items:center;justify-content:center;">
          <span style="position:absolute;inset:0;border-radius:9999px;background:rgba(239,68,68,0.28);border:2px solid #fbbf24;box-shadow:0 0 18px rgba(239,68,68,0.85);"></span>
          <span style="position:relative;font-size:24px;line-height:1;filter:drop-shadow(0 2px 4px rgba(0,0,0,0.65));">🎅</span>
        </div>`,
        iconSize: [44, 44],
        iconAnchor: [22, 22],
      });
      const marker = L.marker([santa.lat, santa.lon], { icon: sleighIcon, zIndexOffset: 1000 });
      marker.bindTooltip(tooltipHtml, { className: 'heeler-tooltip', direction: 'top' });
      marker.addTo(map);
      santaMarkerRef.current = marker;
    } else {
      santaMarkerRef.current.setLatLng([santa.lat, santa.lon]);
      santaMarkerRef.current.setTooltipContent(tooltipHtml);
    }

    if (followSanta) {
      if (needsFollowZoomRef.current) {
        needsFollowZoomRef.current = false;
        const targetZoom = Math.max(map.getZoom(), followZoom);
        map.setView([santa.lat, santa.lon], targetZoom, { animate: true, duration: 0.8 });
      } else {
        const crossingDateLine = Math.abs(map.getCenter().lng - santa.lon) > 180;
        map.panTo([santa.lat, santa.lon], {
          animate: !replayPlaying && !crossingDateLine,
          duration: 0.7,
        });
      }
    }
  }, [santa, followSanta, followZoom, replayPlaying]);

  const mapHeight =
    viewMode === 'phone' ? 'h-[360px]' : viewMode === 'tablet' ? 'h-[450px]' : 'h-[540px]';

  const recentStops = useMemo(() => {
    if (santa.phase === 'prelaunch') return SANTA_ROUTE.slice(0, 6);
    const start = Math.max(0, santa.lastVisitedIdx - 3);
    return SANTA_ROUTE.slice(start, Math.min(SANTA_ROUTE.length, start + 7));
  }, [santa.phase, santa.lastVisitedIdx]);

  const activeYear = new Date(nowMs).getFullYear();

  return (
    <div className="space-y-5">
      {/* Hero Banner */}
      <div className="rounded-2xl border border-rose-500/35 bg-slate-950 bg-gradient-to-br from-rose-950/75 via-slate-900/95 to-emerald-950/75 p-4 sm:p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5 min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wider bg-rose-500/20 text-rose-200 border border-rose-400/40">
                <Radio className="w-3.5 h-3.5 animate-pulse" />
                {isReplaying
                  ? 'Flight Replay Mode'
                  : santa.phase === 'inflight'
                  ? 'Live Worldwide Tracking Active'
                  : santa.phase === 'completed'
                  ? 'Christmas Flight Complete'
                  : 'North Pole Launch Countdown'}
              </span>
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/15 text-emerald-200 border border-emerald-400/35">
                <Snowflake className="w-3 h-3" />
                Annual Special · Dec 23–26
              </span>
              {!inSeason && (
                <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/20 text-amber-200 border border-amber-400/40">
                  Off-Season View
                </span>
              )}
            </div>

            <h1 className="font-editorial text-xl sm:text-2xl font-bold text-white flex flex-wrap items-center gap-2">
              <span>🎅 Heeler Weather Worldwide Santa Tracker ({activeYear})</span>
            </h1>
            <p className="text-xs sm:text-sm text-slate-300 max-w-3xl">
              Tracking Santa&apos;s global Christmas Eve journey across all continents &amp; time zones
              on a NORAD-style worldwide route — from the South Pacific through Asia, Europe, South
              America, and right over Arkansas.
            </p>
          </div>

          <a
            href="https://www.noradsanta.org/"
            target="_blank"
            rel="noopener noreferrer"
            className="shrink-0 inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold bg-amber-500/20 hover:bg-amber-500/30 text-amber-200 border border-amber-400/45 transition"
          >
            <span>Official NORAD Radar</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </div>

      {/* Live Telemetry Strip */}
      <div
        className={`grid ${
          viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-2 lg:grid-cols-4'
        } gap-3`}
      >
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-3.5">
          <div className="text-[11px] font-bold uppercase tracking-wider text-rose-500 dark:text-rose-400 flex items-center gap-1.5">
            <MapPin className="w-3.5 h-3.5" />
            {santa.phase === 'prelaunch' ? 'Current Position' : 'Last / Current Stop'}
          </div>
          <div className="mt-1 text-base font-bold text-slate-900 dark:text-white truncate">
            {santa.currentStop.city}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 truncate">
            {santa.currentStop.region} · {santa.lat.toFixed(1)}°, {santa.lon.toFixed(1)}°
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-3.5">
          <div className="text-[11px] font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400 flex items-center gap-1.5">
            <Compass className="w-3.5 h-3.5" />
            {santa.phase === 'prelaunch' ? 'Takeoff Countdown' : 'Next Destination'}
          </div>
          <div className="mt-1 text-base font-bold text-slate-900 dark:text-white truncate font-mono">
            {santa.phase === 'prelaunch'
              ? formatCountdown(santa.etaTakeoffSec)
              : santa.nextStop
              ? santa.nextStop.city
              : 'North Pole Workshop'}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400 truncate">
            {santa.phase === 'prelaunch'
              ? `Launch: ${formatCentralTime(takeoffUtcMs)}`
              : santa.nextStop
              ? `${santa.nextStop.region} · ETA ${formatCountdown(santa.etaNextSec)}`
              : 'All worldwide deliveries finished!'}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-3.5">
          <div className="text-[11px] font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400 flex items-center gap-1.5">
            <Gift className="w-3.5 h-3.5" />
            Presents Delivered
          </div>
          <div className="mt-1 text-base font-bold font-mono text-slate-900 dark:text-white">
            {santa.presents.toLocaleString()}
          </div>
          <div className="text-xs text-slate-500 dark:text-slate-400">
            {santa.phase === 'inflight'
              ? santa.speedMph === 0
                ? `Delivering Presents · ${santa.progressPct.toFixed(0)}% complete`
                : `Sleigh Speed ~${santa.speedMph.toLocaleString()} mph · ${santa.progressPct.toFixed(0)}% complete`
              : santa.phase === 'completed'
              ? '100% of global route completed'
              : 'Elves loading sleigh at the North Pole'}
          </div>
        </div>

        <div className="rounded-2xl border border-cyan-500/35 bg-cyan-500/10 dark:bg-cyan-950/30 p-3.5">
          <div className="text-[11px] font-bold uppercase tracking-wider text-cyan-700 dark:text-cyan-300 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5" />
            Arkansas Arrival Window
          </div>
          <div className="mt-1 text-base font-bold font-mono text-slate-900 dark:text-white">
            {santa.arkansasVisited
              ? 'Delivered in AR! 🎄'
              : santa.etaArkansasSec != null
              ? formatCountdown(santa.etaArkansasSec)
              : 'Christmas Eve Night'}
          </div>
          <div className="text-xs text-slate-600 dark:text-slate-300 truncate">
            {ARKANSAS_STOP
              ? `Little Rock & AR: ~${formatCentralTime(takeoffUtcMs + ARKANSAS_STOP.arr * 1000)}`
              : 'Central Time Midnight Window'}
          </div>
        </div>
      </div>

      {/* Interactive Worldwide Map Card */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden shadow-sm">
        <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex items-center gap-2">
            <Globe2 className="w-4 h-4 text-rose-500 shrink-0" />
            <div>
              <h2 className="font-bold text-sm text-slate-900 dark:text-white">
                Global Santa Flight Radar Map (Worldwide Coverage)
              </h2>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Gold trail = visited cities · Blue dashed = upcoming worldwide route · Cyan/red pin = Arkansas
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                if (followSanta) {
                  setFollowSanta(false);
                } else {
                  needsFollowZoomRef.current = true;
                  setFollowSanta(true);
                }
              }}
              className={`px-2.5 py-1 rounded-lg text-xs font-semibold border transition cursor-pointer ${
                followSanta
                  ? 'bg-rose-500/20 border-rose-500/50 text-rose-700 dark:text-rose-200'
                  : 'bg-slate-100 dark:bg-slate-800 border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
              }`}
            >
              {followSanta ? 'Following Santa' : 'Follow Santa'}
            </button>
            <button
              type="button"
              onClick={() => {
                setFollowSanta(false);
                mapRef.current?.setView([25, 0], fullWorldZoom, { animate: true });
              }}
              className="px-2.5 py-1 rounded-lg text-xs font-semibold border bg-slate-100 dark:bg-slate-800 border-slate-300 dark:border-slate-700 text-slate-700 dark:text-slate-200 hover:bg-slate-200 dark:hover:bg-slate-700 transition cursor-pointer"
            >
              Full World
            </button>
            <button
              type="button"
              onClick={() => {
                setFollowSanta(false);
                mapRef.current?.setView([34.8, -92.3], 6, { animate: true });
              }}
              className="px-2.5 py-1 rounded-lg text-xs font-semibold border bg-cyan-500/15 border-cyan-500/40 text-cyan-800 dark:text-cyan-200 hover:bg-cyan-500/25 transition cursor-pointer"
            >
              Zoom to Arkansas
            </button>
          </div>
        </div>

        <div className={`w-full ${mapHeight} relative z-0`}>
          <div ref={mapContainerRef} className="w-full h-full" />
        </div>

        {/* Live Status (Pre-Launch) or Rewind & Replay Bar (After Takeoff Only) */}
        {!hasLaunched ? (
          <div className="px-4 py-3 border-t border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 text-slate-700 dark:text-slate-200">
              <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[10px] font-bold uppercase tracking-wider bg-rose-500/15 text-rose-600 dark:text-rose-300 border border-rose-500/35">
                <span className="w-1.5 h-1.5 rounded-full bg-rose-500 animate-pulse" />
                Live View
              </span>
              <span>
                Waiting for North Pole takeoff — rewind &amp; replay unlock automatically once Santa launches.
              </span>
            </div>
            <span className="font-mono text-[11px] font-semibold text-cyan-700 dark:text-cyan-300 shrink-0">
              Liftoff in {formatCountdown(santa.etaTakeoffSec)} ({formatCentralTime(takeoffUtcMs)})
            </span>
          </div>
        ) : (() => {
          const rewindStepSec =
            maxReplaySec >= 7200 ? 3600 : maxReplaySec >= 1200 ? 900 : maxReplaySec >= 300 ? 300 : 60;
          const rewindLabel =
            rewindStepSec >= 3600 ? '-1h' : `-${Math.round(rewindStepSec / 60)}m`;
          const sliderMax = Math.max(1, Math.floor(maxReplaySec));
          const sliderStep = maxReplaySec < 300 ? 5 : 60;
          const sliderVal = Math.max(0, Math.min(sliderMax, Math.round(activeElapsedSec)));
          const isCompletedLive = liveElapsedSec >= FLIGHT_DURATION_SEC;

          return (
            <div className="px-4 py-3 border-t border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 flex flex-wrap items-center gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    if (replayPlaying) {
                      setReplayPlaying(false);
                    } else {
                      if (boundedReplaySec === null || boundedReplaySec >= maxReplaySec - 5) {
                        setReplayElapsedSec(0);
                      }
                      setReplayPlaying(true);
                    }
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white transition cursor-pointer"
                >
                  {replayPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  <span>
                    {replayPlaying
                      ? 'Pause Replay'
                      : isReplaying
                      ? 'Resume Replay'
                      : 'Replay Flight'}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setReplayPlaying(false);
                    const base = boundedReplaySec !== null ? boundedReplaySec : maxReplaySec;
                    setReplayElapsedSec(Math.max(0, base - rewindStepSec));
                  }}
                  disabled={isReplaying && boundedReplaySec <= 0}
                  title={`Rewind ${rewindLabel.slice(1)}`}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-xs font-semibold border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 disabled:opacity-40 disabled:cursor-not-allowed transition cursor-pointer"
                >
                  <Rewind className="w-3.5 h-3.5" />
                  <span>{rewindLabel}</span>
                </button>
                {isReplaying && (
                  <button
                    type="button"
                    onClick={() => {
                      setReplayPlaying(false);
                      setReplayElapsedSec(null);
                    }}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-xs font-semibold border border-emerald-500/45 bg-emerald-500/15 text-emerald-700 dark:text-emerald-200 hover:bg-emerald-500/25 transition cursor-pointer"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    <span>{isCompletedLive ? 'Jump to End' : 'Back to Live'}</span>
                  </button>
                )}
              </div>

              <div className="flex-1 min-w-[200px] flex items-center gap-2.5">
                <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 shrink-0">
                  {formatCentralDateShortTime(takeoffUtcMs)}
                </span>
                <input
                  type="range"
                  min={0}
                  max={sliderMax}
                  step={sliderStep}
                  value={sliderVal}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setReplayPlaying(false);
                    if (!isCompletedLive && v >= sliderMax - Math.min(30, sliderStep)) {
                      setReplayElapsedSec(null);
                    } else {
                      setReplayElapsedSec(v);
                    }
                  }}
                  aria-label="Rewind and replay Santa flight timeline"
                  className="w-full accent-rose-500 cursor-pointer"
                />
                <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400 shrink-0">
                  {isCompletedLive
                    ? formatCentralDateShortTime(takeoffUtcMs + FLIGHT_DURATION_SEC * 1000)
                    : `LIVE · ${formatCentralShortTime(nowMs)}`}
                </span>
              </div>

              {isReplaying && (
                <span className="text-[11px] font-mono font-semibold text-amber-600 dark:text-amber-300 shrink-0">
                  Replaying {formatCentralTime(takeoffUtcMs + activeElapsedSec * 1000)}
                </span>
              )}
            </div>
          );
        })()}
      </div>

      {/* Bottom Split: Worldwide Flight Log + Arkansas Sleigh Weather */}
      <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-1 lg:grid-cols-3'} gap-5`}>
        <div className="lg:col-span-2 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4">
          <h2 className="font-bold text-sm text-slate-900 dark:text-white mb-3">
            Worldwide Flight Log ({SANTA_ROUTE.length} Global Stops)
          </h2>
          <div className="divide-y divide-slate-200/70 dark:divide-slate-800">
            {recentStops.map((s) => {
              const stopIdx = SANTA_ROUTE.indexOf(s);
              const isCurrent = stopIdx === santa.lastVisitedIdx && santa.phase === 'inflight';
              const visited = stopIdx <= santa.lastVisitedIdx && santa.phase !== 'prelaunch';
              return (
                <div
                  key={`${s.city}-${s.arr}`}
                  className={`py-2 flex flex-wrap items-center justify-between gap-2 text-xs ${
                    isCurrent ? 'text-amber-600 dark:text-amber-300 font-bold' : 'text-slate-700 dark:text-slate-300'
                  }`}
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${
                        isCurrent
                          ? 'bg-rose-500 animate-ping'
                          : visited
                          ? 'bg-amber-400'
                          : 'bg-slate-400 dark:bg-slate-600'
                      }`}
                    />
                    <span className="truncate">
                      {s.city}, {s.region}
                    </span>
                  </div>
                  <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400 shrink-0">
                    {formatCentralTime(takeoffUtcMs + s.arr * 1000)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-3">
          <h2 className="font-bold text-sm text-slate-900 dark:text-white flex items-center gap-1.5">
            <Snowflake className="w-4 h-4 text-cyan-400" />
            Arkansas Sleigh Flight Conditions
          </h2>
          {homeData ? (
            <div className="space-y-2 text-xs text-slate-600 dark:text-slate-300">
              <div className="rounded-xl bg-slate-100/80 dark:bg-slate-950/60 p-3 space-y-1">
                <div className="font-semibold text-slate-900 dark:text-white">
                  {homeData.location.name}, {homeData.location.state} (Live)
                </div>
                <div>
                  Temp: <strong className="font-mono">{Math.round(homeData.current.temp_f)}°F</strong> ·{' '}
                  {homeData.current.condition}
                </div>
                <div>
                  Wind: <strong className="font-mono">{Math.round(homeData.current.wind_mph)} mph</strong>{' '}
                  {homeData.current.wind_dir}
                </div>
              </div>
              <p className="leading-relaxed">
                Rudolph&apos;s red nose cuts cleanly through Arkansas winter fog and low clouds — check
                our <strong>Home</strong> and <strong>Live Radar</strong> tabs for exact Christmas Eve
                hourly temperatures and frost timing in your town.
              </p>
            </div>
          ) : (
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Check the Home tab for live Arkansas temperature, wind, and radar conditions for Santa&apos;s
              midnight flyover.
            </p>
          )}
          <div className="pt-2 border-t border-slate-200 dark:border-slate-800 text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed">
            Built with 100% open-data worldwide flight waypoints modeled on the classic NORAD Christmas
            Eve time-zone path (zero trackers or third-party scripts). Official NORAD military Santa
            radar goes live Dec 24 at{' '}
            <a
              href="https://www.noradsanta.org/"
              target="_blank"
              rel="noopener noreferrer"
              className="text-cyan-600 dark:text-cyan-400 hover:underline font-semibold"
            >
              noradsanta.org
            </a>
            .
          </div>
        </div>
      </div>
    </div>
  );
}
