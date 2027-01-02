import { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import { AlertTriangle, CloudRain, Droplets, ExternalLink, Snowflake, Sparkles, Waves } from 'lucide-react';
import { api, resolveApiUrl } from '../api';
import { escapeHtml, safeExternalUrl } from '../utils/sanitize';
import { usePageWake } from '../utils/pageWake';
import {
  ArkansasBaseMap,
  getAlertSvgRenderer,
  getPinSvgRenderer,
} from '../components/ArkansasBaseMap';
import { ForecastLoadingCard, ForecastUpdatingBanner } from '../components/ForecastLoadingState';
import type {
  DomainGeoJson,
  PrecipMapResponse,
  PrecipPoint,
  RiverGauge,
  RiversResponse,
  ViewMode,
  WpcEroResponse,
  WpcWssiResponse,
} from '../types';

function wssiImpactStyle(impact: string): { short: string; label: string; stroke: string; fill: string; fillOpacity: number } {
  const k = impact.trim().toLowerCase();
  if (k === 'extreme') {
    return { short: 'Extreme 4/4', label: 'Level 4/4 — Extreme Winter Impact', stroke: '#9333ea', fill: '#a855f7', fillOpacity: 0.35 };
  }
  if (k === 'major') {
    return { short: 'Major 3/4', label: 'Level 3/4 — Major Winter Impact', stroke: '#dc2626', fill: '#ef4444', fillOpacity: 0.30 };
  }
  if (k === 'moderate') {
    return { short: 'Moderate 2/4', label: 'Level 2/4 — Moderate Winter Impact', stroke: '#ea580c', fill: '#f97316', fillOpacity: 0.26 };
  }
  if (k === 'minor') {
    return { short: 'Minor 1/4', label: 'Level 1/4 — Minor Winter Impact', stroke: '#ca8a04', fill: '#facc15', fillOpacity: 0.24 };
  }
  return { short: 'Limited', label: 'Level 0/4 — Limited / Winter Weather Area', stroke: '#3b82f6', fill: '#93c5fd', fillOpacity: 0.20 };
}

function eroCategoryStyle(dnOrCat: number | string): {
  code: string;
  short: string;
  label: string;
  stroke: string;
  fill: string;
  fillOpacity: number;
} {
  const k = typeof dnOrCat === 'number' ? dnOrCat : dnOrCat.toUpperCase();
  if (k === 4 || k === 'HIGH') {
    return { code: '4/4 HIGH', short: 'High 4/4', label: 'Level 4/4 — High (70%+ Flash Flood)', stroke: '#d946ef', fill: '#e879f9', fillOpacity: 0.34 };
  }
  if (k === 3 || k === 'MDT') {
    return { code: '3/4 MDT', short: 'Moderate 3/4', label: 'Level 3/4 — Moderate (40%+ Flash Flood)', stroke: '#ef4444', fill: '#f06449', fillOpacity: 0.3 };
  }
  if (k === 2 || k === 'SLGT') {
    return { code: '2/4 SLGT', short: 'Slight 2/4', label: 'Level 2/4 — Slight (15%+ Flash Flood)', stroke: '#ca8a04', fill: '#f7e652', fillOpacity: 0.25 };
  }
  return { code: '1/4 MRGL', short: 'Marginal 1/4', label: 'Level 1/4 — Marginal (5%+ Flash Flood)', stroke: '#16a34a', fill: '#79c979', fillOpacity: 0.22 };
}

function riverCategoryMeta(cat?: string | null): { label: string; color: string; elevated: boolean } {
  switch (cat) {
    case 'major':
      return { label: 'Major Flood', color: '#a855f7', elevated: true };
    case 'moderate':
      return { label: 'Moderate Flood', color: '#ef4444', elevated: true };
    case 'minor':
      return { label: 'Minor Flood', color: '#f97316', elevated: true };
    case 'action':
      return { label: 'Action Stage', color: '#eab308', elevated: true };
    case 'no_flooding':
      return { label: 'Normal', color: '#38bdf8', elevated: false };
    default:
      return { label: 'Monitored', color: '#64748b', elevated: false };
  }
}

function effectiveRiverCat(g: RiverGauge): string {
  const rank = (c?: string | null) =>
    c === 'major' ? 0 : c === 'moderate' ? 1 : c === 'minor' ? 2 : c === 'action' ? 3 : c === 'no_flooding' ? 4 : 5;
  return rank(g.forecast_category) < rank(g.observed_category)
    ? g.forecast_category || g.observed_category
    : g.observed_category;
}

interface Props {
  data: PrecipMapResponse | null;
  loading: boolean;
  error?: string | null;
  onRetry?: () => void;
  timeframe: string;
  precipType: string;
  onChangeTimeframe: (tf: string) => void;
  onChangePrecipType: (pt: string) => void;
  dark: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint: (lat: number, lon: number) => void;
  selectedPoint: { lat: number; lon: number; label?: string } | null;
}

// Wide geographic envelope extending cleanly past Arkansas + 50-mile buffer so colors fill the entire visible map
const SURFACE_BOUNDS = {
  south: 30.8,
  north: 38.8,
  west: -97.2,
  east: -87.2,
};

interface PrecipBand {
  min: number;
  label: string;
  hex: string;
  rgba: [number, number, number, number];
}

// Official National Weather Service / WPC QPF liquid precipitation color ramp
const PRECIP_BANDS: PrecipBand[] = [
  { min: 0.01, label: '0.01–0.10"', hex: '#7fff7f', rgba: [127, 255, 127, 138] },
  { min: 0.10, label: '0.10–0.25"', hex: '#00cd00', rgba: [0, 205, 0, 165] },
  { min: 0.25, label: '0.25–0.50"', hex: '#008b00', rgba: [0, 139, 0, 182] },
  { min: 0.50, label: '0.50–0.75"', hex: '#1e90ff', rgba: [30, 144, 255, 190] },
  { min: 0.75, label: '0.75–1.00"', hex: '#0000ee', rgba: [0, 0, 238, 196] },
  { min: 1.00, label: '1.0–1.5"', hex: '#8b00ff', rgba: [139, 0, 255, 204] },
  { min: 1.50, label: '1.5–2.0"', hex: '#ff00ff', rgba: [255, 0, 255, 210] },
  { min: 2.00, label: '2.0–3.0"', hex: '#a50021', rgba: [165, 0, 33, 218] },
  { min: 3.00, label: '3.0–4.0"', hex: '#ff0000', rgba: [255, 0, 0, 222] },
  { min: 4.00, label: '4.0–6.0"', hex: '#ff8c00', rgba: [255, 140, 0, 226] },
  { min: 6.00, label: '6.0"+', hex: '#ffff00', rgba: [255, 255, 0, 232] },
];

// Meteorological Snowfall color ramp (icy blue -> cobalt -> indigo -> violet -> magenta)
const SNOW_BANDS: PrecipBand[] = [
  { min: 0.10, label: '0.1–0.5"', hex: '#bae6fd', rgba: [186, 230, 253, 155] },
  { min: 0.50, label: '0.5–1.0"', hex: '#7dd3fc', rgba: [125, 211, 252, 172] },
  { min: 1.00, label: '1–2"', hex: '#38bdf8', rgba: [56, 189, 248, 188] },
  { min: 2.00, label: '2–4"', hex: '#3b82f6', rgba: [59, 130, 246, 198] },
  { min: 4.00, label: '4–6"', hex: '#6366f1', rgba: [99, 102, 241, 208] },
  { min: 6.00, label: '6–8"', hex: '#8b5cf6', rgba: [139, 92, 246, 216] },
  { min: 8.00, label: '8–12"', hex: '#c026d3', rgba: [192, 38, 211, 224] },
  { min: 12.0, label: '12"+', hex: '#ec4899', rgba: [236, 72, 153, 232] },
];

// NWS/NSSL Freezing Rain (Glaze Ice) impact color ramp (0.25"+ = power-outage threshold)
const ICE_BANDS: PrecipBand[] = [
  { min: 0.01, label: '0.01–0.05"', hex: '#7dd3fc', rgba: [125, 211, 252, 155] },
  { min: 0.05, label: '0.05–0.10"', hex: '#facc15', rgba: [250, 204, 21, 185] },
  { min: 0.10, label: '0.10–0.25"', hex: '#fb923c', rgba: [251, 146, 60, 204] },
  { min: 0.25, label: '0.25–0.50"', hex: '#ef4444', rgba: [239, 68, 68, 218] },
  { min: 0.50, label: '0.50"+', hex: '#d946ef', rgba: [217, 70, 239, 232] },
];

// Freezing Fog probability color ramp (frost mist -> periwinkle -> rime violet -> frost magenta -> live/dense rose)
const FZFG_PROB_BANDS: PrecipBand[] = [
  { min: 15, label: '15–30%', hex: '#bae6fd', rgba: [186, 230, 253, 145] },
  { min: 30, label: '30–50%', hex: '#7dd3fc', rgba: [125, 211, 252, 175] },
  { min: 50, label: '50–70%', hex: '#818cf8', rgba: [129, 140, 248, 198] },
  { min: 70, label: '70–85%', hex: '#c026d3', rgba: [192, 38, 211, 218] },
  { min: 85, label: '85%+', hex: '#f43f5e', rgba: [244, 63, 94, 232] },
];

// Inverted Surface Visibility severity ramp: sev = clamp(4.0 - vis_mi, 0, 4.0)
// Eliminates smearing of <=0.5 mi river-valley fog pockets by surrounding 10+ mi clear stations!
const VIS_SEVERITY_BANDS: PrecipBand[] = [
  { min: 1.0, label: '2–3 mi (Mist)', hex: '#bae6fd', rgba: [186, 230, 253, 140] },
  { min: 2.0, label: '1–2 mi (Fog)', hex: '#38bdf8', rgba: [56, 189, 248, 175] },
  { min: 3.0, label: '0.5–1 mi (Advisory)', hex: '#818cf8', rgba: [129, 140, 248, 200] },
  { min: 3.5, label: '0.25–0.5 mi (Dense)', hex: '#c026d3', rgba: [192, 38, 211, 220] },
  { min: 3.75, label: '≤0.25 mi (Near-Zero)', hex: '#f43f5e', rgba: [244, 63, 94, 234] },
];

function visToSeverity(visMi: number | null | undefined): number {
  if (visMi == null || !Number.isFinite(visMi)) return 0;
  return Math.max(0, 4.0 - Math.min(4.0, Math.max(0, visMi)));
}

function severityToVisMi(sev: number): number {
  return Math.max(0.05, 4.0 - Math.min(4.0, Math.max(0, sev)));
}

function formatVisMi(visMi: number | null | undefined): string {
  if (visMi == null || !Number.isFinite(visMi) || visMi >= 10) return '10+ mi';
  if (visMi < 1) return `${visMi.toFixed(2)} mi`;
  return `${(Math.round(visMi * 10) / 10).toFixed(1)} mi`;
}

function bandsForPrecipType(pt: string, mode: 'likely' | 'worst' = 'likely'): PrecipBand[] {
  if (pt === 'fzfg') return mode === 'worst' ? VIS_SEVERITY_BANDS : FZFG_PROB_BANDS;
  if (pt === 'snow') return SNOW_BANDS;
  if (pt === 'ice') return ICE_BANDS;
  return PRECIP_BANDS;
}

function bandIndexForInches(val: number, bands: PrecipBand[] = PRECIP_BANDS): number {
  if (val < bands[0].min) return -1;
  for (let i = bands.length - 1; i >= 0; i--) {
    if (val >= bands[i].min) return i;
  }
  return -1;
}

function latToMercY(latDeg: number): number {
  const rad = (latDeg * Math.PI) / 180;
  return 6378137 * Math.log(Math.tan(Math.PI / 4 + rad / 2));
}

function mercYToLat(y: number): number {
  return ((2 * Math.atan(Math.exp(y / 6378137)) - Math.PI / 2) * 180) / Math.PI;
}

const PRECIP_KNN = 7;
const PRECIP_REG = 0.030;

function interpolatePrecipAt(
  lat: number,
  lon: number,
  samples: { lat: number; lon: number; val: number }[]
): number {
  const n = samples.length;
  if (!n) return 0;
  const cosLat = Math.cos((lat * Math.PI) / 180);

  // C1 compact-support local Modified Shepard KNN (K=7 nearest stations, smooth zero-slope taper at d=R_8).
  // Prevents interior wet hubs from outvoting outer 0.00" border stations and punching circular holes in the map.
  if (n > PRECIP_KNN) {
    const topD2 = new Float64Array(PRECIP_KNN + 1).fill(Infinity);
    const topVal = new Float64Array(PRECIP_KNN + 1);
    for (let i = 0; i < n; i++) {
      const s = samples[i];
      const dx = (lon - s.lon) * cosLat;
      const dy = lat - s.lat;
      const d2 = dx * dx + dy * dy;
      if (d2 < topD2[PRECIP_KNN]) {
        let pos = PRECIP_KNN;
        while (pos > 0 && d2 < topD2[pos - 1]) {
          topD2[pos] = topD2[pos - 1];
          topVal[pos] = topVal[pos - 1];
          pos--;
        }
        topD2[pos] = d2;
        topVal[pos] = s.val;
      }
    }
    const rCut = Math.max(Math.sqrt(topD2[PRECIP_KNN]), 1e-6);
    let wSum = 0;
    let vSum = 0;
    for (let j = 0; j < PRECIP_KNN; j++) {
      const d2 = topD2[j];
      const tTap = Math.max(0, 1 - Math.sqrt(d2) / rCut);
      const w = (tTap * tTap) / Math.pow(d2 + PRECIP_REG, 1.75);
      wSum += w;
      vSum += w * topVal[j];
    }
    return wSum > 1e-12 ? vSum / wSum : topVal[0];
  }

  let wSum = 0;
  let vSum = 0;
  for (let i = 0; i < n; i++) {
    const s = samples[i];
    const dx = (lon - s.lon) * cosLat;
    const dy = lat - s.lat;
    const d2 = dx * dx + dy * dy + PRECIP_REG;
    const w = 1 / Math.pow(d2, 1.75);
    wSum += w;
    vSum += w * s.val;
  }
  return wSum > 0 ? vSum / wSum : 0;
}

function sampleValueForPoint(p: PrecipPoint, mode: 'likely' | 'worst', isFzfg: boolean): number {
  if (isFzfg) {
    return mode === 'likely'
      ? Math.max(0, Math.min(100, p.freezing_fog_pct ?? p.prob_pct ?? 0))
      : visToSeverity(p.min_visibility_mi);
  }
  return mode === 'likely'
    ? (p.most_likely_min_in + p.most_likely_max_in) * 0.5
    : (p.worst_case_min_in + p.worst_case_max_in) * 0.5;
}

/**
 * Renders a full-map, Web Mercator-aligned filled QPF / Freezing Fog / Surface Visibility contour surface
 * with crisp contour band boundaries covering the entire visible map canvas.
 */
function buildPrecipSurfaceDataUrl(
  points: PrecipPoint[],
  mode: 'likely' | 'worst',
  bands: PrecipBand[],
  isFzfg: boolean
): string | null {
  if (!points.length || typeof document === 'undefined') return null;

  const samples = points.map((p) => ({
    lat: p.lat,
    lon: p.lon,
    val: sampleValueForPoint(p, mode, isFzfg),
  }));

  // Evaluate C1 local Modified Shepard KNN on a smooth 170x140 Web Mercator grid (~4ms),
  // then bilinearly upsample to 510x420 for razor-sharp, smooth isohyet contours on Retina displays.
  const gw = 170;
  const gh = 140;
  const ySouth = latToMercY(SURFACE_BOUNDS.south);
  const yNorth = latToMercY(SURFACE_BOUNDS.north);
  const coarse = new Float32Array(gw * gh);
  const gLats = new Float64Array(gh);
  for (let gy = 0; gy < gh; gy++) {
    const frac = (gy + 0.5) / gh;
    gLats[gy] = mercYToLat(yNorth + (ySouth - yNorth) * frac);
  }
  const gLons = new Float64Array(gw);
  for (let gx = 0; gx < gw; gx++) {
    const frac = (gx + 0.5) / gw;
    gLons[gx] = SURFACE_BOUNDS.west + (SURFACE_BOUNDS.east - SURFACE_BOUNDS.west) * frac;
  }

  for (let gy = 0; gy < gh; gy++) {
    const lat = gLats[gy];
    const rowOff = gy * gw;
    for (let gx = 0; gx < gw; gx++) {
      coarse[rowOff + gx] = interpolatePrecipAt(lat, gLons[gx], samples);
    }
  }

  const width = 510;
  const height = 420;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  // Pass 1: Bilinearly upsample smooth field into discrete precipitation band indices
  const bandGrid = new Int8Array(width * height);
  for (let py = 0; py < height; py++) {
    const fy = ((py + 0.5) / height) * gh - 0.5;
    const y0 = Math.max(0, Math.min(gh - 1, Math.floor(fy)));
    const y1 = Math.min(gh - 1, y0 + 1);
    const ty = Math.max(0, Math.min(1, fy - y0));
    const r0 = y0 * gw;
    const r1 = y1 * gw;
    const rowOff = py * width;
    for (let px = 0; px < width; px++) {
      const fx = ((px + 0.5) / width) * gw - 0.5;
      const x0 = Math.max(0, Math.min(gw - 1, Math.floor(fx)));
      const x1 = Math.min(gw - 1, x0 + 1);
      const tx = Math.max(0, Math.min(1, fx - x0));
      const v00 = coarse[r0 + x0];
      const v10 = coarse[r0 + x1];
      const v01 = coarse[r1 + x0];
      const v11 = coarse[r1 + x1];
      const val = (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty;
      bandGrid[rowOff + px] = bandIndexForInches(val, bands);
    }
  }

  // Pass 2: Colorize pixels + draw subtle isohyet contour lines at band transitions
  const imgData = ctx.createImageData(width, height);
  const data = imgData.data;
  for (let py = 0; py < height; py++) {
    const rowOff = py * width;
    for (let px = 0; px < width; px++) {
      const idx = rowOff + px;
      const b = bandGrid[idx];
      if (b < 0) continue;

      const isEdge =
        (px + 1 < width && bandGrid[idx + 1] !== b) ||
        (py + 1 < height && bandGrid[idx + width] !== b);

      const [r, g, bl, a] = bands[b].rgba;
      const p4 = idx * 4;
      if (isEdge) {
        // Subtle crisp contour edge between rainfall bands
        data[p4] = Math.round(r * 0.65);
        data[p4 + 1] = Math.round(g * 0.65);
        data[p4 + 2] = Math.round(bl * 0.65);
        data[p4 + 3] = Math.min(245, a + 28);
      } else {
        data[p4] = r;
        data[p4 + 1] = g;
        data[p4 + 2] = bl;
        data[p4 + 3] = a;
      }
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return canvas.toDataURL('image/png');
}

interface CursorReadout {
  lat: number;
  lon: number;
  valIn: number;
  modeKind: 'inches' | 'fzfg_pct' | 'vis_mi';
  bandLabel: string;
  nearestCity: string;
  nearestRange: string;
  dominantType: string;
  windowLabel?: string | null;
  extraNote?: string | null;
}

export function PrecipPage({
  data,
  loading,
  error,
  onRetry,
  timeframe,
  precipType,
  onChangeTimeframe,
  onChangePrecipType,
  dark,
  viewMode,
  domainGeo,
  onSelectPoint,
  selectedPoint,
}: Props) {
  const [likelyHover, setLikelyHover] = useState<CursorReadout | null>(null);
  const [worstHover, setWorstHover] = useState<CursorReadout | null>(null);
  const [rivers, setRivers] = useState<RiversResponse | null>(null);
  const [showRivers, setShowRivers] = useState<boolean>(true);
  const [ero, setEro] = useState<WpcEroResponse | null>(null);
  const [showEro, setShowEro] = useState<boolean>(true);
  const [wssi, setWssi] = useState<WpcWssiResponse | null>(null);
  const [showWssi, setShowWssi] = useState<boolean>(true);
  const [showRefs3km, setShowRefs3km] = useState<boolean>(true);
  const refs3km = data?.refs_3km ?? null;
  const { tabVisible, resumeTick } = usePageWake();
  const lastEroFetchRef = useRef<{ day: number; ts: number }>({ day: 0, ts: 0 });
  const lastRiversFetchRef = useRef<number>(0);

  const eroDay = timeframe === '1d' ? 1 : timeframe === '3d' ? 2 : 3;

  useEffect(() => {
    let cancelled = false;
    const loadEroWssi = () => {
      lastEroFetchRef.current = { day: eroDay, ts: Date.now() };
      api
        .ero(eroDay)
        .then((res) => {
          if (!cancelled) setEro(res);
        })
        .catch(() => {});
      api
        .wssi(eroDay)
        .then((res) => {
          if (!cancelled) setWssi(res);
        })
        .catch(() => {});
    };
    const isNewDay = lastEroFetchRef.current.day !== eroDay;
    if (isNewDay || Date.now() - lastEroFetchRef.current.ts >= 1_800_000) {
      loadEroWssi();
    }
    if (!tabVisible) return () => { cancelled = true; };
    const id = window.setInterval(loadEroWssi, 1_800_000); // Silent 30-min ERO/WSSI refresh
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [eroDay, tabVisible, resumeTick]);

  const iceStormImpact = useMemo(() => {
    if (!data) return null;
    // Gate on the loaded payload's own precip_type so switching to Freezing Rain while Rain is still loaded never flashes a false Ice Storm banner!
    if (data.precip_type === 'ice') {
      const peakWorst = data.max_worst_case_in;
      const peakLikely = data.max_most_likely_in;
      if (peakWorst >= 0.25 || peakLikely >= 0.25) {
        return { peakLikely, peakWorst };
      }
      return null;
    }
    if (data.precip_type === 'all') {
      let peakLikely = 0;
      let peakWorst = 0;
      for (const p of data.points) {
        if (!p.in_arkansas) continue;
        const dt = p.dominant_type.toLowerCase();
        if (dt.includes('ice') || dt.includes('freezing')) {
          peakLikely = Math.max(peakLikely, p.most_likely_max_in);
          peakWorst = Math.max(peakWorst, p.worst_case_max_in);
        }
      }
      if (peakWorst >= 0.25 || peakLikely >= 0.25) {
        return { peakLikely, peakWorst };
      }
    }
    return null;
  }, [data, precipType]);

  useEffect(() => {
    if (!tabVisible) return;
    let cancelled = false;
    const loadRivers = () => {
      lastRiversFetchRef.current = Date.now();
      api
        .rivers()
        .then((res) => {
          if (!cancelled) setRivers(res);
        })
        .catch(() => {});
    };
    if (lastRiversFetchRef.current === 0 || Date.now() - lastRiversFetchRef.current >= 600_000) {
      loadRivers();
    }
    const id = window.setInterval(loadRivers, 900_000); // Silent 15-min river gauge refresh
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [tabVisible, resumeTick]);

  const isCompact = viewMode !== 'desktop';
  const mapHeight = viewMode === 'phone' ? 'h-[380px]' : viewMode === 'tablet' ? 'h-[460px]' : 'h-[580px]';
  const mapZoom = viewMode === 'phone' ? 6.2 : 7.0;
  const tfLabel =
    timeframe === '3d' ? '3-Day (72h)' : timeframe === '7d' ? '7-Day / Event Total' : '1-Day (24h)';

  const activeTimeframe = data?.timeframe ?? timeframe;
  const activePrecipType = data?.precip_type ?? precipType;
  const isFzfgData = activePrecipType === 'fzfg';
  const isFzfgSelected = precipType === 'fzfg';
  const leftBands = useMemo(() => bandsForPrecipType(activePrecipType, 'likely'), [activePrecipType]);
  const rightBands = useMemo(() => bandsForPrecipType(activePrecipType, 'worst'), [activePrecipType]);

  // Clear cursor readouts cleanly whenever switching precip types or timeframes so stale units never linger
  useEffect(() => {
    setLikelyHover(null);
    setWorstHover(null);
  }, [activePrecipType, activeTimeframe]);

  // Freezing Fog bridge/overpass safety callout when peak risk >= 25% or live METAR FZFG is active
  const fzfgImpact = useMemo(() => {
    if (!data || data.precip_type !== 'fzfg') return null;
    const peakPct = data.max_freezing_fog_pct ?? 0;
    const liveCities = data.points.filter((p) => p.in_arkansas && p.live_fzfg_active).map((p) => p.name);
    if (peakPct < 25 && liveCities.length === 0) return null;
    return {
      peakPct,
      minVisMi: data.min_visibility_mi ?? null,
      liveCities,
    };
  }, [data]);

  // Strict REFS 3 km 24h overlay matching: never fall back to snow bands on Rain, and hide on Ice/Sleet/Freezing Fog/3d/7d
  const activeRefsOverlayUrl =
    activeTimeframe !== '1d' || timeframe !== '1d' || !refs3km || isFzfgData || isFzfgSelected
      ? null
      : activePrecipType === 'snow'
      ? refs3km.snow_overlay_url
      : activePrecipType === 'rain'
      ? refs3km.ffri_overlay_url
      : activePrecipType === 'ice' || activePrecipType === 'sleet'
      ? null
      : refs3km.ffri_overlay_url || refs3km.snow_overlay_url;
  const refsIsSnowOverlay =
    !!activeRefsOverlayUrl && activeRefsOverlayUrl === refs3km?.snow_overlay_url;

  // Precompute both full-map continuous contour PNGs whenever data changes (~12ms each)
  const likelySurfaceUrl = useMemo(
    () => (data?.points?.length ? buildPrecipSurfaceDataUrl(data.points, 'likely', leftBands, isFzfgData) : null),
    [data, leftBands, isFzfgData]
  );
  const worstSurfaceUrl = useMemo(
    () => (data?.points?.length ? buildPrecipSurfaceDataUrl(data.points, 'worst', rightBands, isFzfgData) : null),
    [data, rightBands, isFzfgData]
  );

  const fzfgSortedArPoints = useMemo(() => {
    if (!data?.points?.length) return [];
    const ar = data.points.filter((p) => p.in_arkansas);
    if (!isFzfgData) return ar;
    return [...ar].sort((a, b) => {
      const la = a.live_fzfg_active ? 1 : 0;
      const lb = b.live_fzfg_active ? 1 : 0;
      if (lb !== la) return lb - la;
      const pa = a.freezing_fog_pct ?? a.prob_pct ?? 0;
      const pb = b.freezing_fog_pct ?? b.prob_pct ?? 0;
      if (pb !== pa) return pb - pa;
      return (a.min_visibility_mi ?? 15) - (b.min_visibility_mi ?? 15);
    });
  }, [data, isFzfgData]);

  const renderSurfaceAndHover = (
    surfaceUrl: string | null,
    mode: 'likely' | 'worst',
    setHover: (r: CursorReadout | null) => void,
    map: L.Map,
    grp: L.LayerGroup
  ) => {
    const onOutMapCleanup = (map: L.Map) => {
      const mapAny = map as L.Map & {
        __heelerPrecipMove?: (e: L.LeafletMouseEvent) => void;
        __heelerPrecipClick?: (e: L.LeafletMouseEvent) => void;
        __heelerPrecipOut?: () => void;
      };
      if (mapAny.__heelerPrecipMove) {
        map.off('mousemove', mapAny.__heelerPrecipMove);
        mapAny.__heelerPrecipMove = undefined;
      }
      if (mapAny.__heelerPrecipClick) {
        map.off('click', mapAny.__heelerPrecipClick);
        mapAny.__heelerPrecipClick = undefined;
      }
      if (mapAny.__heelerPrecipOut) {
        map.off('mouseout', mapAny.__heelerPrecipOut);
        mapAny.__heelerPrecipOut = undefined;
      }
      return mapAny;
    };

    const mapAny = onOutMapCleanup(map);
    if (!data?.points?.length || !surfaceUrl) return;

    const bounds: L.LatLngBoundsExpression = [
      [SURFACE_BOUNDS.south, SURFACE_BOUNDS.west],
      [SURFACE_BOUNDS.north, SURFACE_BOUNDS.east],
    ];

    // Full-map color-filled contour overlay placed in surfacePane (below county/state borders & town labels)
    L.imageOverlay(surfaceUrl, bounds, {
      pane: 'surfacePane',
      opacity: dark ? 0.78 : 0.72,
      interactive: false,
    }).addTo(grp);

    // Optional native 3 km NOAA REFS 24h Flash Flood (FFRI) or Heavy Snow Band overlay
    if (!isFzfgData && showRefs3km && refs3km && activeRefsOverlayUrl) {
      L.imageOverlay(resolveApiUrl(activeRefsOverlayUrl), refs3km.bounds as L.LatLngBoundsExpression, {
        pane: 'surfacePane',
        opacity: 0.65,
        interactive: false,
      }).addTo(grp);
    }

    const modeBands = mode === 'likely' ? leftBands : rightBands;
    const samples = data.points.map((p) => ({
      lat: p.lat,
      lon: p.lon,
      val: sampleValueForPoint(p, mode, isFzfgData),
    }));

    const arPoints = data.points.filter((p) => p.in_arkansas);

    let lastTouchTapTs = 0;
    const onMove = (e: L.LeafletMouseEvent) => {
      const { lat, lng } = e.latlng;
      const rawVal = interpolatePrecipAt(lat, lng, samples);
      let nearest = arPoints[0] ?? data.points[0];
      let bestD2 = Infinity;
      for (const p of arPoints) {
        const d2 = (p.lat - lat) ** 2 + (p.lon - lng) ** 2;
        if (d2 < bestD2) {
          bestD2 = d2;
          nearest = p;
        }
      }
      if (isFzfgData) {
        const modeKind = mode === 'likely' ? 'fzfg_pct' : 'vis_mi';
        const roundedPct = Math.round(Math.max(0, Math.min(100, rawVal)));
        const bIdx =
          mode === 'likely'
            ? bandIndexForInches(roundedPct, modeBands)
            : bandIndexForInches(rawVal, modeBands);
        // For visibility pixels below the 3.0 mi threshold (`rawVal < 1.0`), clamp to 3.1+ so Hover HUD
        // cleanly reports `>3 mi (Clear)` with zero clamped `~3.8 mi` or `~3.0 mi (Clear)` contradictions!
        const displayVal = mode === 'likely' ? roundedPct : bIdx < 0 ? 10 : severityToVisMi(rawVal);
        setHover({
          lat,
          lon: lng,
          valIn: displayVal,
          modeKind,
          bandLabel:
            bIdx >= 0
              ? modeBands[bIdx].label
              : mode === 'likely'
              ? 'Low / None (<15%)'
              : 'Clear',
          nearestCity: `${nearest.name}, ${nearest.state}`,
          nearestRange:
            mode === 'likely'
              ? `${Math.round(Number(nearest.freezing_fog_pct ?? nearest.prob_pct ?? 0) || 0)}% risk`
              : formatVisMi(nearest.min_visibility_mi),
          dominantType: nearest.dominant_type,
          windowLabel: nearest.freezing_fog_window ?? null,
          extraNote:
            nearest.min_bridge_temp_f != null
              ? `Bridge ${nearest.min_bridge_temp_f.toFixed(0)}°F / Road ${(nearest.min_road_temp_f ?? nearest.min_bridge_temp_f).toFixed(0)}°F`
              : null,
        });
      } else {
        const bIdx = bandIndexForInches(rawVal, modeBands);
        const csgd = nearest.csgd_rainfall;
        const extraNote =
          (activePrecipType === 'ice' || nearest.min_bridge_temp_f != null && nearest.min_bridge_temp_f <= 33.5)
            && nearest.min_bridge_temp_f != null
            ? `Modeled Bridge ${nearest.min_bridge_temp_f.toFixed(0)}°F / Road ${(nearest.min_road_temp_f ?? nearest.min_bridge_temp_f).toFixed(0)}°F (METRo)`
            : csgd && csgd.p_25_pct >= 10 && (activePrecipType === 'all' || activePrecipType === 'rain')
            ? `CSGD ≥0.5" ${csgd.p_50_pct}% · ≥1" ${csgd.p_100_pct}%`
            : null;
        setHover({
          lat,
          lon: lng,
          valIn: rawVal,
          modeKind: 'inches',
          bandLabel:
            bIdx >= 0
              ? modeBands[bIdx].label
              : activePrecipType === 'snow'
              ? 'Trace / None (<0.1")'
              : 'Dry (<0.01")',
          nearestCity: `${nearest.name}, ${nearest.state}`,
          nearestRange: mode === 'likely' ? nearest.most_likely_label : nearest.worst_case_label,
          dominantType: nearest.dominant_type,
          extraNote,
        });
      }
    };
    const onClick = (e: L.LeafletMouseEvent) => {
      lastTouchTapTs = Date.now();
      onMove(e);
    };
    const onOut = () => {
      // Preserve readout after touch tap (mobile browsers fire synthetic mouseout right after click)
      if (Date.now() - lastTouchTapTs < 1200) return;
      setHover(null);
    };
    mapAny.__heelerPrecipMove = onMove;
    mapAny.__heelerPrecipClick = onClick;
    mapAny.__heelerPrecipOut = onOut;
    map.on('mousemove', onMove);
    map.on('click', onClick);
    map.on('mouseout', onOut);

    const alertRenderer = getAlertSvgRenderer(map);
    const pinRenderer = getPinSvgRenderer(map);

    // Interactive Freezing Fog & Low-Visibility hub pins (live METAR FZFG + elevated risk pockets)
    if (isFzfgData) {
      for (const p of data.points) {
        const riskPct = Math.round(Number(p.freezing_fog_pct ?? p.prob_pct ?? 0) || 0);
        const visMi = p.min_visibility_mi;
        const liveFz = !!p.live_fzfg_active;
        const highlight =
          mode === 'likely'
            ? liveFz || riskPct >= 20
            : liveFz || (visMi != null && visMi <= 3.0);
        if (!highlight) continue;
        // Derive pin fill directly from active contour band ramp so pins match contours & legend 1-to-1
        const bandVal = mode === 'likely' ? riskPct : visToSeverity(visMi);
        const bandRef = mode === 'likely' ? FZFG_PROB_BANDS : VIS_SEVERITY_BANDS;
        const pbIdx = bandIndexForInches(bandVal, bandRef);
        const fillColor = liveFz ? '#f43f5e' : pbIdx >= 0 ? bandRef[pbIdx].hex : '#bae6fd';
        const marker = L.circleMarker([p.lat, p.lon], {
          pane: 'pinPane',
          renderer: pinRenderer,
          bubblingMouseEvents: false,
          radius: liveFz ? 7.5 : p.in_arkansas ? 5.8 : 4.2,
          color: liveFz ? '#fef08a' : '#0f172a',
          weight: liveFz ? 2.2 : 1.5,
          fillColor,
          fillOpacity: 0.94,
        });
        const winLine = p.freezing_fog_window
          ? `<div class="text-[10.5px] text-slate-300">Peak Window: <strong>${escapeHtml(p.freezing_fog_window)}</strong></div>`
          : '';
        const liveLine = liveFz
          ? `<div class="text-[10.5px] font-bold text-rose-300">● LIVE FREEZING FOG REPORTED${p.live_visibility_mi != null ? ` (${escapeHtml(formatVisMi(p.live_visibility_mi))})` : ''}</div>`
          : p.live_visibility_mi != null
          ? `<div class="text-[10.5px] text-slate-300">Live Airport Visibility: ${escapeHtml(formatVisMi(p.live_visibility_mi))}</div>`
          : '';
        const tipHtml = `<div class="space-y-0.5"><div class="font-bold" style="color:${fillColor}">${escapeHtml(p.name)}, ${escapeHtml(p.state)}</div><div class="text-[11px] text-slate-200">Freezing Fog Risk: <strong>${riskPct}%</strong> · Min Vis: <strong>${escapeHtml(formatVisMi(visMi))}</strong></div>${winLine}${liveLine}</div>`;
        marker.bindTooltip(tipHtml, { direction: 'top', className: 'heeler-tooltip' });
        marker.bindPopup(
          `<div style="min-width:195px;font-family:system-ui,sans-serif;font-size:12px;line-height:1.4;">${tipHtml}</div>`,
          { className: 'heeler-tooltip' }
        );
        marker.on('popupopen', () => marker.closeTooltip());
        marker.addTo(grp);
      }
      return;
    }

    // Optional NOAA WPC Excessive Rainfall Outlook (Flash Flood Risk) polygon overlay
    if (showEro && ero?.geojson?.features?.length) {
      L.geoJSON(ero.geojson, {
        pane: 'alertPane',
        renderer: alertRenderer,
        style: (feature: any) => {
          const dn = Number(feature?.properties?.dn ?? 1);
          const s = eroCategoryStyle(dn);
          return {
            color: s.stroke,
            weight: 2.2,
            dashArray: dn === 1 ? '5 4' : undefined,
            fillColor: s.fill,
            fillOpacity: s.fillOpacity,
          };
        },
        onEachFeature: (feature: any, layer: L.Layer) => {
          const dn = Number(feature?.properties?.dn ?? 1);
          const s = eroCategoryStyle(dn);
          const vt = feature?.properties?.valid_time ? ` · Valid ${escapeHtml(feature.properties.valid_time)}` : '';
          layer.bindTooltip(
            `<div class="space-y-0.5"><div class="font-bold" style="color:${s.stroke}">NOAA WPC Day ${Math.round(Number(ero.day) || 1)} Flash Flood Risk</div><div class="text-[11px] text-slate-200">${escapeHtml(s.label)}${vt}</div></div>`,
            { className: 'heeler-tooltip', sticky: true }
          );
        },
      } as L.GeoJSONOptions).addTo(grp);
    }

    // Optional NOAA WPC Winter Storm Severity Index (WSSI) societal impact overlay
    if (showWssi && wssi?.geojson?.features?.length) {
      L.geoJSON(wssi.geojson, {
        pane: 'alertPane',
        renderer: alertRenderer,
        style: (feature: any) => {
          const imp = String(feature?.properties?.impact ?? 'Minor');
          const s = wssiImpactStyle(imp);
          return {
            color: s.stroke,
            weight: 2.2,
            fillColor: s.fill,
            fillOpacity: s.fillOpacity,
          };
        },
        onEachFeature: (feature: any, layer: L.Layer) => {
          const imp = String(feature?.properties?.impact ?? 'Minor');
          const s = wssiImpactStyle(imp);
          const vt = feature?.properties?.valid_time ? ` · Valid ${escapeHtml(feature.properties.valid_time)}` : '';
          layer.bindTooltip(
            `<div class="space-y-0.5"><div class="font-bold" style="color:${s.stroke}">NOAA WPC Day ${Math.round(Number(wssi.day) || 1)} Winter Impact (WSSI)</div><div class="text-[11px] text-slate-200">${escapeHtml(s.label)}${vt}</div></div>`,
            { className: 'heeler-tooltip', sticky: true }
          );
        },
      } as L.GeoJSONOptions).addTo(grp);
    }

    // Optional live NOAA NWPS River & Flood Gauges overlay
    if (showRivers && rivers?.gauges?.length) {
      for (const g of rivers.gauges) {
        const effCat = effectiveRiverCat(g);
        const meta = riverCategoryMeta(effCat);
        const marker = L.circleMarker([g.lat, g.lon], {
          pane: 'pinPane',
          renderer: pinRenderer,
          bubblingMouseEvents: false,
          radius: meta.elevated ? 6.5 : 3.5,
          color: '#0f172a',
          weight: meta.elevated ? 1.8 : 1.1,
          fillColor: meta.color,
          fillOpacity: meta.elevated ? 0.95 : 0.78,
        });
        const unitEsc = escapeHtml(g.observed_unit);
        const obsStr = g.observed_ft != null ? `${g.observed_ft.toFixed(2)} ${unitEsc}` : 'N/A';
        const fcStr = g.forecast_ft != null ? `${g.forecast_ft.toFixed(2)} ${unitEsc}` : null;
        const safeUrl = safeExternalUrl(g.detail_url);
        marker.bindTooltip(
          `<div class="font-bold" style="color:${meta.color}">${escapeHtml(g.name)} (${escapeHtml(g.lid)})</div><div class="text-[11px] text-slate-200">Status: <strong>${escapeHtml(meta.label)}</strong> · Current: ${obsStr}${fcStr ? ` · Forecast Peak: ${fcStr}` : ''}</div>`,
          { direction: 'top', className: 'heeler-tooltip' }
        );
        marker.bindPopup(
          `<div style="min-width:200px;font-family:system-ui,sans-serif;font-size:12px;line-height:1.4;">
            <div style="font-weight:800;color:${meta.color};margin-bottom:2px;">${escapeHtml(g.name)}</div>
            <div style="font-size:11px;color:#cbd5e1;">NOAA River Gauge <strong>${escapeHtml(g.lid)}</strong> (${escapeHtml(g.state)}) · ${escapeHtml(meta.label)}</div>
            <div style="font-size:11px;color:#e2e8f0;margin-top:4px;"><strong>Current Level:</strong> ${obsStr}${fcStr ? `<br/><strong>Forecast Peak:</strong> ${fcStr}` : ''}</div>
            ${safeUrl ? `<div style="margin-top:6px;"><a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener noreferrer" style="color:#38bdf8;font-weight:700;text-decoration:underline;">Open NOAA River Chart ↗</a></div>` : ''}
          </div>`,
          { className: 'heeler-tooltip' }
        );
        marker.addTo(grp);
      }
    }

    // Live NOAA NSSL FLASH 1 km Flash-Flood Hydrology runoff hotspots (FFG ratio + CREST unit streamflow)
    if ((showRivers || showEro) && rivers?.flash_hydro?.hotspots?.length) {
      for (const h of rivers.flash_hydro.hotspots) {
        if (!Number.isFinite(h.lat) || !Number.isFinite(h.lon)) continue;
        const ffgRatio = Number.isFinite(h.ffg_ratio_pct) ? h.ffg_ratio_pct : 0;
        const crestQ = Number.isFinite(h.crest_unit_q) ? h.crest_unit_q : 0;
        const isCritical = ffgRatio >= 100;
        const color = isCritical ? '#ef4444' : '#f59e0b';
        const marker = L.circleMarker([h.lat, h.lon], {
          pane: 'pinPane',
          renderer: pinRenderer,
          bubblingMouseEvents: false,
          radius: isCritical ? 7.5 : 6.2,
          color: '#fef08a',
          weight: 2,
          fillColor: color,
          fillOpacity: 0.92,
        });
        marker.bindTooltip(
          `<div class="space-y-0.5"><div class="font-bold" style="color:${color}">⚡ NSSL FLASH 1 km Runoff Hotspot</div><div class="text-[11px] text-slate-200">Near ${escapeHtml(h.nearest_hub)} · FFG Ratio: <strong>${ffgRatio.toFixed(0)}%</strong></div><div class="text-[10.5px] text-slate-300">CREST Unit Flow: ${crestQ.toFixed(2)} m³/s/km²</div></div>`,
          { direction: 'top', className: 'heeler-tooltip' }
        );
        marker.bindPopup(
          `<div style="min-width:210px;font-family:system-ui,sans-serif;font-size:12px;line-height:1.4;">
            <div style="font-weight:800;color:${color};margin-bottom:2px;">NOAA NSSL FLASH 1 km Hotspot</div>
            <div style="font-size:11px;color:#cbd5e1;">Near <strong>${escapeHtml(h.nearest_hub)}</strong></div>
            <div style="font-size:11px;color:#e2e8f0;margin-top:4px;"><strong>Flash Flood Guidance Ratio:</strong> ${ffgRatio.toFixed(0)}%<br/><strong>CREST Unit Streamflow:</strong> ${crestQ.toFixed(2)} m³/s/km²</div>
            <div style="font-size:10px;color:#94a3b8;margin-top:4px;">≥100% FFG signals rapid small-creek &amp; urban flash flood potential.</div>
          </div>`,
          { className: 'heeler-tooltip' }
        );
        marker.addTo(grp);
      }
    }
  };

  const renderHoverHud = (hover: CursorReadout | null, label: string) =>
    hover ? (
      <div className="rounded-xl bg-slate-950/90 backdrop-blur border border-white/15 px-3 py-1.5 shadow-lg text-[11px] tabular-nums">
        <div className="font-bold text-white">
          {label}:{' '}
          <span className="text-[#82b8d9] font-mono">
            {hover.modeKind === 'fzfg_pct'
              ? `~${Math.round(hover.valIn)}%`
              : hover.modeKind === 'vis_mi'
              ? hover.valIn > 3.05
                ? '>3 mi'
                : `~${hover.valIn < 1 ? hover.valIn.toFixed(2) : hover.valIn.toFixed(1)} mi`
              : `~${hover.valIn.toFixed(2)}"`}
          </span>{' '}
          <span className="text-slate-300 font-normal">({hover.bandLabel})</span>
        </div>
        <div className="text-[10px] text-slate-300">
          Near {hover.nearestCity}: <strong className="font-mono text-[#e5a852]">{hover.nearestRange}</strong> ·{' '}
          {hover.windowLabel ? `${hover.windowLabel} · ` : ''}
          {hover.dominantType}
          {hover.extraNote ? ` · ${hover.extraNote}` : ''}
        </div>
      </div>
    ) : (
      <div className="rounded-lg bg-slate-950/80 border border-white/10 px-2.5 py-1 text-[10px] text-slate-300">
        {isFzfgData
          ? isCompact
            ? 'Tap map for local freezing fog risk & visibility'
            : 'Hover for local risk & visibility · tap to pin forecast'
          : isCompact
          ? 'Tap map to view local total & pin forecast'
          : 'Hover for local total · tap to pin forecast'}
      </div>
    );

  const buildLegendEl = (title: string, bands: PrecipBand[], includeHydroExtras: boolean) => (
    <div className="flex flex-wrap items-center gap-2.5 text-xs">
      <span className="font-semibold text-slate-600 dark:text-slate-300">{title}</span>
      {bands.map((item) => (
        <span key={item.label} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
          <span className="w-3.5 h-3 rounded-sm border border-white/30" style={{ background: item.hex }} />
          <span className="font-mono text-[11px]">{item.label}</span>
        </span>
      ))}
      {includeHydroExtras && showRefs3km && activeRefsOverlayUrl && (
        <span className="inline-flex items-center gap-1.5 pl-2 ml-1 border-l border-slate-300 dark:border-slate-700 text-fuchsia-700 dark:text-fuchsia-300 font-semibold">
          <span
            className="w-3.5 h-3 rounded-sm border border-white/40"
            style={{
              background: refsIsSnowOverlay
                ? 'linear-gradient(90deg,#60a5fa,#a855f7,#ec4899)'
                : 'linear-gradient(90deg,#f59e0b,#ef4444,#d946ef)',
            }}
          />
          <span>{refsIsSnowOverlay ? 'REFS 3 km Snow Prob' : 'REFS 3 km Flash Flood Prob'}</span>
        </span>
      )}
      {includeHydroExtras && (showRivers || showEro) && (rivers?.flash_hydro?.hotspots?.length ?? 0) > 0 && (
        <span className="inline-flex items-center gap-1.5 pl-2 ml-1 border-l border-slate-300 dark:border-slate-700 text-amber-700 dark:text-amber-300 font-semibold">
          <span className="w-3 h-3 rounded-full border-2 border-yellow-200 bg-amber-500" />
          <span>FLASH 1 km Runoff Hotspot</span>
        </span>
      )}
    </div>
  );

  const scaleTitle =
    activePrecipType === 'fzfg'
      ? 'Freezing Fog Risk:'
      : activePrecipType === 'snow'
      ? 'Snowfall Scale:'
      : activePrecipType === 'ice'
      ? 'Freezing Rain (Glaze Ice) Scale:'
      : 'Accumulation Scale:';

  const leftLegendEl = buildLegendEl(scaleTitle, leftBands, !isFzfgData);
  const rightLegendEl = isFzfgData
    ? buildLegendEl('Min Surface Visibility:', rightBands, false)
    : leftLegendEl;
  const fzfgTfLabel = activeTimeframe === '1d' ? 'Next 24 Hours' : 'Next 72 Hours (High-Res Window)';

  return (
    <div className="space-y-5">
      {/* Controls Bar */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <CloudRain className="w-5 h-5 text-cyan-500" />
          <div>
            <h1 className="font-bold text-lg text-slate-900 dark:text-white">
              Arkansas Rain, Snow, Ice &amp; Freezing Fog Maps
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {isFzfgSelected
                ? 'Direct 3 km HRRR + 2.5 km NBM surface visibility, live METAR FZFG, GOES-19 fog & 1 km valley cold-air drainage'
                : 'Comparing Most Likely totals alongside High-End / Worst-Case totals (1-in-10 chance of reaching this)'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex flex-wrap rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800">
            {[
              { id: '1d', label: '1-Day' },
              { id: '3d', label: '3-Day' },
              { id: '7d', label: '7-Day / Event' },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => onChangeTimeframe(t.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  timeframe === t.id
                    ? 'bg-cyan-600 text-white shadow'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          <div className="inline-flex flex-wrap rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800">
            {[
              { id: 'all', label: 'All Types' },
              { id: 'rain', label: 'Rain' },
              { id: 'snow', label: 'Snow' },
              { id: 'ice', label: 'Freezing Rain' },
              { id: 'sleet', label: 'Sleet' },
              { id: 'fzfg', label: 'Freezing Fog' },
            ].map((pt) => (
              <button
                key={pt.id}
                type="button"
                onClick={() => onChangePrecipType(pt.id)}
                className={`px-2.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  precipType === pt.id
                    ? 'bg-violet-600 text-white shadow'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {pt.label}
              </button>
            ))}
          </div>
          {activeRefsOverlayUrl && (
            <button
              type="button"
              aria-pressed={showRefs3km}
              onClick={() => setShowRefs3km((v) => !v)}
              title="Toggle high-resolution 24-hr NOAA REFS 3 km Flash Flood / Heavy Snow hotspot overlay"
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                showRefs3km
                  ? 'bg-fuchsia-600/15 text-fuchsia-700 dark:text-fuchsia-300 border-fuchsia-500/40'
                  : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-800'
              }`}
            >
              {refsIsSnowOverlay ? <Snowflake className="w-3.5 h-3.5" /> : <CloudRain className="w-3.5 h-3.5" />}
              {refsIsSnowOverlay
                ? `Heavy Snow Bands${refs3km && refs3km.asnow3_peak_pct > 0 ? ` (${refs3km.asnow3_peak_pct}%)` : ''}`
                : `Flash Flood Hotspots${refs3km && refs3km.ffri_peak_pct > 0 ? ` (${refs3km.ffri_peak_pct}%)` : ''}`}
            </button>
          )}
          {!isFzfgSelected && (
            <>
              <button
                type="button"
                aria-pressed={showEro}
                onClick={() => setShowEro((v) => !v)}
                title="Toggle official NOAA Flash Flood Risk outlook (Excessive Rainfall Outlook)"
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showEro
                    ? 'bg-emerald-600/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-800'
                }`}
              >
                <Droplets className="w-3.5 h-3.5" />
                Flash Flood Risk{ero && ero.max_category !== 'NONE' ? ` (${eroCategoryStyle(ero.max_category).short})` : ''}
              </button>
              <button
                type="button"
                aria-pressed={showWssi}
                onClick={() => setShowWssi((v) => !v)}
                title="Toggle official NOAA Winter Storm Impact outlook"
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showWssi
                    ? 'bg-indigo-600/15 text-indigo-700 dark:text-indigo-300 border-indigo-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-800'
                }`}
              >
                <Snowflake className="w-3.5 h-3.5" />
                Winter Impact{wssi && wssi.max_impact !== 'NONE' ? ` (${wssiImpactStyle(wssi.max_impact).short})` : ''}
              </button>
              <button
                type="button"
                aria-pressed={showRivers}
                onClick={() => setShowRivers((v) => !v)}
                title="Toggle live NOAA Arkansas River & Flood Gauges on maps"
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  showRivers
                    ? 'bg-sky-600/15 text-sky-700 dark:text-sky-300 border-sky-500/40'
                    : 'bg-slate-100 dark:bg-slate-950 text-slate-600 dark:text-slate-300 border-slate-200 dark:border-slate-800'
                }`}
              >
                <Waves className="w-3.5 h-3.5" />
                River Gauges{rivers ? ` (${rivers.gauges.length})` : ''}
              </button>
            </>
          )}
        </div>
      </div>

      {/* High-Res 72h Horizon Note when 7-Day is selected on Freezing Fog */}
      {isFzfgSelected && timeframe === '7d' && (
        <div className="rounded-xl border border-sky-500/35 bg-sky-500/10 dark:bg-sky-950/30 px-4 py-2.5 text-xs text-sky-900 dark:text-sky-200">
          <strong>High-Resolution Visibility Horizon:</strong> Direct 3 km HRRR &amp; 2.5 km NBM v5.1 surface visibility guidance covers the next <strong>72 hours (3-Day window)</strong>. Beyond Day 3, radiation fog depends on exact overnight wind and cloud timing.
        </div>
      )}

      {/* Freezing Fog Bridge & Overpass Rime-Frost Safety Callout */}
      {fzfgImpact && (
        <div className="rounded-xl border-2 border-cyan-500/60 bg-cyan-500/10 dark:bg-cyan-950/40 px-4 py-3 flex items-start gap-3">
          <Snowflake className="w-5 h-5 text-cyan-500 dark:text-cyan-300 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-bold text-sm text-cyan-900 dark:text-cyan-100">
              {fzfgImpact.liveCities.length > 0
                ? `Active Freezing Fog Reported (${fzfgImpact.liveCities.slice(0, 3).join(', ')}) — Slick Bridges & Reduced Visibility`
                : `Freezing Fog Potential Across Arkansas (Peak ${fzfgImpact.peakPct}%${fzfgImpact.minVisMi != null ? ` · Visibility down to ${formatVisMi(fzfgImpact.minVisMi)}` : ''})`}
            </p>
            <p className="text-xs text-cyan-950/90 dark:text-cyan-100/85 leading-relaxed">
              Supercooled fog droplets freeze on contact with sub-freezing elevated bridges, overpasses, river-valley roadways, and power lines — creating patchy invisible rime glaze and rapid visibility drops even when radar shows zero precipitation. Slow down and use low-beam headlights.
            </p>
          </div>
        </div>
      )}

      {/* >= 0.25" Ice Storm Power-Outage Threshold Callout (NSSL/NWS Criteria) */}
      {iceStormImpact && (
        <div className="rounded-xl border-2 border-pink-500/60 bg-pink-500/10 dark:bg-pink-950/40 px-4 py-3 flex items-start gap-3">
          <Snowflake className="w-5 h-5 text-pink-500 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <p className="font-bold text-sm text-pink-800 dark:text-pink-200">
              Ice Storm Impact Threshold Reached (≥ 0.25&quot; Freezing Rain) — Tree Limb &amp; Power-Outage Risk
            </p>
            <p className="text-xs text-pink-900/90 dark:text-pink-100/85 leading-relaxed">
              Projected freezing rain reaches up to <strong>{iceStormImpact.peakLikely.toFixed(2)}&quot;</strong> most likely
              (<strong>{iceStormImpact.peakWorst.toFixed(2)}&quot;</strong> worst-case). Per NWS/NSSL guidance, a quarter inch
              of glaze ice adds hundreds of pounds to tree branches and power lines — expect downed limbs, power outages, and
              treacherous bridges and roads.
            </p>
          </div>
        </div>
      )}

      {/* Official NOAA WPC Excessive Rainfall Outlook (Flash Flood Risk) Callout */}
      {!isFzfgData && !isFzfgSelected && showEro && ero && ero.max_category !== 'NONE' && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 dark:bg-emerald-950/30 px-4 py-3 flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
            <div className="space-y-0.5">
              <p className="text-xs sm:text-sm font-bold text-slate-900 dark:text-white">
                NOAA WPC Day {ero.day} Excessive Rainfall Outlook (Flash Flood Risk):{' '}
                <span style={{ color: eroCategoryStyle(ero.max_category).stroke }}>
                  {eroCategoryStyle(ero.max_category).label}
                </span>
              </p>
              <p className="text-xs text-slate-700 dark:text-slate-300">
                Turn Around, Don&apos;t Drown — never drive across water-covered roadways.
                {ero.valid_time ? ` Valid: ${ero.valid_time}.` : ''}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[10.5px] font-mono">
            {[
              { code: 'Marginal', c: '#79c979' },
              { code: 'Slight', c: '#f7e652' },
              { code: 'Moderate', c: '#f06449' },
              { code: 'High', c: '#e879f9' },
            ].map((item) => (
              <span key={item.code} className="inline-flex items-center gap-1 text-slate-700 dark:text-slate-200">
                <span className="w-2.5 h-2.5 rounded-sm border border-black/25" style={{ background: item.c }} />
                {item.code}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Official NOAA WPC Winter Storm Severity Index (WSSI) Callout */}
      {!isFzfgData && !isFzfgSelected && showWssi && wssi && wssi.max_impact !== 'NONE' && (
        <div className="rounded-xl border border-indigo-500/40 bg-indigo-500/10 dark:bg-indigo-950/35 px-4 py-3 flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-2.5">
            <Snowflake className="w-4 h-4 text-indigo-500 dark:text-indigo-300 shrink-0 mt-0.5" />
            <div className="space-y-0.5">
              <p className="text-xs sm:text-sm font-bold text-slate-900 dark:text-white">
                NOAA WPC Day {wssi.day} Winter Storm Severity Index (WSSI):{' '}
                <span style={{ color: wssiImpactStyle(wssi.max_impact).stroke }}>
                  {wssiImpactStyle(wssi.max_impact).label}
                </span>
              </p>
              <p className="text-xs text-slate-700 dark:text-slate-300">
                Combines snow load, ice accumulation weight, blowing snow, and local Arkansas climatology into expected travel &amp; power disruption levels.
                {wssi.valid_time ? ` Valid: ${wssi.valid_time}.` : ''}
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-[10.5px] font-mono">
            {[
              { code: 'Minor', c: '#facc15' },
              { code: 'Moderate', c: '#f97316' },
              { code: 'Major', c: '#ef4444' },
              { code: 'Extreme', c: '#a855f7' },
            ].map((item) => (
              <span key={item.code} className="inline-flex items-center gap-1 text-slate-700 dark:text-slate-200">
                <span className="w-2.5 h-2.5 rounded-sm border border-black/25" style={{ background: item.c }} />
                {item.code}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* High-Res 24-Hr Flash Flood & Heavy Rain/Snow Outlook (NOAA REFS) */}
      {!isFzfgData && !isFzfgSelected && activeTimeframe === '1d' && timeframe === '1d' && refs3km && (
        <div className="rounded-2xl border border-fuchsia-500/30 bg-fuchsia-950/10 dark:bg-fuchsia-950/25 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Droplets className="w-4 h-4 text-fuchsia-500 shrink-0" />
              <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                High-Res 24-Hr Flash Flood &amp; Downpour Outlook (NOAA REFS)
              </h3>
            </div>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono font-semibold bg-fuchsia-500/15 text-fuchsia-700 dark:text-fuchsia-300 border border-fuchsia-500/30">
              Run {refs3km.cycle_label} · Live NOAA Data
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">24-Hr Localized Peak Rain</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                {refs3km.lpmm_peak_in.toFixed(2)}&quot;
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {refs3km.lpmm_top_city ? `Heaviest near ${refs3km.lpmm_top_city}` : 'Under heaviest storm cores'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Flash Flood Risk</div>
              <div className={`mt-0.5 font-mono text-base font-bold ${refs3km.ffri_peak_pct >= 20 ? 'text-rose-500' : 'text-slate-900 dark:text-white'}`}>
                {refs3km.ffri_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                Overwhelms local drainage{refs3km.ari10_peak_pct > 0 ? ` · Rare 10-yr downpour: ${refs3km.ari10_peak_pct}%` : ''}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Heavy Rain Odds (24h)</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                &gt;1&quot;: {refs3km.apcp1_peak_pct}% · &gt;2&quot;: {refs3km.apcp2_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                &gt;3&quot;: {refs3km.apcp3_peak_pct}% · &gt;5&quot;: {refs3km.apcp5_peak_pct}%
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Heavy Snow Odds (24h)</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                &gt;1&quot;: {refs3km.asnow1_peak_pct}% · &gt;3&quot;: {refs3km.asnow3_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                &gt;6&quot;: {refs3km.asnow6_peak_pct}% (localized bands)
              </div>
            </div>
          </div>
          <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{refs3km.status_note}</p>
        </div>
      )}

      {loading && data && (
        <ForecastUpdatingBanner
          accent="cyan"
          message={
            isFzfgSelected
              ? `Updating ${timeframe === '1d' ? '24-Hour' : '72-Hour'} freezing fog & visibility maps...`
              : `Updating ${tfLabel} precipitation outlook...`
          }
          detail={
            isFzfgSelected
              ? 'Blending 3 km HRRR visibility, 2.5 km NBM fog probability, live airport sensors & valley drainage...'
              : 'Recalculating Most Likely & High-End totals and local summary...'
          }
        />
      )}

      {/* Surface fetch error banner even when stale previous-tab data exists so failed tab switches never masquerade */}
      {!loading && error && data && (
        <div className="rounded-xl border border-amber-500/45 bg-amber-500/10 dark:bg-amber-950/35 px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
            <div className="text-slate-800 dark:text-slate-200">
              <strong>
                {data.precip_type !== precipType || data.timeframe !== timeframe
                  ? `Could not load ${isFzfgSelected ? 'Freezing Fog & Visibility' : `${tfLabel} ${precipType}`} data`
                  : 'Live map refresh interrupted'}
                .
              </strong>{' '}
              Showing previously loaded view until connection recovers.
            </div>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-3 py-1.5 rounded-lg font-semibold bg-amber-600 hover:bg-amber-500 text-white transition cursor-pointer"
            >
              Retry
            </button>
          )}
        </div>
      )}

      {/* AI Precipitation Discussion */}
      {data && (
        <div className="rounded-xl border border-cyan-500/30 bg-cyan-950/20 dark:bg-cyan-950/30 px-4 py-3 flex items-start gap-2.5 text-sm">
          <Sparkles className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
          <p className="text-slate-800 dark:text-slate-200 leading-relaxed">{data.ai_summary}</p>
        </div>
      )}

      {loading && !data ? (
        <ForecastLoadingCard
          accent="cyan"
          title={
            isFzfgSelected
              ? `Preparing ${timeframe === '1d' ? '24-Hour' : '72-Hour'} freezing fog & visibility maps across Arkansas...`
              : `Preparing ${tfLabel} precipitation forecast across Arkansas...`
          }
          detail={
            isFzfgSelected
              ? 'Loading 3 km HRRR surface visibility, 2.5 km NBM fog probability, GOES-19 satellite fog, and live airport visibility sensors...'
              : 'Updating Arkansas rain, snow & ice totals, official NOAA flash flood & winter outlooks, and live river gauges...'
          }
        />
      ) : data ? (
          <>
            {/* Side-by-Side Full-Map Color-Filled Contour Maps */}
            <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'} gap-5`}>
              <ArkansasBaseMap
                title={isFzfgData ? `Freezing Fog Probability — ${fzfgTfLabel}` : `Most Likely Total — ${tfLabel}`}
                subtitle={
                  isFzfgData
                    ? `Sub-freezing supercooled fog risk across Arkansas (peak ${data.max_freezing_fog_pct ?? 0}%)`
                    : `Best-estimate forecast across Arkansas (peak ${data.max_most_likely_in.toFixed(2)}")`
                }
                badgeText={isFzfgData ? 'FREEZING FOG RISK' : data.meta.ai_active ? 'MOST LIKELY' : 'BACKUP MODEL'}
                badgeVariant={isFzfgData ? 'ai' : data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderHoverHud(likelyHover, isFzfgData ? 'Freezing Fog Risk' : 'Most Likely')}
                deps={[data, likelySurfaceUrl, isFzfgData, rivers, showRivers, ero, showEro, wssi, showWssi, showRefs3km, refs3km, activeRefsOverlayUrl]}
                renderOverlays={(map, grp) =>
                  renderSurfaceAndHover(likelySurfaceUrl, 'likely', setLikelyHover, map, grp)
                }
                legend={leftLegendEl}
              />

              <ArkansasBaseMap
                title={isFzfgData ? `Minimum Surface Visibility — ${fzfgTfLabel}` : `High-End / Worst-Case Total — ${tfLabel}`}
                subtitle={
                  isFzfgData
                    ? `Lowest modeled/observed visibility across Arkansas (low ${formatVisMi(data.min_visibility_mi)})`
                    : `Upper-end scenario: ~1-in-10 chance of reaching this (peak ${data.max_worst_case_in.toFixed(2)}")`
                }
                badgeText={isFzfgData ? 'SURFACE VISIBILITY' : 'HIGH-END (1-IN-10)'}
                badgeVariant={isFzfgData ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderHoverHud(worstHover, isFzfgData ? 'Min Visibility' : 'High-End')}
                deps={[data, worstSurfaceUrl, isFzfgData, rivers, showRivers, ero, showEro, wssi, showWssi, showRefs3km, refs3km, activeRefsOverlayUrl]}
                renderOverlays={(map, grp) =>
                  renderSurfaceAndHover(worstSurfaceUrl, 'worst', setWorstHover, map, grp)
                }
                legend={rightLegendEl}
              />
            </div>

            {/* Live Arkansas River & Flood Stage Monitor */}
            {!isFzfgData && rivers && (
              <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Waves className="w-4 h-4 text-sky-500" />
                    <div>
                      <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                        Live Arkansas River &amp; Flood Gauges (NOAA)
                      </h3>
                      <p className="text-[11px] text-slate-500 dark:text-slate-400">
                        Monitoring {rivers.total_monitored} official river gauges across Arkansas · &ldquo;Action&rdquo; = rising near flood stage
                      </p>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono">
                    <span className="px-2 py-0.5 rounded-full bg-purple-500/15 text-purple-600 dark:text-purple-300 border border-purple-500/30">
                      Major: {rivers.major_count}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-600 dark:text-rose-300 border border-rose-500/30">
                      Moderate: {rivers.moderate_count}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-orange-500/15 text-orange-600 dark:text-orange-300 border border-orange-500/30">
                      Minor: {rivers.minor_count}
                    </span>
                    <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/30">
                      Action: {rivers.action_count}
                    </span>
                  </div>
                </div>
                {rivers.flash_hydro && (() => {
                  const fh = rivers.flash_hydro;
                  const tier = fh.flash_flood_tier ?? 'None';
                  const tierCls =
                    tier === 'High Flash Flood Risk' || tier === 'Flash Flood Threat' || /extreme|high|threat/i.test(tier)
                      ? 'bg-rose-500/20 text-rose-700 dark:text-rose-300 border border-rose-500/40'
                      : tier === 'Elevated Runoff' || /elevated/i.test(tier)
                      ? 'bg-amber-500/20 text-amber-800 dark:text-amber-300 border border-amber-500/40'
                      : 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30';
                  const maxFfg = Number.isFinite(fh.max_ffg_ratio_pct) ? fh.max_ffg_ratio_pct : 0;
                  const maxCrest = Number.isFinite(fh.max_crest_unit_q_cms_km2) ? fh.max_crest_unit_q_cms_km2 : 0;
                  return (
                  <div className="px-4 py-2 border-b border-slate-200 dark:border-slate-800 bg-sky-500/5 dark:bg-sky-950/25 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <div className="flex items-center gap-2 font-semibold text-slate-700 dark:text-slate-200">
                      <Droplets className="w-3.5 h-3.5 text-sky-500 shrink-0" />
                      <span>NOAA NSSL FLASH 1 km Soil &amp; Runoff:</span>
                      <span className={`px-2 py-0.5 rounded-full font-mono text-[10.5px] font-bold ${tierCls}`}>
                        {tier}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-3 font-mono text-slate-600 dark:text-slate-300">
                      <span>Max FFG Ratio: {maxFfg.toFixed(0)}%</span>
                      <span>Peak CREST Flow: {maxCrest.toFixed(2)} m³/s/km²</span>
                      {fh.mean_soil_sat_pct != null && Number.isFinite(fh.mean_soil_sat_pct) && (
                        <span>AR Soil Sat: {fh.mean_soil_sat_pct.toFixed(0)}%</span>
                      )}
                      {(fh.hotspots?.length ?? 0) > 0 && (
                        <span className="text-amber-700 dark:text-amber-300 font-bold">
                          Hotspots: {fh.hotspots!.length}
                        </span>
                      )}
                    </div>
                  </div>
                  );
                })()}
                {isCompact ? (
                  <div className={`p-3 grid ${viewMode === 'tablet' ? 'grid-cols-2' : 'grid-cols-1'} gap-2.5 text-xs`}>
                    {rivers.gauges.slice(0, 12).map((g) => {
                      const eff = effectiveRiverCat(g);
                      const meta = riverCategoryMeta(eff);
                      return (
                        <div
                          key={g.lid}
                          className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1.5"
                        >
                          <div className="flex items-start justify-between gap-2">
                            <span className="font-semibold text-slate-900 dark:text-white leading-snug">
                              {g.name}{' '}
                              <span className="font-mono text-[10px] font-normal text-slate-500">
                                ({g.lid} · {g.state})
                              </span>
                            </span>
                            {safeExternalUrl(g.detail_url) && (
                            <a
                              href={safeExternalUrl(g.detail_url)!}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="shrink-0 inline-flex items-center gap-0.5 text-[11px] font-semibold text-cyan-600 dark:text-cyan-400 hover:underline"
                            >
                              NOAA <ExternalLink className="w-3 h-3" />
                            </a>
                            )}
                          </div>
                          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                            <span className="inline-flex items-center gap-1 font-bold" style={{ color: meta.color }}>
                              <span className="w-2 h-2 rounded-full" style={{ background: meta.color }} />
                              {meta.label}
                            </span>
                            <span className="font-mono text-slate-700 dark:text-slate-300">
                              Current: {g.observed_ft != null ? `${g.observed_ft.toFixed(2)} ${g.observed_unit}` : '—'} ·
                              Peak: {g.forecast_ft != null ? `${g.forecast_ft.toFixed(2)} ${g.observed_unit}` : '—'}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-slate-50 dark:bg-slate-950/70 text-slate-500 dark:text-slate-400 uppercase text-[11px]">
                      <tr>
                        <th className="px-4 py-2">River &amp; Gauge</th>
                        <th className="px-4 py-2">Flood Status</th>
                        <th className="px-4 py-2 text-right">Current Level</th>
                        <th className="px-4 py-2 text-right">Forecast Peak</th>
                        <th className="px-4 py-2 text-right">River Chart</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                      {rivers.gauges.slice(0, 12).map((g) => {
                        const eff = effectiveRiverCat(g);
                        const meta = riverCategoryMeta(eff);
                        return (
                          <tr key={g.lid} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                            <td className="px-4 py-2 font-semibold text-slate-900 dark:text-white">
                              {g.name}{' '}
                              <span className="font-mono text-[10px] font-normal text-slate-500 dark:text-slate-400">
                                ({g.lid} · {g.state})
                              </span>
                            </td>
                            <td className="px-4 py-2">
                              <span
                                className="inline-flex items-center gap-1.5 text-[11px] font-bold"
                                style={{ color: meta.color }}
                              >
                                <span className="w-2 h-2 rounded-full" style={{ background: meta.color }} />
                                {meta.label}
                              </span>
                            </td>
                            <td className="px-4 py-2 text-right font-mono text-slate-800 dark:text-slate-200">
                              {g.observed_ft != null ? `${g.observed_ft.toFixed(2)} ${g.observed_unit}` : '—'}
                            </td>
                            <td className="px-4 py-2 text-right font-mono text-slate-600 dark:text-slate-300">
                              {g.forecast_ft != null ? `${g.forecast_ft.toFixed(2)} ${g.observed_unit}` : '—'}
                            </td>
                            <td className="px-4 py-2 text-right">
                              {safeExternalUrl(g.detail_url) ? (
                              <a
                                href={safeExternalUrl(g.detail_url)!}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="inline-flex items-center gap-1 text-[11px] font-semibold text-cyan-600 dark:text-cyan-400 hover:underline"
                              >
                                NOAA <ExternalLink className="w-3 h-3" />
                              </a>
                              ) : '—'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                )}
              </div>
            )}

            {/* City-by-City Breakdown */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800">
                <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                  {isFzfgData
                    ? `Town-by-Town Freezing Fog & Visibility Outlook — ${fzfgTfLabel}`
                    : `Town-by-Town Accumulation Ranges (${tfLabel})`}
                </h3>
              </div>
              {isCompact ? (
                <div className={`p-3 grid ${viewMode === 'tablet' ? 'grid-cols-2' : 'grid-cols-1'} gap-2.5 text-xs`}>
                  {fzfgSortedArPoints.map((p) => (
                    <div
                      key={p.id}
                      className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1.5">
                        <span className="font-semibold text-slate-900 dark:text-white inline-flex items-center gap-1.5">
                          {p.name}, {p.state}
                          {isFzfgData && p.live_fzfg_active && (
                            <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-600 dark:text-rose-300 text-[9.5px] font-mono">
                              LIVE FZFG
                            </span>
                          )}
                        </span>
                        <span className={`font-mono text-[11px] font-semibold ${p.live_fzfg_active ? 'text-rose-500' : 'text-cyan-600 dark:text-cyan-400'}`}>
                          {isFzfgData
                            ? `${p.freezing_fog_pct ?? p.prob_pct}% · ${p.dominant_type}`
                            : `${p.prob_pct}% · ${p.dominant_type}`}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                        {isFzfgData ? (
                          <>
                            <span className="text-slate-700 dark:text-slate-200">
                              Min Vis: <strong>{formatVisMi(p.min_visibility_mi)}</strong>
                            </span>
                            <span className="text-cyan-700 dark:text-cyan-300">
                              {p.freezing_fog_window ?? '—'}
                            </span>
                          </>
                        ) : (
                          <>
                            <span className="text-slate-700 dark:text-slate-200">
                              Likely: <strong>{p.most_likely_label}</strong>
                            </span>
                            <span className="text-amber-600 dark:text-amber-400">
                              Worst: <strong>{p.worst_case_label}</strong>
                            </span>
                          </>
                        )}
                      </div>
                      {(p.csgd_rainfall && p.csgd_rainfall.p_25_pct >= 10 && !isFzfgData) ||
                      (p.min_bridge_temp_f != null && (isFzfgData || activePrecipType === 'ice' || p.min_bridge_temp_f <= 33)) ? (
                        <div className="text-[10.5px] font-mono text-slate-500 dark:text-slate-400 flex flex-wrap items-center justify-between gap-1.5">
                          {p.csgd_rainfall && p.csgd_rainfall.p_25_pct >= 10 && !isFzfgData && (
                            <span>
                              CSGD ≥0.25&quot; {p.csgd_rainfall.p_25_pct}% · ≥0.5&quot; {p.csgd_rainfall.p_50_pct}% · ≥1&quot; {p.csgd_rainfall.p_100_pct}%
                            </span>
                          )}
                          {p.min_bridge_temp_f != null &&
                            (isFzfgData || activePrecipType === 'ice' || p.min_bridge_temp_f <= 33) && (
                              <span className="text-fuchsia-600 dark:text-fuchsia-300">
                                Bridge {p.min_bridge_temp_f.toFixed(0)}°F / Road {(p.min_road_temp_f ?? p.min_bridge_temp_f).toFixed(0)}°F
                                {(p.bridge_ice_risk_pct ?? 0) >= 20 ? ` (${p.bridge_ice_risk_pct}% ice)` : ''}
                              </span>
                            )}
                        </div>
                      ) : null}
                    </div>
                  ))}
                </div>
              ) : (() => {
                const hasAnyCsgd =
                  !isFzfgData &&
                  fzfgSortedArPoints.some((p) => Boolean(p.csgd_rainfall && p.csgd_rainfall.p_10_pct >= 1));
                const showBridgeCol =
                  isFzfgData ||
                  activePrecipType === 'ice' ||
                  activePrecipType === 'snow' ||
                  activePrecipType === 'sleet' ||
                  (!hasAnyCsgd &&
                    fzfgSortedArPoints.some(
                      (p) =>
                        p.min_bridge_temp_f != null &&
                        (p.min_bridge_temp_f <= 35 || (p.bridge_ice_risk_pct ?? 0) >= 15)
                    ));
                const showCsgdCol = !showBridgeCol && (timeframe === '1d' || hasAnyCsgd);
                return (
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 dark:bg-slate-950/70 text-slate-500 dark:text-slate-400 uppercase text-[11px]">
                    <tr>
                      <th className="px-4 py-2.5">City</th>
                      <th className="px-4 py-2.5">{isFzfgData ? 'Status' : 'Dominant Type'}</th>
                      <th className="px-4 py-2.5">{isFzfgData ? 'Freezing Fog Risk' : 'Chance'}</th>
                      <th className="px-4 py-2.5">{isFzfgData ? 'Min Visibility' : 'Most Likely Range'}</th>
                      <th className="px-4 py-2.5">{isFzfgData ? 'Peak Window' : 'Worst-Case Range'}</th>
                      {(showBridgeCol || showCsgdCol) && (
                        <th className="px-4 py-2.5">
                          {showBridgeCol ? 'Modeled Bridge / Road (METRo)' : 'Point Exceedance (CSGD)'}
                        </th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                    {fzfgSortedArPoints.map((p) => (
                      <tr key={p.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                        <td className="px-4 py-2 font-semibold text-slate-900 dark:text-white">
                          {p.name}, {p.state}
                          {isFzfgData && p.live_fzfg_active && (
                            <span className="ml-2 px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-600 dark:text-rose-300 text-[10px] font-mono">
                              LIVE FZFG
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-2 text-slate-600 dark:text-slate-300">{p.dominant_type}</td>
                        <td className="px-4 py-2 font-mono text-cyan-600 dark:text-cyan-400">
                          {isFzfgData ? `${p.freezing_fog_pct ?? p.prob_pct}%` : `${p.prob_pct}%`}
                        </td>
                        <td className="px-4 py-2 font-mono font-semibold text-slate-900 dark:text-white">
                          {isFzfgData ? formatVisMi(p.min_visibility_mi) : p.most_likely_label}
                        </td>
                        <td className="px-4 py-2 font-mono font-semibold text-amber-600 dark:text-amber-400">
                          {isFzfgData ? p.freezing_fog_window ?? '—' : p.worst_case_label}
                        </td>
                        {(showBridgeCol || showCsgdCol) && (
                          <td className="px-4 py-2 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                            {showBridgeCol ? (
                              p.min_bridge_temp_f != null ? (
                                <span>
                                  {p.min_bridge_temp_f.toFixed(0)}°F / {(p.min_road_temp_f ?? p.min_bridge_temp_f).toFixed(0)}°F
                                  {(p.bridge_ice_risk_pct ?? 0) >= 15 ? ` (${p.bridge_ice_risk_pct}% ice)` : ''}
                                </span>
                              ) : (
                                '—'
                              )
                            ) : p.csgd_rainfall && p.csgd_rainfall.p_10_pct >= 5 ? (
                              <span>
                                ≥0.25&quot; {p.csgd_rainfall.p_25_pct}% · ≥0.5&quot; {p.csgd_rainfall.p_50_pct}% · ≥1&quot; {p.csgd_rainfall.p_100_pct}%
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
                );
              })()}
            </div>
          </>
      ) : (
        <div className="rounded-2xl border border-cyan-500/30 bg-white dark:bg-slate-900/80 p-6 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="font-semibold text-slate-900 dark:text-white">
              {isFzfgSelected
                ? 'Freezing Fog & Visibility maps are temporarily unavailable'
                : 'Precipitation maps are temporarily unavailable'}
            </p>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {error
                ? 'The live forecast engine is reconnecting. Core NWS forecasts and live warnings remain available on the Home tab.'
                : isFzfgSelected
                ? 'No freezing fog visibility dataset returned yet. Please retry in a moment.'
                : 'No precipitation dataset returned yet. Please retry in a moment.'}
            </p>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-cyan-600 hover:bg-cyan-500 text-white transition cursor-pointer"
            >
              Retry
            </button>
          )}
        </div>
      )}
    </div>
  );
}
