import { useState } from 'react';
import L from 'leaflet';
import { resolveApiUrl } from '../api';
import { escapeHtml, safeExternalUrl } from '../utils/sanitize';
import { AlertTriangle, CalendarRange, Clock, Droplets, ExternalLink, Moon, Radio, RotateCw, ShieldAlert, Sparkles, Thermometer, Wind, Zap } from 'lucide-react';
import { ArkansasBaseMap } from '../components/ArkansasBaseMap';
import { ForecastLoadingCard, ForecastUpdatingBanner } from '../components/ForecastLoadingState';
import type {
  DomainGeoJson,
  MesoscaleDiscussion,
  RefsSevereSummary,
  SevereExtendedDay,
  SevereExtendedPoint,
  SevereExtendedResponse,
  SevereMapResponse,
  SeverePoint,
  ViewMode,
} from '../types';

export type SevereOutlookSelection = 1 | 2 | 3 | '4-8';

interface Props {
  data: SevereMapResponse | null;
  extendedData: SevereExtendedResponse | null;
  loading: boolean;
  error?: string | null;
  onRetry?: () => void;
  outlookDay: SevereOutlookSelection;
  onChangeOutlookDay: (day: SevereOutlookSelection) => void;
  dark: boolean;
  viewMode: ViewMode;
  domainGeo: DomainGeoJson | null;
  onSelectPoint: (lat: number, lon: number) => void;
  selectedPoint: { lat: number, lon: number; label?: string } | null;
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

function severeProbRgb(prob: number): [number, number, number, number] {
  if (prob >= 62) return [168, 85, 247, 118]; // 65-90% purple
  if (prob >= 47) return [217, 70, 239, 110]; // 50-60% magenta
  if (prob >= 32) return [239, 68, 68, 102]; // 35-45% red
  if (prob >= 17) return [249, 115, 22, 96]; // 20-30% orange
  if (prob >= 7.5) return [234, 179, 8, 88]; // 10-15% yellow
  return [6, 182, 212, 74]; // 5% cyan
}

const SEVERE_DOMAIN_BOUNDS = {
  minLat: 32.29,
  maxLat: 37.21,
  minLon: -95.52,
  maxLon: -88.79,
};

type SevereCompareMode = 'both' | 'heeler' | 'spc';

type GeoRing = [number, number][];
type GeoPolygonCoords = GeoRing[];

interface NormalizedSpcFeature {
  dn: number;
  label: string;
  tierHex: string;
  tierRgb: [number, number, number];
  polygons: GeoPolygonCoords[];
  rawFeature: any;
}

function spcTierStyle(dn: number): { hex: string; rgb: [number, number, number] } {
  if (dn >= 45) return { hex: '#ef4444', rgb: [239, 68, 68] };
  if (dn >= 30) return { hex: '#f97316', rgb: [249, 115, 22] };
  if (dn >= 15) return { hex: '#facc15', rgb: [250, 204, 21] };
  if (dn >= 5) return { hex: '#38bdf8', rgb: [56, 189, 248] };
  return { hex: '#4ade80', rgb: [74, 222, 128] };
}

function extractPolygonsFromGeometry(geom: any): GeoPolygonCoords[] {
  if (!geom || !geom.type) return [];
  if (geom.type === 'Polygon' && Array.isArray(geom.coordinates)) {
    return [geom.coordinates as GeoPolygonCoords];
  }
  if (geom.type === 'MultiPolygon' && Array.isArray(geom.coordinates)) {
    return geom.coordinates as GeoPolygonCoords[];
  }
  if (geom.type === 'GeometryCollection' && Array.isArray(geom.geometries)) {
    const out: GeoPolygonCoords[] = [];
    for (const g of geom.geometries) {
      out.push(...extractPolygonsFromGeometry(g));
    }
    return out;
  }
  return [];
}

function normalizeSpcFeatures(spcLayer: any): NormalizedSpcFeature[] {
  const feats = Array.isArray(spcLayer?.features) ? spcLayer.features : [];
  const out: NormalizedSpcFeature[] = [];
  for (const f of feats) {
    const props = f?.properties ?? {};
    const rawDn = Number(props.DN ?? props.dn ?? 0);
    const labelStr = String(props.LABEL ?? props.label ?? '').trim();
    const inferredDn =
      rawDn > 0
        ? rawDn
        : labelStr && !Number.isNaN(Number(labelStr))
        ? Math.round(Number(labelStr) <= 1 ? Number(labelStr) * 100 : Number(labelStr))
        : 0;
    if (inferredDn <= 0) continue;
    const polygons = extractPolygonsFromGeometry(f?.geometry);
    if (polygons.length === 0) continue;
    const tier = spcTierStyle(inferredDn);
    out.push({
      dn: inferredDn,
      label: `NWS SPC ${inferredDn}%`,
      tierHex: tier.hex,
      tierRgb: tier.rgb,
      polygons,
      rawFeature: f,
    });
  }
  out.sort((a, b) => a.dn - b.dn);
  return out;
}

function pointInRing(lon: number, lat: number, ring: GeoRing): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect =
      yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function pointInPolygons(lon: number, lat: number, polygons: GeoPolygonCoords[]): boolean {
  for (const poly of polygons) {
    if (!poly.length || !pointInRing(lon, lat, poly[0])) continue;
    let inHole = false;
    for (let h = 1; h < poly.length; h++) {
      if (pointInRing(lon, lat, poly[h])) {
        inHole = true;
        break;
      }
    }
    if (!inHole) return true;
  }
  return false;
}

function findSpcArkansasBadgeAnchor(
  feat: NormalizedSpcFeature,
  higherFeatures: NormalizedSpcFeature[]
): [number, number] | null {
  const hits: [number, number][] = [];
  const latMin = 33.15;
  const latMax = 36.35;
  const lonMin = -94.45;
  const lonMax = -90.05;
  const rows = 13;
  const cols = 16;

  for (let r = 0; r < rows; r++) {
    const lat = latMin + ((r + 0.5) / rows) * (latMax - latMin);
    for (let c = 0; c < cols; c++) {
      const lon = lonMin + ((c + 0.5) / cols) * (lonMax - lonMin);
      if (!pointInPolygons(lon, lat, feat.polygons)) continue;
      if (higherFeatures.some((hf) => pointInPolygons(lon, lat, hf.polygons))) continue;
      hits.push([lat, lon]);
    }
  }
  if (hits.length === 0) return null;

  let avgLat = 0;
  let avgLon = 0;
  for (const [lat, lon] of hits) {
    avgLat += lat;
    avgLon += lon;
  }
  avgLat /= hits.length;
  avgLon /= hits.length;

  let best = hits[0];
  let bestD2 = Infinity;
  for (const h of hits) {
    const dLat = h[0] - avgLat;
    const dLon = h[1] - avgLon;
    const d2 = dLat * dLat + dLon * dLon;
    if (d2 < bestD2) {
      bestD2 = d2;
      best = h;
    }
  }
  return best;
}

// Renders crisp 45° diagonal white hatch stripes clipped strictly inside Official NWS SPC polygons.
// When comparing against Heeler solid fills, stripes make overlap 100% unmistakable at a glance.
function buildSpcHatchOverlayUrl(
  features: NormalizedSpcFeature[],
  soloMode: boolean
): string | null {
  if (typeof document === 'undefined' || features.length === 0) return null;

  const { minLat, maxLat, minLon, maxLon } = SEVERE_DOMAIN_BOUNDS;
  const latToMercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  const mercNorth = latToMercY(maxLat);
  const mercSouth = latToMercY(minLat);
  const mercSpan = mercNorth - mercSouth || 1e-6;

  const W = 640;
  const H = 504;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const projectX = (lon: number) => ((lon - minLon) / (maxLon - minLon)) * W;
  const projectY = (lat: number) => ((mercNorth - latToMercY(lat)) / mercSpan) * H;

  for (const feat of features) {
    ctx.save();
    ctx.beginPath();
    for (const poly of feat.polygons) {
      for (const ring of poly) {
        if (ring.length < 3) continue;
        ctx.moveTo(projectX(ring[0][0]), projectY(ring[0][1]));
        for (let i = 1; i < ring.length; i++) {
          ctx.lineTo(projectX(ring[i][0]), projectY(ring[i][1]));
        }
        ctx.closePath();
      }
    }
    ctx.clip('evenodd');

    // NEVER use Heeler's blue/yellow solid color fills for Official NWS SPC — keep NWS SPC
    // 100% visually distinct (crisp white diagonal hatch + white dashed border) in BOTH
    // Compare mode and NWS SPC Only mode so the two sources can never look alike!
    if (soloMode) {
      // Subtle neutral charcoal tint inside SPC polygon so white stripes pop crisply over OSM tiles
      ctx.fillStyle = `rgba(15, 23, 42, ${feat.dn >= 30 ? 0.30 : feat.dn >= 15 ? 0.22 : 0.14})`;
      ctx.fillRect(0, 0, W, H);
    }

    // Distinct stripe density by SPC probability tier (5% wider, 15% medium, 30%+ tight)
    const step = feat.dn >= 30 ? 8 : feat.dn >= 15 ? 11 : 17;
    const strokeHatch = (strokeStyle: string, lineWidth: number, offset: number) => {
      ctx.beginPath();
      for (let d = -H; d < W + H; d += step) {
        ctx.moveTo(d + offset, 0);
        ctx.lineTo(d - H + offset, H);
      }
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
    };
    strokeHatch('rgba(9, 13, 22, 0.52)', feat.dn >= 15 ? 3.2 : 2.5, 0.8);
    strokeHatch(
      feat.dn >= 15 ? 'rgba(255, 255, 255, 0.82)' : 'rgba(255, 255, 255, 0.58)',
      feat.dn >= 15 ? 1.6 : 1.2,
      0
    );

    ctx.restore();
  }

  return canvas.toDataURL('image/png');
}

function renderOfficialSpcPolygons(
  spcLayer: any,
  soloMode: boolean,
  grp: L.LayerGroup
) {
  const features = normalizeSpcFeatures(spcLayer);
  if (features.length === 0) return;

  const overlayBounds: L.LatLngBoundsExpression = [
    [SEVERE_DOMAIN_BOUNDS.minLat, SEVERE_DOMAIN_BOUNDS.minLon],
    [SEVERE_DOMAIN_BOUNDS.maxLat, SEVERE_DOMAIN_BOUNDS.maxLon],
  ];

  // 1. Diagonal white hatch fill clipped strictly inside official SPC polygons
  const hatchUrl = buildSpcHatchOverlayUrl(features, soloMode);
  if (hatchUrl) {
    L.imageOverlay(hatchUrl, overlayBounds, {
      pane: 'surfacePane',
      opacity: 0.96,
      interactive: false,
    }).addTo(grp);
  }

  // 2. Vector-sharp double-stroke high-contrast border (dark casing + bright white dashed outline)
  const validGeoJson = {
    type: 'FeatureCollection',
    features: features.map((f) => f.rawFeature),
  } as any;

  L.geoJSON(validGeoJson, {
    pane: 'alertPane',
    interactive: false,
    style: (feat: any) => {
      const dn = Number(feat?.properties?.DN ?? feat?.properties?.dn ?? 0);
      return {
        color: '#090d16',
        weight: dn >= 15 ? 5.6 : 4.6,
        opacity: 0.90,
        fillOpacity: 0,
      };
    },
  }).addTo(grp);

  L.geoJSON(validGeoJson, {
    pane: 'alertPane',
    interactive: false,
    style: (feat: any) => {
      const dn = Number(feat?.properties?.DN ?? feat?.properties?.dn ?? 0);
      return {
        color: '#ffffff',
        weight: dn >= 15 ? 2.8 : 2.1,
        dashArray: dn >= 15 ? '9 6' : '6 6',
        opacity: 0.98,
        fillOpacity: 0,
      };
    },
  }).addTo(grp);

  // 3. Explicit floating "NWS SPC XX%" pill badge inside each SPC band covering Arkansas
  features.forEach((feat, idx) => {
    const higher = features.slice(idx + 1);
    const anchor = findSpcArkansasBadgeAnchor(feat, higher);
    if (!anchor) return;
    L.marker(anchor, {
      pane: 'alertPane',
      interactive: false,
      icon: L.divIcon({
        className: 'heeler-spc-pill',
        html: `<div style="display:inline-flex;align-items:center;gap:5px;white-space:nowrap;padding:2px 7px;border-radius:6px;background:rgba(9,13,22,0.94);border:1.5px dashed #ffffff;box-shadow:0 2px 6px rgba(0,0,0,0.55);color:#ffffff;font:800 10.5px/1.2 system-ui,sans-serif;letter-spacing:0.01em;transform:translate(-50%,-50%);"><span style="width:7px;height:7px;border-radius:9999px;background:${feat.tierHex};display:inline-block;flex-shrink:0;"></span><span>${escapeHtml(feat.label)}</span></div>`,
        iconSize: [0, 0],
        iconAnchor: [0, 0],
      }),
    }).addTo(grp);
  });
}

// Renders continuous Web-Mercator area probability polygons + crisp marching-squares contour
// outlines across the entire affected Arkansas + 50-mile region (no isolated town circles).
function buildDay13HazardContourUrl(
  points: SeverePoint[],
  hazard: 'tornado' | 'wind' | 'hail'
): string | null {
  if (typeof document === 'undefined' || points.length === 0) return null;

  const getVal = (p: SeverePoint): number =>
    hazard === 'tornado'
      ? p.tornado_prob_pct ?? 0
      : hazard === 'wind'
      ? p.wind_prob_pct ?? 0
      : p.hail_prob_pct ?? 0;

  const maxVal = points.reduce((m, p) => Math.max(m, getVal(p)), 0);
  if (maxVal < 5) return null;

  const { minLat, maxLat, minLon, maxLon } = SEVERE_DOMAIN_BOUNDS;
  const latToMercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  const mercYToLat = (y: number) => ((2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180) / Math.PI;
  const mercNorth = latToMercY(maxLat);
  const mercSouth = latToMercY(minLat);
  const mercSpan = mercNorth - mercSouth || 1e-6;
  const cosLat = Math.cos((34.8 * Math.PI) / 180);

  const pLat = points.map((p) => p.lat);
  const pLon = points.map((p) => p.lon);
  const pVal = points.map(getVal);
  const nPts = points.length;

  // 1. Smooth IDW scalar field (104×82) in exact Web Mercator Y across all AR + border stations
  const gw = 104;
  const gh = 82;
  const grid = new Float32Array(gw * gh);
  for (let gy = 0; gy < gh; gy++) {
    const lat = mercYToLat(mercNorth - ((gy + 0.5) / gh) * mercSpan);
    for (let gx = 0; gx < gw; gx++) {
      const lon = minLon + ((gx + 0.5) / gw) * (maxLon - minLon);
      let wSum = 0;
      let vSum = 0;
      for (let i = 0; i < nPts; i++) {
        const dLat = lat - pLat[i];
        const dLon = (lon - pLon[i]) * cosLat;
        const d2 = dLat * dLat + dLon * dLon;
        const w = 1 / Math.pow(d2 + 0.022, 1.75);
        wSum += w;
        vSum += w * pVal[i];
      }
      grid[gy * gw + gx] = wSum > 0 ? vSum / wSum : 0;
    }
  }

  // 2. Translucent filled probability area polygons covering all rural & urban counties continuously
  const W = 520;
  const H = 410;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const img = ctx.createImageData(W, H);
  const pxData = img.data;
  for (let y = 0; y < H; y++) {
    const fy = (y / H) * (gh - 1);
    const y0 = Math.min(gh - 2, Math.floor(fy));
    const dy = fy - y0;
    const r0 = y0 * gw;
    const r1 = (y0 + 1) * gw;
    for (let x = 0; x < W; x++) {
      const fx = (x / W) * (gw - 1);
      const x0 = Math.min(gw - 2, Math.floor(fx));
      const dx = fx - x0;
      const v =
        (grid[r0 + x0] * (1 - dx) + grid[r0 + x0 + 1] * dx) * (1 - dy) +
        (grid[r1 + x0] * (1 - dx) + grid[r1 + x0 + 1] * dx) * dy;
      if (v < 2.6) continue;
      const [cr, cg, cb, ca] = severeProbRgb(v);
      const idx = (y * W + x) * 4;
      pxData[idx] = cr;
      pxData[idx + 1] = cg;
      pxData[idx + 2] = cb;
      pxData[idx + 3] = ca;
    }
  }
  ctx.putImageData(img, 0, 0);

  // 3. Crisp marching-squares polygon contour outlines + explicit "Heeler X%" labels
  const levels: [number, string, string, number][] = [
    [2.6, 'Heeler 5%', '#22d3ee', 1.7],
    [7.5, 'Heeler 10%', '#facc15', 2.0],
    [13.0, 'Heeler 15%', '#facc15', 2.1],
    [17.5, 'Heeler 20%', '#fb923c', 2.2],
    [27.5, 'Heeler 30%', '#f97316', 2.4],
    [42.5, 'Heeler 45%', '#ef4444', 2.6],
    [57.5, 'Heeler 60%', '#e879f9', 2.7],
    [72.5, 'Heeler 75%', '#c084fc', 2.8],
  ];

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.font = '800 11px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  let labelSlot = 0;
  for (const [lvl, tag, strokeHex, lw] of levels) {
    if (maxVal < lvl) continue;
    const candidates: [number, number][] = [];

    const traceContours = () => {
      ctx.beginPath();
      for (let j = 0; j < gh - 1; j++) {
        for (let i = 0; i < gw - 1; i++) {
          const vTL = grid[j * gw + i];
          const vTR = grid[j * gw + i + 1];
          const vBR = grid[(j + 1) * gw + i + 1];
          const vBL = grid[(j + 1) * gw + i];
          const x0 = ((i + 0.5) / gw) * W;
          const x1 = ((i + 1.5) / gw) * W;
          const y0 = ((j + 0.5) / gh) * H;
          const y1 = ((j + 1.5) / gh) * H;

          const seg: [number, number][] = [];
          const t = (a: number, b: number) => (lvl - a) / (b - a);
          if ((vTL < lvl) !== (vTR < lvl)) seg.push([x0 + t(vTL, vTR) * (x1 - x0), y0]);
          if ((vTR < lvl) !== (vBR < lvl)) seg.push([x1, y0 + t(vTR, vBR) * (y1 - y0)]);
          if ((vBL < lvl) !== (vBR < lvl)) seg.push([x0 + t(vBL, vBR) * (x1 - x0), y1]);
          if ((vTL < lvl) !== (vBL < lvl)) seg.push([x0, y0 + t(vTL, vBL) * (y1 - y0)]);

          if (seg.length >= 2) {
            ctx.moveTo(seg[0][0], seg[0][1]);
            ctx.lineTo(seg[1][0], seg[1][1]);
            if (i > 12 && i < gw - 14 && j > 10 && j < gh - 12) {
              candidates.push(seg[0]);
            }
          }
        }
      }
      ctx.stroke();
    };

    ctx.strokeStyle = 'rgba(15, 23, 42, 0.78)';
    ctx.lineWidth = lw + 1.6;
    traceContours();

    ctx.strokeStyle = strokeHex;
    ctx.lineWidth = lw;
    traceContours();

    if (candidates.length > 0) {
      const pickIdx = Math.min(
        candidates.length - 1,
        Math.floor((((labelSlot % 4) + 0.5) / 4.2) * candidates.length)
      );
      labelSlot += 1;
      const [lx, ly] = candidates[pickIdx];
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
      ctx.fillRect(lx - tw / 2, ly - 8, tw, 16);
      ctx.strokeStyle = strokeHex;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(lx - tw / 2, ly - 8, tw, 16);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(tag, lx, ly);
    }
  }
  ctx.restore();

  return canvas.toDataURL('image/png');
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
  compareMode: SevereCompareMode,
  mds: MesoscaleDiscussion[],
  refs: RefsSevereSummary | null | undefined,
  showRefs: boolean,
  grp: L.LayerGroup
) {
  const overlayBounds: L.LatLngBoundsExpression = [
    [SEVERE_DOMAIN_BOUNDS.minLat, SEVERE_DOMAIN_BOUNDS.minLon],
    [SEVERE_DOMAIN_BOUNDS.maxLat, SEVERE_DOMAIN_BOUNDS.maxLon],
  ];
  const showHeeler = compareMode !== 'spc';
  const showSpc = compareMode !== 'heeler';

  // 1. Continuous Heeler area probability polygons covering all urban & rural counties
  if (showHeeler) {
    const hazardPolygonUrl = buildDay13HazardContourUrl(points, hazard);
    if (hazardPolygonUrl) {
      L.imageOverlay(hazardPolygonUrl, overlayBounds, {
        pane: 'surfacePane',
        opacity: 0.94,
        interactive: false,
      }).addTo(grp);
    }
  }

  // 2. Native 3 km NOAA REFS storm-scale supercell rotation swath overlay
  if (showRefs && showHeeler && refs?.overlay_url) {
    L.imageOverlay(resolveApiUrl(refs.overlay_url), refs.bounds as L.LatLngBoundsExpression, {
      pane: 'surfacePane',
      opacity: 0.65,
      interactive: false,
    }).addTo(grp);
  }

  // 3. Official NOAA SPC probability polygon overlay (diagonal white hatch + dark-haloed white dashed outline + NWS SPC pill)
  if (showSpc && spcLayer?.features?.length) {
    renderOfficialSpcPolygons(spcLayer, compareMode === 'spc', grp);
  }

  // 4. Render active SPC Mesoscale Discussion (MD) polygons when present for Arkansas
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

  // 5. Subtle uniform town reference pins strictly inside Arkansas for hover/tap inspection
  //    (area coverage is shown by the continuous polygons above — never isolated town circles)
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
    const spcMeta = spcLevelMeta(p.spc_category);
    const inSpcRisk = spcMeta.rank >= 2;
    const pinFill =
      compareMode === 'spc'
        ? inSpcRisk
          ? '#ffffff'
          : '#64748b'
        : prob > 0
        ? severeProbColor(prob)
        : '#cbd5e1';
    const pinStroke =
      compareMode === 'spc'
        ? '#090d16'
        : compareMode === 'both' && inSpcRisk
        ? '#ffffff'
        : '#0f172a';

    const marker = L.circleMarker([p.lat, p.lon], {
      radius: 3.3,
      color: pinStroke,
      weight: compareMode === 'both' && inSpcRisk ? 1.6 : 1.1,
      fillColor: pinFill,
      fillOpacity: (compareMode === 'spc' ? inSpcRisk : prob > 0) ? 0.92 : 0.50,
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
        <div>Heeler Model: <strong class="font-mono text-amber-300">${prob}%</strong> (Intensity: ${intensityLabel(intensity)})</div>
        <div>Official NWS SPC: <strong style="color:${spcMeta.color}">${spcMeta.label}</strong></div>
        <div class="text-slate-300">Window: ${winStr}</div>
        ${capeLine}
        ${refsLine}
      </div>`,
      { className: 'heeler-tooltip', direction: 'top' }
    );
    marker.addTo(grp);
  }
}

function spcExtendedBadgeCls(status: string): string {
  const s = status.toLowerCase();
  if (s.includes('30%')) return 'bg-orange-500/20 text-orange-700 dark:text-orange-300 border-orange-500/45';
  if (s.includes('15%')) return 'bg-amber-500/20 text-amber-800 dark:text-amber-300 border-amber-500/45';
  if (s.includes('predictability')) return 'bg-purple-500/15 text-purple-700 dark:text-purple-300 border-purple-500/35';
  return 'bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/30';
}

function ingredientsTierBadgeCls(tier: string): string {
  const t = tier.toLowerCase();
  if (t.includes('significant')) return 'bg-rose-500/20 text-rose-700 dark:text-rose-300 border-rose-500/45';
  if (t.includes('elevated')) return 'bg-orange-500/20 text-orange-700 dark:text-orange-300 border-orange-500/45';
  if (t.includes('low') || t.includes('watchable')) return 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35';
  return 'bg-slate-500/15 text-slate-600 dark:text-slate-400 border-slate-500/25';
}

type ExtendedModelLayerKey = 'consensus' | 'euro' | 'gfs' | 'gem';

interface ExtendedLayerVisibility {
  spc: boolean;
  consensus: boolean;
  euro: boolean;
  gfs: boolean;
  gem: boolean;
}

const EXTENDED_MODEL_STYLES: Record<
  ExtendedModelLayerKey,
  {
    label: string;
    shortTag: string;
    rgb: [number, number, number];
    strokeHex: string;
    dash: number[];
    badgeCls: string;
    swatchCls: string;
  }
> = {
  consensus: {
    label: '3-Center Consensus',
    shortTag: 'CONS',
    rgb: [16, 185, 129], // emerald
    strokeHex: '#10b981',
    dash: [],
    badgeCls: 'bg-emerald-500/20 border-emerald-500 text-emerald-800 dark:text-emerald-200',
    swatchCls: 'bg-emerald-500',
  },
  euro: {
    label: 'ECMWF IFS (Euro)',
    shortTag: 'EURO',
    rgb: [56, 189, 248], // sky blue
    strokeHex: '#38bdf8',
    dash: [],
    badgeCls: 'bg-sky-500/20 border-sky-500 text-sky-800 dark:text-sky-200',
    swatchCls: 'bg-sky-400',
  },
  gfs: {
    label: 'NOAA GFS',
    shortTag: 'GFS',
    rgb: [251, 113, 133], // rose/coral
    strokeHex: '#fb7185',
    dash: [8, 5],
    badgeCls: 'bg-rose-500/20 border-rose-500 text-rose-800 dark:text-rose-200',
    swatchCls: 'bg-rose-400',
  },
  gem: {
    label: 'Canadian GEM',
    shortTag: 'GEM',
    rgb: [192, 132, 252], // violet
    strokeHex: '#c084fc',
    dash: [3, 4],
    badgeCls: 'bg-purple-500/20 border-purple-500 text-purple-800 dark:text-purple-200',
    swatchCls: 'bg-purple-400',
  },
};

// Curated 14-city statewide Arkansas sample (every major hub & geographic region)
const EXTENDED_CITY_SAMPLE_IDS = new Set([
  'little-rock-ar',
  'fayetteville-ar',
  'fort-smith-ar',
  'jonesboro-ar',
  'conway-ar',
  'searcy-ar',
  'hot-springs-ar',
  'pine-bluff-ar',
  'west-memphis-ar',
  'texarkana-ar',
  'el-dorado-ar',
  'harrison-ar',
  'batesville-ar',
  'monticello-ar',
]);

const EXT_CONTOUR_BOUNDS = {
  minLat: 32.29,
  maxLat: 37.21,
  minLon: -95.52,
  maxLon: -88.79,
};

// Renders a single model's translucent, see-through Web-Mercator contour polygon + crisp outline
// in its own signature hue so multiple toggled models remain legible right through each other.
function buildExtendedModelContourUrl(
  points: SevereExtendedPoint[],
  model: ExtendedModelLayerKey,
  labelOffsetIdx: number
): string | null {
  if (typeof document === 'undefined' || points.length === 0) return null;

  const getVal = (p: SevereExtendedPoint): number => {
    if (model === 'euro') return p.euro_prob_pct ?? 0;
    if (model === 'gfs') return p.gfs_prob_pct ?? 0;
    if (model === 'gem') return p.gem_prob_pct ?? 0;
    return p.model_consensus_prob_pct ?? 0;
  };

  const maxVal = points.reduce((m, p) => Math.max(m, getVal(p)), 0);
  if (maxVal < 5) return null;

  const style = EXTENDED_MODEL_STYLES[model];
  const [cr, cg, cb] = style.rgb;
  const { minLat, maxLat, minLon, maxLon } = EXT_CONTOUR_BOUNDS;
  const latToMercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  const mercYToLat = (y: number) => ((2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180) / Math.PI;
  const mercNorth = latToMercY(maxLat);
  const mercSouth = latToMercY(minLat);
  const mercSpan = mercNorth - mercSouth || 1e-6;
  const cosLat = Math.cos((34.8 * Math.PI) / 180);

  const pLat = points.map((p) => p.lat);
  const pLon = points.map((p) => p.lon);
  const pVal = points.map(getVal);
  const nPts = points.length;

  // 1. Tight-kernel smooth IDW scalar field (96×76) in exact Web Mercator Y so 5% zones don't wash out
  const gw = 96;
  const gh = 76;
  const grid = new Float32Array(gw * gh);
  for (let gy = 0; gy < gh; gy++) {
    const lat = mercYToLat(mercNorth - ((gy + 0.5) / gh) * mercSpan);
    for (let gx = 0; gx < gw; gx++) {
      const lon = minLon + ((gx + 0.5) / gw) * (maxLon - minLon);
      let wSum = 0;
      let vSum = 0;
      for (let i = 0; i < nPts; i++) {
        const dLat = lat - pLat[i];
        const dLon = (lon - pLon[i]) * cosLat;
        const d2 = dLat * dLat + dLon * dLon;
        const w = 1 / Math.pow(d2 + 0.024, 1.75);
        wSum += w;
        vSum += w * pVal[i];
      }
      grid[gy * gw + gx] = wSum > 0 ? vSum / wSum : 0;
    }
  }

  // 2. Translucent see-through fill bands (alpha 42–92/255 = 16%–36% so stacked models stay transparent!)
  const W = 480;
  const H = 380;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const img = ctx.createImageData(W, H);
  const pxData = img.data;
  for (let y = 0; y < H; y++) {
    const fy = (y / H) * (gh - 1);
    const y0 = Math.min(gh - 2, Math.floor(fy));
    const dy = fy - y0;
    const r0 = y0 * gw;
    const r1 = (y0 + 1) * gw;
    for (let x = 0; x < W; x++) {
      const fx = (x / W) * (gw - 1);
      const x0 = Math.min(gw - 2, Math.floor(fx));
      const dx = fx - x0;
      const v =
        (grid[r0 + x0] * (1 - dx) + grid[r0 + x0 + 1] * dx) * (1 - dy) +
        (grid[r1 + x0] * (1 - dx) + grid[r1 + x0 + 1] * dx) * dy;
      if (v < 2.6) continue;
      const alpha =
        v >= 22 ? 92 : v >= 13 ? 76 : v >= 7.5 ? 60 : 44;
      const idx = (y * W + x) * 4;
      pxData[idx] = cr;
      pxData[idx + 1] = cg;
      pxData[idx + 2] = cb;
      pxData[idx + 3] = alpha;
    }
  }
  ctx.putImageData(img, 0, 0);

  // 3. Crisp marching-squares polygon contour outlines with model-specific dash style & pill label
  const levels: [number, string, number][] = [
    [2.6, `${style.shortTag} 5%`, 2.2],
    [7.5, `${style.shortTag} 10%`, 2.6],
    [13.0, `${style.shortTag} 15%`, 3.0],
    [22.0, `${style.shortTag} 25%`, 3.2],
  ];

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.font = '800 10.5px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';

  for (const [lvl, tag, lw] of levels) {
    if (maxVal < lvl) continue;
    const candidates: [number, number][] = [];

    // Dark subtle backing stroke first so bright lines read on light & dark maps alike
    const traceContours = () => {
      ctx.beginPath();
      for (let j = 0; j < gh - 1; j++) {
        for (let i = 0; i < gw - 1; i++) {
          const vTL = grid[j * gw + i];
          const vTR = grid[j * gw + i + 1];
          const vBR = grid[(j + 1) * gw + i + 1];
          const vBL = grid[(j + 1) * gw + i];
          const x0 = ((i + 0.5) / gw) * W;
          const x1 = ((i + 1.5) / gw) * W;
          const y0 = ((j + 0.5) / gh) * H;
          const y1 = ((j + 1.5) / gh) * H;

          const seg: [number, number][] = [];
          const t = (a: number, b: number) => (lvl - a) / (b - a);
          if ((vTL < lvl) !== (vTR < lvl)) seg.push([x0 + t(vTL, vTR) * (x1 - x0), y0]);
          if ((vTR < lvl) !== (vBR < lvl)) seg.push([x1, y0 + t(vTR, vBR) * (y1 - y0)]);
          if ((vBL < lvl) !== (vBR < lvl)) seg.push([x0 + t(vBL, vBR) * (x1 - x0), y1]);
          if ((vTL < lvl) !== (vBL < lvl)) seg.push([x0, y0 + t(vTL, vBL) * (y1 - y0)]);

          if (seg.length >= 2) {
            ctx.moveTo(seg[0][0], seg[0][1]);
            ctx.lineTo(seg[1][0], seg[1][1]);
            if (i > 12 && i < gw - 14 && j > 10 && j < gh - 12) {
              candidates.push(seg[0]);
            }
          }
        }
      }
      ctx.stroke();
    };

    ctx.setLineDash(style.dash);
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.75)';
    ctx.lineWidth = lw + 1.6;
    traceContours();

    ctx.strokeStyle = style.strokeHex;
    ctx.lineWidth = lw;
    traceContours();

    if (candidates.length > 0) {
      // Stagger label positions across models so stacked tags never collide
      const pickIdx = Math.min(
        candidates.length - 1,
        Math.floor(((labelOffsetIdx + 0.5) / 4.5) * candidates.length)
      );
      const [lx, ly] = candidates[pickIdx];
      ctx.setLineDash([]);
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
      ctx.fillRect(lx - tw / 2, ly - 8, tw, 16);
      ctx.strokeStyle = style.strokeHex;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(lx - tw / 2, ly - 8, tw, 16);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(tag, lx, ly);
    }
  }
  ctx.restore();

  return canvas.toDataURL('image/png');
}

function renderExtendedSevereLayer(
  day: SevereExtendedDay,
  layers: ExtendedLayerVisibility,
  showAllCities: boolean,
  grp: L.LayerGroup
) {
  const overlayBounds: L.LatLngBoundsExpression = [
    [EXT_CONTOUR_BOUNDS.minLat, EXT_CONTOUR_BOUNDS.minLon],
    [EXT_CONTOUR_BOUNDS.maxLat, EXT_CONTOUR_BOUNDS.maxLon],
  ];

  // 1. Render EVERY enabled global model polygon independently (translucent & see-through!)
  const modelOrder: ExtendedModelLayerKey[] = ['consensus', 'euro', 'gfs', 'gem'];
  modelOrder.forEach((key, idx) => {
    if (!layers[key]) return;
    const contourUrl = buildExtendedModelContourUrl(day.points, key, idx);
    if (contourUrl) {
      L.imageOverlay(contourUrl, overlayBounds, {
        pane: 'surfacePane',
        opacity: 0.95,
        interactive: false,
      }).addTo(grp);
    }
  });

  // 2. Official NOAA SPC Day 4–8 Polygon Overlay (diagonal white hatch + dark-haloed white dashed border + NWS SPC pill)
  if (layers.spc && day.spc_geojson?.features?.length) {
    const anyHeelerModelOn = layers.consensus || layers.euro || layers.gfs || layers.gem;
    renderOfficialSpcPolygons(day.spc_geojson, !anyHeelerModelOn, grp);
  }

  // 3. Subtle uniform town reference pins (area coverage is displayed by continuous polygons above)
  const arPoints = day.points.filter(
    (pt: SevereExtendedPoint) =>
      pt.in_arkansas && (showAllCities || EXTENDED_CITY_SAMPLE_IDS.has(pt.id))
  );

  const anyHeelerModelOn = layers.consensus || layers.euro || layers.gfs || layers.gem;
  for (const p of arPoints) {
    let modelMax = 0;
    if (layers.consensus) modelMax = Math.max(modelMax, p.model_consensus_prob_pct ?? 0);
    if (layers.euro) modelMax = Math.max(modelMax, p.euro_prob_pct ?? 0);
    if (layers.gfs) modelMax = Math.max(modelMax, p.gfs_prob_pct ?? 0);
    if (layers.gem) modelMax = Math.max(modelMax, p.gem_prob_pct ?? 0);
    const inSpc = layers.spc && p.spc_prob_pct >= 15;

    let pinFill = '#cbd5e1';
    let pinStroke = '#0f172a';
    let pinOpacity = 0.5;
    if (anyHeelerModelOn && modelMax > 0) {
      pinFill = severeProbColor(modelMax);
      pinStroke = inSpc ? '#ffffff' : '#0f172a';
      pinOpacity = 0.92;
    } else if (inSpc) {
      pinFill = '#ffffff';
      pinStroke = '#090d16';
      pinOpacity = 0.92;
    }

    const marker = L.circleMarker([p.lat, p.lon], {
      radius: 3.5,
      color: pinStroke,
      weight: inSpc ? 1.6 : 1.1,
      fillColor: pinFill,
      fillOpacity: pinOpacity,
    });
    marker.bindTooltip(
      `<div class="space-y-0.5">
        <div class="font-bold text-white">${escapeHtml(p.name)}, ${escapeHtml(p.state)} · Day ${day.day_offset} (${escapeHtml(day.day_label)})</div>
        <div>Official SPC Day ${day.day_offset}: <strong class="text-amber-300">${p.spc_prob_pct >= 15 ? `${p.spc_prob_pct}% Severe` : escapeHtml(day.spc_status)}</strong></div>
        <div>3-Center Combined: <strong class="font-mono text-amber-300">${p.combined_prob_pct}%</strong> (${escapeHtml(p.ingredients_level)})</div>
        <div class="text-cyan-300 font-mono text-[11px]">Cons: ${p.model_consensus_prob_pct ?? 0}% · Euro: ${p.euro_prob_pct ?? 0}% · GFS: ${p.gfs_prob_pct ?? 0}% · GEM: ${p.gem_prob_pct ?? 0}%</div>
        <div class="text-slate-300">CAPE: ${p.peak_cape_jkg} J/kg · 0–6km Shear: ${p.peak_shear_kt} kt · Dew: ${p.peak_dewpoint_f}°F</div>
        <div class="text-slate-400">Peak Gust: ${p.peak_gust_mph} mph · Rain: ${p.precip_in.toFixed(2)}"${p.peak_window ? ` · Window: ${escapeHtml(p.peak_window)}` : ''}</div>
        <div class="text-rose-300 text-[10.5px] font-semibold">Extended Uncertainty (${escapeHtml(day.uncertainty_level)}) — subject to major shifts</div>
      </div>`,
      { className: 'heeler-tooltip', direction: 'top' }
    );
    marker.addTo(grp);
  }
}

export function SeverePage({
  data,
  extendedData,
  loading,
  error,
  onRetry,
  outlookDay,
  onChangeOutlookDay,
  dark,
  viewMode,
  domainGeo,
  onSelectPoint,
  selectedPoint,
}: Props) {
  const [compareMode, setCompareMode] = useState<SevereCompareMode>('both');
  const [showRefs, setShowRefs] = useState(true);
  const [selectedExtDayOffset, setSelectedExtDayOffset] = useState<number | null>(null);
  const [extLayers, setExtLayers] = useState<ExtendedLayerVisibility>({
    spc: true,
    consensus: true,
    euro: false,
    gfs: false,
    gem: false,
  });
  const toggleExtLayer = (key: keyof ExtendedLayerVisibility) =>
    setExtLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  const [showAllExtCities, setShowAllExtCities] = useState(false);
  const isExtended = outlookDay === '4-8';
  const refs = data?.refs_3km ?? null;
  const isCompact = viewMode !== 'desktop';
  const mapHeight = viewMode === 'phone' ? 'h-[380px]' : viewMode === 'tablet' ? 'h-[460px]' : 'h-[540px]';
  const mapZoom = viewMode === 'phone' ? 6.2 : 7.0;
  const activeMds = data?.mesoscale_discussions ?? [];
  const stormEnv = data?.storm_environment ?? null;
  const effectiveDay = isExtended ? 4 : (data?.outlook_day ?? outlookDay);

  // Pick selected day inside Days 4-8 (default to highest-signal day, or Day 4 if all quiet)
  const extDays = extendedData?.days ?? [];
  const defaultExtDay =
    extDays.reduce<SevereExtendedDay | null>((best, d) => {
      if (!best) return d;
      if (d.spc_max_prob_pct !== best.spc_max_prob_pct) {
        return d.spc_max_prob_pct > best.spc_max_prob_pct ? d : best;
      }
      if (d.heeler_max_prob_pct !== best.heeler_max_prob_pct) {
        return d.heeler_max_prob_pct > best.heeler_max_prob_pct ? d : best;
      }
      return best;
    }, null) ?? extDays[0] ?? null;
  const activeExtDay =
    extDays.find((d) => d.day_offset === selectedExtDayOffset) ?? defaultExtDay;
  const maxSpcMeta = (data?.points ?? [])
    .filter((p) => p.in_arkansas)
    .reduce((best, p) => {
      const m = spcLevelMeta(p.spc_category);
      return m.rank > best.rank ? m : best;
    }, spcLevelMeta('NONE'));

  const legend = (
    <div className="space-y-1.5 text-[11px]">
      {compareMode !== 'spc' && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="font-semibold text-slate-700 dark:text-slate-200">Heeler Model (Solid Fill):</span>
          {[
            { l: '5%', c: '#06b6d4' },
            { l: '10–15%', c: '#eab308' },
            { l: '20–30%', c: '#f97316' },
            { l: '35–45%', c: '#ef4444' },
            { l: '50–60%', c: '#d946ef' },
            { l: '65–90%', c: '#a855f7' },
          ].map((x) => (
            <span key={x.l} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
              <span className="w-3 h-2.5 rounded-sm border border-white/40" style={{ background: x.c }} />
              <span className="font-mono">{x.l}</span>
            </span>
          ))}
        </div>
      )}
      {compareMode !== 'heeler' && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-600 dark:text-slate-300">
          <span className="inline-flex items-center gap-1.5 font-semibold text-slate-800 dark:text-white">
            <span
              className="w-5 h-3 rounded-sm border border-dashed border-white shadow-sm inline-block shrink-0"
              style={{
                backgroundColor: '#0f172a',
                backgroundImage:
                  'repeating-linear-gradient(-45deg, rgba(255,255,255,0.85) 0 1.5px, transparent 1.5px 5px)',
              }}
            />
            <span>Official NWS SPC (White Dashed Border + Diagonal Stripes)</span>
          </span>
          <span className="text-slate-500 dark:text-slate-400">
            {compareMode === 'both' ? (
              <>
                · Stripes over color = <strong>Both agree</strong> · Tighter stripes = higher SPC %
              </>
            ) : (
              <>· Wider stripes = 5% · Medium stripes = 15% · Tight stripes = 30%+</>
            )}
          </span>
        </div>
      )}
    </div>
  );

  const renderMapStatusPill = (hazard: 'tornado' | 'wind' | 'hail', spcLayer: any) => {
    const arPts = (data?.points ?? []).filter((p) => p.in_arkansas);
    const heelerMax = arPts.reduce(
      (m, p) =>
        Math.max(
          m,
          hazard === 'tornado' ? p.tornado_prob_pct : hazard === 'wind' ? p.wind_prob_pct : p.hail_prob_pct
        ),
      0
    );
    const spcFeats = normalizeSpcFeatures(spcLayer);
    const spcMax = spcFeats.reduce((m, f) => Math.max(m, f.dn), 0);
    const label =
      compareMode === 'heeler'
        ? `Heeler Only · AR max ${heelerMax}%`
        : compareMode === 'spc'
        ? spcMax > 0
          ? `NWS SPC Only · up to ${spcMax}%`
          : 'NWS SPC Only · No risk area'
        : `Compare · Heeler ${heelerMax}% · NWS SPC ${spcMax > 0 ? `${spcMax}%` : '0%'}`;
    return (
      <div className="px-2.5 py-1 rounded-lg bg-slate-950/90 text-[10.5px] font-semibold text-white border border-white/20 shadow backdrop-blur">
        {label}
      </div>
    );
  };

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <ShieldAlert className="w-5 h-5 text-rose-500 shrink-0" />
          <div>
            <h1 className="font-bold text-lg text-slate-900 dark:text-white flex flex-wrap items-center gap-2">
              <span>
                {isExtended
                  ? 'Severe Weather Extended Outlook — Days 4–8'
                  : `Severe Weather Probabilistic Maps — Day ${outlookDay} Outlook`}
              </span>
              {isExtended ? (
                <span className="px-2 py-0.5 rounded-full text-[11px] font-bold border bg-amber-500/20 text-amber-800 dark:text-amber-300 border-amber-500/45">
                  Greater Uncertainty Past Days 1–3
                </span>
              ) : (
                data && (
                  <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${maxSpcMeta.badgeCls}`}>
                    Official SPC: {maxSpcMeta.label}
                  </span>
                )
              )}
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {isExtended
                ? 'Hybrid Official NOAA SPC Day 4–8 Outlooks + 3-Center Global Consensus (ECMWF IFS · NOAA GFS · Canadian GEM)'
                : 'Independent 0%–90% probabilities (5% increments) · Intensity 0–3 · Official SPC Day 1–3 & Live Mesoscale Discussions'}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex flex-wrap rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800">
            {(
              [
                { day: 1 as const, label: 'Day 1 (Today)' },
                { day: 2 as const, label: 'Day 2 (Tomorrow)' },
                { day: 3 as const, label: 'Day 3' },
                { day: '4-8' as const, label: 'Days 4–8' },
              ]
            ).map((opt) => (
              <button
                key={String(opt.day)}
                type="button"
                onClick={() => onChangeOutlookDay(opt.day)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  outlookDay === opt.day
                    ? opt.day === '4-8'
                      ? 'bg-amber-600 text-white shadow'
                      : 'bg-rose-600 text-white shadow'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          {!isExtended && (
            <div
              role="group"
              aria-label="Map layer comparison"
              className="inline-flex flex-wrap rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800"
            >
              {(
                [
                  { id: 'both' as const, label: 'Compare Both' },
                  { id: 'heeler' as const, label: 'Heeler Only' },
                  { id: 'spc' as const, label: 'NWS SPC Only' },
                ]
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={compareMode === opt.id}
                  onClick={() => setCompareMode(opt.id)}
                  className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition cursor-pointer ${
                    compareMode === opt.id
                      ? 'bg-sky-600 text-white shadow'
                      : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
          {!isExtended && outlookDay <= 2 && (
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

      {/* DAYS 4–8 EXTENDED SEVERE VIEW (Hybrid Official NOAA SPC Day 4–8 + Independent Heeler Ingredients) */}
      {isExtended ? (
        loading && !extendedData ? (
          <ForecastLoadingCard
            accent="amber"
            title="Preparing Days 4–8 Extended Severe Weather Outlook..."
            detail="Loading official NOAA SPC Day 4–8 outlooks, 3-center global severe consensus (ECMWF IFS · NOAA GFS · Canadian GEM), and Arkansas meteorology AI briefing..."
          />
        ) : extendedData && activeExtDay ? (
          <div className="space-y-5">
            {loading && (
              <ForecastUpdatingBanner
                accent="amber"
                message="Refreshing Days 4–8 Extended Severe Outlook..."
                detail="Updating SPC Day 4–8 areas and 3-center global severe consensus..."
              />
            )}
            {/* Explicit Greater Forecast Uncertainty Past Days 1–3 Banner */}
            <div className="rounded-xl border-2 border-amber-500/65 bg-amber-500/12 dark:bg-amber-950/35 px-4 py-3.5 flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-amber-600 dark:text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="font-bold text-sm text-amber-900 dark:text-amber-200 flex flex-wrap items-center gap-2">
                  <span>Greater Forecast Uncertainty Past Days 1–3</span>
                  <span className="px-2 py-0.5 rounded-full text-[10.5px] font-extrabold uppercase bg-amber-500/25 text-amber-900 dark:text-amber-100 border border-amber-500/45">
                    Early Awareness Only · {extendedData.window_label}
                  </span>
                </p>
                <p className="text-xs text-amber-950/90 dark:text-amber-100/90 leading-relaxed">
                  {extendedData.uncertainty_notice}
                </p>
              </div>
            </div>

            {/* Interactive 5-Day Selector Strip Inside Days 4–8 */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <CalendarRange className="w-4 h-4 text-amber-500 shrink-0" />
                  <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                    Select Extended Outlook Day (Days 4–8)
                  </h3>
                </div>
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  Tap any day below to inspect its SPC polygon &amp; Arkansas severe ingredients
                </span>
              </div>

              <div className={`grid gap-2.5 ${isCompact ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-5'}`}>
                {extendedData.days.map((d) => {
                  const selected = d.day_offset === activeExtDay.day_offset;
                  return (
                    <button
                      key={d.day_offset}
                      type="button"
                      onClick={() => setSelectedExtDayOffset(d.day_offset)}
                      className={`text-left rounded-xl border p-3 transition cursor-pointer space-y-1.5 ${
                        selected
                          ? 'border-amber-500 bg-amber-500/12 dark:bg-amber-950/35 ring-2 ring-amber-500/35 shadow-sm'
                          : 'border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 hover:border-slate-400 dark:hover:border-slate-600'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-xs font-extrabold text-slate-900 dark:text-white">
                          Day {d.day_offset}
                        </span>
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9.5px] font-bold uppercase ${
                            d.uncertainty_level === 'Very High'
                              ? 'bg-rose-500/15 text-rose-700 dark:text-rose-300'
                              : 'bg-amber-500/15 text-amber-800 dark:text-amber-300'
                          }`}
                        >
                          {d.uncertainty_level} Unc.
                        </span>
                      </div>
                      <div className="text-[11px] font-semibold text-slate-600 dark:text-slate-300">
                        {d.day_label}
                      </div>
                      <div className="flex flex-wrap gap-1 pt-0.5">
                        <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold border ${spcExtendedBadgeCls(d.spc_status)}`}>
                          SPC: {d.spc_status}
                        </span>
                      </div>
                      <div className="flex items-center justify-between pt-1 border-t border-slate-200/70 dark:border-slate-800 text-[11px]">
                        <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold border ${ingredientsTierBadgeCls(d.ingredients_tier)}`}>
                          {d.ingredients_tier}
                        </span>
                        <span className="font-mono font-bold text-slate-900 dark:text-white">
                          {d.heeler_max_prob_pct}%
                        </span>
                      </div>
                      <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 dark:text-slate-400">
                        <span>E:{d.euro_max_prob_pct ?? 0}% G:{d.gfs_max_prob_pct ?? 0}% C:{d.gem_max_prob_pct ?? 0}%</span>
                        {d.model_agreement && (
                          <span
                            className={`px-1 py-0.5 rounded text-[9px] font-bold uppercase ${
                              d.model_agreement === 'High'
                                ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                                : d.model_agreement === 'Moderate'
                                  ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300'
                                  : 'bg-rose-500/15 text-rose-700 dark:text-rose-300'
                            }`}
                          >
                            {d.model_agreement} Agr.
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                        CAPE {d.peak_cape_jkg} · Shear {d.peak_shear_kt}kt
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* AI Extended Severe Discussion */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-amber-500 shrink-0" />
                  <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                    Days 4–8 Arkansas Severe Pattern Briefing
                  </h3>
                </div>
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${
                    extendedData.meta.ai_active
                      ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35'
                      : 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35'
                  }`}
                >
                  {extendedData.meta.ai_active
                    ? `Heeler AI (${extendedData.meta.ai_model ?? 'heeler-met'})`
                    : 'Calibrated SPC + 3-Center Guidance'}
                </span>
              </div>
              <p className="text-sm text-slate-700 dark:text-slate-200 leading-relaxed">
                {extendedData.ai_discussion}
              </p>
            </div>

            {/* Overnight Window Notice if Selected Extended Day Peaks After Dark */}
            {activeExtDay.nocturnal_risk && (
              <div className="rounded-xl border border-purple-500/50 bg-purple-950/15 dark:bg-purple-950/40 px-4 py-3 flex items-start gap-3">
                <Moon className="w-5 h-5 text-purple-500 dark:text-purple-300 shrink-0 mt-0.5" />
                <div className="text-xs text-purple-950 dark:text-purple-100 leading-relaxed">
                  <strong>Potential Overnight Storm Window (Day {activeExtDay.day_offset} · {activeExtDay.day_label}):</strong>{' '}
                  Current 3-center extended timing favors peak ingredients during evening or overnight hours. Timing at Day {activeExtDay.day_offset} can shift significantly — check back in Days 1–3 for exact arrival windows.
                </div>
              </div>
            )}

            {/* Selected Day 5-Card Severe Ingredients Diagnostics Strip */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  Day {activeExtDay.day_offset} ({activeExtDay.day_label}) Severe Ingredients Diagnostics
                </h3>
                <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${spcExtendedBadgeCls(activeExtDay.spc_status)}`}>
                  Official SPC Day {activeExtDay.day_offset}: {activeExtDay.spc_status}
                </span>
              </div>

              <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
                <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                    <Zap className="w-3.5 h-3.5 text-amber-500" /> Peak CAPE
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                    {activeExtDay.peak_cape_jkg.toLocaleString()} J/kg
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">
                    {activeExtDay.peak_cape_jkg >= 1500
                      ? 'Strong instability'
                      : activeExtDay.peak_cape_jkg >= 500
                        ? 'Moderate instability'
                        : activeExtDay.peak_cape_jkg >= 200
                          ? 'Weak / conditional'
                          : 'Stable / limited'}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                    <RotateCw className={`w-3.5 h-3.5 ${activeExtDay.peak_shear_kt >= 40 ? 'text-amber-500' : 'text-emerald-500'}`} /> 0–6 km Shear
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                    {activeExtDay.peak_shear_kt} kt
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">
                    {activeExtDay.peak_shear_kt >= 45
                      ? 'Strong storm organization'
                      : activeExtDay.peak_shear_kt >= 30
                        ? 'Organized storm capable'
                        : 'Weak deep-layer shear'}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                    <Droplets className="w-3.5 h-3.5 text-sky-500" /> Peak Dew Point
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                    {activeExtDay.peak_dewpoint_f}°F
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">
                    {activeExtDay.peak_dewpoint_f >= 63
                      ? 'Rich Gulf moisture'
                      : activeExtDay.peak_dewpoint_f >= 56
                        ? 'Modest moisture return'
                        : 'Dry / limited fuel'}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                    <Wind className="w-3.5 h-3.5 text-cyan-500" /> Peak Gusts
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                    {activeExtDay.peak_gust_mph} mph
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">
                    3-Center AR consensus
                  </div>
                </div>

                <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 dark:bg-amber-950/30 p-3 col-span-2 md:col-span-1">
                  <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-amber-800 dark:text-amber-300 font-semibold">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-500" /> Uncertainty
                  </div>
                  <div className="mt-1 text-base font-bold text-amber-900 dark:text-amber-200">
                    {activeExtDay.uncertainty_level}
                  </div>
                  <div className="text-[11px] text-amber-800/90 dark:text-amber-300/90">
                    Day {activeExtDay.day_offset} · Track &amp; timing fluid
                  </div>
                </div>
              </div>

              {/* 3-Center Global Model Agreement Strip */}
              {activeExtDay.model_agreement && (
                <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10.5px] font-extrabold uppercase border ${
                        activeExtDay.model_agreement === 'High'
                          ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35'
                          : activeExtDay.model_agreement === 'Moderate'
                            ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35'
                            : 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35'
                      }`}
                    >
                      Model Agreement: {activeExtDay.model_agreement}
                    </span>
                    <span className="text-slate-700 dark:text-slate-300">
                      {activeExtDay.model_agreement_note}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-2.5 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                    <span>Euro IFS (45%): <strong>{activeExtDay.euro_max_prob_pct ?? 0}%</strong></span>
                    <span>NOAA GFS (35%): <strong>{activeExtDay.gfs_max_prob_pct ?? 0}%</strong></span>
                    <span>GEM (20%): <strong>{activeExtDay.gem_max_prob_pct ?? 0}%</strong></span>
                  </div>
                </div>
              )}

              <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
                {activeExtDay.summary}
              </p>
            </div>

            {/* Independent Multi-Model Transparent Polygon Toggles + Combined Severe Potential Map */}
            <div className="space-y-2.5">
              {(() => {
                const maxCons = activeExtDay.points.filter((p) => p.in_arkansas).reduce((m, p) => Math.max(m, p.model_consensus_prob_pct ?? 0), 0);
                const maxEuro = activeExtDay.points.filter((p) => p.in_arkansas).reduce((m, p) => Math.max(m, p.euro_prob_pct ?? 0), 0);
                const maxGfs = activeExtDay.points.filter((p) => p.in_arkansas).reduce((m, p) => Math.max(m, p.gfs_prob_pct ?? 0), 0);
                const maxGem = activeExtDay.points.filter((p) => p.in_arkansas).reduce((m, p) => Math.max(m, p.gem_prob_pct ?? 0), 0);
                const activeCount = Object.values(extLayers).filter(Boolean).length;
                return (
                  <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 px-3.5 py-2.5 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-bold text-slate-700 dark:text-slate-200">
                        Overlay Polygons (toggle multiple to compare see-through layers):
                      </span>
                      <div className="flex flex-wrap items-center gap-2 text-[11px]">
                        <button
                          type="button"
                          onClick={() =>
                            setExtLayers({ spc: true, consensus: true, euro: false, gfs: false, gem: false })
                          }
                          className="text-emerald-600 dark:text-emerald-400 font-semibold hover:underline cursor-pointer"
                        >
                          Compare (SPC + Cons)
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() =>
                            setExtLayers({ spc: true, consensus: false, euro: false, gfs: false, gem: false })
                          }
                          className="text-amber-600 dark:text-amber-400 font-semibold hover:underline cursor-pointer"
                        >
                          NWS SPC Only
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() =>
                            setExtLayers({ spc: false, consensus: true, euro: false, gfs: false, gem: false })
                          }
                          className="text-cyan-600 dark:text-cyan-400 font-semibold hover:underline cursor-pointer"
                        >
                          Heeler Only
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() =>
                            setExtLayers({ spc: true, consensus: true, euro: true, gfs: true, gem: true })
                          }
                          className="text-sky-600 dark:text-sky-400 font-semibold hover:underline cursor-pointer"
                        >
                          All On
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() =>
                            setExtLayers({ spc: false, consensus: false, euro: false, gfs: false, gem: false })
                          }
                          className="text-slate-500 dark:text-slate-400 font-semibold hover:underline cursor-pointer"
                        >
                          Clear ({activeCount})
                        </button>
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {/* SPC Day 4–8 independent toggle */}
                      <button
                        type="button"
                        onClick={() => toggleExtLayer('spc')}
                        className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-bold border transition cursor-pointer ${
                          extLayers.spc
                            ? 'bg-slate-900 border-white/80 text-white shadow-sm'
                            : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70 text-slate-500 dark:text-slate-400 hover:border-slate-400'
                        }`}
                      >
                        <span
                          className="w-4 h-2.5 rounded-sm border border-dashed border-white inline-block shrink-0"
                          style={{
                            backgroundColor: '#0f172a',
                            backgroundImage:
                              'repeating-linear-gradient(-45deg, rgba(255,255,255,0.85) 0 1.5px, transparent 1.5px 4.5px)',
                          }}
                        />
                        <span>Official NWS SPC</span>
                        <span className="font-mono opacity-85">
                          {activeExtDay.spc_max_prob_pct}%
                        </span>
                      </button>

                      {(
                        [
                          ['consensus', maxCons],
                          ['euro', maxEuro],
                          ['gfs', maxGfs],
                          ['gem', maxGem],
                        ] as [ExtendedModelLayerKey, number][]
                      ).map(([id, maxP]) => {
                        const st = EXTENDED_MODEL_STYLES[id];
                        const on = extLayers[id];
                        return (
                          <button
                            key={id}
                            type="button"
                            onClick={() => toggleExtLayer(id)}
                            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] font-bold border transition cursor-pointer ${
                              on
                                ? `${st.badgeCls} shadow-sm`
                                : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70 text-slate-500 dark:text-slate-400 hover:border-slate-400'
                            }`}
                          >
                            <span className={`w-2.5 h-2.5 rounded-sm ${st.swatchCls} ${on ? 'opacity-100' : 'opacity-45'}`} />
                            <span>{st.label}</span>
                            <span className="font-mono opacity-80">{maxP}%</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                );
              })()}

              <ArkansasBaseMap
                title={`Day ${activeExtDay.day_offset} (${activeExtDay.day_label}) Combined Severe Potential Map`}
                subtitle={`Multi-layer translucent polygons · Official SPC (${activeExtDay.spc_status}) + 3-Center Global Models (Euro · GFS · GEM)`}
                badgeText={`DAY ${activeExtDay.day_offset} EXTENDED · ${activeExtDay.uncertainty_level.toUpperCase()} UNCERTAINTY`}
                badgeVariant="failover"
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[activeExtDay, extLayers, showAllExtCities]}
                bottomLeftOverlay={
                  <div className="px-2.5 py-1 rounded-lg bg-slate-950/90 text-[10.5px] font-semibold text-white border border-white/20 shadow backdrop-blur">
                    {(() => {
                      const activeNames: string[] = [];
                      if (extLayers.spc) activeNames.push(`NWS SPC (${activeExtDay.spc_max_prob_pct}%)`);
                      if (extLayers.consensus) activeNames.push('Heeler Cons');
                      if (extLayers.euro) activeNames.push('Euro');
                      if (extLayers.gfs) activeNames.push('GFS');
                      if (extLayers.gem) activeNames.push('GEM');
                      return activeNames.length > 0
                        ? `Showing: ${activeNames.join(' + ')}`
                        : 'All polygon layers hidden — toggle above';
                    })()}
                  </div>
                }
                renderOverlays={(_map, grp) =>
                  renderExtendedSevereLayer(activeExtDay, extLayers, showAllExtCities, grp)
                }
                legend={
                  <div className="flex flex-wrap items-center gap-3 text-[11px]">
                    <span className="font-semibold text-slate-600 dark:text-slate-300">Polygon Layers:</span>
                    <span className="inline-flex items-center gap-1.5 font-semibold text-slate-800 dark:text-white">
                      <span
                        className="w-4 h-2.5 rounded-sm border border-dashed border-white inline-block shrink-0"
                        style={{
                          backgroundColor: '#0f172a',
                          backgroundImage:
                            'repeating-linear-gradient(-45deg, rgba(255,255,255,0.85) 0 1.5px, transparent 1.5px 4.5px)',
                        }}
                      />
                      Official NWS SPC (white dashed + stripes)
                    </span>
                    <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-300">
                      <span className="w-3.5 h-2 rounded-sm border border-emerald-500 bg-emerald-500/30 inline-block" />
                      Consensus (solid)
                    </span>
                    <span className="inline-flex items-center gap-1 text-sky-700 dark:text-sky-300">
                      <span className="w-3.5 h-2 rounded-sm border border-sky-400 bg-sky-400/30 inline-block" />
                      Euro IFS (solid)
                    </span>
                    <span className="inline-flex items-center gap-1 text-rose-700 dark:text-rose-300">
                      <span className="w-3.5 h-2 rounded-sm border border-dashed border-rose-400 bg-rose-400/30 inline-block" />
                      GFS (dashed)
                    </span>
                    <span className="inline-flex items-center gap-1 text-purple-700 dark:text-purple-300">
                      <span className="w-3.5 h-2 rounded-sm border border-dotted border-purple-400 bg-purple-400/30 inline-block" />
                      GEM (dotted)
                    </span>
                  </div>
                }
              />
            </div>

            {/* Town-by-Town Extended Severe Ingredients Breakdown (Curated 14-City Statewide Sample) */}
            {(() => {
              const allAr = activeExtDay.points.filter((p) => p.in_arkansas);
              const displayedCities = showAllExtCities
                ? allAr
                : allAr.filter((p) => EXTENDED_CITY_SAMPLE_IDS.has(p.id));
              return (
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Clock className="w-4 h-4 text-amber-500 shrink-0" />
                  <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                    Day {activeExtDay.day_offset} ({activeExtDay.day_label}) Severe Ingredients — {showAllExtCities ? `All ${allAr.length} Arkansas Cities` : `Statewide Sample (${displayedCities.length} Cities)`}
                  </h3>
                </div>
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="text-[11px] text-amber-700 dark:text-amber-300 font-semibold">
                    {activeExtDay.uncertainty_level} Uncertainty · Combined Signal Only
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowAllExtCities((v) => !v)}
                    className="px-2.5 py-1 rounded-lg text-[11px] font-semibold border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/80 text-slate-700 dark:text-slate-200 hover:border-sky-500 transition cursor-pointer"
                  >
                    {showAllExtCities ? 'Show 14-City Sample' : `Show All ${allAr.length} Cities`}
                  </button>
                </div>
              </div>

              {isCompact ? (
                <div className={`p-3 grid ${viewMode === 'tablet' ? 'grid-cols-2' : 'grid-cols-1'} gap-2.5 text-xs`}>
                  {displayedCities.map((p) => (
                    <div
                      key={p.id}
                      className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-slate-900 dark:text-white">
                          {p.name}, {p.state}
                        </span>
                        <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${ingredientsTierBadgeCls(p.ingredients_level)}`}>
                          {p.combined_prob_pct}% · {p.ingredients_level}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">CAPE</div>
                          <div>{p.peak_cape_jkg}</div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Shear</div>
                          <div>{p.peak_shear_kt} kt</div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Dew Pt</div>
                          <div>{p.peak_dewpoint_f}°F</div>
                        </div>
                      </div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 dark:text-slate-400">
                        <span>E:{p.euro_prob_pct ?? 0}% G:{p.gfs_prob_pct ?? 0}% C:{p.gem_prob_pct ?? 0}%</span>
                        <span>{p.peak_window ?? 'Quiet'}</span>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="bg-slate-50 dark:bg-slate-950/70 text-slate-500 dark:text-slate-400 uppercase text-[11px]">
                      <tr>
                        <th className="px-4 py-2.5">City</th>
                        <th className="px-4 py-2.5">SPC Day {activeExtDay.day_offset}</th>
                        <th className="px-4 py-2.5">Combined</th>
                        <th className="px-4 py-2.5">Euro / GFS / GEM</th>
                        <th className="px-4 py-2.5">Peak CAPE</th>
                        <th className="px-4 py-2.5">0–6 km Shear</th>
                        <th className="px-4 py-2.5">Peak Dew Pt</th>
                        <th className="px-4 py-2.5">Gust / Rain</th>
                        <th className="px-4 py-2.5">Rough Window</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                      {displayedCities.map((p) => (
                        <tr key={p.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                          <td className="px-4 py-2 font-semibold text-slate-900 dark:text-white">
                            {p.name}, {p.state}
                          </td>
                          <td className="px-4 py-2">
                            {p.spc_prob_pct >= 15 ? (
                              <span className={`px-2 py-0.5 rounded text-[10.5px] font-bold border ${spcExtendedBadgeCls(`${p.spc_prob_pct}%`)}`}>
                                {p.spc_prob_pct}% Severe
                              </span>
                            ) : (
                              <span className="text-slate-400">—</span>
                            )}
                          </td>
                          <td className="px-4 py-2">
                            <span className={`px-2 py-0.5 rounded text-[10.5px] font-bold border ${ingredientsTierBadgeCls(p.ingredients_level)}`}>
                              {p.combined_prob_pct}% · {p.ingredients_level}
                            </span>
                          </td>
                          <td className="px-4 py-2 font-mono text-slate-600 dark:text-slate-300">
                            {p.euro_prob_pct ?? 0}% / {p.gfs_prob_pct ?? 0}% / {p.gem_prob_pct ?? 0}%
                          </td>
                          <td className="px-4 py-2 font-mono">{p.peak_cape_jkg} J/kg</td>
                          <td className="px-4 py-2 font-mono">{p.peak_shear_kt} kt</td>
                          <td className="px-4 py-2 font-mono">{p.peak_dewpoint_f}°F</td>
                          <td className="px-4 py-2 font-mono text-slate-500 dark:text-slate-400">
                            {p.peak_gust_mph} mph · {p.precip_in.toFixed(2)}&quot;
                          </td>
                          <td className="px-4 py-2 font-mono text-cyan-600 dark:text-cyan-400">
                            {p.peak_window ?? '—'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
              );
            })()}
          </div>
        ) : null
      ) : (
      <>
      {loading && data && (
        <ForecastUpdatingBanner
          accent="rose"
          message={`Loading Day ${outlookDay} Severe Weather Outlook...`}
          detail="Updating SPC convective polygons, storm-scale CAPE/helicity diagnostics, and AI severe discussion..."
        />
      )}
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
                      rel="noopener noreferrer"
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
                {stormEnv.peak_cape_jkg > 0 || effectiveDay === 1
                  ? `${stormEnv.peak_cape_jkg.toLocaleString()} J/kg`
                  : 'Stable (0 J/kg)'}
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
                {stormEnv.peak_gust_mph > 0 || effectiveDay === 1
                  ? `${stormEnv.peak_gust_mph} mph`
                  : 'Day ' + effectiveDay}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">
                {stormEnv.peak_gust_mph > 0 ? 'AR 3-center peak' : 'Regional severe outlook'}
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
        <ForecastLoadingCard
          accent="rose"
          title={`Preparing Day ${outlookDay} Severe Weather Outlook across Arkansas...`}
          detail="Analyzing official NOAA SPC convective outlooks, Mesoscale Discussions, UCAR GFS/RAP CAPE & helicity, 3 km NOAA REFS supercell rotation swaths, and local AI severe discussion..."
        />
      ) : data ? (
          <>
            {/* Direct Map Layer Switcher right above the maps so mobile & desktop users can flip without scrolling */}
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-bold text-slate-700 dark:text-slate-200">
                Map Overlay Mode (Day {effectiveDay}):
              </span>
              <div
                role="group"
                aria-label="Map layer comparison"
                className="inline-flex flex-wrap rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800"
              >
                {(
                  [
                    { id: 'both' as const, label: 'Compare Both' },
                    { id: 'heeler' as const, label: 'Heeler Model Only' },
                    { id: 'spc' as const, label: 'Official NWS SPC Only' },
                  ]
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={compareMode === opt.id}
                    onClick={() => setCompareMode(opt.id)}
                    className={`px-2.5 py-1 rounded-lg text-xs font-semibold transition cursor-pointer ${
                      compareMode === opt.id
                        ? 'bg-sky-600 text-white shadow'
                        : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Day 1 & Day 2: Three Dedicated Maps (Tornado, Damaging Wind, Hail) · Day 3: Combined Severe Probability Map */}
            {effectiveDay === 3 ? (
              <ArkansasBaseMap
                title="Day 3 Combined Severe Probability Map"
                subtitle="Independent Heeler 3-Center Model (solid color fill) vs Official NWS SPC (white dashed border + diagonal stripes)"
                badgeText="DAY 3 SEVERE"
                badgeVariant={data.meta.ai_active ? 'ai' : 'official'}
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderMapStatusPill('wind', data.spc_overlays.wind)}
                deps={[data, compareMode, showRefs]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'wind', data.spc_overlays.wind, compareMode, activeMds, null, false, grp)
                }
                legend={legend}
              />
            ) : (
            <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'} gap-5`}>
              <ArkansasBaseMap
                title={`Day ${effectiveDay} Tornado Risk Map`}
                subtitle="Independent Heeler Model (solid fill) vs Official NWS SPC (white dashed + stripes) · Tap any town pin to compare"
                badgeText={`DAY ${effectiveDay} TORNADO`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderMapStatusPill('tornado', data.spc_overlays.tornado)}
                deps={[data, compareMode, showRefs]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'tornado', data.spc_overlays.tornado, compareMode, activeMds, refs, showRefs, grp)
                }
                legend={legend}
              />

              <ArkansasBaseMap
                title={`Day ${effectiveDay} Damaging Wind Risk Map`}
                subtitle="Independent Heeler Model (solid fill) vs Official NWS SPC (white dashed + stripes) · Tap any town pin to compare"
                badgeText={`DAY ${effectiveDay} WIND`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderMapStatusPill('wind', data.spc_overlays.wind)}
                deps={[data, compareMode, showRefs]}
                renderOverlays={(_map, grp) =>
                  renderSevereHazard(data.points, 'wind', data.spc_overlays.wind, compareMode, activeMds, refs, showRefs, grp)
                }
                legend={legend}
              />

              <div className={viewMode === 'desktop' ? 'lg:col-span-2' : ''}>
                <ArkansasBaseMap
                  title={`Day ${effectiveDay} Hail Risk Map`}
                  subtitle="Independent Heeler Model (solid fill) vs Official NWS SPC (white dashed + stripes) · Tap any town pin to compare"
                  badgeText={`DAY ${effectiveDay} HAIL`}
                  badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                  dark={dark}
                  domainGeo={domainGeo}
                  showBufferBorder={false}
                  heightClass={mapHeight}
                  initialZoom={mapZoom}
                  onSelectPoint={onSelectPoint}
                  selectedPoint={selectedPoint}
                  bottomLeftOverlay={renderMapStatusPill('hail', data.spc_overlays.hail)}
                  deps={[data, compareMode, showRefs]}
                  renderOverlays={(_map, grp) =>
                    renderSevereHazard(data.points, 'hail', data.spc_overlays.hail, compareMode, activeMds, refs, showRefs, grp)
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
      ) : (
        <div className="rounded-2xl border border-rose-500/30 bg-white dark:bg-slate-900/80 p-6 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="font-semibold text-slate-900 dark:text-white">
              Severe outlook maps are temporarily unavailable
            </p>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {error
                ? 'The home AI workstation may be reconnecting. Official NWS warnings and live radar remain available on the Home tab.'
                : 'No severe outlook dataset returned yet. Please retry in a moment.'}
            </p>
          </div>
          {onRetry && (
            <button
              type="button"
              onClick={onRetry}
              className="px-3.5 py-2 rounded-lg text-xs font-semibold bg-rose-600 hover:bg-rose-500 text-white transition cursor-pointer"
            >
              Retry
            </button>
          )}
        </div>
      )}
      </>
      )}
    </div>
  );
}
