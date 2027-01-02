import { useState } from 'react';
import L from 'leaflet';
import { resolveApiUrl } from '../api';
import { escapeHtml, safeExternalUrl } from '../utils/sanitize';
import { AlertTriangle, CalendarRange, Clock, Droplets, ExternalLink, Moon, Radio, RotateCw, ShieldAlert, Sparkles, Thermometer, Wind, Zap } from 'lucide-react';
import {
  ArkansasBaseMap,
  getAlertSvgRenderer,
  getPinSvgRenderer,
  getSpcBorderSvgRenderer,
  getSpcSvgRenderer,
} from '../components/ArkansasBaseMap';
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

// Heeler distinct cool-spectrum 0%-90% (5% step) severe probability color ramp
// (Cyan -> Royal Blue -> Indigo -> Violet -> Purple) so ZERO tiers ever collide with
// Official NWS SPC's warm green -> yellow -> orange -> red palette!
function severeProbColor(prob: number): string {
  if (prob === 0) return '#475569';
  if (prob <= 5) return '#06b6d4';
  if (prob <= 15) return '#3b82f6';
  if (prob <= 30) return '#6366f1';
  if (prob <= 45) return '#9333ea';
  if (prob <= 60) return '#c026d3';
  return '#e879f9';
}

function severeProbRgb(prob: number, isTornado = false): [number, number, number, number] {
  if (prob >= 62.5) return [232, 121, 249, 138]; // 65-90% bright orchid
  if (prob >= 47.5) return [192, 38, 211, 130]; // 50-60% electric purple
  if (prob >= 32.5) return [147, 51, 234, 122]; // 35-45% vivid violet
  if (prob >= 17.5) return [99, 102, 241, 114]; // 20-30% electric indigo
  if (prob >= 7.5) return [59, 130, 246, 106]; // 10-15% royal blue
  if (isTornado && prob < 3.5) return [103, 232, 249, 68]; // 2% light aqua-cyan
  return [6, 182, 212, 92]; // 5% cyan
}

// Independent Heeler General Thunderstorm & Lightning non-severe ramp (soft sky -> vivid sky -> electric cobalt)
// Distinct from both SPC's green/yellow/orange/red severe palette and Heeler's purple/orchid severe tiers.
function thunderProbRgb(prob: number): [number, number, number, number] {
  if (prob >= 57.5) return [2, 132, 199, 126]; // 60%+ Widespread Thunderstorms
  if (prob >= 32.5) return [14, 165, 233, 98]; // 35-55% Scattered Thunderstorms
  return [56, 189, 248, 66]; // 15-30% Isolated Thunder
}

function thunderTierLabel(prob: number, serverTier?: string): string {
  if (serverTier && serverTier !== 'None' && prob >= 15) return serverTier;
  if (prob >= 60) return 'Widespread';
  if (prob >= 35) return 'Scattered';
  if (prob >= 15) return 'Isolated';
  return 'None';
}

function thunderBadgeCls(prob: number): string {
  if (prob >= 60) return 'bg-sky-500/25 text-sky-800 dark:text-sky-200 border-sky-400/55';
  if (prob >= 35) return 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/40';
  if (prob >= 15) return 'bg-cyan-500/12 text-cyan-700 dark:text-cyan-300 border-cyan-500/35';
  return 'bg-slate-500/10 text-slate-500 dark:text-slate-400 border-slate-500/25';
}

// Wide geographic envelope matching PrecipPage's SURFACE_BOUNDS (extending cleanly past Arkansas + 50-mi buffer)
// so Heeler shading, contours, and NWS SPC inner edge ribbons fill 100% edge-to-edge on phone, tablet, and widescreen!
const SEVERE_DOMAIN_BOUNDS = {
  minLat: 30.8,
  maxLat: 38.8,
  minLon: -97.6,
  maxLon: -86.8,
};

type SevereCompareMode = 'overlay' | 'split' | 'heeler' | 'spc';

type GeoRing = [number, number][];
type GeoPolygonCoords = GeoRing[];

interface NormalizedSpcFeature {
  dn: number;
  label: string;
  tierHex: string;
  tierRgb: [number, number, number];
  isIntensity: boolean;
  cigTier?: 1 | 2 | 3;
  polygons: GeoPolygonCoords[];
  rawFeature: any;
}

function spcTierStyle(
  dn: number,
  isTornado = false
): { hex: string; rgb: [number, number, number] } {
  if (isTornado) {
    // Official NOAA SPC Tornado probability scale:
    // 2% MRGL (green), 5% SLGT (amber-brown), 10% ENH (gold), 15% MDT (red), 30% HIGH (magenta), 45%+ (purple)
    if (dn >= 45) return { hex: '#9333ea', rgb: [147, 51, 234] };
    if (dn >= 30) return { hex: '#d946ef', rgb: [217, 70, 239] };
    if (dn >= 15) return { hex: '#ef4444', rgb: [239, 68, 68] };
    if (dn >= 10) return { hex: '#facc15', rgb: [250, 204, 21] };
    if (dn >= 5) return { hex: '#d97706', rgb: [217, 119, 6] };
    return { hex: '#22c55e', rgb: [34, 197, 94] };
  }
  // March 3, 2026 NOAA SPC Wind / Hail scale (including new 75% & 90% Extreme Wind tiers!)
  if (dn >= 90) return { hex: '#9333ea', rgb: [147, 51, 234] };
  if (dn >= 75) return { hex: '#d946ef', rgb: [217, 70, 239] };
  if (dn >= 60) return { hex: '#f43f5e', rgb: [244, 63, 94] };
  if (dn >= 45) return { hex: '#ef4444', rgb: [239, 68, 68] };
  if (dn >= 30) return { hex: '#f97316', rgb: [249, 115, 22] };
  if (dn >= 15) return { hex: '#facc15', rgb: [250, 204, 21] };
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

const ktToMph = (kt: number) => Math.round(kt * 1.15078);

function normalizeSpcFeatures(
  spcLayer: any,
  isTornado = false,
  isCategorical = false,
  isHail = false
): NormalizedSpcFeature[] {
  const feats = Array.isArray(spcLayer?.features) ? spcLayer.features : [];
  const out: NormalizedSpcFeature[] = [];
  for (const f of feats) {
    const props = f?.properties ?? {};
    const rawDn = Number(props.DN ?? props.dn ?? 0);
    const labelStr = String(props.LABEL ?? props.label ?? '').trim();
    const label2Str = String(props.LABEL2 ?? props.label2 ?? '').trim();
    const compactLabel = labelStr.toUpperCase().replace(/\s+/g, '');
    const upper = `${labelStr} ${label2Str}`.toUpperCase();
    const compactAll = upper.replace(/\s+/g, '');
    const isIntensity =
      /^(CIG\d*|SIGN)$/.test(compactLabel) ||
      /\bCIG\s*[1-3]?\b/.test(upper) ||
      /CONDITIONAL\s+INTENSITY|SIGNIFICANT/.test(upper);

    const polygons = extractPolygonsFromGeometry(f?.geometry);
    if (polygons.length === 0) continue;

    if (isCategorical) {
      const cat = labelStr.toUpperCase();
      const catMeta: Record<string, { dn: number; label: string; hex: string; rgb: [number, number, number] }> = {
        TSTM: { dn: 1, label: 'NWS T-Storm', hex: '#4ade80', rgb: [74, 222, 128] },
        MRGL: { dn: 2, label: 'NWS 1/5', hex: '#22c55e', rgb: [34, 197, 94] },
        SLGT: { dn: 3, label: 'NWS 2/5', hex: '#facc15', rgb: [250, 204, 21] },
        ENH: { dn: 4, label: 'NWS 3/5', hex: '#f97316', rgb: [249, 115, 22] },
        MDT: { dn: 5, label: 'NWS 4/5', hex: '#ef4444', rgb: [239, 68, 68] },
        HIGH: { dn: 6, label: 'NWS 5/5', hex: '#d946ef', rgb: [217, 70, 239] },
      };
      const cm = catMeta[cat];
      if (!cm) continue;
      out.push({
        dn: cm.dn,
        label: cm.label,
        tierHex: cm.hex,
        tierRgb: cm.rgb,
        isIntensity: false,
        polygons,
        rawFeature: f,
      });
      continue;
    }

    if (isIntensity) {
      let cigTier: 1 | 2 | 3 =
        compactAll.includes('CIG3') || /(?:GROUP|LEVEL)\s*3/.test(upper)
          ? 3
          : compactAll.includes('CIG2') || /(?:GROUP|LEVEL)\s*2/.test(upper)
          ? 2
          : 1;
      // NOAA SPC SCN 26-11: Hail Conditional Intensity defines CIG1-CIG2 (no CIG3 tier)
      if (isHail && cigTier > 2) cigTier = 2;
      const cigStyle =
        cigTier === 3
          ? { tag: 'NWS Tier 3', hex: '#f472b6', rgb: [244, 114, 182] as [number, number, number] }
          : cigTier === 2
          ? { tag: 'NWS Tier 2', hex: '#fde047', rgb: [253, 224, 71] as [number, number, number] }
          : { tag: 'NWS Tier 1', hex: '#f8fafc', rgb: [248, 250, 252] as [number, number, number] };
      out.push({
        dn: cigTier,
        label: cigStyle.tag,
        tierHex: cigStyle.hex,
        tierRgb: cigStyle.rgb,
        isIntensity: true,
        cigTier,
        polygons,
        rawFeature: f,
      });
      continue;
    }

    const cleanedNum = labelStr.replace(/%$/, '').trim();
    const inferredDn =
      rawDn > 0
        ? rawDn
        : cleanedNum && !Number.isNaN(Number(cleanedNum))
        ? Math.round(Number(cleanedNum) <= 1 ? Number(cleanedNum) * 100 : Number(cleanedNum))
        : 0;
    if (inferredDn <= 0) continue;
    const tier = spcTierStyle(inferredDn, isTornado);
    out.push({
      dn: inferredDn,
      label: `NWS ${inferredDn}%`,
      tierHex: tier.hex,
      tierRgb: tier.rgb,
      isIntensity: false,
      polygons,
      rawFeature: f,
    });
  }
  out.sort((a, b) => Number(a.isIntensity) - Number(b.isIntensity) || a.dn - b.dn);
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

// Exact 12 major Arkansas city label coordinates & names matching `ArkansasBaseMap.tsx::AR_REFERENCE_TOWNS`
// so pixel-exact AABB collision detection keeps floating NWS & Heeler pills strictly clear of every city name on mobile & desktop!
const AR_MAJOR_CITY_LABELS: [number, number, string][] = [
  [34.7465, -92.2896, 'Little Rock'],
  [35.0864, -91.9043, 'Beebe'],
  [34.2284, -92.0032, 'Pine Bluff'],
  [34.5037, -93.0552, 'Hot Springs'],
  [35.2784, -93.1338, 'Russellville'],
  [35.3859, -94.3985, 'Fort Smith'],
  [36.0626, -94.1574, 'Fayetteville'],
  [36.2298, -93.1077, 'Harrison'],
  [35.8423, -90.7043, 'Jonesboro'],
  [33.6290, -91.7910, 'Monticello'],
  [33.2076, -92.6663, 'El Dorado'],
  [33.4418, -94.0377, 'Texarkana'],
];

interface PixelBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

function boxesOverlapArea(a: PixelBox, b: PixelBox, pad = 3): number {
  const ox = Math.min(a.x1 + pad, b.x1) - Math.max(a.x0 - pad, b.x0);
  const oy = Math.min(a.y1 + pad, b.y1) - Math.max(a.y0 - pad, b.y0);
  return ox > 0 && oy > 0 ? ox * oy : 0;
}

function estimatePillSizePx(tag: string, isNarrow: boolean): { halfW: number; halfH: number } {
  const charPx = isNarrow ? 5.8 : 6.4;
  const w = Math.max(54, Math.ceil(tag.length * charPx) + 24);
  const h = isNarrow ? 19 : 21;
  return { halfW: w / 2, halfH: h / 2 };
}

function buildCityLabelPixelBoxes(map: L.Map): PixelBox[] {
  return AR_MAJOR_CITY_LABELS.map(([lat, lon, name]) => {
    const pt = map.latLngToContainerPoint([lat, lon]);
    const labelW = Math.ceil(name.length * 6.8) + 12;
    return {
      x0: pt.x - 6,
      y0: pt.y - 9,
      x1: pt.x + 6 + labelW,
      y1: pt.y + 9,
    };
  });
}

function pickCleanArkansasAnchor(
  map: L.Map,
  candidates: [number, number][],
  usedBoxes: PixelBox[],
  pillTag: string,
  avoidBox?: PixelBox | null
): { anchor: [number, number]; box: PixelBox } | null {
  if (candidates.length === 0) return null;
  const size = map.getSize();
  if (size.x < 80 || size.y < 80) return null;
  const isNarrow = size.x < 460;
  const { halfW, halfH } = estimatePillSizePx(pillTag, isNarrow);
  const cityBoxes = buildCityLabelPixelBoxes(map);

  // Protect UI chrome: zoom/AR controls (top-left), "Tap map" hint (top-right), status pill (bottom-left)
  const chromeBoxes: PixelBox[] = [
    { x0: 0, y0: 0, x1: 52, y1: 124 },
    { x0: size.x - 145, y0: 0, x1: size.x, y1: 36 },
    { x0: 0, y0: size.y - 54, x1: Math.min(size.x * 0.72, 260), y1: size.y },
  ];

  let avgX = 0;
  let avgY = 0;
  const projPts = candidates.map(([lat, lon]) => {
    const pt = map.latLngToContainerPoint([lat, lon]);
    avgX += pt.x;
    avgY += pt.y;
    return { lat, lon, x: pt.x, y: pt.y };
  });
  avgX /= projPts.length;
  avgY /= projPts.length;

  let best: { anchor: [number, number]; box: PixelBox } | null = null;
  let bestScore = -Infinity;

  for (const p of projPts) {
    const box: PixelBox = {
      x0: p.x - halfW,
      y0: p.y - halfH,
      x1: p.x + halfW,
      y1: p.y + halfH,
    };
    // Stay strictly inside visible map container
    if (box.x0 < 8 || box.x1 > size.x - 8 || box.y0 < 10 || box.y1 > size.y - 26) continue;

    let collisionArea = 0;
    for (const cb of chromeBoxes) collisionArea += boxesOverlapArea(box, cb, 4);
    if (collisionArea > 0) continue;

    let pillOverlap = 0;
    for (const ub of usedBoxes) pillOverlap += boxesOverlapArea(box, ub, 5);
    if (pillOverlap > 0) continue;

    let cityOverlap = 0;
    for (const lb of cityBoxes) cityOverlap += boxesOverlapArea(box, lb, 4);
    if (cityOverlap > 0) continue;

    const avoidOverlap = avoidBox ? boxesOverlapArea(box, avoidBox, 4) : 0;
    const distCentroidPx = Math.hypot(p.x - avgX, p.y - avgY);
    const score = -distCentroidPx * 0.45 - avoidOverlap * 0.25;
    if (score > bestScore) {
      bestScore = score;
      best = { anchor: [p.lat, p.lon], box };
    }
  }
  return best;
}

function findSpcArkansasBadgeAnchor(
  map: L.Map,
  feat: NormalizedSpcFeature,
  higherFeatures: NormalizedSpcFeature[],
  usedBoxes: PixelBox[]
): { anchor: [number, number]; box: PixelBox } | null {
  const hits: [number, number][] = [];
  const latMin = 33.05;
  const latMax = 36.45;
  const lonMin = -94.55;
  const lonMax = -89.75;
  const rows = 20;
  const cols = 24;

  for (let r = 0; r < rows; r++) {
    const lat = latMin + ((r + 0.5) / rows) * (latMax - latMin);
    for (let c = 0; c < cols; c++) {
      const lon = lonMin + ((c + 0.5) / cols) * (lonMax - lonMin);
      if (!pointInPolygons(lon, lat, feat.polygons)) continue;
      if (higherFeatures.some((hf) => pointInPolygons(lon, lat, hf.polygons))) continue;
      hits.push([lat, lon]);
    }
  }
  return pickCleanArkansasAnchor(map, hits, usedBoxes, feat.label);
}

interface FloatingMapPill {
  lat: number;
  lon: number;
  tag: string;
  accentHex: string;
  dashed?: boolean;
  hatched?: boolean;
}

function addRetinaModelPill(pill: FloatingMapPill, grp: L.LayerGroup, pane = 'heelerPillPane', isNarrow = false) {
  const bStyle = pill.dashed ? 'dashed' : 'solid';
  const fontSz = isNarrow ? '9px' : '10px';
  const pad = isNarrow ? '1.5px 5px' : '2px 6px';
  const swatchHtml = pill.hatched
    ? `<span style="width:10px;height:8px;border-radius:2px;border:1px solid rgba(186,230,253,0.9);background:repeating-linear-gradient(-45deg,rgba(186,230,253,0.95) 0 1.5px,rgba(14,116,144,0.45) 1.5px 4px);display:inline-block;flex-shrink:0;"></span>`
    : `<span style="width:6px;height:6px;border-radius:2px;background:${pill.accentHex};display:inline-block;flex-shrink:0;"></span>`;
  L.marker([pill.lat, pill.lon], {
    pane,
    interactive: false,
    icon: L.divIcon({
      className: 'heeler-model-pill',
      html: `<div style="display:inline-flex;align-items:center;gap:4px;white-space:nowrap;padding:${pad};border-radius:5px;background:rgba(9,13,22,0.92);border:1.5px ${bStyle} ${pill.accentHex};box-shadow:0 2px 6px rgba(0,0,0,0.55);color:#ffffff;font:800 ${fontSz}/1.15 system-ui,sans-serif;letter-spacing:0.01em;transform:translate(-50%,-50%);">${swatchHtml}<span>${escapeHtml(pill.tag)}</span></div>`,
      iconSize: [0, 0],
      iconAnchor: [0, 0],
    }),
  }).addTo(grp);
}

// Renders a crisp inward-only colored edge ribbon hugging ONLY the inside perimeter of each Official
// NWS SPC polygon while keeping 100% of the interior transparent (zero muddy color mixing with Heeler!).
function buildSpcInnerRibbonUrl(features: NormalizedSpcFeature[]): string | null {
  if (typeof document === 'undefined' || features.length === 0) return null;
  const { minLat, maxLat, minLon, maxLon } = SEVERE_DOMAIN_BOUNDS;
  const latToMercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
  const mercNorth = latToMercY(maxLat);
  const mercSouth = latToMercY(minLat);
  const mercSpan = mercNorth - mercSouth || 1e-6;

  const W = 960;
  const H = 760;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const toX = (lon: number) => ((lon - minLon) / (maxLon - minLon)) * W;
  const toY = (lat: number) => ((mercNorth - latToMercY(lat)) / mercSpan) * H;

  for (const feat of features) {
    const path = new Path2D();
    for (const poly of feat.polygons) {
      for (const ring of poly) {
        if (ring.length < 3) continue;
        path.moveTo(toX(ring[0][0]), toY(ring[0][1]));
        for (let i = 1; i < ring.length; i++) {
          path.lineTo(toX(ring[i][0]), toY(ring[i][1]));
        }
        path.closePath();
      }
    }

    const [r, g, b] = feat.tierRgb;
    const outerAlpha = 0.24;
    const innerAlpha = feat.isIntensity ? 0.54 : 0.56;
    ctx.save();
    ctx.clip(path, 'evenodd');
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    // Soft outer-to-inner inset glow (~13px inside edge) + crisp inner ribbon (~5px inside edge)
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${outerAlpha})`;
    ctx.lineWidth = 26;
    ctx.stroke(path);
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${innerAlpha})`;
    ctx.lineWidth = 10;
    ctx.stroke(path);
    ctx.restore();
  }

  return canvas.toDataURL('image/png');
}

// Clean Official NWS SPC polygon renderer (zero muddy color mixing):
// - Full Fill mode (NWS SPC Only or Split Wipe right side): authentic NOAA SPC shaded fill + solid vector border
// - Clean Overlay mode (over Heeler fill): ZERO interior fill (0% opacity) — draws an inward-only colored
//   edge ribbon showing which side is inside + razor-sharp dark-haloed colored dashed vector boundary!
function renderOfficialSpcPolygons(
  map: L.Map,
  spcLayer: any,
  fullFillMode: boolean,
  usedBoxes: PixelBox[],
  grp: L.LayerGroup,
  isTornado = false,
  isCategorical = false,
  isHail = false
) {
  const features = normalizeSpcFeatures(spcLayer, isTornado, isCategorical, isHail);
  if (features.length === 0) return;
  const isNarrow = map.getSize().x < 460;
  const fontSz = isNarrow ? '9px' : '10px';
  const pad = isNarrow ? '1.5px 5px' : '2px 6px';

  const probFeatures = features.filter((f) => !f.isIntensity);
  const intensityFeatures = features.filter((f) => f.isIntensity);

  // Inject normalized `dn` directly onto feature properties so inferred-DN features ALWAYS match their tier color!
  const probGeoJson = {
    type: 'FeatureCollection',
    features: probFeatures.map((f) => ({
      ...f.rawFeature,
      properties: {
        ...(f.rawFeature?.properties ?? {}),
        __normDn: f.dn,
        __tierHex: f.tierHex,
        __isCategorical: isCategorical,
      },
    })),
  } as any;

  const spcFillRenderer = getSpcSvgRenderer(map);
  const spcBorderRenderer = getSpcBorderSvgRenderer(map);

  if (probFeatures.length > 0) {
    if (fullFillMode) {
      // Authentic NOAA SPC shaded fill inside spcPane (clipped right in Split Wipe, full in NWS SPC Only)
      L.geoJSON(probGeoJson, {
        pane: 'spcPane',
        interactive: false,
        style: (feat: any) => {
          const dn = Number(feat?.properties?.__normDn ?? feat?.properties?.DN ?? feat?.properties?.dn ?? 0);
          const hex = feat?.properties?.__tierHex || spcTierStyle(dn, isTornado).hex;
          const catMode = Boolean(feat?.properties?.__isCategorical);
          const highTier = catMode ? dn >= 4 : isTornado ? dn >= 10 : dn >= 30;
          const midTier = catMode ? dn >= 3 : isTornado ? dn >= 5 : dn >= 15;
          return {
            renderer: spcFillRenderer,
            color: hex,
            weight: 0,
            fillColor: hex,
            fillOpacity: highTier ? 0.44 : midTier ? 0.37 : 0.32,
          };
        },
      }).addTo(grp);
    }

    // Razor-sharp vector double-stroke outline on spcBorderPane (above counties, clipped right in Split Wipe)
    L.geoJSON(probGeoJson, {
      pane: 'spcBorderPane',
      interactive: false,
      style: (feat: any) => {
        const dn = Number(feat?.properties?.__normDn ?? feat?.properties?.DN ?? feat?.properties?.dn ?? 0);
        const catMode = Boolean(feat?.properties?.__isCategorical);
        const prominent = catMode ? dn >= 3 : isTornado ? dn >= 10 : dn >= 15;
        return {
          renderer: spcBorderRenderer,
          color: '#090d16',
          weight: prominent ? 5.6 : 4.6,
          opacity: 0.94,
          fillOpacity: 0,
        };
      },
    }).addTo(grp);

    L.geoJSON(probGeoJson, {
      pane: 'spcBorderPane',
      interactive: false,
      style: (feat: any) => {
        const dn = Number(feat?.properties?.__normDn ?? feat?.properties?.DN ?? feat?.properties?.dn ?? 0);
        const hex = feat?.properties?.__tierHex || spcTierStyle(dn, isTornado).hex;
        const catMode = Boolean(feat?.properties?.__isCategorical);
        const prominent = catMode ? dn >= 3 : isTornado ? dn >= 10 : dn >= 15;
        return {
          renderer: spcBorderRenderer,
          color: hex,
          weight: prominent ? 2.8 : 2.3,
          dashArray: fullFillMode ? undefined : prominent ? '10 6' : '8 5',
          opacity: 1.0,
          fillOpacity: 0,
        };
      },
    }).addTo(grp);
  }

  // Inward-only semi-transparent edge ribbons on spcPane:
  // - Clean Overlay mode: both probability polygons and NWS Stronger-Storm Intensity Tiers (CIG1–3)
  // - Full Fill / Split modes: NWS Stronger-Storm Intensity Tiers (CIG1–3) so inside/outside is always unmistakable!
  const ribbonFeatures = fullFillMode ? intensityFeatures : [...probFeatures, ...intensityFeatures];
  if (ribbonFeatures.length > 0) {
    const ribbonUrl = buildSpcInnerRibbonUrl(ribbonFeatures);
    if (ribbonUrl) {
      L.imageOverlay(
        ribbonUrl,
        [
          [SEVERE_DOMAIN_BOUNDS.minLat, SEVERE_DOMAIN_BOUNDS.minLon],
          [SEVERE_DOMAIN_BOUNDS.maxLat, SEVERE_DOMAIN_BOUNDS.maxLon],
        ],
        {
          pane: 'spcPane',
          opacity: 0.96,
          interactive: false,
        }
      ).addTo(grp);
    }
  }

  // March 3, 2026 NOAA SPC Conditional Intensity Groups (CIG1 / CIG2 / CIG3) — distinct visual stroke per tier!
  if (intensityFeatures.length > 0) {
    for (const feat of intensityFeatures) {
      const tier = feat.cigTier ?? 1;
      const singleFc = { type: 'FeatureCollection', features: [feat.rawFeature] } as any;
      L.geoJSON(singleFc, {
        pane: 'spcBorderPane',
        interactive: false,
        style: {
          renderer: spcBorderRenderer,
          color: '#090d16',
          weight: tier === 3 ? 5.2 : tier === 2 ? 4.6 : 4.0,
          opacity: 0.90,
          fillOpacity: 0,
        },
      }).addTo(grp);
      L.geoJSON(singleFc, {
        pane: 'spcBorderPane',
        interactive: false,
        style: {
          renderer: spcBorderRenderer,
          color: feat.tierHex,
          weight: tier === 3 ? 3.2 : tier === 2 ? 2.6 : 2.0,
          dashArray: tier === 3 ? '8 3 2 3' : tier === 2 ? '6 4 2 4' : '3 5',
          opacity: 0.98,
          fillOpacity: 0,
        },
      }).addTo(grp);
    }
  }

  // Explicit floating Retina "NWS XX%" pill badges inside spcPillPane (pixel-collision-free on mobile & desktop!)
  probFeatures.forEach((feat, idx) => {
    const higher = probFeatures.slice(idx + 1);
    const placed = findSpcArkansasBadgeAnchor(map, feat, higher, usedBoxes);
    if (!placed) return;
    usedBoxes.push(placed.box);
    const pillBorder = fullFillMode ? `1.5px solid ${feat.tierHex}` : `1.5px dashed ${feat.tierHex}`;
    L.marker(placed.anchor, {
      pane: 'spcPillPane',
      interactive: false,
      icon: L.divIcon({
        className: 'heeler-spc-pill',
        html: `<div style="display:inline-flex;align-items:center;gap:4px;white-space:nowrap;padding:${pad};border-radius:5px;background:rgba(9,13,22,0.92);border:${pillBorder};box-shadow:0 2px 6px rgba(0,0,0,0.55);color:#ffffff;font:800 ${fontSz}/1.15 system-ui,sans-serif;letter-spacing:0.01em;transform:translate(-50%,-50%);"><span style="width:6px;height:6px;border-radius:9999px;background:${feat.tierHex};display:inline-block;flex-shrink:0;"></span><span>${escapeHtml(feat.label)}</span></div>`,
        iconSize: [0, 0],
        iconAnchor: [0, 0],
      }),
    }).addTo(grp);
  });

  intensityFeatures.forEach((feat, idx) => {
    const higherCig = intensityFeatures.slice(idx + 1);
    const placed = findSpcArkansasBadgeAnchor(map, feat, higherCig, usedBoxes);
    if (!placed) return;
    usedBoxes.push(placed.box);
    L.marker(placed.anchor, {
      pane: 'spcPillPane',
      interactive: false,
      icon: L.divIcon({
        className: 'heeler-spc-pill',
        html: `<div style="display:inline-flex;align-items:center;gap:4px;white-space:nowrap;padding:${pad};border-radius:5px;background:rgba(9,13,22,0.92);border:1.5px dotted ${feat.tierHex};box-shadow:0 2px 6px rgba(0,0,0,0.55);color:${feat.tierHex};font:800 ${fontSz}/1.15 system-ui,sans-serif;letter-spacing:0.02em;transform:translate(-50%,-50%);"><span style="width:5px;height:5px;border-radius:9999px;background:${feat.tierHex};display:inline-block;flex-shrink:0;"></span><span>${escapeHtml(feat.label)}</span></div>`,
        iconSize: [0, 0],
        iconAnchor: [0, 0],
      }),
    }).addTo(grp);
  });
}

// Renders continuous Web-Mercator area probability polygons + crisp marching-squares contour outlines
// PLUS a dedicated cool ice-cyan diagonal hatching layer (`sigUrl`) for Heeler Sig (zero competing border lines!)
function buildDay13HazardContourUrl(
  map: L.Map,
  points: SeverePoint[],
  hazard: 'tornado' | 'wind' | 'hail' | 'thunder',
  usedBoxes: PixelBox[]
): { url: string; sigUrl: string | null; pills: FloatingMapPill[] } | null {
  if (typeof document === 'undefined' || points.length === 0) return null;

  const getVal = (p: SeverePoint): number =>
    hazard === 'thunder'
      ? p.thunder_prob_pct ?? 0
      : hazard === 'tornado'
      ? p.tornado_prob_pct ?? 0
      : hazard === 'wind'
      ? p.wind_prob_pct ?? 0
      : p.hail_prob_pct ?? 0;

  const getSig = (p: SeverePoint): number =>
    hazard === 'thunder'
      ? 0
      : hazard === 'tornado'
      ? p.tornado_sig ?? 0
      : hazard === 'wind'
      ? p.wind_sig ?? 0
      : p.hail_sig ?? 0;

  const isTornado = hazard === 'tornado';
  const isThunder = hazard === 'thunder';
  const maxVal = points.reduce((m, p) => Math.max(m, getVal(p)), 0);
  const maxSig = points.reduce((m, p) => Math.max(m, getSig(p)), 0);
  const arMaxSig = points.reduce((m, p) => (p.in_arkansas ? Math.max(m, getSig(p)) : m), 0);
  if (maxVal < (isThunder ? 15 : isTornado ? 2 : 5) && maxSig < 1) return null;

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
  const pSig = points.map(getSig);
  const nPts = points.length;

  // 1. C1 compact-support local Modified Shepard KNN (K=7 nearest stations, smooth zero-slope taper at d=R_8)
  //    Prevents 40+ distant Arkansas cities from outvoting border 0% stations and wrapping fake contours behind them!
  const gw = 136;
  const gh = 108;
  const grid = new Float32Array(gw * gh);
  const sigGrid = new Float32Array(gw * gh);
  const kNN = 7;
  const useLocal = nPts > kNN;
  const topD2 = new Float64Array(kNN + 1);
  const topIdx = new Int32Array(kNN + 1);
  for (let gy = 0; gy < gh; gy++) {
    const lat = mercYToLat(mercNorth - ((gy + 0.5) / gh) * mercSpan);
    for (let gx = 0; gx < gw; gx++) {
      const lon = minLon + ((gx + 0.5) / gw) * (maxLon - minLon);
      let wSum = 0;
      let vSum = 0;
      let iSum = 0;
      if (useLocal) {
        topD2.fill(Infinity);
        for (let i = 0; i < nPts; i++) {
          const dLat = lat - pLat[i];
          const dLon = (lon - pLon[i]) * cosLat;
          const d2 = dLat * dLat + dLon * dLon;
          if (d2 < topD2[kNN]) {
            let pos = kNN;
            while (pos > 0 && d2 < topD2[pos - 1]) {
              topD2[pos] = topD2[pos - 1];
              topIdx[pos] = topIdx[pos - 1];
              pos--;
            }
            topD2[pos] = d2;
            topIdx[pos] = i;
          }
        }
        const rCut = Math.max(Math.sqrt(topD2[kNN]), 1e-6);
        for (let j = 0; j < kNN; j++) {
          const d2 = topD2[j];
          const idx = topIdx[j];
          const tTap = Math.max(0, 1 - Math.sqrt(d2) / rCut);
          const w = (tTap * tTap) / Math.pow(d2 + 0.030, 1.75);
          wSum += w;
          vSum += w * pVal[idx];
          iSum += w * pSig[idx];
        }
        grid[gy * gw + gx] = wSum > 1e-12 ? vSum / wSum : pVal[topIdx[0]];
        sigGrid[gy * gw + gx] = wSum > 1e-12 ? iSum / wSum : pSig[topIdx[0]];
      } else {
        for (let i = 0; i < nPts; i++) {
          const dLat = lat - pLat[i];
          const dLon = (lon - pLon[i]) * cosLat;
          const d2 = dLat * dLat + dLon * dLon;
          const w = 1 / Math.pow(d2 + 0.030, 1.75);
          wSum += w;
          vSum += w * pVal[i];
          iSum += w * pSig[i];
        }
        grid[gy * gw + gx] = wSum > 0 ? vSum / wSum : 0;
        sigGrid[gy * gw + gx] = wSum > 0 ? iSum / wSum : 0;
      }
    }
  }

  // 2. Translucent filled probability area polygons covering all rural & urban counties continuously edge-to-edge
  //    Uses exact cell-center bilinear indexing so fill aligns pixel-for-pixel with marching-squares contours!
  const W = 960;
  const H = 760;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const img = ctx.createImageData(W, H);
  const pxData = img.data;
  const minFill = isThunder ? 12.5 : isTornado ? 1.4 : 2.5;
  for (let y = 0; y < H; y++) {
    const fy = Math.max(0, Math.min(gh - 1.001, ((y + 0.5) / H) * gh - 0.5));
    const y0 = Math.floor(fy);
    const dy = fy - y0;
    const r0 = y0 * gw;
    const r1 = (y0 + 1) * gw;
    for (let x = 0; x < W; x++) {
      const fx = Math.max(0, Math.min(gw - 1.001, ((x + 0.5) / W) * gw - 0.5));
      const x0 = Math.floor(fx);
      const dx = fx - x0;
      const v =
        (grid[r0 + x0] * (1 - dx) + grid[r0 + x0 + 1] * dx) * (1 - dy) +
        (grid[r1 + x0] * (1 - dx) + grid[r1 + x0 + 1] * dx) * dy;
      if (v < minFill) continue;
      const [cr, cg, cb, ca] = isThunder ? thunderProbRgb(v) : severeProbRgb(v, isTornado);
      const idx = (y * W + x) * 4;
      pxData[idx] = cr;
      pxData[idx + 1] = cg;
      pxData[idx + 2] = cb;
      pxData[idx + 3] = ca;
    }
  }
  ctx.putImageData(img, 0, 0);

  // 3. Crisp marching-squares contour outlines aligned 1-to-1 with legend bands (including saddle cells!)
  const levels: [number, number, string, string, number][] = isThunder
    ? [
        [12.5, 32.5, 'Heeler 15–30%', '#7dd3fc', 1.9],
        [32.5, 57.5, 'Heeler 35–55%', '#0ea5e9', 2.2],
        [57.5, 999.0, 'Heeler 60%+', '#38bdf8', 2.6],
      ]
    : isTornado
    ? [
        [1.4, 3.5, 'Heeler 2%', '#67e8f9', 1.8],
        [3.5, 7.5, 'Heeler 5%', '#06b6d4', 2.1],
        [7.5, 17.5, 'Heeler 10–15%', '#3b82f6', 2.3],
        [17.5, 32.5, 'Heeler 20–30%', '#818cf8', 2.6],
        [32.5, 47.5, 'Heeler 35–45%', '#a855f7', 2.8],
        [47.5, 62.5, 'Heeler 50–60%', '#d946ef', 3.0],
        [62.5, 999.0, 'Heeler 65%+', '#f0abfc', 3.2],
      ]
    : [
        [2.5, 7.5, 'Heeler 5%', '#22d3ee', 2.0],
        [7.5, 17.5, 'Heeler 10–15%', '#3b82f6', 2.3],
        [17.5, 32.5, 'Heeler 20–30%', '#818cf8', 2.6],
        [32.5, 47.5, 'Heeler 35–45%', '#a855f7', 2.8],
        [47.5, 62.5, 'Heeler 50–60%', '#d946ef', 3.0],
        [62.5, 999.0, 'Heeler 65%+', '#f0abfc', 3.2],
      ];

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const bandEntries: { tag: string; strokeHex: string; candidates: [number, number][] }[] = [];
  for (const [lvl, nextLvl, tag, strokeHex, lw] of levels) {
    if (maxVal < lvl) continue;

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
          }
          if (seg.length >= 4) {
            ctx.moveTo(seg[2][0], seg[2][1]);
            ctx.lineTo(seg[3][0], seg[3][1]);
          }
        }
      }
      ctx.stroke();
    };

    ctx.strokeStyle = 'rgba(15, 23, 42, 0.80)';
    ctx.lineWidth = lw + 1.8;
    traceContours();

    ctx.strokeStyle = strokeHex;
    ctx.lineWidth = lw;
    traceContours();

    // Collect clean Arkansas cells in this probability band (expanded to border counties)
    const bandCandidates: [number, number][] = [];
    for (let gy = 0; gy < gh; gy += 2) {
      const lat = mercYToLat(mercNorth - ((gy + 0.5) / gh) * mercSpan);
      if (lat < 33.05 || lat > 36.45) continue;
      for (let gx = 0; gx < gw; gx += 2) {
        const lon = minLon + ((gx + 0.5) / gw) * (maxLon - minLon);
        if (lon < -94.55 || lon > -89.75) continue;
        const v = grid[gy * gw + gx];
        if (v >= lvl && v < nextLvl) {
          bandCandidates.push([lat, lon]);
        }
      }
    }
    if (bandCandidates.length >= 4) {
      bandEntries.push({ tag, strokeHex, candidates: bandCandidates });
    }
  }
  ctx.restore();

  // 4. Heeler Significant Severe Intensity rendered as crisp cool ice-cyan diagonal hatching (///)
  //    clipped strictly inside the Heeler Sig zone (and cross-hatched XXX for High Sig >= 2).
  //    Uses interior texture ONLY (zero competing border line, zero pink clash with NWS Tier 3!).
  let sigUrl: string | null = null;
  let sigPillEntry: {
    tag: string;
    strokeHex: string;
    candidates: [number, number][];
    perimeterCandidates: [number, number][];
    contourBox: PixelBox | null;
  } | null = null;
  if (maxSig >= 1) {
    const sigCanvas = document.createElement('canvas');
    sigCanvas.width = W;
    sigCanvas.height = H;
    const sctx = sigCanvas.getContext('2d');
    const lvl = 0.55;
    const strokeHex = '#bae6fd';
    const tag = arMaxSig >= 2 ? 'Heeler High Sig' : 'Heeler Sig';
    let drewAnySig = false;

    if (sctx) {
      const sImg = sctx.createImageData(W, H);
      const sData = sImg.data;
      const period = 16;
      const halfP = period * 0.5;
      for (let y = 0; y < H; y++) {
        const fy = Math.max(0, Math.min(gh - 1.001, ((y + 0.5) / H) * gh - 0.5));
        const y0 = Math.floor(fy);
        const dy = fy - y0;
        const r0 = y0 * gw;
        const r1 = (y0 + 1) * gw;
        for (let x = 0; x < W; x++) {
          const fx = Math.max(0, Math.min(gw - 1.001, ((x + 0.5) / W) * gw - 0.5));
          const x0 = Math.floor(fx);
          const dx = fx - x0;
          const v =
            (sigGrid[r0 + x0] * (1 - dx) + sigGrid[r0 + x0 + 1] * dx) * (1 - dy) +
            (sigGrid[r1 + x0] * (1 - dx) + sigGrid[r1 + x0 + 1] * dx) * dy;
          if (v < 0.48) continue;
          const mask = Math.max(0, Math.min(1, (v - 0.48) / 0.14));
          if (mask <= 0.01) continue;
          drewAnySig = true;

          // Primary 45° diagonal hatch (///) — crisp anti-aliased cool ice-cyan stripe with subtle dark halo
          const d1 = Math.abs(((x + y) % period) - halfP);
          let stripe = Math.max(0, Math.min(1, (1.85 - d1) / 0.85));
          let halo = Math.max(0, Math.min(1, (2.95 - d1) / 1.0)) * (1 - stripe);

          // High Sig (>= 1.45) adds perpendicular cross-hatch (\\\) for instant tier distinction
          if (v > 1.38) {
            const m2 = Math.max(0, Math.min(1, (v - 1.38) / 0.14));
            const mod2 = ((x - y) % period + period) % period;
            const d2 = Math.abs(mod2 - halfP);
            const s2 = Math.max(0, Math.min(1, (1.75 - d2) / 0.85)) * m2;
            const h2 = Math.max(0, Math.min(1, (2.85 - d2) / 1.0)) * m2 * (1 - s2);
            stripe = Math.max(stripe, s2);
            halo = Math.max(halo, h2) * (1 - stripe);
          }

          // Subtle interior ice-white tint between stripes so the hatched boundary reads cleanly without a line
          const idx = (y * W + x) * 4;
          if (stripe > 0.02) {
            sData[idx] = 205;
            sData[idx + 1] = 238;
            sData[idx + 2] = 255;
            sData[idx + 3] = Math.round(mask * (22 + 178 * stripe));
          } else if (halo > 0.02) {
            sData[idx] = 12;
            sData[idx + 1] = 20;
            sData[idx + 2] = 36;
            sData[idx + 3] = Math.round(mask * (18 + 68 * halo));
          } else {
            sData[idx] = 186;
            sData[idx + 1] = 230;
            sData[idx + 2] = 253;
            sData[idx + 3] = Math.round(mask * 22);
          }
        }
      }
      if (drewAnySig) {
        sctx.putImageData(sImg, 0, 0);
        sigUrl = sigCanvas.toDataURL('image/png');
      }
    }

    const sigCandidates: [number, number][] = [];
    let minPx = Infinity;
    let maxPx = -Infinity;
    let minPy = Infinity;
    let maxPy = -Infinity;
    for (let gy = 0; gy < gh; gy += 2) {
      const lat = mercYToLat(mercNorth - ((gy + 0.5) / gh) * mercSpan);
      if (lat < 33.05 || lat > 36.45) continue;
      for (let gx = 0; gx < gw; gx += 2) {
        const lon = minLon + ((gx + 0.5) / gw) * (maxLon - minLon);
        if (lon < -94.55 || lon > -89.75) continue;
        if (sigGrid[gy * gw + gx] >= lvl) {
          sigCandidates.push([lat, lon]);
          const pt = map.latLngToContainerPoint([lat, lon]);
          if (pt.x < minPx) minPx = pt.x;
          if (pt.x > maxPx) maxPx = pt.x;
          if (pt.y < minPy) minPy = pt.y;
          if (pt.y > maxPy) maxPy = pt.y;
        }
      }
    }
    if (sigCandidates.length >= 4 && Number.isFinite(minPx)) {
      const contourBox: PixelBox = { x0: minPx, y0: minPy, x1: maxPx, y1: maxPy };
      // Also generate outer-rim offsets just outside small contours so the pill never buries its own pink ring!
      const cx = 0.5 * (minPx + maxPx);
      const cy = 0.5 * (minPy + maxPy);
      const perimeterOffsets: [number, number][] = [
        [cx, minPy - 18],
        [cx, maxPy + 18],
        [maxPx + 42, cy],
        [minPx - 42, cy],
        [cx + 30, minPy - 18],
        [cx - 30, maxPy + 18],
      ];
      const perimeterCandidates: [number, number][] = perimeterOffsets.map(([px, py]) => {
        const ll = map.containerPointToLatLng([px, py]);
        return [ll.lat, ll.lng];
      });
      sigPillEntry = { tag, strokeHex, candidates: sigCandidates, perimeterCandidates, contourBox };
    }
  }

  // Keep map uncluttered: show at most 2 Heeler probability pills (outermost band + peak risk core) + 1 Sig pill
  const selectedBands =
    bandEntries.length <= 2
      ? bandEntries
      : [bandEntries[0], bandEntries[bandEntries.length - 1]];

  const pills: FloatingMapPill[] = [];
  for (const band of selectedBands) {
    const placed = pickCleanArkansasAnchor(map, band.candidates, usedBoxes, band.tag);
    if (placed) {
      usedBoxes.push(placed.box);
      pills.push({ lat: placed.anchor[0], lon: placed.anchor[1], tag: band.tag, accentHex: band.strokeHex });
    }
  }
  if (sigPillEntry && sigPillEntry.contourBox) {
    const isNarrow = map.getSize().x < 460;
    const pSz = estimatePillSizePx(sigPillEntry.tag, isNarrow);
    const cw = sigPillEntry.contourBox.x1 - sigPillEntry.contourBox.x0;
    const ch = sigPillEntry.contourBox.y1 - sigPillEntry.contourBox.y0;
    const contourIsSmall = cw < pSz.halfW * 2.6 || ch < pSz.halfH * 3.0;
    const placed = contourIsSmall
      ? pickCleanArkansasAnchor(map, sigPillEntry.perimeterCandidates, usedBoxes, sigPillEntry.tag, sigPillEntry.contourBox)
      : pickCleanArkansasAnchor(map, sigPillEntry.candidates, usedBoxes, sigPillEntry.tag);
    if (placed) {
      usedBoxes.push(placed.box);
      pills.push({
        lat: placed.anchor[0],
        lon: placed.anchor[1],
        tag: sigPillEntry.tag,
        accentHex: sigPillEntry.strokeHex,
        hatched: true,
      });
    }
  }

  return { url: canvas.toDataURL('image/png'), sigUrl, pills };
}

function spcLevelMeta(cat: string): { rank: number; short: string; label: string; color: string; badgeCls: string } {
  switch ((cat || '').toUpperCase()) {
    case 'HIGH':
      return { rank: 6, short: '5/5 High', label: 'Level 5/5 — High', color: '#d946ef', badgeCls: 'bg-fuchsia-500/20 text-fuchsia-700 dark:text-fuchsia-300 border-fuchsia-500/40' };
    case 'MDT':
      return { rank: 5, short: '4/5 Moderate', label: 'Level 4/5 — Moderate', color: '#ef4444', badgeCls: 'bg-rose-500/20 text-rose-700 dark:text-rose-300 border-rose-500/40' };
    case 'ENH':
      return { rank: 4, short: '3/5 Enhanced', label: 'Level 3/5 — Enhanced', color: '#f97316', badgeCls: 'bg-orange-500/20 text-orange-700 dark:text-orange-300 border-orange-500/40' };
    case 'SLGT':
      return { rank: 3, short: '2/5 Slight', label: 'Level 2/5 — Slight', color: '#eab308', badgeCls: 'bg-amber-500/20 text-amber-800 dark:text-amber-300 border-amber-500/40' };
    case 'MRGL':
      return { rank: 2, short: '1/5 Marginal', label: 'Level 1/5 — Marginal', color: '#22c55e', badgeCls: 'bg-emerald-500/20 text-emerald-700 dark:text-emerald-300 border-emerald-500/40' };
    case 'TSTM':
      return { rank: 1, short: 'General Thunder', label: 'General Thunderstorms', color: '#4ade80', badgeCls: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35' };
    default:
      return { rank: 0, short: '0/5 None', label: 'Level 0/5 — None', color: '#64748b', badgeCls: 'bg-slate-500/15 text-slate-600 dark:text-slate-300 border-slate-500/30' };
  }
}

function intensityLabel(level: number, sig = 0, hazard?: 'tornado' | 'wind' | 'hail' | 'combined'): string {
  const sigTag =
    hazard === 'tornado'
      ? 'EF2+ Potential'
      : hazard === 'wind'
      ? '75+ mph Potential'
      : hazard === 'hail'
      ? '2"+ Hail Potential'
      : 'Stronger Storms Potential';
  const base =
    level >= 5
      ? '5/5 — High'
      : level === 4
      ? '4/5 — Moderate'
      : level === 3
      ? '3/5 — Enhanced'
      : level === 2
      ? '2/5 — Slight'
      : level === 1
      ? '1/5 — Marginal'
      : '0/5 — None';
  if (sig >= 2) return `${base} · Heeler High Sig (${sigTag})`;
  if (sig >= 1) return `${base} · Heeler Sig (${sigTag})`;
  return base;
}

function heelerLevelTextCls(level: number): string {
  if (level >= 5) return 'text-fuchsia-600 dark:text-fuchsia-300';
  if (level === 4) return 'text-rose-600 dark:text-rose-400';
  if (level === 3) return 'text-orange-600 dark:text-orange-400';
  if (level === 2) return 'text-amber-700 dark:text-amber-300';
  if (level === 1) return 'text-emerald-700 dark:text-emerald-400';
  return 'text-slate-500 dark:text-slate-400';
}

function renderSevereHazard(
  map: L.Map,
  points: SeverePoint[],
  hazard: 'tornado' | 'wind' | 'hail' | 'combined' | 'thunder',
  spcLayer: any,
  compareMode: SevereCompareMode,
  mds: MesoscaleDiscussion[],
  refs: RefsSevereSummary | null | undefined,
  showRefs: boolean,
  grp: L.LayerGroup
) {
  const isThunder = hazard === 'thunder';
  const contourHazard: 'tornado' | 'wind' | 'hail' | 'thunder' = hazard === 'combined' ? 'wind' : hazard;
  const overlayBounds: L.LatLngBoundsExpression = [
    [SEVERE_DOMAIN_BOUNDS.minLat, SEVERE_DOMAIN_BOUNDS.minLon],
    [SEVERE_DOMAIN_BOUNDS.maxLat, SEVERE_DOMAIN_BOUNDS.maxLon],
  ];
  const showHeeler = compareMode !== 'spc';
  const showSpc = compareMode !== 'heeler';
  const isSplit = compareMode === 'split';
  const isNarrow = map.getSize().x < 460;
  const sharedBoxes: PixelBox[] = [];

  // 1. Continuous Heeler cool-spectrum probability polygons + cool diagonal hatching (Heeler Sig) on heelerPane!
  const hazardOverlay = showHeeler
    ? buildDay13HazardContourUrl(map, points, contourHazard, sharedBoxes)
    : null;
  if (hazardOverlay) {
    L.imageOverlay(hazardOverlay.url, overlayBounds, {
      pane: 'heelerPane',
      opacity: 0.94,
      interactive: false,
    }).addTo(grp);
    if (hazardOverlay.sigUrl) {
      L.imageOverlay(hazardOverlay.sigUrl, overlayBounds, {
        pane: 'heelerPane',
        opacity: 0.96,
        interactive: false,
      }).addTo(grp);
    }
  }

  // 2. Optional native 3 km NOAA REFS storm-scale supercell rotation swath overlay (off by default to prevent clutter)
  if (!isThunder && showRefs && showHeeler && refs?.overlay_url) {
    L.imageOverlay(resolveApiUrl(refs.overlay_url), refs.bounds as L.LatLngBoundsExpression, {
      pane: 'heelerPane',
      opacity: 0.60,
      interactive: false,
    }).addTo(grp);
  }

  // 3. Official NOAA SPC polygon overlay on spcPane + spcBorderPane (clipped RIGHT in Split Slider)
  //    - Full authentic NOAA SPC shading in 'spc' & 'split' modes
  //    - Zero-interior-fill inward-only colored edge ribbon + dashed border in 'overlay' mode (ZERO color mud!)
  if (showSpc && spcLayer?.features?.length) {
    renderOfficialSpcPolygons(
      map,
      spcLayer,
      compareMode === 'spc' || isSplit,
      sharedBoxes,
      grp,
      hazard === 'tornado',
      isThunder,
      hazard === 'hail'
    );
  }

  // 4. Crisp Retina DOM "Heeler X%" pills on heelerPillPane (clipped LEFT in Split Slider)
  if (hazardOverlay) {
    for (const pill of hazardOverlay.pills) {
      addRetinaModelPill(pill, grp, 'heelerPillPane', isNarrow);
    }
  }

  // 5. Render active SPC Mesoscale Discussion (MD) polygons when present for Arkansas
  const alertRenderer = getAlertSvgRenderer(map);
  const pinRenderer = getPinSvgRenderer(map);
  for (const md of mds) {
    if (!md.geometry) continue;
    const mdLayer = L.geoJSON(
      { type: 'Feature', properties: { title: md.title }, geometry: md.geometry } as any,
      {
        pane: 'alertPane',
        renderer: alertRenderer,
        style: {
          color: '#c084fc',
          weight: 2.2,
          dashArray: '6 4',
          fillColor: '#a855f7',
          fillOpacity: 0.12,
        },
      } as L.GeoJSONOptions
    );
    mdLayer.bindTooltip(
      `<div class="space-y-0.5"><div class="font-bold text-purple-300">${escapeHtml(md.title)}</div><div class="text-[11px] text-slate-200">${escapeHtml(md.concerning)}</div>${md.watch_probability ? `<div class="text-[11px] text-amber-300 font-semibold">Watch Prob: ${escapeHtml(md.watch_probability)}</div>` : ''}</div>`,
      { className: 'heeler-tooltip', sticky: true }
    );
    mdLayer.addTo(grp);
  }

  // 6. Clean uniform neutral hover/tap city markers (14 well-spaced statewide hubs — zero competing dot colors!)
  const spcFeats = spcLayer?.features?.length
    ? normalizeSpcFeatures(spcLayer, hazard === 'tornado', isThunder, hazard === 'hail')
    : [];
  const hazardName =
    hazard === 'thunder'
      ? 'Thunder'
      : hazard === 'tornado'
      ? 'Tornado'
      : hazard === 'wind'
      ? 'Wind'
      : hazard === 'hail'
      ? 'Hail'
      : 'Severe';
  const arPins = points.filter(
    (pt) => pt.in_arkansas && EXTENDED_CITY_SAMPLE_IDS.has(pt.id)
  );
  for (const p of arPins) {
    const thunderPct = p.thunder_prob_pct ?? 0;
    const thunderTier = thunderTierLabel(thunderPct, p.thunder_tier);
    const prob =
      contourHazard === 'thunder'
        ? thunderPct
        : contourHazard === 'tornado'
        ? p.tornado_prob_pct
        : contourHazard === 'wind'
        ? p.wind_prob_pct
        : p.hail_prob_pct;
    const intensity =
      contourHazard === 'thunder'
        ? 0
        : contourHazard === 'tornado'
        ? p.tornado_intensity
        : contourHazard === 'wind'
        ? p.wind_intensity
        : p.hail_intensity;
    const sigTier =
      contourHazard === 'thunder'
        ? 0
        : contourHazard === 'tornado'
        ? p.tornado_sig ?? 0
        : contourHazard === 'wind'
        ? p.wind_sig ?? 0
        : p.hail_sig ?? 0;
    const spcMeta = spcLevelMeta(p.spc_category);
    let citySpcProb = 0;
    let citySpcCig = 0;
    for (const f of spcFeats) {
      if (!pointInPolygons(p.lon, p.lat, f.polygons)) continue;
      if (f.isIntensity) {
        citySpcCig = Math.max(citySpcCig, f.cigTier ?? 1);
      } else {
        citySpcProb = Math.max(citySpcProb, f.dn);
      }
    }
    const hasSpcSignal = isThunder
      ? spcMeta.rank >= 1
      : hazard === 'combined'
      ? citySpcProb > 0 || spcMeta.rank >= 2
      : citySpcProb > 0;
    const hasActiveSignal = (showHeeler && prob > 0) || (showSpc && hasSpcSignal);

    const marker = L.circleMarker([p.lat, p.lon], {
      pane: 'pinPane',
      renderer: pinRenderer,
      radius: hasActiveSignal ? 3.5 : 2.8,
      color: '#ffffff',
      weight: hasActiveSignal ? 1.6 : 1.1,
      fillColor: '#0f172a',
      fillOpacity: hasActiveSignal ? 0.94 : 0.72,
    });

    const refsLine =
      !isThunder && p.refs_uh25_pct != null
        ? `<div class="text-cyan-300">Storm-Scale Rotation Risk: ${Math.round(Number(p.refs_uh25_pct) || 0)}% · Heavy Storm Cores: ${Math.round(Number(p.refs_maxref50_pct) || 0)}%</div>`
        : '';

    const onsetQuantiles =
      p.arrival_t10 && p.arrival_t90 && p.arrival_t10 !== p.arrival_t90
        ? ` <span class="text-[10px] text-cyan-300">[${escapeHtml(p.arrival_t10)}–${escapeHtml(p.arrival_t90)}]</span>`
        : '';
    const winStr = p.arrival_time
      ? `${escapeHtml(p.arrival_time)}${onsetQuantiles} – ${escapeHtml(p.end_time ?? 'TBD')}`
      : 'None projected';
    const capeLine =
      p.peak_cape_jkg > 0 || p.peak_gust_mph > 0
        ? `<div class="text-slate-400">Storm Fuel (CAPE): ${Math.round(Number(p.peak_cape_jkg) || 0)} · Gusts: ${Math.round(Number(p.peak_gust_mph) || 0)} mph</div>`
        : '';
    const spcLine =
      isThunder
        ? `<div>Official NWS SPC: <strong style="color:${spcMeta.color}">${spcMeta.label}</strong></div>`
        : hazard === 'combined'
        ? `<div>Official NWS SPC: <strong style="color:${spcMeta.color}">${spcMeta.label}</strong>${
            citySpcProb > 0
              ? ` <span class="font-mono text-slate-300">(${citySpcProb}%${citySpcCig > 0 ? ` · CIG${citySpcCig}` : ''})</span>`
              : ''
          }</div>`
        : citySpcProb > 0
        ? `<div>Official NWS SPC ${hazardName}: <strong style="color:${spcTierStyle(citySpcProb, hazard === 'tornado').hex}">${citySpcProb}%${citySpcCig > 0 ? ` (CIG${citySpcCig})` : ''}</strong></div>`
        : `<div>Official NWS SPC ${hazardName}: <strong class="text-slate-400">0%</strong>${
            spcMeta.rank >= 1
              ? ` <span class="text-slate-400 text-[10.5px]">(Overall: ${escapeHtml(spcMeta.label)})</span>`
              : ''
          }</div>`;
    const heelerLine = isThunder
      ? `<div>Heeler Thunder: <strong class="font-mono text-sky-300">${Math.round(Number(thunderPct) || 0)}%</strong> (${escapeHtml(thunderTier === 'None' ? 'No Thunderstorms' : `${thunderTier} Thunderstorms`)})</div>`
      : `<div>Heeler Model: <strong class="font-mono text-cyan-300">${Math.round(Number(prob) || 0)}%</strong> (Level ${escapeHtml(intensityLabel(intensity, sigTier, hazard))})</div>`;
    const extraThunderLine =
      !isThunder && thunderPct >= 15
        ? `<div class="text-sky-300">Heeler Thunder: <strong class="font-mono">${Math.round(Number(thunderPct) || 0)}%</strong> (${escapeHtml(thunderTier)})</div>`
        : '';

    marker.bindTooltip(
      `<div class="space-y-0.5">
        <div class="font-bold text-white">${escapeHtml(p.name)}, ${escapeHtml(p.state)}</div>
        ${heelerLine}
        ${extraThunderLine}
        ${spcLine}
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

// Synced 1-to-1 with the 12 `major: true` cities in ArkansasBaseMap.tsx (zero unlabeled orphan dots!)
const EXTENDED_CITY_SAMPLE_IDS = new Set([
  'little-rock-ar',
  'fayetteville-ar',
  'fort-smith-ar',
  'jonesboro-ar',
  'beebe-ar',
  'hot-springs-ar',
  'pine-bluff-ar',
  'russellville-ar',
  'harrison-ar',
  'monticello-ar',
  'el-dorado-ar',
  'texarkana-ar',
]);

const EXT_CONTOUR_BOUNDS = {
  minLat: 30.8,
  maxLat: 38.8,
  minLon: -97.6,
  maxLon: -86.8,
};

// Renders a single model's translucent, see-through Web-Mercator contour polygon + crisp outline
// in its own signature hue so multiple toggled models remain legible right through each other.
function buildExtendedModelContourUrl(
  map: L.Map,
  points: SevereExtendedPoint[],
  model: ExtendedModelLayerKey,
  usedBoxes: PixelBox[],
  maxPillsForModel: number
): { url: string; pills: FloatingMapPill[] } | null {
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

  // 1. C1 compact-support local Modified Shepard KNN (K=7 nearest stations, smooth zero-slope taper at d=R_8)
  //    Eliminates distant-point wrap-around holes outside the border buffer while staying crease-free!
  const gw = 124;
  const gh = 98;
  const grid = new Float32Array(gw * gh);
  const kNN = 7;
  const useLocal = nPts > kNN;
  const topD2 = new Float64Array(kNN + 1);
  const topIdx = new Int32Array(kNN + 1);
  for (let gy = 0; gy < gh; gy++) {
    const lat = mercYToLat(mercNorth - ((gy + 0.5) / gh) * mercSpan);
    for (let gx = 0; gx < gw; gx++) {
      const lon = minLon + ((gx + 0.5) / gw) * (maxLon - minLon);
      let wSum = 0;
      let vSum = 0;
      if (useLocal) {
        topD2.fill(Infinity);
        for (let i = 0; i < nPts; i++) {
          const dLat = lat - pLat[i];
          const dLon = (lon - pLon[i]) * cosLat;
          const d2 = dLat * dLat + dLon * dLon;
          if (d2 < topD2[kNN]) {
            let pos = kNN;
            while (pos > 0 && d2 < topD2[pos - 1]) {
              topD2[pos] = topD2[pos - 1];
              topIdx[pos] = topIdx[pos - 1];
              pos--;
            }
            topD2[pos] = d2;
            topIdx[pos] = i;
          }
        }
        const rCut = Math.max(Math.sqrt(topD2[kNN]), 1e-6);
        for (let j = 0; j < kNN; j++) {
          const d2 = topD2[j];
          const idx = topIdx[j];
          const tTap = Math.max(0, 1 - Math.sqrt(d2) / rCut);
          const w = (tTap * tTap) / Math.pow(d2 + 0.024, 1.75);
          wSum += w;
          vSum += w * pVal[idx];
        }
        grid[gy * gw + gx] = wSum > 1e-12 ? vSum / wSum : pVal[topIdx[0]];
      } else {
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
  }

  // 2. Translucent see-through fill bands with cell-center bilinear alignment
  const W = 640;
  const H = 510;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const img = ctx.createImageData(W, H);
  const pxData = img.data;
  for (let y = 0; y < H; y++) {
    const fy = Math.max(0, Math.min(gh - 1.001, ((y + 0.5) / H) * gh - 0.5));
    const y0 = Math.floor(fy);
    const dy = fy - y0;
    const r0 = y0 * gw;
    const r1 = (y0 + 1) * gw;
    for (let x = 0; x < W; x++) {
      const fx = Math.max(0, Math.min(gw - 1.001, ((x + 0.5) / W) * gw - 0.5));
      const x0 = Math.floor(fx);
      const dx = fx - x0;
      const v =
        (grid[r0 + x0] * (1 - dx) + grid[r0 + x0 + 1] * dx) * (1 - dy) +
        (grid[r1 + x0] * (1 - dx) + grid[r1 + x0 + 1] * dx) * dy;
      if (v < 2.5) continue;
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

  // 3. Crisp marching-squares polygon contour outlines + capped pixel-collision-free Retina pills
  const levels: [number, number, string, number][] = [
    [2.5, 7.5, `${style.shortTag} 5%`, 2.2],
    [7.5, 13.0, `${style.shortTag} 10%`, 2.6],
    [13.0, 22.0, `${style.shortTag} 15%`, 3.0],
    [22.0, 999.0, `${style.shortTag} 25%`, 3.2],
  ];

  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';

  const bandEntries: { tag: string; candidates: [number, number][] }[] = [];
  for (const [lvl, nextLvl, tag, lw] of levels) {
    if (maxVal < lvl) continue;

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
          }
          if (seg.length >= 4) {
            ctx.moveTo(seg[2][0], seg[2][1]);
            ctx.lineTo(seg[3][0], seg[3][1]);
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

    const bandCandidates: [number, number][] = [];
    for (let gy = 0; gy < gh; gy += 2) {
      const lat = mercYToLat(mercNorth - ((gy + 0.5) / gh) * mercSpan);
      if (lat < 33.05 || lat > 36.45) continue;
      for (let gx = 0; gx < gw; gx += 2) {
        const lon = minLon + ((gx + 0.5) / gw) * (maxLon - minLon);
        if (lon < -94.55 || lon > -89.75) continue;
        const v = grid[gy * gw + gx];
        if (v >= lvl && v < nextLvl) {
          bandCandidates.push([lat, lon]);
        }
      }
    }
    if (bandCandidates.length >= 4) {
      bandEntries.push({ tag, candidates: bandCandidates });
    }
  }
  ctx.restore();

  const chosen =
    bandEntries.length <= maxPillsForModel
      ? bandEntries
      : maxPillsForModel === 1
      ? [bandEntries[bandEntries.length - 1]]
      : [bandEntries[0], bandEntries[bandEntries.length - 1]];

  const pills: FloatingMapPill[] = [];
  for (const b of chosen) {
    const placed = pickCleanArkansasAnchor(map, b.candidates, usedBoxes, b.tag);
    if (placed) {
      usedBoxes.push(placed.box);
      pills.push({ lat: placed.anchor[0], lon: placed.anchor[1], tag: b.tag, accentHex: style.strokeHex });
    }
  }

  return { url: canvas.toDataURL('image/png'), pills };
}

function renderExtendedSevereLayer(
  map: L.Map,
  day: SevereExtendedDay,
  layers: ExtendedLayerVisibility,
  extSplitMode: boolean,
  showAllCities: boolean,
  grp: L.LayerGroup
) {
  const overlayBounds: L.LatLngBoundsExpression = [
    [EXT_CONTOUR_BOUNDS.minLat, EXT_CONTOUR_BOUNDS.minLon],
    [EXT_CONTOUR_BOUNDS.maxLat, EXT_CONTOUR_BOUNDS.maxLon],
  ];
  const isNarrow = map.getSize().x < 460;
  const sharedBoxes: PixelBox[] = [];

  // 1. Render enabled global model polygons on heelerPane (clipped LEFT in Split Slider)
  const modelOrder: ExtendedModelLayerKey[] = ['consensus', 'euro', 'gfs', 'gem'];
  const activeModelCount = modelOrder.filter((k) => layers[k]).length;
  const maxPillsPerModel = activeModelCount >= 2 ? 1 : 2;
  const extPills: FloatingMapPill[] = [];
  modelOrder.forEach((key) => {
    if (!layers[key]) return;
    const overlay = buildExtendedModelContourUrl(map, day.points, key, sharedBoxes, maxPillsPerModel);
    if (overlay) {
      L.imageOverlay(overlay.url, overlayBounds, {
        pane: 'heelerPane',
        opacity: 0.95,
        interactive: false,
      }).addTo(grp);
      extPills.push(...overlay.pills);
    }
  });

  // 2. Official NOAA SPC Day 4–8 Polygon Overlay on spcPane + spcBorderPane (clipped RIGHT in Split Slider)
  const anyHeelerModelOn = layers.consensus || layers.euro || layers.gfs || layers.gem;
  if (layers.spc && day.spc_geojson?.features?.length) {
    renderOfficialSpcPolygons(
      map,
      day.spc_geojson,
      !anyHeelerModelOn || extSplitMode,
      sharedBoxes,
      grp
    );
  }

  for (const pill of extPills) {
    addRetinaModelPill(pill, grp, 'heelerPillPane', isNarrow);
  }

  // 3. Clean uniform neutral city markers (hover/tap for exact model vs SPC numbers)
  const extPinRenderer = getPinSvgRenderer(map);
  const arPoints = day.points.filter(
    (pt: SevereExtendedPoint) =>
      pt.in_arkansas && (showAllCities || EXTENDED_CITY_SAMPLE_IDS.has(pt.id))
  );

  for (const p of arPoints) {
    let modelMax = 0;
    if (layers.consensus) modelMax = Math.max(modelMax, p.model_consensus_prob_pct ?? 0);
    if (layers.euro) modelMax = Math.max(modelMax, p.euro_prob_pct ?? 0);
    if (layers.gfs) modelMax = Math.max(modelMax, p.gfs_prob_pct ?? 0);
    if (layers.gem) modelMax = Math.max(modelMax, p.gem_prob_pct ?? 0);
    const inSpc = layers.spc && p.spc_prob_pct >= 15;
    const hasSignal = (anyHeelerModelOn && modelMax > 0) || inSpc;

    const marker = L.circleMarker([p.lat, p.lon], {
      pane: 'pinPane',
      renderer: extPinRenderer,
      radius: hasSignal ? 3.5 : 2.8,
      color: '#ffffff',
      weight: hasSignal ? 1.6 : 1.1,
      fillColor: '#0f172a',
      fillOpacity: hasSignal ? 0.94 : 0.72,
    });
    const dayOff = Math.round(Number(day.day_offset) || 0);
    const spcP = Math.round(Number(p.spc_prob_pct) || 0);
    const spcCityLabel =
      spcP >= 15
        ? `${spcP}% Severe`
        : day.spc_max_prob_pct >= 15
        ? 'Outside SPC risk area'
        : day.spc_status;
    const spcCityCls = spcP >= 15 ? 'text-amber-300' : 'text-slate-400';
    const combP = Math.round(Number(p.combined_prob_pct) || 0);
    const consP = Math.round(Number(p.model_consensus_prob_pct) || 0);
    const euroP = Math.round(Number(p.euro_prob_pct) || 0);
    const gfsP = Math.round(Number(p.gfs_prob_pct) || 0);
    const gemP = Math.round(Number(p.gem_prob_pct) || 0);
    const capeN = Math.round(Number(p.peak_cape_jkg) || 0);
    const dewN = Math.round(Number(p.peak_dewpoint_f) || 0);
    const gustN = Math.round(Number(p.peak_gust_mph) || 0);
    marker.bindTooltip(
      `<div class="space-y-0.5">
        <div class="font-bold text-white">${escapeHtml(p.name)}, ${escapeHtml(p.state)} · Day ${dayOff} (${escapeHtml(day.day_label)})</div>
        <div>Official SPC Day ${dayOff}: <strong class="${spcCityCls}">${escapeHtml(spcCityLabel)}</strong></div>
        <div>3-Center Combined: <strong class="font-mono text-amber-300">${combP}%</strong> (${escapeHtml(p.ingredients_level)})</div>
        <div class="text-cyan-300 font-mono text-[11px]">Cons: ${consP}% · Euro: ${euroP}% · GFS: ${gfsP}% · GEM: ${gemP}%</div>
        <div class="text-slate-300">Storm Fuel (CAPE): ${capeN} · Wind Shear: ${Math.round(Number(ktToMph(p.peak_shear_kt)) || 0)} mph · Dew Pt: ${dewN}°F</div>
        <div class="text-slate-400">Peak Gust: ${gustN} mph · Rain: ${(Number(p.precip_in) || 0).toFixed(2)}"${p.peak_window ? ` · Window: ${escapeHtml(p.peak_window)}` : ''}</div>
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
  const [compareMode, setCompareMode] = useState<SevereCompareMode>('overlay');
  const [showRefs, setShowRefs] = useState(false);
  const [selectedExtDayOffset, setSelectedExtDayOffset] = useState<number | null>(null);
  const [extSplitMode, setExtSplitMode] = useState(false);
  const [extLayers, setExtLayers] = useState<ExtendedLayerVisibility>({
    spc: true,
    consensus: true,
    euro: false,
    gfs: false,
    gem: false,
  });
  const toggleExtLayer = (key: keyof ExtendedLayerVisibility) => {
    setExtSplitMode(false);
    setExtLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };
  const [showAllExtCities, setShowAllExtCities] = useState(false);
  const isExtended = outlookDay === '4-8';
  const refs = data?.refs_3km ?? null;
  const isCompact = viewMode !== 'desktop';
  const mapHeight = viewMode === 'phone' ? 'h-[370px]' : viewMode === 'tablet' ? 'h-[450px]' : 'h-[500px]';
  const mapZoom = viewMode === 'phone' ? 6.1 : viewMode === 'tablet' ? 6.6 : 6.8;
  const effectiveDay = isExtended ? 4 : (data?.outlook_day ?? outlookDay);
  const activeMds = effectiveDay === 1 ? (data?.mesoscale_discussions ?? []) : [];
  const stormEnv = data?.storm_environment ?? null;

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

  const renderHazardLegend = (hazardKind: 'tornado' | 'wind' | 'hail' | 'combined') => {
    const isTornado = hazardKind === 'tornado';
    const isWind = hazardKind === 'wind';
    const isHail = hazardKind === 'hail';
    const spcItemsBoth = isTornado
      ? [
          { l: '2%', c: '#22c55e' },
          { l: '5%', c: '#d97706' },
          { l: '10%', c: '#facc15' },
          { l: '15%', c: '#ef4444' },
          { l: '30%', c: '#d946ef' },
          { l: '45%+', c: '#9333ea' },
        ]
      : isWind
      ? [
          { l: '5%', c: '#4ade80' },
          { l: '15%', c: '#facc15' },
          { l: '30%', c: '#f97316' },
          { l: '45%', c: '#ef4444' },
          { l: '60%', c: '#f43f5e' },
          { l: '75%', c: '#d946ef' },
          { l: '90%', c: '#9333ea' },
        ]
      : [
          { l: '5%', c: '#4ade80' },
          { l: '15%', c: '#facc15' },
          { l: '30%', c: '#f97316' },
          { l: '45%', c: '#ef4444' },
          { l: '60%', c: '#f43f5e' },
        ];
    const spcItemsSolo = isTornado
      ? [
          { l: '2% Marginal', c: '#22c55e' },
          { l: '5% Slight', c: '#d97706' },
          { l: '10% Enhanced', c: '#facc15' },
          { l: '15% Enh/Mod', c: '#ef4444' },
          { l: '30% Mod/High', c: '#d946ef' },
          { l: '45%+ High', c: '#9333ea' },
        ]
      : isWind
      ? [
          { l: '5% Marginal', c: '#4ade80' },
          { l: '15% Slight', c: '#facc15' },
          { l: '30% Enhanced', c: '#f97316' },
          { l: '45% Moderate', c: '#ef4444' },
          { l: '60% High', c: '#f43f5e' },
          { l: '75% Extreme', c: '#d946ef' },
          { l: '90% Extreme', c: '#9333ea' },
        ]
      : isHail
      ? [
          { l: '5% Marginal', c: '#4ade80' },
          { l: '15% Slight', c: '#facc15' },
          { l: '30% Enhanced', c: '#f97316' },
          { l: '45% Moderate', c: '#ef4444' },
          { l: '60% Max Hail', c: '#f43f5e' },
        ]
      : [
          { l: '5% Marginal', c: '#4ade80' },
          { l: '15% Slight', c: '#facc15' },
          { l: '30% Enhanced', c: '#f97316' },
          { l: '45% Moderate', c: '#ef4444' },
          { l: '60% High', c: '#f43f5e' },
        ];
    return (
      <div className="space-y-1.5 text-[11px]">
        {compareMode !== 'spc' && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="font-semibold text-slate-700 dark:text-slate-200">Heeler Model (Cool Blue–Purple Fill):</span>
            {(isTornado
              ? [
                  { l: '2%', c: '#67e8f9' },
                  { l: '5%', c: '#06b6d4' },
                  { l: '10–15%', c: '#3b82f6' },
                  { l: '20–30%', c: '#6366f1' },
                  { l: '35–45%', c: '#9333ea' },
                  { l: '50–60%', c: '#c026d3' },
                  { l: '65–90%', c: '#e879f9' },
                ]
              : isHail
              ? [
                  { l: '5%', c: '#06b6d4' },
                  { l: '10–15%', c: '#3b82f6' },
                  { l: '20–30%', c: '#6366f1' },
                  { l: '35–45%', c: '#9333ea' },
                  { l: '50–60%', c: '#c026d3' },
                ]
              : [
                  { l: '5%', c: '#06b6d4' },
                  { l: '10–15%', c: '#3b82f6' },
                  { l: '20–30%', c: '#6366f1' },
                  { l: '35–45%', c: '#9333ea' },
                  { l: '50–60%', c: '#c026d3' },
                  { l: '65–90%', c: '#e879f9' },
                ]
            ).map((x) => (
              <span key={x.l} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
                <span className="w-3 h-2.5 rounded-sm border border-white/40" style={{ background: x.c }} />
                <span className="font-mono">{x.l}</span>
              </span>
            ))}
          </div>
        )}
        {compareMode !== 'spc' && (
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-slate-600 dark:text-slate-300">
            <span
              className="w-5 h-3.5 rounded-sm border border-sky-200/80 inline-block shrink-0"
              style={{
                background:
                  'repeating-linear-gradient(-45deg, rgba(186,230,253,0.92) 0 2px, rgba(14,116,144,0.42) 2px 5.5px)',
              }}
            />
            <span>
              <strong className="text-sky-700 dark:text-sky-200">Hatched Area (Heeler Sig):</strong>{' '}
              {isTornado
                ? 'Heeler stronger-storm zone — higher chance of stronger EF2+ tornadoes.'
                : isWind
                ? 'Heeler stronger-storm zone — higher chance of 75+ mph damaging winds.'
                : isHail
                ? 'Heeler stronger-storm zone — higher chance of 2"+ hail.'
                : 'Heeler stronger-storm zone — higher chance of EF2+ tornadoes, 75+ mph wind, or 2"+ hail.'}
            </span>
          </div>
        )}
        {compareMode === 'overlay' && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-600 dark:text-slate-300">
            <span className="font-semibold text-slate-800 dark:text-white">
              Official NWS SPC {isTornado ? 'Tornado ' : isWind ? 'Wind ' : isHail ? 'Hail ' : ''}(Dashed Outline + Inner Edge Ribbon):
            </span>
            {spcItemsBoth.map((x) => (
              <span key={x.l} className="inline-flex items-center gap-1">
                <span className="w-4 h-0 border-t-2 border-dashed inline-block shrink-0" style={{ borderColor: x.c }} />
                <span className="font-mono">{x.l}</span>
              </span>
            ))}
          </div>
        )}
        {(compareMode === 'spc' || compareMode === 'split') && (
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="font-semibold text-slate-700 dark:text-slate-200">
              Official NWS SPC {isTornado ? 'Tornado ' : isWind ? 'Wind ' : isHail ? 'Hail ' : ''}{compareMode === 'split' ? '(Right Side of Slider):' : 'Risk:'}
            </span>
            {spcItemsSolo.map((x) => (
              <span key={x.l} className="inline-flex items-center gap-1 text-slate-600 dark:text-slate-300">
                <span className="w-3 h-2.5 rounded-sm border border-white/40" style={{ background: x.c }} />
                <span className="font-mono">{x.l}</span>
              </span>
            ))}
          </div>
        )}
        {compareMode !== 'heeler' && (
          <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-slate-600 dark:text-slate-300">
            <span className="inline-flex items-center gap-1 px-1.5 py-1 rounded bg-slate-900 border border-slate-700/80 shrink-0">
              <span className="w-3 h-0 border-t-2 border-dotted border-white inline-block" />
              <span className="w-3 h-0 border-t-2 border-dashed border-yellow-300 inline-block" />
              {!isHail && <span className="w-3 h-0 border-t-2 border-dashed border-pink-400 inline-block" />}
            </span>
            <span>
              <strong className="text-slate-800 dark:text-white">
                {isHail
                  ? 'NWS Stronger-Storm Intensity Tiers (1–2, Dashed + Inner Edge):'
                  : 'NWS Stronger-Storm Intensity Tiers (1–3, Dashed + Inner Edge):'}
              </strong>{' '}
              {isTornado
                ? 'White = Tier 1 (stronger EF2+ possible) · Yellow = Tier 2 (high-end EF2–EF3+) · Pink = Tier 3 (violent tornado potential).'
                : isWind
                ? 'White = Tier 1 (75+ mph gusts) · Yellow = Tier 2 (widespread 75–85+ mph) · Pink = Tier 3 (extreme derecho gusts).'
                : isHail
                ? 'White = Tier 1 (2"+ hail possible) · Yellow = Tier 2 (2.5"+ giant hail potential; NWS SPC hail caps at Tier 2).'
                : 'White = Tier 1 · Yellow = Tier 2 · Pink = Tier 3 higher-end severe storm intensity.'}
            </span>
          </div>
        )}
        <p className="text-[10.5px] text-slate-500 dark:text-slate-400">
          Percentages = chance of severe weather within 25 miles of any point (separate from storm intensity tiers).
        </p>
      </div>
    );
  };
  const legend = renderHazardLegend('combined');
  const windLegend = renderHazardLegend('wind');
  const hailLegend = renderHazardLegend('hail');
  const tornadoLegend = renderHazardLegend('tornado');
  const thunderLegend = (
    <div className="space-y-1.5 text-[11px]">
      {compareMode !== 'spc' && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="font-semibold text-slate-700 dark:text-slate-200">Heeler Thunder (Sky Fill):</span>
          {[
            { l: '15–30% Isolated', c: '#38bdf8' },
            { l: '35–55% Scattered', c: '#0ea5e9' },
            { l: '60%+ Widespread', c: '#0284c7' },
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
          <span className="font-semibold text-slate-800 dark:text-white">
            Official NWS SPC ({compareMode === 'overlay' ? 'Dashed Outline + Inner Edge' : compareMode === 'split' ? 'Right Side Shaded' : 'Shaded Outlook'}):
          </span>
          {[
            { l: 'TSTM', c: '#4ade80' },
            { l: '1/5 MRGL', c: '#22c55e' },
            { l: '2/5 SLGT', c: '#facc15' },
            { l: '3/5 ENH', c: '#f97316' },
            { l: '4/5 MDT', c: '#ef4444' },
            { l: '5/5 HIGH', c: '#d946ef' },
          ].map((x) => (
            <span key={x.l} className="inline-flex items-center gap-1">
              {compareMode === 'overlay' ? (
                <span className="w-4 h-0 border-t-2 border-dashed inline-block shrink-0" style={{ borderColor: x.c }} />
              ) : (
                <span className="w-3 h-2.5 rounded-sm border border-white/40 inline-block shrink-0" style={{ background: x.c }} />
              )}
              <span className="font-mono">{x.l}</span>
            </span>
          ))}
        </div>
      )}
      <p className="text-[10.5px] text-slate-500 dark:text-slate-400">
        Non-severe thunderstorm &amp; lightning chance within 25 miles (separate from Severe Levels 1/5–5/5).
      </p>
    </div>
  );
  const maxArThunderPct = (data?.points ?? []).reduce(
    (m, p) => (p.in_arkansas ? Math.max(m, p.thunder_prob_pct ?? 0) : m),
    0
  );
  const maxArThunderTier = thunderTierLabel(maxArThunderPct);
  const mapCompareSubtitle = (isDay3: boolean) =>
    compareMode === 'heeler'
      ? isDay3
        ? 'Showing Heeler 3-Center Independent Model Ensemble Only'
        : 'Showing Heeler Independent Model Ensemble Only'
      : compareMode === 'spc'
      ? 'Showing Official NOAA / NWS Storm Prediction Center Outlook Only'
      : compareMode === 'split'
      ? 'Drag ◀ ▶ slider to compare pure Heeler Model (left) vs Official NWS SPC (right)'
      : isDay3
      ? 'Shaded Area = Heeler 3-Center Model · Dashed Outline + Inner Edge = Official NWS SPC'
      : 'Shaded Area = Heeler Model · Dashed Outline + Inner Edge = Official NWS SPC';

  const splitConfigDay13 = {
    enabled: compareMode === 'split',
    leftLabel: 'Heeler Model',
    rightLabel: 'Official NWS SPC',
    leftAccent: '#38bdf8',
    rightAccent: '#facc15',
  };

  const renderMapStatusPill = (hazard: 'tornado' | 'wind' | 'hail' | 'thunder', spcLayer: any) => {
    const arPts = (data?.points ?? []).filter((p) => p.in_arkansas);
    if (hazard === 'thunder') {
      const thMax = arPts.reduce((m, p) => Math.max(m, p.thunder_prob_pct ?? 0), 0);
      const thTier = thunderTierLabel(thMax);
      const hlrTxt = thMax >= 15 ? `Heeler Thunder ${thMax}% (${thTier})` : 'Heeler Thunder 0%';
      const spcTxt = maxSpcMeta.rank >= 1 ? maxSpcMeta.short : 'None';
      const lbl =
        compareMode === 'heeler'
          ? `AR Max · ${hlrTxt}`
          : compareMode === 'spc'
          ? `AR Max · NWS ${spcTxt}`
          : compareMode === 'split'
          ? `AR Max · ${hlrTxt} | NWS ${spcTxt}`
          : `AR Max · ${hlrTxt} · NWS ${spcTxt}`;
      return (
        <div className="px-2.5 py-1 rounded-lg bg-slate-950/90 text-[10.5px] font-semibold text-white border border-white/20 shadow backdrop-blur">
          {lbl}
        </div>
      );
    }
    const heelerMax = arPts.reduce(
      (m, p) =>
        Math.max(
          m,
          hazard === 'tornado' ? p.tornado_prob_pct : hazard === 'wind' ? p.wind_prob_pct : p.hail_prob_pct
        ),
      0
    );
    const heelerMaxSig = arPts.reduce(
      (m, p) =>
        Math.max(
          m,
          hazard === 'tornado' ? p.tornado_sig ?? 0 : hazard === 'wind' ? p.wind_sig ?? 0 : p.hail_sig ?? 0
        ),
      0
    );
    const heelerSigTag = heelerMaxSig >= 2 ? ' (High Sig)' : heelerMaxSig >= 1 ? ' (Sig)' : '';
    const allSpcFeats = normalizeSpcFeatures(spcLayer, hazard === 'tornado', false, hazard === 'hail');
    const spcFeats = allSpcFeats.filter((f) => !f.isIntensity);
    const spcCigFeats = allSpcFeats.filter((f) => f.isIntensity);
    // Test strictly against real Arkansas hubs (no coarse border-state bbox false positives!)
    const polyTouchesAr = (polys: NormalizedSpcFeature['polygons']): boolean =>
      arPts.some((p) => pointInPolygons(p.lon, p.lat, polys));
    const spcMax = spcFeats.reduce((m, f) => (polyTouchesAr(f.polygons) ? Math.max(m, f.dn) : m), 0);
    const spcMaxCig = spcCigFeats.reduce((m, f) => (polyTouchesAr(f.polygons) ? Math.max(m, f.cigTier ?? 1) : m), 0);
    const spcCigTag = spcMaxCig >= 1 ? ` (T${spcMaxCig})` : '';
    const spcValTxt = spcMax > 0 ? `${spcMax}%${spcCigTag}` : '0%';
    const label =
      compareMode === 'heeler'
        ? `AR Max · Heeler ${heelerMax}%${heelerSigTag}`
        : compareMode === 'spc'
        ? spcMax > 0
          ? `AR Max · NWS SPC ${spcValTxt}`
          : 'NWS SPC Only · No risk area'
        : compareMode === 'split'
        ? `AR Max · Heeler ${heelerMax}%${heelerSigTag} | NWS ${spcValTxt}`
        : `AR Max · Heeler ${heelerMax}%${heelerSigTag} · NWS ${spcValTxt}`;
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
                  <>
                    <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${maxSpcMeta.badgeCls}`}>
                      Official NWS SPC: {maxSpcMeta.label}
                    </span>
                    {maxArThunderPct >= 15 && (
                      <span className={`px-2 py-0.5 rounded-full text-[11px] font-bold border ${thunderBadgeCls(maxArThunderPct)}`}>
                        Heeler Thunder: {maxArThunderTier} ({maxArThunderPct}%)
                      </span>
                    )}
                  </>
                )
              )}
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {isExtended
                ? 'Hybrid Official NOAA SPC Day 4–8 Outlooks + 3-Center Global Consensus (ECMWF IFS · NOAA GFS · Canadian GEM)'
                : 'Chance within 25 miles (0%–90%) · Risk Level 0–5 + Sig · Official NWS SPC Outlooks & Pre-Watch Updates'}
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
                          {d.uncertainty_level} Uncertainty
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
                        <span>Euro {d.euro_max_prob_pct ?? 0}% · US {d.gfs_max_prob_pct ?? 0}% · Can {d.gem_max_prob_pct ?? 0}%</span>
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
                            {d.model_agreement}
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                        Fuel {d.peak_cape_jkg} · Shear {ktToMph(d.peak_shear_kt)} mph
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
                    <Zap className="w-3.5 h-3.5 text-amber-500" /> Storm Fuel (CAPE)
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                    {activeExtDay.peak_cape_jkg.toLocaleString()}
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">
                    {activeExtDay.peak_cape_jkg >= 1500
                      ? 'Strong storm energy'
                      : activeExtDay.peak_cape_jkg >= 500
                        ? 'Moderate storm energy'
                        : activeExtDay.peak_cape_jkg >= 200
                          ? 'Weak / limited fuel'
                          : 'Stable / low fuel'}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                    <RotateCw className={`w-3.5 h-3.5 ${activeExtDay.peak_shear_kt >= 40 ? 'text-amber-500' : 'text-emerald-500'}`} /> Storm Wind Shear
                  </div>
                  <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                    {ktToMph(activeExtDay.peak_shear_kt)} mph
                  </div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-400">
                    {activeExtDay.peak_shear_kt >= 45
                      ? 'Strong storm organization'
                      : activeExtDay.peak_shear_kt >= 30
                        ? 'Organized storms possible'
                        : 'Weak wind shear'}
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
                    <span>Euro Model: <strong>{activeExtDay.euro_max_prob_pct ?? 0}%</strong></span>
                    <span>US GFS: <strong>{activeExtDay.gfs_max_prob_pct ?? 0}%</strong></span>
                    <span>Canadian: <strong>{activeExtDay.gem_max_prob_pct ?? 0}%</strong></span>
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
                        Map View &amp; Model Layers:
                      </span>
                      <div className="flex flex-wrap items-center gap-2 text-[11px]">
                        <button
                          type="button"
                          onClick={() => {
                            setExtSplitMode(false);
                            setExtLayers({ spc: true, consensus: true, euro: false, gfs: false, gem: false });
                          }}
                          className={`font-semibold hover:underline cursor-pointer ${!extSplitMode && extLayers.spc && extLayers.consensus && !extLayers.euro && !extLayers.gfs && !extLayers.gem ? 'text-emerald-600 dark:text-emerald-400 underline' : 'text-emerald-600 dark:text-emerald-400'}`}
                        >
                          Clean Overlay
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            setExtSplitMode(true);
                            setExtLayers({ spc: true, consensus: true, euro: false, gfs: false, gem: false });
                          }}
                          className={`font-semibold hover:underline cursor-pointer ${extSplitMode ? 'text-sky-500 dark:text-sky-300 underline' : 'text-sky-600 dark:text-sky-400'}`}
                        >
                          Split Slider
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            setExtSplitMode(false);
                            setExtLayers({ spc: true, consensus: false, euro: false, gfs: false, gem: false });
                          }}
                          className="text-amber-600 dark:text-amber-400 font-semibold hover:underline cursor-pointer"
                        >
                          NWS SPC Only
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            setExtSplitMode(false);
                            setExtLayers({ spc: false, consensus: true, euro: false, gfs: false, gem: false });
                          }}
                          className="text-cyan-600 dark:text-cyan-400 font-semibold hover:underline cursor-pointer"
                        >
                          Heeler Only
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            setExtSplitMode(false);
                            setExtLayers({ spc: true, consensus: true, euro: true, gfs: true, gem: true });
                          }}
                          className="text-indigo-600 dark:text-indigo-400 font-semibold hover:underline cursor-pointer"
                        >
                          All On
                        </button>
                        <span className="text-slate-400">·</span>
                        <button
                          type="button"
                          onClick={() => {
                            setExtSplitMode(false);
                            setExtLayers({ spc: false, consensus: false, euro: false, gfs: false, gem: false });
                          }}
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
                        <span className="w-4 h-0 border-t-2 border-dashed border-amber-400 inline-block shrink-0" />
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
                subtitle={
                  extSplitMode
                    ? 'Drag ◀ ▶ slider to compare 3-Center Heeler Consensus (left) vs Official NWS SPC (right)'
                    : `Clean monochrome map · Official SPC (${activeExtDay.spc_status}) + 3-Center Global Models (Euro · GFS · GEM)`
                }
                badgeText={`DAY ${activeExtDay.day_offset} EXTENDED · ${activeExtDay.uncertainty_level.toUpperCase()} UNCERTAINTY`}
                badgeVariant="failover"
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                monochromeBasemap={true}
                hideTownDots={true}
                fitArkansasBounds={true}
                splitCompare={{
                  enabled: extSplitMode,
                  leftLabel: 'Heeler Consensus',
                  rightLabel: 'Official NWS SPC',
                  leftAccent: '#10b981',
                  rightAccent: '#facc15',
                }}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                deps={[activeExtDay, extLayers, extSplitMode, showAllExtCities, viewMode]}
                bottomLeftOverlay={
                  <div className="px-2.5 py-1 rounded-lg bg-slate-950/90 text-[10.5px] font-semibold text-white border border-white/20 shadow backdrop-blur">
                    {(() => {
                      if (extSplitMode) {
                        return `Split · Heeler Cons | NWS SPC (${activeExtDay.spc_max_prob_pct}%)`;
                      }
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
                renderOverlays={(map, grp) =>
                  renderExtendedSevereLayer(map, activeExtDay, extLayers, extSplitMode, showAllExtCities, grp)
                }
                legend={
                  <div className="flex flex-wrap items-center gap-3 text-[11px]">
                    <span className="font-semibold text-slate-600 dark:text-slate-300">Polygon Layers:</span>
                    <span className="inline-flex items-center gap-1.5 font-semibold text-slate-800 dark:text-white">
                      {extSplitMode ? (
                        <span className="w-3.5 h-2 rounded-sm border border-amber-400 bg-amber-400/35 inline-block shrink-0" />
                      ) : (
                        <span className="w-4 h-0 border-t-2 border-dashed border-amber-400 inline-block shrink-0" />
                      )}
                      Official NWS SPC ({extSplitMode ? 'right side shaded' : 'dashed outline + inner edge ribbon'})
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
                    {showAllExtCities ? `Show ${EXTENDED_CITY_SAMPLE_IDS.size}-City Sample` : `Show All ${allAr.length} Cities`}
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
                          <div className="text-[10px] text-slate-500">Storm Fuel</div>
                          <div>{p.peak_cape_jkg}</div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Wind Shear</div>
                          <div>{ktToMph(p.peak_shear_kt)} mph</div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Dew Pt</div>
                          <div>{p.peak_dewpoint_f}°F</div>
                        </div>
                      </div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-slate-500 dark:text-slate-400">
                        <span>Euro {p.euro_prob_pct ?? 0}% · US {p.gfs_prob_pct ?? 0}% · Can {p.gem_prob_pct ?? 0}%</span>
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
                        <th className="px-4 py-2.5">Euro / US / Can</th>
                        <th className="px-4 py-2.5">Storm Fuel (CAPE)</th>
                        <th className="px-4 py-2.5">Wind Shear</th>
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
                          <td className="px-4 py-2 font-mono">{p.peak_cape_jkg}</td>
                          <td className="px-4 py-2 font-mono">{ktToMph(p.peak_shear_kt)} mph</td>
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
        ) : (
          <div className="rounded-2xl border border-amber-500/35 bg-amber-500/10 p-6 text-center space-y-3">
            <p className="text-sm font-semibold text-amber-800 dark:text-amber-200">
              Days 4–8 Extended Severe Outlook is temporarily unavailable.
            </p>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {error || 'Unable to load SPC Day 4–8 & 3-center global severe guidance right now.'}
            </p>
            {onRetry && (
              <button
                type="button"
                onClick={onRetry}
                className="px-4 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-bold transition cursor-pointer"
              >
                Retry Days 4–8 Outlook
              </button>
            )}
          </div>
        )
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
              Official NWS Stronger-Storm Risk Zone Active (Day {effectiveDay})
            </p>
            <p className="text-xs text-rose-800 dark:text-rose-100/90">
              Official Storm Prediction Center stronger-storm (hatched/CIG) hazards intersecting Arkansas:{' '}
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
              <div>
                <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                  Pre-Watch Storm Updates — NWS SPC ({activeMds.length})
                </h3>
                <p className="text-[11px] text-slate-600 dark:text-slate-400">
                  Short-term heads-up from national forecasters — a Watch may be issued soon.
                </p>
              </div>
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
                        Chance of Watch: {md.watch_probability}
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
                      Read Full NWS Update <ExternalLink className="w-3 h-3" />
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
                <Zap className="w-3.5 h-3.5 text-amber-500" /> Storm Fuel (CAPE)
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                {stormEnv.peak_cape_jkg > 0 || effectiveDay === 1
                  ? `${stormEnv.peak_cape_jkg.toLocaleString()}`
                  : 'Low (0)'}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">{stormEnv.cape_label}</div>
            </div>

            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <RotateCw className={`w-3.5 h-3.5 ${(stormEnv.srh_0_1km ?? 0) >= 200 || stormEnv.hslc_risk ? 'text-amber-500' : 'text-emerald-500'}`} /> Low-Level Spin
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                {effectiveDay === 1 && stormEnv.srh_0_1km != null
                  ? `${stormEnv.srh_0_1km}`
                  : stormEnv.hslc_risk
                  ? 'Elevated (HSLC)'
                  : effectiveDay === 1
                  ? 'N/A'
                  : 'Day 1 only'}
              </div>
              <div className={`text-[11px] ${stormEnv.hslc_risk ? 'text-amber-600 dark:text-amber-300 font-semibold' : 'text-slate-600 dark:text-slate-400'}`}>
                {stormEnv.hslc_risk
                  ? 'Fast-Spinning Storms Possible!'
                  : stormEnv.srh_0_3km != null && effectiveDay === 1
                  ? `Low-level spin (0–3 km: ${stormEnv.srh_0_3km})`
                  : 'Tracked live on Day 1'}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <Wind className="w-3.5 h-3.5 text-cyan-500" /> Peak Wind Gusts
              </div>
              <div className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">
                {stormEnv.peak_gust_mph > 0 || effectiveDay === 1
                  ? `${stormEnv.peak_gust_mph} mph`
                  : '—'}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">
                {stormEnv.peak_gust_mph > 0 ? 'Arkansas model peak' : 'Regional severe outlook'}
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
                  ? 'Above ground · Lower = larger hail'
                  : 'Above ground · Hail melting height'}
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-500 dark:text-slate-400 font-semibold">
                <Radio className="w-3.5 h-3.5 text-purple-500" /> NWS Strong-Storm &amp; Pre-Watch
              </div>
              <div className="mt-1 text-base font-bold text-slate-900 dark:text-white">
                {stormEnv.significant_severe ? 'Stronger-Storm Zone' : 'None Active'}
              </div>
              <div className="text-[11px] text-slate-600 dark:text-slate-400">
                {outlookDay === 1
                  ? activeMds.length > 0
                    ? `${activeMds.length} pre-watch update${activeMds.length > 1 ? 's' : ''}`
                    : 'No active pre-watch updates'
                  : `Day ${outlookDay} NWS Outlook`}
              </div>
            </div>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">{stormEnv.environment_note}</p>
        </div>
      )}

      {/* High-Res Storm-Scale Outlook (NOAA REFS) */}
      {refs && effectiveDay <= 2 && (
        <div className="rounded-2xl border border-fuchsia-500/30 bg-fuchsia-950/10 dark:bg-fuchsia-950/25 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <RotateCw className="w-4 h-4 text-fuchsia-500 shrink-0" />
              <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                High-Res Storm-Scale Outlook (NOAA REFS · Day {refs.day})
              </h3>
            </div>
            <span className="px-2 py-0.5 rounded-full text-[11px] font-mono font-semibold bg-fuchsia-500/15 text-fuchsia-700 dark:text-fuchsia-300 border border-fuchsia-500/30">
              Run {refs.cycle_label} · Live NOAA Data
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5 text-xs">
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Rotating Storm Risk</div>
              <div className={`mt-0.5 font-mono text-base font-bold ${refs.uh25_peak_pct >= 15 ? 'text-amber-500' : 'text-slate-900 dark:text-white'}`}>
                {refs.uh25_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">Rotating updraft signal</div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Strong Supercell Risk</div>
              <div className={`mt-0.5 font-mono text-base font-bold ${refs.uh75_peak_pct >= 10 ? 'text-rose-500' : 'text-slate-900 dark:text-white'}`}>
                {refs.uh75_peak_pct}%{refs.uh150_peak_pct > 0 ? ` (Extreme: ${refs.uh150_peak_pct}%)` : ''}
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {refs.top_city ? `Peak near ${refs.top_city}` : 'Tornado / hail rotation'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Heavy Storm / Hail Cores</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                {refs.maxref50_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {refs.day === 1 ? `Lightning odds: ${refs.ltng_peak_pct}%` : 'High-res simulated radar'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">High Storm Fuel Chance</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                {refs.cape1000_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">
                {refs.day === 1 ? `Very high fuel: ${refs.cape2000_peak_pct}%` : 'Storm-scale energy'}
              </div>
            </div>
            <div className="rounded-xl border border-slate-200/80 dark:border-slate-800 bg-white/75 dark:bg-slate-950/60 p-2.5">
              <div className="text-[10.5px] uppercase tracking-wider text-slate-500 font-semibold">Low-Level Spin Risk</div>
              <div className="mt-0.5 font-mono text-base font-bold text-slate-900 dark:text-white">
                {refs.hlcy200_peak_pct}%
              </div>
              <div className="text-[10.5px] text-slate-500 dark:text-slate-400">Rotating wind profile</div>
            </div>
          </div>
          <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
            {refs.status_note}
            {refs.overlay_url && showRefs ? ' Shaded storm rotation corridor is overlaid on the maps below.' : ''}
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
          detail="Checking official NWS outlooks, pre-watch updates, high-resolution storm models, and local Arkansas storm timing..."
        />
      ) : data ? (
          <>
            {/* Single, crystal-clear Map Comparison Toolbar directly above the maps */}
            <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5">
                <div className="text-xs font-bold text-slate-800 dark:text-slate-100">
                  Day {effectiveDay} Map Comparison View
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">
                  {compareMode === 'overlay'
                    ? 'Heeler cool fill + NWS dashed outline with inward-only edge ribbon (no color overlap).'
                    : compareMode === 'split'
                    ? 'Drag the vertical ◀ ▶ handle across Arkansas to wipe between Heeler (left) and Official NWS SPC (right).'
                    : compareMode === 'heeler'
                    ? 'Pure Heeler independent model probabilities across Arkansas.'
                    : 'Pure Official NOAA / NWS Storm Prediction Center risk outlook.'}
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2.5">
                <div
                  role="group"
                  aria-label="Map layer comparison"
                  className="inline-flex flex-wrap rounded-xl bg-slate-100 dark:bg-slate-950 p-1 border border-slate-200 dark:border-slate-800"
                >
                  {(
                    [
                      { id: 'overlay' as const, label: 'Clean Overlay' },
                      { id: 'split' as const, label: 'Split Slider' },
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
                {effectiveDay <= 2 && refs?.overlay_url && (
                  <label className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 text-[11px] font-semibold text-slate-700 dark:text-slate-300 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={showRefs}
                      onChange={(e) => setShowRefs(e.target.checked)}
                      className="rounded border-slate-400 accent-fuchsia-500"
                    />
                    Show Storm Rotation Tracks
                  </label>
                )}
              </div>
            </div>

            {/* Day 1 & Day 2: Four Dedicated Maps (Tornado, Wind, Hail, General Thunder) · Day 3: Combined Severe + General Thunder */}
            {effectiveDay === 3 ? (
              <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'} gap-5`}>
                <ArkansasBaseMap
                  title="Day 3 Combined Severe Probability Map"
                  subtitle={mapCompareSubtitle(true)}
                  badgeText="DAY 3 SEVERE"
                  badgeVariant={data.meta.ai_active ? 'ai' : 'official'}
                  dark={dark}
                  domainGeo={domainGeo}
                  showBufferBorder={false}
                  monochromeBasemap={true}
                  hideTownDots={true}
                  fitArkansasBounds={true}
                  splitCompare={splitConfigDay13}
                  heightClass={mapHeight}
                  initialZoom={mapZoom}
                  onSelectPoint={onSelectPoint}
                  selectedPoint={selectedPoint}
                  bottomLeftOverlay={renderMapStatusPill('wind', data.spc_overlays.wind)}
                  deps={[data, compareMode, showRefs, viewMode]}
                  renderOverlays={(map, grp) =>
                    renderSevereHazard(map, data.points, 'combined', data.spc_overlays.wind, compareMode, activeMds, null, false, grp)
                  }
                  legend={legend}
                />

                <ArkansasBaseMap
                  title="Day 3 General Thunder & Lightning Map"
                  subtitle={mapCompareSubtitle(true)}
                  badgeText="DAY 3 THUNDER"
                  badgeVariant={data.meta.ai_active ? 'ai' : 'official'}
                  dark={dark}
                  domainGeo={domainGeo}
                  showBufferBorder={false}
                  monochromeBasemap={true}
                  hideTownDots={true}
                  fitArkansasBounds={true}
                  splitCompare={splitConfigDay13}
                  heightClass={mapHeight}
                  initialZoom={mapZoom}
                  onSelectPoint={onSelectPoint}
                  selectedPoint={selectedPoint}
                  bottomLeftOverlay={renderMapStatusPill('thunder', data.spc_overlays.categorical)}
                  deps={[data, compareMode, showRefs, viewMode]}
                  renderOverlays={(map, grp) =>
                    renderSevereHazard(map, data.points, 'thunder', data.spc_overlays.categorical, compareMode, activeMds, null, false, grp)
                  }
                  legend={thunderLegend}
                />
              </div>
            ) : (
            <div className={`grid ${viewMode === 'desktop' ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'} gap-5`}>
              <ArkansasBaseMap
                title={`Day ${effectiveDay} Tornado Risk Map`}
                subtitle={mapCompareSubtitle(false)}
                badgeText={`DAY ${effectiveDay} TORNADO`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                monochromeBasemap={true}
                hideTownDots={true}
                fitArkansasBounds={true}
                splitCompare={splitConfigDay13}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderMapStatusPill('tornado', data.spc_overlays.tornado)}
                deps={[data, compareMode, showRefs, viewMode]}
                renderOverlays={(map, grp) =>
                  renderSevereHazard(map, data.points, 'tornado', data.spc_overlays.tornado, compareMode, activeMds, refs, showRefs, grp)
                }
                legend={tornadoLegend}
              />

              <ArkansasBaseMap
                title={`Day ${effectiveDay} Damaging Wind Risk Map`}
                subtitle={mapCompareSubtitle(false)}
                badgeText={`DAY ${effectiveDay} WIND`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                monochromeBasemap={true}
                hideTownDots={true}
                fitArkansasBounds={true}
                splitCompare={splitConfigDay13}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderMapStatusPill('wind', data.spc_overlays.wind)}
                deps={[data, compareMode, showRefs, viewMode]}
                renderOverlays={(map, grp) =>
                  renderSevereHazard(map, data.points, 'wind', data.spc_overlays.wind, compareMode, activeMds, refs, showRefs, grp)
                }
                legend={windLegend}
              />

              <ArkansasBaseMap
                title={`Day ${effectiveDay} Hail Risk Map`}
                subtitle={mapCompareSubtitle(false)}
                badgeText={`DAY ${effectiveDay} HAIL`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                monochromeBasemap={true}
                hideTownDots={true}
                fitArkansasBounds={true}
                splitCompare={splitConfigDay13}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderMapStatusPill('hail', data.spc_overlays.hail)}
                deps={[data, compareMode, showRefs, viewMode]}
                renderOverlays={(map, grp) =>
                  renderSevereHazard(map, data.points, 'hail', data.spc_overlays.hail, compareMode, activeMds, refs, showRefs, grp)
                }
                legend={hailLegend}
              />

              <ArkansasBaseMap
                title={`Day ${effectiveDay} General Thunder & Lightning Map`}
                subtitle={mapCompareSubtitle(false)}
                badgeText={`DAY ${effectiveDay} THUNDER`}
                badgeVariant={data.meta.ai_active ? 'ai' : 'failover'}
                dark={dark}
                domainGeo={domainGeo}
                showBufferBorder={false}
                monochromeBasemap={true}
                hideTownDots={true}
                fitArkansasBounds={true}
                splitCompare={splitConfigDay13}
                heightClass={mapHeight}
                initialZoom={mapZoom}
                onSelectPoint={onSelectPoint}
                selectedPoint={selectedPoint}
                bottomLeftOverlay={renderMapStatusPill('thunder', data.spc_overlays.categorical)}
                deps={[data, compareMode, showRefs, viewMode]}
                renderOverlays={(map, grp) =>
                  renderSevereHazard(map, data.points, 'thunder', data.spc_overlays.categorical, compareMode, activeMds, null, false, grp)
                }
                legend={thunderLegend}
              />
            </div>
            )}

            {/* Projected Town Arrival & End Times Table */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden">
              <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Clock className="w-4 h-4 text-cyan-400 shrink-0" />
                  <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                    Projected Storm Arrival &amp; End Times + Risk Levels by Town/City
                  </h3>
                </div>
                <span className="text-[11px] text-slate-500 dark:text-slate-400">
                  Risk Level: 0 = None · 1 = Marginal · 2 = Slight · 3 = Enhanced · 4 = Moderate · 5 = High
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
                        <span
                          className="font-mono text-[11px] text-cyan-600 dark:text-cyan-400"
                          title={
                            p.arrival_t10 && p.arrival_t90
                              ? `Arrival spread (10th–90th %ile): ${p.arrival_t10} – ${p.arrival_t90}`
                              : undefined
                          }
                        >
                          {p.arrival_time ?? '—'}
                          {p.arrival_t10 && p.arrival_t90 && p.arrival_t10 !== p.arrival_t90
                            ? ` [${p.arrival_t10}–${p.arrival_t90}]`
                            : ''}{' '}
                          → {p.end_time ?? '—'}
                        </span>
                      </div>
                      {effectiveDay === 3 ? (
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2.5 py-1.5 border border-slate-200/70 dark:border-slate-800 font-mono text-[11px] flex items-center justify-between">
                          <span className="text-[10.5px] text-slate-500">Combined Severe (All Hazards)</span>
                          <div className="flex items-center gap-1">
                            <span>{p.wind_prob_pct}% ·</span>
                            <strong className={heelerLevelTextCls(p.wind_intensity)}>{p.wind_intensity}/5</strong>
                            {(p.wind_sig ?? 0) >= 1 && (
                              <span className="px-1 rounded text-[9px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                                {(p.wind_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                              </span>
                            )}
                          </div>
                        </div>
                      ) : (
                      <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px]">
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Tornado</div>
                          <div className="flex flex-wrap items-center gap-1">
                            <span>{p.tornado_prob_pct}% ·</span>
                            <strong className={heelerLevelTextCls(p.tornado_intensity)}>{p.tornado_intensity}/5</strong>
                            {(p.tornado_sig ?? 0) >= 1 && (
                              <span className="px-1 rounded text-[9px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                                {(p.tornado_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                              </span>
                            )}
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Wind</div>
                          <div className="flex flex-wrap items-center gap-1">
                            <span>{p.wind_prob_pct}% ·</span>
                            <strong className={heelerLevelTextCls(p.wind_intensity)}>{p.wind_intensity}/5</strong>
                            {(p.wind_sig ?? 0) >= 1 && (
                              <span className="px-1 rounded text-[9px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                                {(p.wind_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                              </span>
                            )}
                          </div>
                        </div>
                        <div className="rounded-lg bg-white/70 dark:bg-slate-900/70 px-2 py-1 border border-slate-200/70 dark:border-slate-800">
                          <div className="text-[10px] text-slate-500">Hail</div>
                          <div className="flex flex-wrap items-center gap-1">
                            <span>{p.hail_prob_pct}% ·</span>
                            <strong className={heelerLevelTextCls(p.hail_intensity)}>{p.hail_intensity}/5</strong>
                            {(p.hail_sig ?? 0) >= 1 && (
                              <span className="px-1 rounded text-[9px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                                {(p.hail_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                      )}
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-500 dark:text-slate-400">
                        <span>Storm Fuel: {p.peak_cape_jkg.toLocaleString()} · Gust: {p.peak_gust_mph} mph</span>
                        {(p.thunder_prob_pct ?? 0) >= 15 && (
                          <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold border ${thunderBadgeCls(p.thunder_prob_pct ?? 0)}`}>
                            Thunder: {p.thunder_prob_pct}% ({thunderTierLabel(p.thunder_prob_pct ?? 0, p.thunder_tier)})
                          </span>
                        )}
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
                      {effectiveDay === 3 ? (
                        <th className="px-4 py-2.5">Combined Severe (Prob / Level)</th>
                      ) : (
                        <>
                          <th className="px-4 py-2.5">Tornado (Prob / Level)</th>
                          <th className="px-4 py-2.5">Wind (Prob / Level)</th>
                          <th className="px-4 py-2.5">Hail (Prob / Level)</th>
                        </>
                      )}
                      <th className="px-4 py-2.5">Thunder / Lightning</th>
                      <th className="px-4 py-2.5">Storm Fuel / Gust</th>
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
                        <td
                          className="px-4 py-2 font-mono text-cyan-600 dark:text-cyan-400"
                          title={
                            p.arrival_t10 && p.arrival_t90
                              ? `10th–90th percentile multi-model storm onset spread: ${p.arrival_t10} – ${p.arrival_t90}`
                              : undefined
                          }
                        >
                          {p.arrival_time ?? '—'}
                          {p.arrival_t10 && p.arrival_t90 && p.arrival_t10 !== p.arrival_t90 && (
                            <div className="text-[10px] text-slate-500 dark:text-slate-400">
                              [{p.arrival_t10}–{p.arrival_t90}]
                            </div>
                          )}
                        </td>
                        <td className="px-4 py-2 font-mono text-slate-600 dark:text-slate-300">
                          {p.end_time ?? '—'}
                        </td>
                        {effectiveDay === 3 ? (
                          <td className="px-4 py-2 font-mono">
                            {p.wind_prob_pct}% · <strong className={heelerLevelTextCls(p.wind_intensity)}>{p.wind_intensity}/5</strong>
                            {(p.wind_sig ?? 0) >= 1 && (
                              <span className="ml-1.5 px-1.5 py-0.5 rounded text-[9.5px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                                {(p.wind_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                              </span>
                            )}
                          </td>
                        ) : (
                        <>
                        <td className="px-4 py-2 font-mono">
                          {p.tornado_prob_pct}% · <strong className={heelerLevelTextCls(p.tornado_intensity)}>{p.tornado_intensity}/5</strong>
                          {(p.tornado_sig ?? 0) >= 1 && (
                            <span className="ml-1.5 px-1.5 py-0.5 rounded text-[9.5px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                              {(p.tornado_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-2 font-mono">
                          {p.wind_prob_pct}% · <strong className={heelerLevelTextCls(p.wind_intensity)}>{p.wind_intensity}/5</strong>
                          {(p.wind_sig ?? 0) >= 1 && (
                            <span className="ml-1.5 px-1.5 py-0.5 rounded text-[9.5px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                              {(p.wind_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-2 font-mono">
                          {p.hail_prob_pct}% · <strong className={heelerLevelTextCls(p.hail_intensity)}>{p.hail_intensity}/5</strong>
                          {(p.hail_sig ?? 0) >= 1 && (
                            <span className="ml-1.5 px-1.5 py-0.5 rounded text-[9.5px] font-bold bg-pink-500/20 text-pink-600 dark:text-pink-300 border border-pink-500/40">
                              {(p.hail_sig ?? 0) >= 2 ? 'High Sig' : 'Sig'}
                            </span>
                          )}
                        </td>
                        </>
                        )}
                        <td className="px-4 py-2">
                          {(p.thunder_prob_pct ?? 0) >= 15 ? (
                            <span className={`px-2 py-0.5 rounded text-[10.5px] font-bold border font-mono ${thunderBadgeCls(p.thunder_prob_pct ?? 0)}`}>
                              {p.thunder_prob_pct}% · {thunderTierLabel(p.thunder_prob_pct ?? 0, p.thunder_tier)}
                            </span>
                          ) : (
                            <span className="font-mono text-slate-400">0%</span>
                          )}
                        </td>
                        <td className="px-4 py-2 font-mono text-slate-500 dark:text-slate-400">
                          {p.peak_cape_jkg.toLocaleString()} · {p.peak_gust_mph} mph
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
                ? 'The live forecast engine is reconnecting. Official NWS warnings and live radar remain available on the Home tab.'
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
