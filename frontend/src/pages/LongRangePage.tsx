import { useEffect, useMemo, useRef, useState } from 'react';
import { escapeHtml } from '../utils/sanitize';
import {
  BookOpen,
  CalendarClock,
  CalendarRange,
  CloudRain,
  Compass,
  Download,
  ExternalLink,
  Info,
  MapPin,
  Share2,
  Snowflake,
  Sparkles,
  Thermometer,
  TrendingDown,
  TrendingUp,
  X,
  Activity,
  AlertTriangle,
} from 'lucide-react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { ForecastLoadingCard, ForecastUpdatingBanner } from '../components/ForecastLoadingState';
import { SeasonalOutlookView } from '../components/SeasonalOutlookView';
import type {
  DomainGeoJson,
  LongRangeGridPoint,
  LongRangeMapSnapshot,
  LongRangeResponse,
  LongRangeSnowOutlook,
  LongRangeSnowPoint,
  SeasonalOutlookResponse,
  ThemeMode,
  ViewMode,
} from '../types';

interface LongRangePageProps {
  data: LongRangeResponse | null;
  loading: boolean;
  error: string | null;
  seasonalData: SeasonalOutlookResponse | null;
  seasonalLoading: boolean;
  seasonalError: string | null;
  domainGeo: DomainGeoJson | null;
  theme: ThemeMode;
  viewMode: ViewMode;
  onRetry: () => void;
  onRetrySeasonal: () => void;
  onOpenLearnLongRange: () => void;
}

type HorizonTab = '6-10' | '8-14' | '1m' | '3m';
type MapLayerMode = 'upper_air' | 'temp_anom' | 'precip_850' | 'cpc';
type CpcSubLayer = 'temp' | 'precip';

const REF_CITIES: { name: string; lat: number; lon: number; bold?: boolean }[] = [
  { name: 'Denver', lat: 39.74, lon: -104.99 },
  { name: 'Omaha', lat: 41.26, lon: -95.93 },
  { name: 'Wichita', lat: 37.69, lon: -97.34 },
  { name: 'Chicago', lat: 41.88, lon: -87.63 },
  { name: 'Oklahoma City', lat: 35.47, lon: -97.52 },
  { name: 'Little Rock', lat: 34.75, lon: -92.29, bold: true },
  { name: 'Memphis', lat: 35.15, lon: -90.05 },
  { name: 'Dallas', lat: 32.78, lon: -96.8 },
  { name: 'Houston', lat: 29.76, lon: -95.37 },
  { name: 'Atlanta', lat: 33.75, lon: -84.39 },
  { name: 'Nashville', lat: 36.16, lon: -86.78 },
];

// Cubic Catmull-Rom 1D interpolation for smooth atmospheric fields (zero boxy grid kinks!)
function cubicInterp(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

// Bicubic Catmull-Rom 2D interpolation on a row-major regular lat×lon grid
function sampleGrid(
  snap: LongRangeMapSnapshot,
  lat: number,
  lon: number,
  getter: (p: LongRangeGridPoint) => number
): number {
  const { rows, cols, min_lat, max_lat, min_lon, max_lon, points } = snap;
  const latSpan = max_lat - min_lat;
  const lonSpan = max_lon - min_lon;
  if (rows < 2 || cols < 2 || points.length < rows * cols || latSpan <= 0 || lonSpan <= 0) return 0;
  const rPos = Math.max(0, Math.min(rows - 1, ((lat - min_lat) / latSpan) * (rows - 1)));
  const cPos = Math.max(0, Math.min(cols - 1, ((lon - min_lon) / lonSpan) * (cols - 1)));
  const r1 = Math.min(rows - 2, Math.floor(rPos));
  const c1 = Math.min(cols - 2, Math.floor(cPos));
  const dr = rPos - r1;
  const dc = cPos - c1;

  const clampR = (r: number) => Math.max(0, Math.min(rows - 1, r));
  const clampC = (c: number) => Math.max(0, Math.min(cols - 1, c));
  const at = (r: number, c: number) => getter(points[clampR(r) * cols + clampC(c)]);

  const rowVals = [-1, 0, 1, 2].map((ro) =>
    cubicInterp(
      at(r1 + ro, c1 - 1),
      at(r1 + ro, c1),
      at(r1 + ro, c1 + 1),
      at(r1 + ro, c1 + 2),
      dc
    )
  );
  return cubicInterp(rowVals[0], rowVals[1], rowVals[2], rowVals[3], dr);
}

type ColorStop = [number, number, number, number, number]; // [val, r, g, b, a]

function lerpStops(stops: ColorStop[], val: number): [number, number, number, number] {
  if (val <= stops[0][0]) return [stops[0][1], stops[0][2], stops[0][3], stops[0][4]];
  const last = stops[stops.length - 1];
  if (val >= last[0]) return [last[1], last[2], last[3], last[4]];
  for (let i = 0; i < stops.length - 1; i++) {
    const a = stops[i];
    const b = stops[i + 1];
    if (val >= a[0] && val <= b[0]) {
      const t = (val - a[0]) / Math.max(1e-6, b[0] - a[0]);
      // Smoothstep eases transitions so contours look sharp & organic with zero stair-stepping
      const s = t * t * (3 - 2 * t);
      return [
        Math.round(a[1] + (b[1] - a[1]) * s),
        Math.round(a[2] + (b[2] - a[2]) * s),
        Math.round(a[3] + (b[3] - a[3]) * s),
        Math.round(a[4] + (b[4] - a[4]) * s),
      ];
    }
  }
  return [0, 0, 0, 0];
}

const UPPER_AIR_STOPS: ColorStop[] = [
  [-16, 12, 68, 125, 178],
  [-10, 22, 114, 168, 160],
  [-5, 52, 158, 188, 134],
  [-1.8, 108, 188, 206, 65],
  [-0.6, 108, 188, 206, 0],
  [0.6, 250, 214, 96, 0],
  [2.0, 250, 214, 96, 95],
  [5.5, 245, 170, 48, 145],
  [10.0, 232, 116, 26, 168],
  [15.0, 198, 64, 18, 182],
];

const TEMP_ANOM_STOPS: ColorStop[] = [
  [-16, 29, 78, 216, 175],
  [-9, 37, 99, 235, 148],
  [-4, 56, 189, 248, 105],
  [-1.5, 56, 189, 248, 0],
  [1.5, 251, 191, 36, 0],
  [4, 251, 191, 36, 105],
  [9, 249, 115, 22, 148],
  [16, 220, 38, 38, 175],
];

const PRECIP_STOPS: ColorStop[] = [
  [0.04, 52, 211, 153, 0],
  [0.14, 52, 211, 153, 115],
  [0.45, 16, 185, 129, 152],
  [0.95, 5, 150, 105, 175],
  [1.55, 245, 158, 11, 186],
  [2.2, 220, 38, 38, 196],
];

// Smooth continuous RGBA palette for 500mb anomaly / temp anomaly / precip shading
function colorForLayer(mode: MapLayerMode, val: number): [number, number, number, number] {
  if (mode === 'upper_air') return lerpStops(UPPER_AIR_STOPS, val);
  if (mode === 'temp_anom') return lerpStops(TEMP_ANOM_STOPS, val);
  return lerpStops(PRECIP_STOPS, val);
}

// Draws high-DPI smooth bicubic shaded grid + crisp 500mb contours + jet arrows (or 850mb 0°C line) onto an offscreen canvas
function renderPatternOverlayCanvas(
  snap: LongRangeMapSnapshot,
  mode: MapLayerMode,
  width = 1120,
  height?: number
): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;

  const { min_lat, max_lat, min_lon, max_lon } = snap;
  // Exact EPSG:3857 Web Mercator projection so 500mb contours, jet arrows, and the 850mb 0°C freezing line
  // align pixel-for-pixel with Leaflet's OpenStreetMap basemap (eliminating ~52 mi latitudinal drift!)
  const latToMercY = (lat: number) => {
    const rad = (lat * Math.PI) / 180;
    return Math.log(Math.tan(Math.PI / 4 + rad / 2));
  };
  const mercYToLat = (y: number) => ((2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180) / Math.PI;
  const mercNorth = latToMercY(max_lat);
  const mercSouth = latToMercY(min_lat);
  const mercSpan = mercNorth - mercSouth || 1e-6;
  const lonSpanRad = Math.max(1e-6, ((max_lon - min_lon) * Math.PI) / 180);
  // Match canvas aspect ratio to exact EPSG:3857 domain bounds when height is omitted so jet arrows aren't skewed
  const canvasHeight = height ?? Math.max(200, Math.round(width * (mercSpan / lonSpanRad)));
  const pxPerRadX = width / lonSpanRad;
  const pxPerRadY = canvasHeight / mercSpan;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = canvasHeight;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  const latToY = (lat: number) => ((mercNorth - latToMercY(lat)) / mercSpan) * canvasHeight;
  const lonToX = (lon: number) => ((lon - min_lon) / (max_lon - min_lon)) * width;

  // 1. Full 1px-per-pixel bicubic smooth raster in Web Mercator Y
  const img = ctx.createImageData(width, canvasHeight);
  const getter =
    mode === 'upper_air'
      ? (p: LongRangeGridPoint) => p.z500_anom_dam
      : mode === 'temp_anom'
        ? (p: LongRangeGridPoint) => p.temp_anom_f
        : (p: LongRangeGridPoint) => p.precip_in;

  for (let py = 0; py < canvasHeight; py++) {
    const lat = mercYToLat(mercNorth - ((py + 0.5) / canvasHeight) * mercSpan);
    const rowOff = py * width * 4;
    for (let px = 0; px < width; px++) {
      const lon = min_lon + ((px + 0.5) / width) * (max_lon - min_lon);
      const val = sampleGrid(snap, lat, lon, getter);
      const [r, g, b, a] = colorForLayer(mode, val);
      if (a === 0) continue;
      const idx = rowOff + px * 4;
      img.data[idx] = r;
      img.data[idx + 1] = g;
      img.data[idx + 2] = b;
      img.data[idx + 3] = a;
    }
  }
  ctx.putImageData(img, 0, 0);

  // 2. High-resolution anti-aliased marching-squares iso-contours (in matching Web Mercator Y)
  const drawIsoLine = (
    fieldGetter: (p: LongRangeGridPoint) => number,
    levels: number[],
    stroke: string,
    lineWidth: number,
    dashed: boolean,
    labelSuffix?: string
  ) => {
    const nx = 112;
    const ny = Math.max(64, Math.round(nx * (canvasHeight / width)));
    const gridVals: number[][] = [];
    for (let j = 0; j <= ny; j++) {
      const row: number[] = [];
      const lat = mercYToLat(mercNorth - (j / ny) * mercSpan);
      for (let i = 0; i <= nx; i++) {
        const lon = min_lon + (i / nx) * (max_lon - min_lon);
        row.push(sampleGrid(snap, lat, lon, fieldGetter));
      }
      gridVals.push(row);
    }

    ctx.save();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.setLineDash(dashed ? [10, 7] : []);
    ctx.font = '700 13px system-ui, sans-serif';

    const queuedLabels: { x: number; y: number; txt: string }[] = [];

    for (const lvl of levels) {
      let labeled = false;
      ctx.beginPath();
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          const vTL = gridVals[j][i];
          const vTR = gridVals[j][i + 1];
          const vBR = gridVals[j + 1][i + 1];
          const vBL = gridVals[j + 1][i];
          const x0 = (i / nx) * width;
          const x1 = ((i + 1) / nx) * width;
          const y0 = (j / ny) * canvasHeight;
          const y1 = ((j + 1) / ny) * canvasHeight;

          const pts: [number, number][] = [];
          const interp = (a: number, b: number) => (lvl - a) / (b - a);
          if ((vTL < lvl) !== (vTR < lvl)) pts.push([x0 + interp(vTL, vTR) * (x1 - x0), y0]);
          if ((vTR < lvl) !== (vBR < lvl)) pts.push([x1, y0 + interp(vTR, vBR) * (y1 - y0)]);
          if ((vBL < lvl) !== (vBR < lvl)) pts.push([x0 + interp(vBL, vBR) * (x1 - x0), y1]);
          if ((vTL < lvl) !== (vBL < lvl)) pts.push([x0, y0 + interp(vTL, vBL) * (y1 - y0)]);

          if (pts.length === 4) {
            const center = 0.25 * (vTL + vTR + vBR + vBL);
            if ((vTL < lvl) === (center < lvl)) {
              ctx.moveTo(pts[0][0], pts[0][1]);
              ctx.lineTo(pts[1][0], pts[1][1]);
              ctx.moveTo(pts[2][0], pts[2][1]);
              ctx.lineTo(pts[3][0], pts[3][1]);
            } else {
              ctx.moveTo(pts[0][0], pts[0][1]);
              ctx.lineTo(pts[3][0], pts[3][1]);
              ctx.moveTo(pts[1][0], pts[1][1]);
              ctx.lineTo(pts[2][0], pts[2][1]);
            }
          } else if (pts.length >= 2) {
            ctx.moveTo(pts[0][0], pts[0][1]);
            ctx.lineTo(pts[1][0], pts[1][1]);
          }

          if (pts.length >= 2 && !labeled && labelSuffix !== undefined && i >= 6 && i <= nx - 8 && j >= 4 && j <= ny - 5) {
            labeled = true;
            const txt = labelSuffix.startsWith('=') ? labelSuffix.slice(1) : `${lvl}${labelSuffix}`;
            queuedLabels.push({ x: pts[0][0], y: pts[0][1], txt });
          }
        }
      }
      ctx.stroke();
    }

    // Draw contour labels AFTER all strokes so lines never paint across text boxes
    ctx.setLineDash([]);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const lbl of queuedLabels) {
      const tw = ctx.measureText(lbl.txt).width + 8;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.86)';
      ctx.fillRect(lbl.x - tw / 2, lbl.y - 9, tw, 16);
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(lbl.txt, lbl.x, lbl.y - 1);
    }
    ctx.restore();
  };

  if (mode === 'upper_air') {
    drawIsoLine(
      (p) => p.z500_dam,
      [528, 534, 540, 546, 552, 558, 564, 570, 576, 582, 588, 594],
      'rgba(15, 23, 42, 0.72)',
      1.8,
      false,
      ''
    );

    // 3. Jet-Stream Steering Arrows along the strongest 500mb flow corridor
    ctx.save();
    for (const pt of snap.points) {
      if (pt.wind500_kt < 38) continue;
      if (pt.lat <= min_lat + 0.5 || pt.lat >= max_lat - 0.5) continue;
      if (pt.lon <= min_lon + 0.5 || pt.lon >= max_lon - 0.5) continue;
      const cx = lonToX(pt.lon);
      const cy = latToY(pt.lat);
      const vx = pt.u500_kt * pxPerRadX;
      const vy = -pt.v500_kt * pxPerRadY; // canvas y grows downward
      const mag = Math.hypot(vx, vy) || 1;
      const ux = vx / mag;
      const uy = vy / mag;
      const len = Math.min(44, Math.max(24, pt.wind500_kt * 0.45));
      const x1 = cx - (ux * len) / 2;
      const y1 = cy - (uy * len) / 2;
      const x2 = cx + (ux * len) / 2;
      const y2 = cy + (uy * len) / 2;
      const angle = Math.atan2(y2 - y1, x2 - x1);

      // Bold dark outline + bright golden arrow (easy to read on any basemap)
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.9)';
      ctx.fillStyle = '#fde047';
      ctx.lineWidth = 6.5;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2 - Math.cos(angle) * 7, y2 - Math.sin(angle) * 7);
      ctx.stroke();

      ctx.strokeStyle = '#fde047';
      ctx.lineWidth = 3.5;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2 - Math.cos(angle) * 6, y2 - Math.sin(angle) * 6);
      ctx.stroke();

      const head = 11;
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - head * Math.cos(angle - 0.45), y2 - head * Math.sin(angle - 0.45));
      ctx.lineTo(x2 - head * Math.cos(angle + 0.45), y2 - head * Math.sin(angle + 0.45));
      ctx.closePath();
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.9)';
      ctx.stroke();
    }
    ctx.restore();
  } else if (mode === 'precip_850') {
    // Icy cyan dashed 850mb 0°C freezing line
    drawIsoLine((p) => p.t850_c, [0], '#38bdf8', 3.2, true, '=32°F Freezing Line (aloft)');
  } else if (mode === 'temp_anom') {
    drawIsoLine((p) => p.temp_anom_f, [-10, -5, 0, 5, 10], 'rgba(15, 23, 42, 0.65)', 1.5, true, '°F');
  }

  return canvas;
}

function renderPatternOverlayDataUrl(
  snap: LongRangeMapSnapshot,
  mode: MapLayerMode,
  width = 1120,
  height?: number
): string {
  const canvas = renderPatternOverlayCanvas(snap, mode, width, height);
  return canvas ? canvas.toDataURL('image/png') : '';
}

function drawRoundRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const safeW = Math.max(1, w);
  const safeH = Math.max(1, h);
  const rad = Math.min(r, safeW / 2, safeH / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + safeW, y, x + safeW, y + safeH, rad);
  ctx.arcTo(x + safeW, y + safeH, x, y + safeH, rad);
  ctx.arcTo(x, y + safeH, x, y, rad);
  ctx.arcTo(x, y, x + safeW, y, rad);
  ctx.closePath();
}

// Synchronous 1600×900 Branded Heeler Weather Network Share Graphic PNG builder
function buildBrandedShareGraphicCanvas(
  data: LongRangeResponse,
  snap: LongRangeMapSnapshot | null,
  layerMode: MapLayerMode,
  domainGeo: DomainGeoJson | null,
  horizonLabel = 'Days 6–14',
  windowLabelOverride?: string
): HTMLCanvasElement | null {
  if (typeof document === 'undefined') return null;
  const W = 1600;
  const H = 900;
  const canvas = document.createElement('canvas');
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  // Background
  ctx.fillStyle = '#0c1220';
  ctx.fillRect(0, 0, W, H);

  // Header bar
  const hdrGrad = ctx.createLinearGradient(0, 0, W, 0);
  hdrGrad.addColorStop(0, '#0f294a');
  hdrGrad.addColorStop(1, '#163861');
  ctx.fillStyle = hdrGrad;
  ctx.fillRect(0, 0, W, 112);

  ctx.fillStyle = '#f59e0b';
  ctx.fillRect(0, 108, W, 4);

  // Brand title
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 34px system-ui, sans-serif';
  ctx.fillText('HEELER WEATHER NETWORK', 42, 52);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '600 20px system-ui, sans-serif';
  const allShareEvents = data.special_events?.length
    ? data.special_events
    : data.special_event
      ? [data.special_event]
      : [];
  const activeWinLabel = windowLabelOverride || data.window_label;
  const subTitle = allShareEvents.length > 0
    ? `${allShareEvents.map((e) => e.name.replace(/ Pattern$/, '')).join(' & ')} · ${horizonLabel} Outlook (${activeWinLabel})`
    : `Extended Pattern Outlook · ${horizonLabel} (${activeWinLabel})`;
  ctx.fillText(subTitle, 42, 86);

  // Right header timestamp + 6h schedule
  ctx.textAlign = 'right';
  ctx.fillStyle = '#f8fafc';
  ctx.font = '700 22px system-ui, sans-serif';
  ctx.fillText(`Updated ${data.updated_at_label} · Next Update ${data.next_update_label}`, W - 42, 48);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '600 17px system-ui, sans-serif';
  ctx.fillText(`Updates every ${data.update_cadence_hours} hours · ${data.location.name}, ${data.location.state} · heelerwn.com`, W - 42, 82);
  ctx.textAlign = 'left';

  // Left panel card (Takeaways & Regional Split)
  const lx = 42;
  const ly = 136;
  const lw = 640;
  const lh = 716;
  ctx.fillStyle = '#131d33';
  ctx.strokeStyle = '#243554';
  ctx.lineWidth = 2;
  drawRoundRect(ctx, lx, ly, lw, lh, 18);
  ctx.fill();
  ctx.stroke();

  // Confidence badge + Trend badge
  const spreadColor =
    data.spread_level === 'Low Spread'
      ? '#10b981'
      : data.spread_level === 'Moderate Spread'
        ? '#f59e0b'
        : '#f43f5e';
  const shareConfidenceLabel =
    data.spread_level === 'Low Spread'
      ? 'HIGH CONFIDENCE'
      : data.spread_level === 'Moderate Spread'
        ? 'MEDIUM CONFIDENCE'
        : 'LOW CONFIDENCE';
  ctx.fillStyle = spreadColor;
  drawRoundRect(ctx, lx + 24, ly + 22, 198, 34, 17);
  ctx.fill();
  ctx.fillStyle = '#090d16';
  ctx.font = '800 15px system-ui, sans-serif';
  ctx.fillText(shareConfidenceLabel, lx + 38, ly + 44);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 14px system-ui, sans-serif';
  ctx.fillText(
    `Avg ±${Math.max(2, Math.round(data.avg_spread_deg_f / 2))}°F · ${data.ensemble_member_count || 203} Sampled Global Ensemble Runs`,
    lx + 232,
    ly + 44
  );

  // Word-wrap helper
  const drawWrapped = (text: string, x: number, startY: number, maxW: number, lineH: number, maxLines = 4) => {
    const words = String(text || '').split(/\s+/);
    let line = '';
    let y = startY;
    let lines = 0;
    for (const w of words) {
      const test = line ? `${line} ${w}` : w;
      if (ctx.measureText(test).width > maxW && line) {
        ctx.fillText(line, x, y);
        line = w;
        y += lineH;
        lines++;
        if (lines >= maxLines) break;
      } else {
        line = test;
      }
    }
    if (line && lines < maxLines) {
      ctx.fillText(line, x, y);
      y += lineH;
    }
    return y;
  };

  // Headline
  ctx.fillStyle = '#ffffff';
  ctx.font = '800 28px Georgia, serif';
  let curY = drawWrapped(data.pattern_headline, lx + 24, ly + 98, lw - 48, 34, 2) + 12;

  // Bullets (clamped so Arkansas Regional Split box always fits cleanly)
  ctx.font = '500 19px system-ui, sans-serif';
  for (const b of data.bullets.slice(0, 4)) {
    if (curY > ly + 475) break;
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(lx + 34, curY - 6, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#e2e8f0';
    curY = drawWrapped(b, lx + 52, curY, lw - 76, 26, 2) + 12;
  }

  // Arkansas Regional Split box (safe clamped geometry)
  const splitY = Math.min(ly + lh - 210, Math.max(curY + 8, ly + 495));
  const splitH = Math.max(180, ly + lh - splitY - 20);
  ctx.fillStyle = '#0d1526';
  ctx.strokeStyle = '#1e2d4a';
  drawRoundRect(ctx, lx + 22, splitY, lw - 44, splitH, 12);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#38bdf8';
  ctx.font = '800 14px system-ui, sans-serif';
  ctx.fillText('ARKANSAS REGIONAL BREAKDOWN & TRAVEL WINDOW', lx + 38, splitY + 26);

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '500 14px system-ui, sans-serif';
  let sy = splitY + 48;
  const maxSy = splitY + splitH - 12;
  if (sy <= maxSy) sy = drawWrapped(`• ${data.regional_split.ozarks_note}`, lx + 38, sy, lw - 76, 18, 2) + 3;
  if (sy <= maxSy) sy = drawWrapped(`• ${data.regional_split.central_note}`, lx + 38, sy, lw - 76, 18, 2) + 3;
  if (sy <= maxSy) sy = drawWrapped(`• ${data.regional_split.south_delta_note}`, lx + 38, sy, lw - 76, 18, 2) + 3;
  if (sy <= maxSy) {
    ctx.fillStyle = '#34d399';
    drawWrapped(`✓ ${data.regional_split.cleanest_travel_window}`, lx + 38, sy, lw - 76, 18, 1);
  }

  // Right panel: Rendered Regional Pattern Map (100% synchronous Web Mercator)
  const mx = 708;
  const my = 136;
  const mw = 850;
  const mh = 656;
  ctx.fillStyle = '#102033';
  ctx.strokeStyle = '#243554';
  ctx.lineWidth = 2;
  drawRoundRect(ctx, mx, my, mw, mh, 18);
  ctx.fill();
  ctx.stroke();

  if (snap) {
    const mapCanvas = renderPatternOverlayCanvas(
      snap,
      layerMode === 'cpc' ? 'upper_air' : layerMode,
      mw,
      mh
    );

    const latToMercY = (lat: number) => {
      const rad = (lat * Math.PI) / 180;
      return Math.log(Math.tan(Math.PI / 4 + rad / 2));
    };
    const mercNorth = latToMercY(snap.max_lat);
    const mercSouth = latToMercY(snap.min_lat);
    const mercSpan = mercNorth - mercSouth || 1e-6;
    const lonX = (lon: number) => mx + ((lon - snap.min_lon) / (snap.max_lon - snap.min_lon)) * mw;
    const latY = (lat: number) => my + ((mercNorth - latToMercY(lat)) / mercSpan) * mh;

    ctx.save();
    drawRoundRect(ctx, mx, my, mw, mh, 18);
    ctx.clip();

    // Subtle lat/lon graticule in Web Mercator
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    for (let lat = 30; lat <= 45; lat += 5) {
      const y = latY(lat);
      ctx.beginPath();
      ctx.moveTo(mx, y);
      ctx.lineTo(mx + mw, y);
      ctx.stroke();
    }
    for (let lon = -105; lon <= -85; lon += 5) {
      const x = lonX(lon);
      ctx.beginPath();
      ctx.moveTo(x, my);
      ctx.lineTo(x, my + mh);
      ctx.stroke();
    }

    if (mapCanvas) {
      ctx.drawImage(mapCanvas, mx, my, mw, mh);
    }

    // Draw all surrounding US States in crisp black, then Arkansas in bold bright white
    const drawGeoFeatures = (feats: any[], stroke: string, lineW: number, fill?: string) => {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineW;
      if (fill) ctx.fillStyle = fill;
      for (const f of feats) {
        const geom = f.geometry;
        if (!geom) continue;
        const polys = geom.type === 'Polygon' ? [geom.coordinates] : geom.type === 'MultiPolygon' ? geom.coordinates : [];
        for (const poly of polys) {
          const ring = poly[0];
          if (!ring?.length) continue;
          ctx.beginPath();
          ring.forEach(([lo, la]: [number, number], idx: number) => {
            if (idx === 0) ctx.moveTo(lonX(lo), latY(la));
            else ctx.lineTo(lonX(lo), latY(la));
          });
          ctx.closePath();
          if (fill) ctx.fill();
          ctx.stroke();
        }
      }
    };

    const usStateFeats = domainGeo?.us_states?.features || [];
    const otherStates = usStateFeats.filter((f: any) => f.properties?.name !== 'Arkansas');
    const arState = usStateFeats.filter((f: any) => f.properties?.name === 'Arkansas');
    drawGeoFeatures(otherStates, '#000000', 1.8);
    drawGeoFeatures(domainGeo?.ar_counties?.features || [], 'rgba(255, 255, 255, 0.55)', 1.0, 'rgba(255, 255, 255, 0.08)');
    drawGeoFeatures(arState, '#ffffff', 2.6);

    // Reference cities
    for (const c of REF_CITIES) {
      const cx = lonX(c.lon);
      const cy = latY(c.lat);
      ctx.fillStyle = c.bold ? '#f59e0b' : '#ffffff';
      ctx.beginPath();
      ctx.arc(cx, cy, c.bold ? 5 : 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.font = c.bold ? '800 15px system-ui, sans-serif' : '600 13px system-ui, sans-serif';
      ctx.fillStyle = 'rgba(9, 13, 22, 0.85)';
      ctx.fillText(c.name, cx + 8, cy + 5);
      ctx.fillStyle = c.bold ? '#fde68a' : '#f1f5f9';
      ctx.fillText(c.name, cx + 7, cy + 4);
    }

    // Upper-level L / H markers (only on upper-air / CPC upper-air backdrop; inset cleanly inside frame with dark pill)
    if (layerMode === 'upper_air' || layerMode === 'cpc') {
      for (const m of snap.markers) {
        if (!Number.isFinite(m.lat) || !Number.isFinite(m.lon)) continue;
        const labelTxt = String(m.label || (m.kind === 'L' ? 'Upper Low' : 'Upper Ridge'));
        ctx.font = '700 13px system-ui, sans-serif';
        const pillW = Math.ceil(ctx.measureText(labelTxt).width) + 18;
        const halfPillW = pillW / 2;
        const padX = Math.max(36, halfPillW + 10);
        const mxp = Math.max(mx + padX, Math.min(mx + mw - padX, lonX(m.lon)));
        const avoidsStamp = mxp + halfPillW > mx + mw - 328;
        const maxBottomY = avoidsStamp ? my + mh - 74 : my + mh - 36;
        const myp = Math.max(my + 46, Math.min(maxBottomY, latY(m.lat)));

        ctx.font = '900 44px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.lineWidth = 6;
        ctx.strokeStyle = '#020617';
        ctx.strokeText(m.kind, mxp, myp);
        // High-contrast Upper-Air colors: Cool Dip (L) = sky blue, Warm Ridge (H) = warm amber on dark outline (>9:1 WCAG)
        ctx.fillStyle = m.kind === 'L' ? '#38bdf8' : '#fbbf24';
        ctx.fillText(m.kind, mxp, myp);

        const pillY = myp + 6;
        ctx.fillStyle = 'rgba(15, 23, 42, 0.90)';
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.30)';
        ctx.lineWidth = 1.2;
        drawRoundRect(ctx, mxp - halfPillW, pillY, pillW, 22, 11);
        ctx.fill();
        ctx.stroke();

        ctx.font = '700 13px system-ui, sans-serif';
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(labelTxt, mxp, pillY + 15.5);
        ctx.textAlign = 'left';
      }
    }

    // Valid stamp bottom-right inside map
    ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
    ctx.fillRect(mx + mw - 320, my + mh - 42, 306, 30);
    ctx.fillStyle = '#f8fafc';
    ctx.font = '700 15px system-ui, sans-serif';
    ctx.fillText(snap.valid_label, mx + mw - 308, my + mh - 22);
    ctx.restore();
  } else {
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 20px system-ui, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Upper-air pattern map temporarily unavailable', mx + mw / 2, my + mh / 2);
    ctx.textAlign = 'left';
  }

  // Footer note below map
  ctx.fillStyle = '#94a3b8';
  ctx.font = '600 15px system-ui, sans-serif';
  const modelFamilyLabel = (data.ensemble_member_count || 0) >= 100
    ? '5-Center Global Forecast Blend (U.S., Euro, German DWD, Canadian & U.K. Models)'
    : 'Direct AWS S3 Dual-AI Blend (ECMWF AIFS-ENS + NOAA AI-GEFS)';
  ctx.fillText(
    `${modelFamilyLabel} · 6-Hr Shift: ${data.trend_vs_prev_run.label}`,
    mx,
    my + mh + 34
  );
  ctx.fillStyle = '#64748b';
  ctx.font = '500 14px system-ui, sans-serif';
  ctx.fillText(
    `${horizonLabel} outlooks show large-scale weather patterns & probabilities, not exact rainfall or snowfall totals.`,
    mx,
    my + mh + 56
  );

  return canvas;
}

function triggerFileDownload(href: string, filename: string) {
  const a = document.createElement('a');
  a.href = href;
  a.download = filename;
  a.rel = 'noopener';
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  window.setTimeout(() => {
    try {
      document.body.removeChild(a);
    } catch {
      // ignore
    }
  }, 200);
}

type SnowProbThreshold = 'dusting' | '1in' | '3in';
type SnowSpreadMetric = 'max' | 'p90';

// 21 well-spaced Arkansas cities displayed as on-map labels (all 26 points drive the smooth IDW surface + hover/tap readout)
const SNOW_MAP_LABELED_CITIES = new Set([
  'Fayetteville',
  'Harrison',
  'Mountain Home',
  'Pocahontas',
  'Jonesboro',
  'Blytheville',
  'Fort Smith',
  'Russellville',
  'Batesville',
  'Searcy',
  'Wynne',
  'West Memphis',
  'Mena',
  'Little Rock',
  'Hot Springs',
  'Stuttgart',
  'Pine Bluff',
  'Texarkana',
  'Camden',
  'El Dorado',
  'Monticello',
]);

const SNOW_MAP_BOUNDS = {
  minLat: 32.72,
  maxLat: 36.75,
  minLon: -94.82,
  maxLon: -89.42,
};

function snowProbBandColor(pct: number): [number, number, number] {
  if (pct < 5) return [63, 68, 76];      // charcoal gray (<5%)
  if (pct < 15) return [224, 236, 252];  // pale frost blue (5-14%)
  if (pct < 25) return [186, 217, 254];  // ice blue (15-24%)
  if (pct < 40) return [134, 188, 252];  // sky blue (25-39%)
  if (pct < 55) return [78, 146, 246];   // medium blue (40-54%)
  if (pct < 70) return [37, 99, 235];    // cobalt blue (55-69%)
  return [29, 78, 216];                  // deep royal blue (70%+)
}

function snowSpreadBandColor(inches: number): [number, number, number] {
  if (inches < 0.5) return [63, 68, 76];    // charcoal gray (<0.5")
  if (inches < 1.5) return [154, 158, 50];  // olive-gold (0.5-1.4")
  if (inches < 2.5) return [250, 204, 21];  // bright yellow (1.5-2.4")
  if (inches < 4.0) return [251, 146, 60];  // orange (2.5-3.9")
  if (inches < 6.0) return [220, 38, 38];   // red (4.0-5.9")
  return [107, 16, 55];                     // deep burgundy (6.0"+)
}

function drawArkansasSnowCanvas(
  canvas: HTMLCanvasElement,
  points: LongRangeSnowPoint[],
  mode: 'prob' | 'spread',
  probThreshold: SnowProbThreshold,
  spreadMetric: SnowSpreadMetric,
  domainGeo: DomainGeoJson | null,
  selectedCity: string | null,
  userLoc: { name: string; lat: number; lon: number } | null
) {
  const W = 880;
  const H = 704;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W;
    canvas.height = H;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx || points.length === 0) return;

  const { minLat, maxLat, minLon, maxLon } = SNOW_MAP_BOUNDS;
  const latToMercY = (lat: number) => {
    const rad = (lat * Math.PI) / 180;
    return Math.log(Math.tan(Math.PI / 4 + rad / 2));
  };
  const mercYToLat = (y: number) => ((2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180) / Math.PI;
  const mercNorth = latToMercY(maxLat);
  const mercSouth = latToMercY(minLat);
  const mercSpan = mercNorth - mercSouth || 1e-6;
  const lonToX = (lon: number) => ((lon - minLon) / (maxLon - minLon)) * W;
  const latToY = (lat: number) => ((mercNorth - latToMercY(lat)) / mercSpan) * H;

  const getVal = (p: LongRangeSnowPoint): number => {
    if (mode === 'prob') {
      if (probThreshold === '1in') return p.prob_1in_pct;
      if (probThreshold === '3in') return p.prob_3in_pct;
      return p.prob_dusting_pct;
    }
    return spreadMetric === 'p90' ? p.p90_in : p.max_outlier_in;
  };

  // Precompute values and cosine-scaled longitude factor for isotropic distance in Arkansas (~34.8°N)
  const cosLat = Math.cos((34.8 * Math.PI) / 180);
  const pLat = points.map((p) => p.lat);
  const pLon = points.map((p) => p.lon);
  const pVal = points.map(getVal);
  const nPts = points.length;

  // 1. Compute C1 compact-support local Modified Shepard KNN (K=7) scalar field on 110×88 grid, then upscale to 440×352
  const gw = 110;
  const gh = 88;
  const coarse = new Float32Array(gw * gh);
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
          const w = (tTap * tTap) / Math.pow(d2 + 0.045, 1.45);
          wSum += w;
          vSum += w * pVal[idx];
        }
        coarse[gy * gw + gx] = wSum > 1e-12 ? vSum / wSum : pVal[topIdx[0]];
      } else {
        for (let i = 0; i < nPts; i++) {
          const dLat = lat - pLat[i];
          const dLon = (lon - pLon[i]) * cosLat;
          const d2 = dLat * dLat + dLon * dLon;
          // Soft regularization kernel (0.045 deg^2 ≈ 14 mi) prevents sharp bullseyes around individual cities
          const w = 1 / Math.pow(d2 + 0.045, 1.45);
          wSum += w;
          vSum += w * pVal[i];
        }
        coarse[gy * gw + gx] = wSum > 0 ? vSum / wSum : 0;
      }
    }
  }

  const rw = 440;
  const rh = 352;
  const off = document.createElement('canvas');
  off.width = rw;
  off.height = rh;
  const octx = off.getContext('2d');
  if (octx) {
    const img = octx.createImageData(rw, rh);
    const data = img.data;
    for (let y = 0; y < rh; y++) {
      const fy = Math.max(0, Math.min(gh - 1.001, ((y + 0.5) / rh) * gh - 0.5));
      const y0 = Math.min(gh - 2, Math.floor(fy));
      const dy = fy - y0;
      const row0 = y0 * gw;
      const row1 = (y0 + 1) * gw;
      for (let x = 0; x < rw; x++) {
        const fx = Math.max(0, Math.min(gw - 1.001, ((x + 0.5) / rw) * gw - 0.5));
        const x0 = Math.min(gw - 2, Math.floor(fx));
        const dx = fx - x0;
        const v00 = coarse[row0 + x0];
        const v10 = coarse[row0 + x0 + 1];
        const v01 = coarse[row1 + x0];
        const v11 = coarse[row1 + x0 + 1];
        const v = (v00 * (1 - dx) + v10 * dx) * (1 - dy) + (v01 * (1 - dx) + v11 * dx) * dy;
        const [r, g, b] = mode === 'prob' ? snowProbBandColor(v) : snowSpreadBandColor(v);
        const idx = (y * rw + x) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, W, H);
  }

  // 2. Draw Arkansas county lines, surrounding state borders (black), and bold Arkansas state outline
  const drawFeats = (feats: any[], stroke: string, lineW: number) => {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lineW;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (const f of feats) {
      const geom = f.geometry;
      if (!geom) continue;
      const polys =
        geom.type === 'Polygon'
          ? [geom.coordinates]
          : geom.type === 'MultiPolygon'
            ? geom.coordinates
            : [];
      for (const poly of polys) {
        const ring = poly[0];
        if (!ring?.length) continue;
        ctx.beginPath();
        for (let i = 0; i < ring.length; i++) {
          const [lo, la] = ring[i] as [number, number];
          const px = lonToX(lo);
          const py = latToY(la);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.stroke();
      }
    }
  };

  const usFeats = domainGeo?.us_states?.features || [];
  const otherStates = usFeats.filter((f: any) => f.properties?.name !== 'Arkansas');
  const arState = usFeats.filter((f: any) => f.properties?.name === 'Arkansas');
  const arCounties = domainGeo?.ar_counties?.features || [];

  // Subtle county boundaries readable over both pale blue/yellow and dark charcoal
  drawFeats(arCounties, 'rgba(255, 255, 255, 0.22)', 1.5);
  drawFeats(arCounties, 'rgba(15, 23, 42, 0.52)', 1.0);
  drawFeats(otherStates, '#000000', 2.4);
  drawFeats(arState, '#000000', 4.4);
  drawFeats(arState, '#ffffff', 2.1);

  // 3. Highlight user's selected Arkansas location pin if inside map bounds
  if (
    userLoc &&
    userLoc.lat >= minLat + 0.1 &&
    userLoc.lat <= maxLat - 0.1 &&
    userLoc.lon >= minLon + 0.1 &&
    userLoc.lon <= maxLon - 0.1
  ) {
    const ux = lonToX(userLoc.lon);
    const uy = latToY(userLoc.lat);
    ctx.save();
    ctx.beginPath();
    ctx.arc(ux, uy, 8, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(245, 158, 11, 0.32)';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(ux, uy, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = '#f59e0b';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#ffffff';
    ctx.stroke();
    ctx.restore();
  }

  // 4. Draw crisp, non-overlapping city value + name labels
  ctx.save();
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';

  for (const pt of points) {
    const isSelected = selectedCity === pt.name;
    if (!SNOW_MAP_LABELED_CITIES.has(pt.name) && !isSelected) continue;
    const cx = lonToX(pt.lon);
    const cy = latToY(pt.lat);
    const rawVal = getVal(pt);
    const valStr =
      mode === 'prob'
        ? `${Math.round(rawVal)}%`
        : rawVal < 0.05
          ? '0"'
          : rawVal >= 10
            ? `${Math.round(rawVal)}"`
            : `${rawVal.toFixed(1)}"`;

    // Value label (bold, high-contrast halo)
    ctx.font = isSelected ? '900 22px system-ui, sans-serif' : '800 18px system-ui, sans-serif';
    ctx.lineWidth = 4.5;
    ctx.strokeStyle = 'rgba(9, 13, 22, 0.92)';
    ctx.strokeText(valStr, cx, cy - 7);
    ctx.fillStyle = isSelected ? '#fde047' : '#ffffff';
    ctx.fillText(valStr, cx, cy - 7);

    // City name right underneath
    ctx.font = isSelected ? '800 13.5px system-ui, sans-serif' : '700 12.5px system-ui, sans-serif';
    ctx.lineWidth = 3.8;
    ctx.strokeStyle = 'rgba(9, 13, 22, 0.92)';
    ctx.strokeText(pt.name, cx, cy + 10);
    ctx.fillStyle = isSelected ? '#fef08a' : '#f1f5f9';
    ctx.fillText(pt.name, cx, cy + 10);
  }
  ctx.restore();
}

function ArkansasSnowPotentialSection({
  snow,
  domainGeo,
  userLoc,
  compact,
}: {
  snow: LongRangeSnowOutlook;
  domainGeo: DomainGeoJson | null;
  userLoc: { name: string; lat: number; lon: number };
  compact: boolean;
}) {
  const [probThreshold, setProbThreshold] = useState<SnowProbThreshold>('dusting');
  const [spreadMetric, setSpreadMetric] = useState<SnowSpreadMetric>('p90');
  const [selectedCity, setSelectedCity] = useState<string | null>(null);

  const probCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const spreadCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (probCanvasRef.current) {
      drawArkansasSnowCanvas(
        probCanvasRef.current,
        snow.points,
        'prob',
        probThreshold,
        spreadMetric,
        domainGeo,
        selectedCity,
        userLoc
      );
    }
    if (spreadCanvasRef.current) {
      drawArkansasSnowCanvas(
        spreadCanvasRef.current,
        snow.points,
        'spread',
        probThreshold,
        spreadMetric,
        domainGeo,
        selectedCity,
        userLoc
      );
    }
  }, [snow, probThreshold, spreadMetric, domainGeo, selectedCity, userLoc]);

  const handleCanvasPointer = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;
    const { minLat, maxLat, minLon, maxLon } = SNOW_MAP_BOUNDS;
    const latToMercY = (lat: number) => Math.log(Math.tan(Math.PI / 4 + (lat * Math.PI) / 360));
    const mercYToLat = (y: number) => ((2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180) / Math.PI;
    const mercNorth = latToMercY(maxLat);
    const mercSouth = latToMercY(minLat);
    const lon = minLon + nx * (maxLon - minLon);
    const lat = mercYToLat(mercNorth - ny * (mercNorth - mercSouth));

    let best: LongRangeSnowPoint | null = null;
    let bestD2 = Infinity;
    for (const pt of snow.points) {
      const d2 = (pt.lat - lat) ** 2 + (pt.lon - lon) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = pt;
      }
    }
    if (best && bestD2 < 0.35) {
      setSelectedCity(best.name);
    } else {
      setSelectedCity(null);
    }
  };

  const activePoint = useMemo(() => {
    if (selectedCity) {
      return snow.points.find((p) => p.name === selectedCity) || null;
    }
    // Default readout to the nearest Arkansas anchor to the user's selected location
    let best: LongRangeSnowPoint | null = null;
    let bestD2 = Infinity;
    for (const pt of snow.points) {
      const d2 = (pt.lat - userLoc.lat) ** 2 + (pt.lon - userLoc.lon) ** 2;
      if (d2 < bestD2) {
        bestD2 = d2;
        best = pt;
      }
    }
    return best;
  }, [snow.points, selectedCity, userLoc.lat, userLoc.lon]);

  const probTitle =
    probThreshold === 'dusting'
      ? 'Probability of At Least a Dusting (≥ 0.1")'
      : probThreshold === '1in'
        ? 'Probability of At Least 1 Inch (≥ 1")'
        : 'Probability of At Least 3 Inches (≥ 3")';

  const spreadTitle =
    spreadMetric === 'max'
      ? 'Extreme Outlier (1–2% Worst Case — NOT a Forecast)'
      : 'High-End Scenario (1-in-10 Chance)';

  return (
    <div className="rounded-2xl border border-sky-500/30 dark:border-sky-500/25 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-4 shadow-sm">
      {/* Header Bar */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-extrabold uppercase tracking-wider bg-sky-500/15 text-sky-800 dark:text-sky-300 border border-sky-500/35">
              <Snowflake className="w-3.5 h-3.5" />
              Days 6–14 Arkansas Snow Potential
            </span>
            {snow.peak_day_label && snow.max_dusting_prob_pct >= 5 && (
              <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-amber-500/15 text-amber-800 dark:text-amber-300 border border-amber-500/35">
                Peak Signal: {snow.peak_day_label}
              </span>
            )}
          </div>
          <h2 className="font-editorial text-lg sm:text-xl font-bold text-slate-900 dark:text-white">
            {snow.headline}
          </h2>
        </div>

        <span className="text-[11px] font-mono px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-700">
          {snow.member_count} Global Model Runs (Euro · U.S. · Canadian)
        </span>
      </div>

      {/* Side-by-Side Dual Arkansas Maps (Stacks cleanly on Phone & Tablet — Zero Side Scroll!) */}
      <div className={`grid gap-4 ${compact ? 'grid-cols-1' : 'grid-cols-1 lg:grid-cols-2'}`}>
        {/* LEFT PANEL: Probability of Snow */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 overflow-hidden flex flex-col">
          <div className="bg-gradient-to-r from-[#102a54] to-[#1d447d] text-white px-3.5 py-2.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs sm:text-sm font-bold tracking-tight">{probTitle}</span>
              <span className="text-[10px] font-mono text-sky-200">{snow.window_label}</span>
            </div>
            {/* Threshold Pills */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1">
                {(
                  [
                    ['dusting', '≥ 0.1" Dusting'],
                    ['1in', '≥ 1"'],
                    ['3in', '≥ 3"'],
                  ] as [SnowProbThreshold, string][]
                ).map(([id, lbl]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setProbThreshold(id)}
                    className={`px-2 py-0.5 rounded text-[11px] font-bold transition cursor-pointer ${
                      probThreshold === id
                        ? 'bg-sky-300 text-slate-950 shadow-sm'
                        : 'bg-slate-900/45 text-slate-200 hover:bg-slate-900/70'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              {/* Compact Color Scale */}
              <div className="flex items-center gap-1 text-[10px] font-mono text-sky-100">
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#3f444c] border border-white/25" title="<5%" />
                <span>&lt;5%</span>
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#e0ecfc]" title="5–14%" />
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#86bcfc]" title="25–39%" />
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#2563eb]" title="55–69%" />
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#1d4ed8]" title="70%+" />
                <span>70%+</span>
              </div>
            </div>
          </div>

          <div className="relative w-full aspect-[5/4] bg-[#3f444c]">
            <canvas
              ref={probCanvasRef}
              onClick={handleCanvasPointer}
              onMouseMove={handleCanvasPointer}
              onMouseLeave={() => setSelectedCity(null)}
              className="w-full h-full block cursor-crosshair"
              aria-label={probTitle}
            />
          </div>
        </div>

        {/* RIGHT PANEL: Extreme Max / High-End Outlier Spread */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 overflow-hidden flex flex-col">
          <div className="bg-gradient-to-r from-[#231942] to-[#3b1d54] text-white px-3.5 py-2.5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs sm:text-sm font-bold tracking-tight">{spreadTitle}</span>
              <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-rose-500/25 border border-rose-400/50 text-[10px] font-extrabold text-rose-200 uppercase">
                <AlertTriangle className="w-3 h-3" />
                High Uncertainty
              </span>
            </div>
            {/* Spread Mode Pills + Color Scale */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1">
                {(
                  [
                    ['p90', 'High-End (1-in-10)'],
                    ['max', 'Extreme Outlier (1–2%)'],
                  ] as [SnowSpreadMetric, string][]
                ).map(([id, lbl]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => setSpreadMetric(id)}
                    className={`px-2 py-0.5 rounded text-[11px] font-bold transition cursor-pointer ${
                      spreadMetric === id
                        ? 'bg-amber-400 text-slate-950 shadow-sm'
                        : 'bg-slate-900/45 text-slate-200 hover:bg-slate-900/70'
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-1 text-[10px] font-mono text-amber-100">
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#3f444c] border border-white/25" title='<0.5"' />
                <span>0&quot;</span>
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#9a9e32]" title='0.5-1.4"' />
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#facc15]" title='1.5-2.4"' />
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#fb923c]" title='2.5-3.9"' />
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#dc2626]" title='4-5.9"' />
                <span className="inline-block w-3 h-2.5 rounded-sm bg-[#6b1037]" title='6"+' />
                <span>6&quot;+</span>
              </div>
            </div>
          </div>

          <div className="relative w-full aspect-[5/4] bg-[#3f444c]">
            <canvas
              ref={spreadCanvasRef}
              onClick={handleCanvasPointer}
              onMouseMove={handleCanvasPointer}
              onMouseLeave={() => setSelectedCity(null)}
              className="w-full h-full block cursor-crosshair"
              aria-label={spreadTitle}
            />
          </div>
        </div>
      </div>

      {/* Live City Readout Strip (Hover or Tap Anywhere Across All 26 Arkansas Anchors) */}
      {activePoint && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 rounded-xl bg-slate-100/90 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700/80 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-bold text-slate-900 dark:text-white">
              {selectedCity ? 'Inspecting:' : `Closest city to ${userLoc.name}:`} {activePoint.name} ({activePoint.region})
            </span>
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              (Tap or hover map to inspect all 26 cities)
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
            <span className="text-sky-700 dark:text-sky-300 font-bold">
              Dusting: {activePoint.prob_dusting_pct}%
            </span>
            <span className="text-indigo-700 dark:text-indigo-300 font-bold">
              ≥1&quot;: {activePoint.prob_1in_pct}%
            </span>
            <span className="text-slate-700 dark:text-slate-300">
              ≥3&quot;: {activePoint.prob_3in_pct}%
            </span>
            <span className="text-amber-700 dark:text-amber-300 font-bold">
              High-End (1-in-10): {activePoint.p90_in.toFixed(1)}&quot;
            </span>
            <span className="text-rose-700 dark:text-rose-300 font-bold">
              Extreme Outlier: {activePoint.max_outlier_in.toFixed(1)}&quot;
            </span>
          </div>
        </div>
      )}

      {/* Bottom Meteorologist Caution Box (NWS-Style Plain-English Context & High-Uncertainty Warning) */}
      <div className="rounded-xl border-2 border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950/75 p-3.5 sm:p-4 space-y-2">
        <ul className="space-y-2">
          {snow.bullets.map((bullet, idx) => {
            const isUncertainty = bullet.startsWith('High Uncertainty:');
            return (
              <li
                key={idx}
                className="flex items-start gap-2.5 text-xs sm:text-sm text-slate-800 dark:text-slate-200 leading-relaxed"
              >
                <span
                  className={`mt-1.5 w-2 h-2 rounded-full shrink-0 ${
                    isUncertainty ? 'bg-rose-500' : 'bg-sky-500'
                  }`}
                />
                <span>
                  {isUncertainty ? (
                    <>
                      <strong className="text-rose-700 dark:text-rose-400 underline decoration-rose-500/60 underline-offset-2">
                        High Uncertainty:
                      </strong>
                      {bullet.slice('High Uncertainty:'.length)}
                    </>
                  ) : (
                    bullet
                  )}
                </span>
              </li>
            );
          })}
        </ul>
      </div>
    </div>
  );
}

export function LongRangePage({
  data,
  loading,
  error,
  seasonalData,
  seasonalLoading,
  seasonalError,
  domainGeo,
  theme,
  viewMode,
  onRetry,
  onRetrySeasonal,
  onOpenLearnLongRange,
}: LongRangePageProps) {
  const [horizon, setHorizon] = useState<HorizonTab>('6-10');
  const [selectedMapId, setSelectedMapId] = useState<string>('days_6_10');
  const [layerMode, setLayerMode] = useState<MapLayerMode>('upper_air');
  const [cpcSubLayer, setCpcSubLayer] = useState<CpcSubLayer>('temp');
  const [sharePreview, setSharePreview] = useState<{
    url: string;
    isObjectUrl: boolean;
    blob: Blob | null;
    filename: string;
  } | null>(null);
  const [shareStatus, setShareStatus] = useState<string | null>(null);

  const handleHorizonChange = (next: HorizonTab) => {
    setHorizon(next);
    if (next === '6-10') {
      if (data?.maps?.some((m) => m.id === 'days_6_10')) setSelectedMapId('days_6_10');
    } else if (next === '8-14') {
      const keyMap = data?.maps?.find((m) => m.id === 'key_system');
      const keyIn814 = keyMap && data?.days?.some((d) => d.date === keyMap.valid_date && d.day_offset >= 8);
      if (keyIn814) {
        setSelectedMapId('key_system');
      } else if (data?.maps?.some((m) => m.id === 'days_8_14')) {
        setSelectedMapId('days_8_14');
      }
    }
  };

  const closeSharePreview = () => {
    setSharePreview((prev) => {
      if (prev?.isObjectUrl) {
        try {
          URL.revokeObjectURL(prev.url);
        } catch {
          // ignore
        }
      }
      return null;
    });
    setShareStatus(null);
  };

  useEffect(() => {
    return () => {
      if (sharePreview?.isObjectUrl) {
        try {
          URL.revokeObjectURL(sharePreview.url);
        } catch {
          // ignore
        }
      }
    };
  }, [sharePreview]);

  useEffect(() => {
    if (!sharePreview) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeSharePreview();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [sharePreview]);

  const handleOpenAndDownloadShareGraphic = () => {
    if (!data) return;
    setShareStatus(null);
    const shareHorizonLabel = horizon === '6-10' ? 'Days 6–10' : 'Days 8–14';
    const canvas = buildBrandedShareGraphicCanvas(
      data,
      activeMap,
      layerMode,
      domainGeo,
      shareHorizonLabel,
      filteredStats?.windowLabel
    );
    if (!canvas) {
      setShareStatus('Could not render share graphic on this device.');
      return;
    }
    const filename = `heeler-long-range-${activeMap?.valid_date || 'outlook'}.png`;
    const finalize = (url: string, isObjectUrl: boolean, blob: Blob | null) => {
      setSharePreview((prev) => {
        if (prev?.isObjectUrl) {
          try {
            URL.revokeObjectURL(prev.url);
          } catch {
            // ignore
          }
        }
        return { url, isObjectUrl, blob, filename };
      });
      // Immediately trigger browser download AND keep preview open so iOS/mobile/desktop users can view, share, or save
      triggerFileDownload(url, filename);
    };

    if (typeof canvas.toBlob === 'function') {
      canvas.toBlob(
        (blob) => {
          if (blob) {
            const objUrl = URL.createObjectURL(blob);
            finalize(objUrl, true, blob);
          } else {
            finalize(canvas.toDataURL('image/png'), false, null);
          }
        },
        'image/png'
      );
    } else {
      finalize(canvas.toDataURL('image/png'), false, null);
    }
  };

  const handleNativeShareGraphic = async () => {
    if (!sharePreview?.blob) return;
    try {
      const file = new File([sharePreview.blob], sharePreview.filename, { type: 'image/png' });
      const nav = navigator as Navigator & {
        canShare?: (d: { files?: File[] }) => boolean;
        share?: (d: { title?: string; text?: string; files?: File[] }) => Promise<void>;
      };
      if (nav.share && (!nav.canShare || nav.canShare({ files: [file] }))) {
        await nav.share({
          title: 'Heeler Weather Network — Extended Pattern Outlook',
          text: data?.pattern_headline || 'Arkansas Days 6–14 Extended Pattern Outlook',
          files: [file],
        });
        setShareStatus('Shared cleanly!');
        return;
      }
      triggerFileDownload(sharePreview.url, sharePreview.filename);
      setShareStatus('Download triggered — or press & hold the image to save to Photos.');
    } catch (e) {
      if ((e as Error)?.name !== 'AbortError') {
        triggerFileDownload(sharePreview.url, sharePreview.filename);
      }
    }
  };

  const compact = viewMode === 'phone' || viewMode === 'tablet';

  const activeMap: LongRangeMapSnapshot | null = useMemo(() => {
    if (!data?.maps?.length) return null;
    return data.maps.find((m) => m.id === selectedMapId) || data.maps[0];
  }, [data, selectedMapId]);

  const overlayDataUrl = useMemo(() => {
    if (!activeMap || layerMode === 'cpc') return '';
    return renderPatternOverlayDataUrl(activeMap, layerMode);
  }, [activeMap, layerMode]);

  const mapDivRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const tileLayerRef = useRef<L.TileLayer | null>(null);
  const overlayLayerRef = useRef<L.LayerGroup | null>(null);

  const markerIcons = useMemo(() => {
    const makeIcon = (kind: string) => {
      const safeKind = kind === 'L' ? 'L' : 'H';
      return L.divIcon({
        className: 'heeler-synoptic-icon',
        html: `<div style="display:flex;flex-direction:column;align-items:center;transform:translate(-50%,-50%);pointer-events:none;">
          <div style="font-size:28px;font-weight:900;line-height:1;color:${safeKind === 'L' ? '#38bdf8' : '#fbbf24'};-webkit-text-stroke:1.5px #020617;text-shadow:0 0 3px #020617, 0 2px 6px rgba(2,6,23,0.95);">${safeKind}</div>
          <div style="margin-top:2px;padding:1px 6px;border-radius:999px;background:rgba(15,23,42,0.88);color:#f8fafc;font-size:10px;font-weight:700;white-space:nowrap;border:1px solid rgba(255,255,255,0.28);">${safeKind === 'L' ? 'Upper Low' : 'Upper Ridge'}</div>
        </div>`,
        iconSize: [0, 0],
      });
    };
    return { makeIcon };
  }, []);

  const dark = theme !== 'light';

  const isSixToTen = horizon === '6-10';
  const isShortRangeTab = horizon === '6-10' || horizon === '8-14';
  const activeCpcRange: '6_10' | '8_14' = isSixToTen ? '6_10' : '8_14';

  const filteredDays = useMemo(() => {
    if (!data?.days?.length) return [];
    if (horizon === '6-10') {
      const sub = data.days.filter((d) => d.day_offset >= 6 && d.day_offset <= 10);
      return sub.length > 0 ? sub : data.days;
    }
    const sub = data.days.filter((d) => d.day_offset >= 8 && d.day_offset <= 14);
    return sub.length > 0 ? sub : data.days;
  }, [data, horizon]);

  const activeKeyDayDate = useMemo(() => {
    if (!filteredDays.length) return null;
    const explicit = filteredDays.find((d) => d.is_key_system_day);
    if (explicit) return explicit.date;
    let best = filteredDays[0];
    let bestScore = -1;
    for (const d of filteredDays) {
      const score = d.precip_prob_pct * 3 + d.frozen_member_pct * 4 + Math.abs(d.temp_anomaly_f);
      if (score > bestScore) {
        bestScore = score;
        best = d;
      }
    }
    return best.date;
  }, [filteredDays]);

  const visibleSpecialEvents = useMemo(() => {
    if (!data) return [];
    const list = data.special_events?.length
      ? data.special_events
      : data.special_event
        ? [data.special_event]
        : [];
    return list.filter((ev) => {
      const offsets = ev.day_offsets ?? [];
      if (offsets.length === 0) return true;
      return horizon === '6-10'
        ? offsets.some((o) => o >= 6 && o <= 10)
        : offsets.some((o) => o >= 8 && o <= 14);
    });
  }, [data, horizon]);

  const filteredStats = useMemo(() => {
    if (!data) return null;
    const list = filteredDays.length > 0 ? filteredDays : data.days;
    if (!list.length) return null;
    const windowLabel =
      list.length === 1
        ? list[0].day_label
        : `${list[0].day_label} – ${list[list.length - 1].day_label}`;
    const avgSpread = Math.round(
      list.reduce((s, d) => s + d.spread_deg_f, 0) / Math.max(1, list.length)
    );
    const spreadLevel =
      avgSpread <= 11
        ? 'Low Spread'
        : avgSpread <= 19
          ? 'Moderate Spread'
          : 'High Spread';
    // Match Official NOAA CPC by using daily MEAN temp ((high + low)/2 - (normal_high + normal_low)/2)
    const avgAnom =
      list.reduce(
        (s, d) =>
          s + ((d.high_p50_f + d.low_p50_f) / 2 - (d.normal_high_f + d.normal_low_f) / 2),
        0
      ) / Math.max(1, list.length);
    const maxPrecip = Math.max(...list.map((d) => d.precip_prob_pct));
    const avgPrecip = Math.round(
      list.reduce((s, d) => s + d.precip_prob_pct, 0) / Math.max(1, list.length)
    );
    const maxFrozen = Math.max(...list.map((d) => d.frozen_member_pct));
    const tempTrendLabel =
      avgAnom >= 2.5
        ? `Warmer (+${avgAnom.toFixed(1)}°F vs avg)`
        : avgAnom <= -2.5
          ? `Cooler (${avgAnom.toFixed(1)}°F vs avg)`
          : `Near Normal (${avgAnom >= 0 ? '+' : ''}${avgAnom.toFixed(1)}°F)`;
    const tempTrendPct = Math.max(18, Math.min(95, Math.round(50 + avgAnom * 4)));
    const precipLabel =
      maxPrecip >= 60
        ? 'Active Rain Signal'
        : maxPrecip >= 35
          ? 'Passing Shower Odds'
          : maxPrecip >= 20
            ? 'Light / Spotty Odds'
            : 'Mostly Dry Pattern';
    const hazardLabel =
      maxFrozen >= 25
        ? 'Wintry Mix Signal'
        : maxFrozen >= 10
          ? 'Low Wintry Signal'
          : 'No Major Winter Signal';
    return {
      windowLabel,
      avgSpread,
      spreadLevel,
      avgAnom,
      tempTrendLabel,
      tempTrendPct,
      precipLabel,
      maxPrecip,
      avgPrecip,
      hazardLabel,
      maxFrozen,
    };
  }, [data, filteredDays]);

  // Initialize Leaflet map once when 6–10 or 8–14 Day container mounts (100% FOSS OpenStreetMap — zero API keys/watermarks!)
  useEffect(() => {
    if (!isShortRangeTab || !mapDivRef.current || mapRef.current) return;
    const map = L.map(mapDivRef.current, {
      center: [34.8, -92.35],
      zoom: viewMode === 'phone' ? 6.25 : 6.75,
      zoomSnap: 0.25,
      zoomDelta: 0.5,
      minZoom: 4.5,
      maxZoom: 9,
      maxBounds: [
        [24.5, -109.5],
        [47.5, -78.5],
      ],
      maxBoundsViscosity: 0.85,
      scrollWheelZoom: false,
      zoomControl: true,
    });

    // Dedicated z-index panes so black US state borders & white Arkansas border always sit crisply ABOVE model shading
    const patternPane = map.createPane('patternOverlayPane');
    patternPane.style.zIndex = '410';
    patternPane.style.pointerEvents = 'none';
    const bordersPane = map.createPane('stateBordersPane');
    bordersPane.style.zIndex = '450';
    bordersPane.style.pointerEvents = 'none';
    const markersPane = map.createPane('synopticMarkerPane');
    markersPane.style.zIndex = '520';

    const tl = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> (ODbL) · Heeler Weather Network',
      maxZoom: 18,
      detectRetina: true,
      className: dark ? 'heeler-osm-dark' : 'heeler-osm-light',
    }).addTo(map);
    tl.bringToBack();

    const group = L.layerGroup().addTo(map);
    const ro = new ResizeObserver(() => {
      map.invalidateSize({ animate: false });
    });
    ro.observe(mapDivRef.current);
    mapRef.current = map;
    tileLayerRef.current = tl;
    overlayLayerRef.current = group;
    return () => {
      ro.disconnect();
      try {
        map.stop();
        map.off();
        map.remove();
      } catch {
        // ignore leaflet teardown race
      }
      mapRef.current = null;
      tileLayerRef.current = null;
      overlayLayerRef.current = null;
    };
  }, [Boolean(data), isShortRangeTab]);

  // Keep Arkansas framed tightly when switching between Phone / Tablet / Desktop view modes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    map.setView([34.8, -92.35], viewMode === 'phone' ? 6.25 : 6.75, { animate: false });
  }, [viewMode]);

  // Update OpenStreetMap dark/light filter cleanly when theme changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (tileLayerRef.current) tileLayerRef.current.remove();
    const tl = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> (ODbL) · Heeler Weather Network',
      maxZoom: 18,
      detectRetina: true,
      className: dark ? 'heeler-osm-dark' : 'heeler-osm-light',
    }).addTo(map);
    tl.bringToBack();
    tileLayerRef.current = tl;
  }, [dark]);

  // Sync map overlays: smooth bicubic pattern (or CPC PNG), crisp BLACK surrounding US states, WHITE Arkansas border, L/H markers & pin
  useEffect(() => {
    const group = overlayLayerRef.current;
    if (!group || !data) return;
    group.clearLayers();

    if (layerMode !== 'cpc' && activeMap && overlayDataUrl) {
      L.imageOverlay(
        overlayDataUrl,
        [
          [activeMap.min_lat, activeMap.min_lon],
          [activeMap.max_lat, activeMap.max_lon],
        ],
        { opacity: 0.78, pane: 'patternOverlayPane' }
      ).addTo(group);
    } else if (layerMode === 'cpc') {
      const cpcUrl =
        activeCpcRange === '6_10'
          ? cpcSubLayer === 'temp'
            ? data.cpc_6_10_temp_overlay_url || data.cpc_temp_overlay_url
            : data.cpc_6_10_precip_overlay_url || data.cpc_precip_overlay_url
          : cpcSubLayer === 'temp'
            ? data.cpc_temp_overlay_url
            : data.cpc_precip_overlay_url;
      if (cpcUrl) {
        L.imageOverlay(
          cpcUrl,
          [
            [25, -108],
            [47, -80],
          ],
          { opacity: 0.66, pane: 'patternOverlayPane' }
        ).addTo(group);
      }
    }

    // All surrounding US States outlined in crisp BLACK for instant geographic reference
    if (domainGeo?.us_states?.features?.length) {
      const otherStates = {
        type: 'FeatureCollection',
        features: domainGeo.us_states.features.filter((f: any) => f.properties?.name !== 'Arkansas'),
      };
      const arkansasState = {
        type: 'FeatureCollection',
        features: domainGeo.us_states.features.filter((f: any) => f.properties?.name === 'Arkansas'),
      };
      L.geoJSON(otherStates as any, {
        pane: 'stateBordersPane',
        style: {
          color: '#000000',
          weight: 1.8,
          opacity: 0.92,
          fillOpacity: 0,
        },
        interactive: false,
      }).addTo(group);

      // Arkansas counties subtle white interior + bold bright WHITE outer state border
      if (domainGeo?.ar_counties) {
        L.geoJSON(domainGeo.ar_counties, {
          pane: 'stateBordersPane',
          style: {
            color: '#ffffff',
            weight: 0.85,
            opacity: 0.62,
            fillColor: '#ffffff',
            fillOpacity: 0.06,
          },
          interactive: false,
        }).addTo(group);
      }

      L.geoJSON(arkansasState as any, {
        pane: 'stateBordersPane',
        style: {
          color: '#ffffff',
          weight: 2.6,
          opacity: 1,
          fillOpacity: 0,
        },
        interactive: false,
      }).addTo(group);
    } else if (domainGeo?.ar_counties) {
      L.geoJSON(domainGeo.ar_counties, {
        pane: 'stateBordersPane',
        style: {
          color: '#ffffff',
          weight: 1.2,
          opacity: 0.8,
          fillColor: '#ffffff',
          fillOpacity: 0.08,
        },
        interactive: false,
      }).addTo(group);
    }

    if (
      layerMode === 'upper_air' &&
      activeMap?.markers &&
      Number.isFinite(activeMap.min_lat) &&
      Number.isFinite(activeMap.max_lat) &&
      Number.isFinite(activeMap.min_lon) &&
      Number.isFinite(activeMap.max_lon)
    ) {
      const latMargin = Math.min(1.0, Math.max(0, (activeMap.max_lat - activeMap.min_lat) * 0.25));
      const lonMargin = Math.min(1.5, Math.max(0, (activeMap.max_lon - activeMap.min_lon) * 0.25));
      const minLatInset = activeMap.min_lat + latMargin;
      const maxLatInset = activeMap.max_lat - latMargin;
      const minLonInset = activeMap.min_lon + lonMargin;
      const maxLonInset = activeMap.max_lon - lonMargin;
      for (const m of activeMap.markers) {
        if (!Number.isFinite(m.lat) || !Number.isFinite(m.lon)) continue;
        // Keep L/H markers at their true synoptic position while gently insetting strictly at the grid edge
        const clampedLat = Math.max(minLatInset, Math.min(maxLatInset, m.lat));
        const clampedLon = Math.max(minLonInset, Math.min(maxLonInset, m.lon));
        L.marker([clampedLat, clampedLon], {
          icon: markerIcons.makeIcon(m.kind),
          pane: 'synopticMarkerPane',
          interactive: false,
        }).addTo(group);
      }
    }

    const pin = L.circleMarker([data.location.lat, data.location.lon], {
      radius: 6,
      color: '#ffffff',
      weight: 2,
      fillColor: '#f59e0b',
      fillOpacity: 1,
      pane: 'synopticMarkerPane',
    }).addTo(group);
    pin.bindTooltip(`${escapeHtml(data.location.name)}, ${escapeHtml(data.location.state)}`, {
      direction: 'top',
      offset: [0, -6],
      permanent: !compact,
    });
  }, [data, horizon, activeMap, overlayDataUrl, layerMode, cpcSubLayer, activeCpcRange, domainGeo, theme, compact, markerIcons]);

  const horizonSwitcher = (
    <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-2 sm:p-2.5 shadow-sm flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-1.5" role="tablist" aria-label="Long-Range Forecast Horizon">
        {(
          [
            ['6-10', '6–10 Days', 'Next week trend'],
            ['8-14', '8–14 Days', 'Week 2 trend'],
            ['1m', '1-Month Outlook', 'Next 30 days'],
            ['3m', '3-Month Seasonal', 'Next 3 months'],
          ] as [HorizonTab, string, string][]
        ).map(([id, title, sub]) => {
          const active = horizon === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => handleHorizonChange(id)}
              className={`px-3 py-2 rounded-xl text-left transition cursor-pointer border ${
                active
                  ? 'bg-indigo-600 text-white border-indigo-500 shadow-sm'
                  : 'bg-slate-50 dark:bg-slate-800/70 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700 hover:border-indigo-400'
              }`}
            >
              <div className="text-xs font-extrabold leading-tight">{title}</div>
              <div
                className={`text-[10px] font-mono leading-tight mt-0.5 ${
                  active ? 'text-indigo-100' : 'text-slate-500 dark:text-slate-400'
                }`}
              >
                {sub}
              </div>
            </button>
          );
        })}
      </div>
      <div className="text-[11px] text-slate-500 dark:text-slate-400 px-1">
        Heeler projections directly alongside NOAA&apos;s official climate outlooks
      </div>
    </div>
  );

  if (horizon === '1m' || horizon === '3m') {
    const activeSeasonal =
      seasonalData ? (horizon === '1m' ? seasonalData.one_month : seasonalData.three_month) : null;
    return (
      <div className="space-y-4">
        {horizonSwitcher}
        {seasonalLoading && !seasonalData && (
          <ForecastLoadingCard
            accent="indigo"
            title={
              horizon === '1m'
                ? 'Loading 1-Month Sub-Seasonal Outlook...'
                : 'Loading 3-Month Seasonal Climate Outlook...'
            }
            detail="Loading long-range climate projections, Official NOAA outlooks, and El Niño / La Niña status..."
          />
        )}
        {seasonalError && !seasonalData && (
          <div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-center space-y-3">
            <p className="text-sm font-semibold text-rose-700 dark:text-rose-300">
              Could not load the {horizon === '1m' ? '1-Month' : '3-Month Seasonal'} Outlook right now.
            </p>
            <p className="text-xs text-slate-600 dark:text-slate-400">{seasonalError}</p>
            <button
              type="button"
              onClick={onRetrySeasonal}
              className="px-4 py-2 rounded-lg bg-sky-600 text-white text-xs font-bold hover:bg-sky-500 transition cursor-pointer"
            >
              Retry Seasonal Model
            </button>
          </div>
        )}
        {seasonalLoading && seasonalData && (
          <ForecastUpdatingBanner
            accent="indigo"
            message={`Refreshing ${horizon === '1m' ? '1-Month' : '3-Month Seasonal'} Climate Outlook...`}
            detail="Updating hindcast-debiased NOAA NMME, ECMWF EC46/SEAS5 climate ensembles, and Official NOAA CPC outlooks..."
          />
        )}
        {seasonalData && activeSeasonal && (
          <SeasonalOutlookView
            horizon={activeSeasonal}
            enso={seasonalData.enso}
            aiBriefing={seasonalData.ai_briefing}
            aiModelUsed={seasonalData.ai_model_used}
            updatedAtLabel={seasonalData.updated_at_label}
            modelSources={seasonalData.model_sources}
            domainGeo={domainGeo}
            theme={theme}
            viewMode={viewMode}
            userLoc={data?.location ?? null}
          />
        )}
      </div>
    );
  }

  if (loading && !data) {
    return (
      <div className="space-y-4">
        {horizonSwitcher}
        <ForecastLoadingCard
          accent="indigo"
          title="Preparing Days 6–14 Long Range Pattern Outlook..."
          detail="Blending 203–211 sampled global ensemble runs across 4–5 centers (U.S., Euro, German DWD [Days 6–7], Canadian &amp; U.K. models), jet stream pattern maps, official NOAA outlooks, and Arkansas snow odds..."
        />
      </div>
    );
  }

  if (error && !data) {
    return (
      <div className="space-y-4">
        {horizonSwitcher}
        <div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-6 text-center space-y-3">
          <p className="text-sm font-semibold text-rose-700 dark:text-rose-300">
            Could not load the Days 6–14 Long Range Pattern Outlook right now.
          </p>
          <p className="text-xs text-slate-600 dark:text-slate-400">{error}</p>
          <button
            onClick={onRetry}
            className="px-4 py-2 rounded-lg bg-sky-600 text-white text-xs font-bold hover:bg-sky-500 transition"
          >
            Retry Long Range Model
          </button>
        </div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="space-y-4">
        {horizonSwitcher}
        <ForecastLoadingCard
          accent="indigo"
          title="Preparing Days 6–14 Long Range Pattern Outlook..."
          detail="Loading multi-center 203–211-member Dual-AI ensemble spreads, 500mb steering maps, and Official NOAA CPC comparisons..."
        />
      </div>
    );
  }

  const activeSpreadLevel = filteredStats?.spreadLevel ?? data.spread_level;
  const spreadTone =
    activeSpreadLevel === 'Low Spread'
      ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border-emerald-500/35'
      : activeSpreadLevel === 'Moderate Spread'
        ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35'
        : 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35';

  // Global temperature scale across Days 6-14 for proportional range bars
  const allTemps = filteredDays.flatMap((d) => [d.low_p10_f, d.high_p90_f, d.normal_high_f, d.normal_low_f]);
  const scaleMin = Math.min(...allTemps, 20) - 4;
  const scaleMax = Math.max(...allTemps, 65) + 4;
  const pctOnScale = (t: number) => Math.max(0, Math.min(100, ((t - scaleMin) / Math.max(1, scaleMax - scaleMin)) * 100));

  const rawMemberCount = data.ensemble_member_count === 243 ? 211 : data.ensemble_member_count || 0;
  const activeMemberCount =
    !isSixToTen && rawMemberCount > 203
      ? 203
      : rawMemberCount || (isSixToTen ? 211 : 203);
  const activeCentersDesc =
    rawMemberCount >= 100
      ? isSixToTen && rawMemberCount > 203
        ? 'U.S., Euro, German DWD [Days 6–7], Canadian & U.K. models'
        : 'U.S., Euro, Canadian & U.K. models (4 centers)'
      : 'Direct AWS S3 Dual-AI Euro AIFS-ENS + NOAA AI-GEFS backup';

  const sliceBadgeText = isSixToTen
    ? `Days 6–10 Outlook · ${filteredStats?.windowLabel || data.window_label}`
    : `Days 8–14 Outlook · ${filteredStats?.windowLabel || data.window_label}`;

  const activeCpcTemp = isSixToTen ? data.cpc_6_10_temp : data.cpc_8_14_temp;
  const activeCpcPrecip = isSixToTen ? data.cpc_6_10_precip : data.cpc_8_14_precip;
  const activeHeelerTemp = isSixToTen ? data.heeler_6_10_temp : data.heeler_8_14_temp;
  const activeHeelerPrecip = isSixToTen ? data.heeler_6_10_precip : data.heeler_8_14_precip;
  const formatCpcStyle = (v?: { category: string; probability_pct: number } | null) =>
    v
      ? `${v.category}${
          v.category !== 'Equal Chances' &&
          v.category !== 'Temporarily Unavailable' &&
          v.probability_pct > 0
            ? ` (${v.probability_pct}%)`
            : ''
        }`
      : null;

  return (
    <div className="space-y-4">
      {horizonSwitcher}
      {loading && (
        <ForecastUpdatingBanner
          accent="indigo"
          message="Updating Days 6–14 Long Range Pattern Outlook..."
          detail="Recalculating multi-center 203–211-member ensemble spread, Arkansas snow potential, and AI briefing..."
        />
      )}
      {/* Top Status & 6-Hour Schedule Header */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wide bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border border-indigo-500/30">
                <CalendarRange className="w-3.5 h-3.5" />
                {sliceBadgeText}
              </span>
              <span className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${spreadTone}`}>
                {activeSpreadLevel === 'Low Spread'
                  ? 'High Confidence'
                  : activeSpreadLevel === 'Moderate Spread'
                    ? 'Medium Confidence'
                    : 'Low Confidence'}{' '}
                (±{Math.max(2, Math.round((filteredStats?.avgSpread ?? data.avg_spread_deg_f) / 2))}°F range)
              </span>
            </div>
            <h1 className="font-editorial text-xl sm:text-2xl font-bold text-slate-900 dark:text-slate-100">
              {data.pattern_headline}
            </h1>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Centered for <strong className="text-slate-800 dark:text-slate-200">{data.location.name}, {data.location.state}</strong> · Pattern &amp; probability guidance from {activeMemberCount} sampled global ensemble runs ({activeCentersDesc})
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={onOpenLearnLongRange}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/80 text-slate-700 dark:text-slate-200 hover:border-sky-500 transition cursor-pointer"
            >
              <BookOpen className="w-3.5 h-3.5 text-sky-500" />
              How to Read This
            </button>
            <button
              type="button"
              onClick={handleOpenAndDownloadShareGraphic}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-amber-500 hover:bg-amber-400 text-slate-950 transition cursor-pointer shadow-sm"
              title="View, share, or download a branded 1600×900 Heeler Weather Network Extended Outlook PNG graphic"
            >
              <Download className="w-3.5 h-3.5" />
              Save Share Graphic
            </button>
          </div>
        </div>

        {/* Side-by-Side Comparison: Heeler vs. Official NOAA Climate Center */}
        <p className="mt-3 pt-2.5 border-t border-slate-200/80 dark:border-slate-800 text-[11px] text-slate-500 dark:text-slate-400">
          Note: Outlook % = odds of finishing warmer/cooler (or wetter/drier) than typical — not how much hotter or wetter. &ldquo;Equal Chances&rdquo; = no clear tilt either way.
        </p>
        <div className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <Thermometer className="w-3.5 h-3.5 text-amber-500" />
                {isSixToTen ? '6–10 Day' : '8–14 Day'} Temperature: Heeler vs. NOAA CPC
              </span>
              {(activeHeelerTemp?.valid_label || activeCpcTemp?.valid_label) && (
                <span className="text-[10px] font-mono text-slate-500">
                  {activeHeelerTemp?.valid_label || activeCpcTemp?.valid_label}
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-lg border border-sky-500/30 bg-sky-500/5 dark:bg-sky-500/10 p-2.5">
                <div className="text-[10px] font-extrabold uppercase text-sky-700 dark:text-sky-300">
                  Heeler {activeMemberCount}-Member
                </div>
                <div className="font-bold text-slate-900 dark:text-white mt-0.5">
                  {formatCpcStyle(activeHeelerTemp) ?? (filteredStats?.tempTrendLabel ?? data.temp_trend_label)}
                </div>
                {filteredStats && (
                  <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                    Avg {filteredStats.avgAnom >= 0 ? '+' : ''}
                    {filteredStats.avgAnom.toFixed(1)}°F vs. normal
                  </div>
                )}
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2.5">
                <div className="text-[10px] font-extrabold uppercase text-slate-500 dark:text-slate-400">
                  Official NOAA CPC
                </div>
                <div className="font-bold text-slate-900 dark:text-white mt-0.5">
                  {formatCpcStyle(activeCpcTemp) ?? 'View NOAA CPC Map Layer'}
                </div>
                {activeCpcTemp?.valid_label && (
                  <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                    Valid {activeCpcTemp.valid_label}
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 p-3 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <CloudRain className="w-3.5 h-3.5 text-emerald-500" />
                {isSixToTen ? '6–10 Day' : '8–14 Day'} Precipitation: Heeler vs. NOAA CPC
              </span>
              {(activeHeelerPrecip?.valid_label || activeCpcPrecip?.valid_label) && (
                <span className="text-[10px] font-mono text-slate-500">
                  {activeHeelerPrecip?.valid_label || activeCpcPrecip?.valid_label}
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 dark:bg-emerald-500/10 p-2.5">
                <div className="text-[10px] font-extrabold uppercase text-emerald-700 dark:text-emerald-300">
                  Heeler {activeMemberCount}-Member
                </div>
                <div className="font-bold text-slate-900 dark:text-white mt-0.5">
                  {formatCpcStyle(activeHeelerPrecip) ?? 'Equal Chances'}
                </div>
                {filteredStats && (
                  <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                    Peak daily rain {filteredStats.maxPrecip}%
                  </div>
                )}
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2.5">
                <div className="text-[10px] font-extrabold uppercase text-slate-500 dark:text-slate-400">
                  Official NOAA CPC
                </div>
                <div className="font-bold text-slate-900 dark:text-white mt-0.5">
                  {formatCpcStyle(activeCpcPrecip) ?? 'View NOAA CPC Map Layer'}
                </div>
                {activeCpcPrecip?.valid_label && (
                  <div className="text-[10px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                    Valid {activeCpcPrecip.valid_label}
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Explicit 6-Hour Update Cadence + Run-to-Run Trend Bar */}
        <div className="mt-3 pt-3 border-t border-slate-200/80 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-sky-500/10 border border-sky-500/25 text-sky-800 dark:text-sky-300 font-semibold">
              <CalendarClock className="w-3.5 h-3.5" />
              Updates every {data.update_cadence_hours} hours
            </span>
            <span className="text-slate-600 dark:text-slate-400 font-mono text-[11px]">
              Last updated: <strong className="text-slate-900 dark:text-slate-200">{data.updated_at_label}</strong> · Next update out: <strong className="text-sky-700 dark:text-sky-300">{data.next_update_label}</strong>
            </span>
          </div>

          <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-100 dark:bg-slate-800/90 border border-slate-200 dark:border-slate-700 text-[11px] font-semibold text-slate-700 dark:text-slate-200">
            {data.trend_vs_prev_run.direction === 'cooler' ? (
              <TrendingDown className="w-3.5 h-3.5 text-sky-500" />
            ) : data.trend_vs_prev_run.direction === 'warmer' ? (
              <TrendingUp className="w-3.5 h-3.5 text-amber-500" />
            ) : (
              <Activity className="w-3.5 h-3.5 text-emerald-500" />
            )}
            <span>Change vs. 6 hours ago: {data.trend_vs_prev_run.label}</span>
          </div>
        </div>
      </div>

      {/* Automatic Special Holiday / Major Event Spotlights (shows all matching holidays on Full 6–14, or only that half's holidays on First/Second Half) */}
      {visibleSpecialEvents.length > 0 && (
        <div
          className={`grid gap-4 ${
            visibleSpecialEvents.length > 1 && !compact ? 'grid-cols-1 lg:grid-cols-2' : 'grid-cols-1'
          }`}
        >
          {visibleSpecialEvents.map((ev) => {
            const offsets = ev.day_offsets ?? [];
            const inSixTen = offsets.some((o) => o >= 6 && o <= 10);
            const inEightFourteen = offsets.some((o) => o >= 8 && o <= 14);
            const halfTag =
              inSixTen && inEightFourteen
                ? 'Days 6–10 & 8–14'
                : inSixTen
                  ? 'Days 6–10 Window'
                  : inEightFourteen
                    ? 'Days 8–14 Window'
                    : null;
            return (
              <div
                key={`${ev.name}-${ev.date_range}`}
                className="rounded-2xl border-2 border-amber-500/40 bg-gradient-to-r from-amber-500/10 via-sky-500/10 to-indigo-500/10 p-4 sm:p-5 shadow-sm flex flex-col justify-between gap-2"
              >
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-extrabold uppercase tracking-wider bg-amber-500 text-slate-950">
                        <Sparkles className="w-3.5 h-3.5" />
                        {ev.badge}
                      </span>
                      {halfTag && (
                        <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-bold bg-indigo-500/15 text-indigo-700 dark:text-indigo-300 border border-indigo-500/30">
                          {halfTag}
                        </span>
                      )}
                    </div>
                    <div className="flex flex-wrap gap-1.5 text-[11px] font-semibold">
                      <span className="px-2.5 py-1 rounded-lg bg-white/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-200">
                        {ev.temp_outlook}
                      </span>
                      <span className="px-2.5 py-1 rounded-lg bg-white/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-700 text-sky-800 dark:text-sky-300">
                        {ev.precip_outlook}
                      </span>
                    </div>
                  </div>
                  <h2 className="font-editorial text-lg sm:text-xl font-bold text-slate-900 dark:text-white">
                    {ev.name} ({ev.date_range})
                  </h2>
                  <p className="text-sm text-slate-800 dark:text-slate-200 leading-relaxed">
                    {ev.summary}
                  </p>
                </div>
                <p className="pt-1 text-xs font-semibold text-emerald-700 dark:text-emerald-300">
                  Travel &amp; Outdoor Window: {ev.best_travel_note}
                </p>
              </div>
            );
          })}
        </div>
      )}

      {/* Main 2-Column Hero Split: Left Takeaways & Regional Split + Right Regional Pattern Map + Days 8–14 Temp Spread */}
      <div className={`grid gap-4 ${compact ? 'grid-cols-1' : 'grid-cols-1 xl:grid-cols-12'}`}>
        {/* Left Panel: Plain-English Takeaways, Gauges, & Arkansas Regional Split */}
        <div className={`order-1 ${compact ? '' : 'xl:col-span-5'} space-y-4`}>
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Key Pattern Takeaways
              </h2>
              {data.ai_model_used && (
                <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300">
                  Heeler AI Summary
                </span>
              )}
            </div>

            <ul className="space-y-2.5">
              {data.bullets.map((bullet, i) => (
                <li
                  key={i}
                  className="flex items-start gap-2.5 text-sm text-slate-800 dark:text-slate-200 leading-relaxed"
                >
                  <span className="mt-1.5 w-2 h-2 rounded-full bg-amber-500 shrink-0" />
                  <span>{bullet}</span>
                </li>
              ))}
            </ul>

            <div className="rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200/80 dark:border-slate-700/70 p-3 text-xs text-slate-600 dark:text-slate-300 flex items-start gap-2">
              <Info className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
              <span>{data.spread_badge_note}</span>
            </div>

            {/* 3 Compact Probability Gauges */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-3">
                <div className="flex items-center gap-1.5 text-[11px] font-bold text-slate-500 dark:text-slate-400">
                  <Thermometer className="w-3.5 h-3.5 text-amber-500" />
                  Temp vs. Normal
                </div>
                <div className="mt-1 text-xs font-bold text-slate-900 dark:text-slate-100">
                  {formatCpcStyle(activeHeelerTemp) ?? (filteredStats?.tempTrendLabel ?? data.temp_trend_label)}
                </div>
                <div className="mt-1.5 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${
                      (activeHeelerTemp
                        ? activeHeelerTemp.category === 'Below Normal'
                        : (filteredStats?.avgAnom ?? 0) <= -1.2)
                        ? 'bg-sky-500'
                        : 'bg-amber-500'
                    }`}
                    style={{ width: `${activeHeelerTemp?.probability_pct ?? filteredStats?.tempTrendPct ?? data.temp_trend_pct}%` }}
                  />
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-3">
                <div className="flex items-center gap-1.5 text-[11px] font-bold text-slate-500 dark:text-slate-400">
                  <CloudRain className="w-3.5 h-3.5 text-sky-500" />
                  Peak Daily Rain
                </div>
                <div className="mt-1 text-xs font-bold text-slate-900 dark:text-slate-100">
                  {filteredStats?.maxPrecip ?? data.precip_signal_pct}% ({filteredStats?.precipLabel ?? data.precip_signal_label})
                </div>
                <div className="mt-1.5 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-sky-500 rounded-full"
                    style={{ width: `${Math.max(8, filteredStats?.maxPrecip ?? data.precip_signal_pct)}%` }}
                  />
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-3">
                <div className="flex items-center gap-1.5 text-[11px] font-bold text-slate-500 dark:text-slate-400">
                  <Snowflake className="w-3.5 h-3.5 text-cyan-500" />
                  Snow / Ice Odds
                </div>
                <div className="mt-1 text-xs font-bold text-slate-900 dark:text-slate-100">
                  {filteredStats?.maxFrozen ?? data.hazard_signal_pct}% ({filteredStats?.hazardLabel ?? data.hazard_signal_label})
                </div>
                <div className="mt-1.5 h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-cyan-500 rounded-full"
                    style={{ width: `${Math.max(5, filteredStats?.maxFrozen ?? data.hazard_signal_pct)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* Arkansas Regional Split Card */}
          <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-2.5">
            <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
              <MapPin className="w-3.5 h-3.5 text-amber-500" />
              Arkansas Regional Split (North vs. South)
            </h2>
            <div className="space-y-2 text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
              <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200/70 dark:border-slate-700/60">
                <strong className="text-sky-700 dark:text-sky-300">Ozarks / North AR:</strong> {data.regional_split.ozarks_note}
              </div>
              <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200/70 dark:border-slate-700/60">
                <strong className="text-indigo-700 dark:text-indigo-300">Central AR:</strong> {data.regional_split.central_note}
              </div>
              <div className="p-2.5 rounded-lg bg-slate-50 dark:bg-slate-800/60 border border-slate-200/70 dark:border-slate-700/60">
                <strong className="text-amber-700 dark:text-amber-300">South AR &amp; Delta:</strong> {data.regional_split.south_delta_note}
              </div>
            </div>
            <div className="pt-1 text-xs font-semibold text-emerald-700 dark:text-emerald-300">
              Cleanest Travel Window: {data.regional_split.cleanest_travel_window}
            </div>
          </div>
        </div>

        {/* Right Panel: Interactive Regional Upper-Air Pattern Map */}
        <div className={`${compact ? 'order-3' : 'order-3 xl:order-2 xl:col-span-7'} rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 flex flex-col gap-3`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400 flex items-center gap-1.5">
                <Compass className="w-3.5 h-3.5 text-sky-500" />
                Regional Steering Pattern (Rockies → Plains → Arkansas → Southeast)
              </h2>
              {activeMap && (
                <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400 mt-0.5">
                  {layerMode === 'cpc'
                    ? `Official NOAA Climate Prediction Center ${activeCpcRange === '6_10' ? '6–10 Day' : '8–14 Day'} Outlook`
                    : `${activeMap.valid_label}${activeMap.model_source ? ` · ${activeMap.model_source}` : ''}`}
                </p>
              )}
            </div>

            {/* Window selector pills */}
            {data.maps.length > 0 && layerMode !== 'cpc' && (
              <div className="flex flex-wrap gap-1">
                {data.maps.map((m) => (
                  <button
                    key={m.id}
                    onClick={() => setSelectedMapId(m.id)}
                    className={`px-2.5 py-1 rounded-lg text-[11px] font-bold transition cursor-pointer ${
                      activeMap?.id === m.id
                        ? 'bg-sky-600 text-white'
                        : 'bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* 4 Layer Toggles */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  ['upper_air', 'Jet Stream & Pattern'],
                  ['temp_anom', 'Warmer / Cooler Map'],
                  ['precip_850', 'Rain & Freezing Line'],
                  ['cpc', activeCpcRange === '6_10' ? 'Official NOAA 6–10d' : 'Official NOAA 8–14d'],
                ] as [MapLayerMode, string][]
              ).map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => setLayerMode(id)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-bold border transition cursor-pointer ${
                    layerMode === id
                      ? 'bg-amber-500/20 border-amber-500 text-amber-800 dark:text-amber-300'
                      : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70 text-slate-600 dark:text-slate-300 hover:border-slate-400'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {layerMode === 'cpc' && (
              <div className="flex flex-wrap gap-1">
                <button
                  onClick={() => setCpcSubLayer('temp')}
                  className={`px-2 py-1 rounded text-[11px] font-bold cursor-pointer ${
                    cpcSubLayer === 'temp'
                      ? 'bg-amber-500 text-slate-950'
                      : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                  }`}
                >
                  NOAA Temp
                </button>
                <button
                  onClick={() => setCpcSubLayer('precip')}
                  className={`px-2 py-1 rounded text-[11px] font-bold cursor-pointer ${
                    cpcSubLayer === 'precip'
                      ? 'bg-emerald-500 text-slate-950'
                      : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300'
                  }`}
                >
                  NOAA Rain/Snow
                </button>
              </div>
            )}
          </div>

          {/* Interactive Leaflet Map */}
          <div className="relative rounded-xl overflow-hidden border border-slate-200 dark:border-slate-700 h-[360px] sm:h-[430px] z-0">
            <div ref={mapDivRef} className="w-full h-full" />
          </div>

          {/* Crisp Layer Legend */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600 dark:text-slate-400">
            {layerMode === 'upper_air' && (
              <div className="flex flex-wrap items-center gap-3">
                <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-sky-600 inline-block" /> Cool Dip (L)</span>
                <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-amber-500 inline-block" /> Warm Ridge (H)</span>
                <span className="inline-flex items-center gap-1"><span className="text-yellow-400 font-black">➔</span> Storm-Steering Jet Stream</span>
              </div>
            )}
            {layerMode === 'temp_anom' && (
              <div className="flex flex-wrap items-center gap-3">
                <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-blue-600 inline-block" /> Cooler Than Normal (°F)</span>
                <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-orange-500 inline-block" /> Warmer Than Normal (°F)</span>
              </div>
            )}
            {layerMode === 'precip_850' && (
              <div className="flex flex-wrap items-center gap-3">
                <span className="inline-flex items-center gap-1"><span className="w-3 h-3 rounded bg-emerald-500 inline-block" /> Main Rain / Storm Corridor</span>
                <span className="inline-flex items-center gap-1"><span className="w-4 h-0.5 border-t-2 border-dashed border-sky-400 inline-block" /> 32°F Freezing Line (aloft — snow/ice line)</span>
              </div>
            )}
            {layerMode === 'cpc' && (
              <span>
                Official NOAA {activeCpcRange === '6_10' ? '6–10 Day' : '8–14 Day'}{' '}
                {cpcSubLayer === 'temp'
                  ? 'Temperature odds (Red/Orange = Warmer than typical, Blue = Cooler than typical).'
                  : 'Precipitation odds (Green = Wetter than typical, Brown/Tan = Drier than typical).'}
              </span>
            )}
          </div>
        </div>

        {/* Days 6–14 Ensemble Temperature Spread & Odds — directly under Arkansas Regional Split on Phone, Tablet & Desktop */}
        <div className={`${compact ? 'order-2' : 'order-2 xl:order-3 xl:col-span-12'} rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-3`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                {isSixToTen ? 'Days 6–10' : 'Days 8–14'}{' '}
                Expected Temperature Range &amp; Odds ({data.location.name}, {data.location.state})
              </h2>
              <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                Each bar shows the 10th–90th percentile temperature range across {activeMemberCount} sampled global ensemble runs. Wider bars = more uncertainty; vertical tick = 30-year normal Arkansas high for that date.
              </p>
            </div>
            <span className="text-[11px] text-slate-500 dark:text-slate-400">
              {(data.ensemble_member_count || 0) >= 100
                ? isSixToTen && (data.ensemble_member_count || 0) > 203
                  ? 'U.S. · Euro · German DWD (D6–7) · Canadian · U.K.'
                  : 'U.S. · Euro · Canadian · U.K. (4 Centers)'
                : 'Direct S3 Dual-AI (Euro AIFS-ENS · NOAA AI-GEFS)'}
            </span>
          </div>

          <div
            className={`grid gap-2.5 ${
              compact
                ? 'grid-cols-1 sm:grid-cols-2'
                : filteredDays.length <= 5
                  ? 'grid-cols-2 md:grid-cols-3 lg:grid-cols-5'
                  : 'grid-cols-2 md:grid-cols-4 lg:grid-cols-7'
            }`}
          >
            {filteredDays.map((d) => {
              const isCardKeyDay = d.date === activeKeyDayDate;
              const hiLeft = pctOnScale(d.high_p10_f);
              const hiWidth = Math.max(8, pctOnScale(d.high_p90_f) - hiLeft);
              const loLeft = pctOnScale(d.low_p10_f);
              const loWidth = Math.max(8, pctOnScale(d.low_p90_f) - loLeft);
              const normTick = pctOnScale(d.normal_high_f);

              const agreeClass =
                d.agreement === 'High'
                  ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                  : d.agreement === 'Moderate'
                    ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300'
                    : 'bg-rose-500/15 text-rose-700 dark:text-rose-300';

              return (
                <div
                  key={d.date}
                  className={`rounded-xl border p-3 flex flex-col justify-between gap-2 ${
                    isCardKeyDay
                      ? 'border-amber-500/60 bg-amber-500/5 dark:bg-amber-500/10'
                      : 'border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50'
                  }`}
                >
                  <div>
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-xs font-extrabold text-slate-900 dark:text-slate-100">
                        {d.day_label}
                      </span>
                      <span className="text-[10px] font-mono text-slate-500">Day {d.day_offset}</span>
                    </div>
                    {isCardKeyDay && (
                      <span className="inline-block mt-1 px-1.5 py-0.5 rounded text-[10px] font-bold bg-amber-500 text-slate-950">
                        Day to Watch
                      </span>
                    )}
                  </div>

                  {/* High & Low Spread Range Bars */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-slate-500">High</span>
                      <span className="font-mono font-bold text-slate-900 dark:text-slate-100">
                        {d.high_p10_f}–{d.high_p90_f}°
                      </span>
                    </div>
                    <div className="relative h-2.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                      <div
                        className="absolute top-0 bottom-0 rounded-full bg-gradient-to-r from-amber-400 to-orange-500 opacity-85"
                        style={{ left: `${hiLeft}%`, width: `${hiWidth}%` }}
                      />
                      <div
                        className="absolute top-0 bottom-0 w-0.5 bg-slate-900 dark:bg-white"
                        style={{ left: `${normTick}%` }}
                        title={`Normal high: ${d.normal_high_f}°F`}
                      />
                    </div>

                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-slate-500">Low</span>
                      <span className="font-mono text-slate-700 dark:text-slate-300">
                        {d.low_p10_f}–{d.low_p90_f}°
                      </span>
                    </div>
                    <div className="relative h-2 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
                      <div
                        className="absolute top-0 bottom-0 rounded-full bg-gradient-to-r from-sky-400 to-indigo-500 opacity-80"
                        style={{ left: `${loLeft}%`, width: `${loWidth}%` }}
                      />
                    </div>
                  </div>

                  {/* Anomaly, Precip, Frozen & Agreement Footer */}
                  <div className="pt-1.5 border-t border-slate-200/80 dark:border-slate-800 space-y-1 text-[11px]">
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500">vs Normal</span>
                      <span
                        className={`font-mono font-bold ${
                          d.temp_anomaly_f <= -3
                            ? 'text-sky-600 dark:text-sky-400'
                            : d.temp_anomaly_f >= 3
                              ? 'text-amber-600 dark:text-amber-400'
                              : 'text-slate-600 dark:text-slate-300'
                        }`}
                      >
                        {d.temp_anomaly_f > 0 ? `+${d.temp_anomaly_f}°F` : `${d.temp_anomaly_f}°F`}
                      </span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500">Precip</span>
                      <span className="font-mono font-bold text-sky-700 dark:text-sky-300">
                        {d.precip_prob_pct}%
                      </span>
                    </div>
                    {d.frozen_member_pct > 0 && (
                      <div className="flex items-center justify-between">
                        <span className="text-cyan-600 dark:text-cyan-400">Wintry</span>
                        <span className="font-mono font-bold text-cyan-600 dark:text-cyan-300">
                          {d.frozen_member_pct}%
                        </span>
                      </div>
                    )}
                    <div className="flex items-center justify-between pt-0.5">
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${agreeClass}`}>
                        {d.agreement === 'High' ? 'High Conf.' : d.agreement === 'Moderate' ? 'Med Conf.' : 'Low Conf.'}
                      </span>
                      {d.euro_mean_high_f != null && d.gefs_mean_high_f != null && (
                        <span
                          className="text-[10px] font-mono text-slate-500"
                          title="Model average highs: Euro, U.S. (GFS), Canadian"
                        >
                          Eu {d.euro_mean_high_f}° · US {d.gefs_mean_high_f}°{d.cmc_mean_high_f != null ? ` · Ca ${d.cmc_mean_high_f}°` : ''}
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Days 8–14 Arkansas Snow Potential (103-Member Physics Ensemble Dual-Map Graphic) */}
      {data.snow_potential && data.snow_potential.points.length > 0 && (
        <ArkansasSnowPotentialSection
          snow={data.snow_potential}
          domainGeo={domainGeo}
          userLoc={data.location}
          compact={compact}
        />
      )}

      {/* Global Pattern Drivers: Live NOAA CPC Days 8–14 AO / NAO / PNA Teleconnections & Weeks 3–4 Outlook */}
      {((data.teleconnections && data.teleconnections.length > 0) || data.week_3_4_outlook) && (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 sm:p-5 space-y-3">
          {data.teleconnections && data.teleconnections.length > 0 && (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-xs font-extrabold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                    Big-Picture Weather Drivers (Days 8–14)
                  </h2>
                  <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                    Large-scale Arctic and Pacific wind patterns that steer cold snaps and storm tracks toward Arkansas. (0 = neutral; below -1 or above +1 = stronger pattern shift.)
                  </p>
                </div>
                <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
                  Source: NOAA CPC · NOAA PSL ROMI + QBO · NCEI PDO · AWS S3 10/100 hPa SPV &amp; NAWR
                </span>
              </div>
              <div className={`grid gap-3 ${compact ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2 lg:grid-cols-3'}`}>
                {data.teleconnections.map((t) => {
                  const phaseClass =
                    t.phase === 'Negative' || t.phase === 'SSW Coupled' || t.phase === 'SSW Active' || t.phase === 'Wave Reflection' || t.phase === 'Alaskan Ridge'
                      ? 'bg-sky-500/15 text-sky-700 dark:text-sky-300 border-sky-500/35'
                      : t.phase.includes('Watch') || t.phase.includes('Easterly')
                        ? 'bg-rose-500/15 text-rose-700 dark:text-rose-300 border-rose-500/35'
                        : t.phase === 'Positive' || t.phase === 'SSW Uncoupled' || t.phase === 'Weakened' || t.phase === 'Pacific Trough'
                          ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/35'
                          : t.phase.startsWith('Phase ')
                            ? 'bg-violet-500/15 text-violet-700 dark:text-violet-300 border-violet-500/35'
                            : 'bg-slate-500/15 text-slate-700 dark:text-slate-300 border-slate-500/30';
                  const fmtIdx = (v: number) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
                  return (
                    <div
                      key={t.id}
                      className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-3.5 space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-extrabold text-slate-900 dark:text-slate-100">
                          {t.name}
                        </span>
                        <span className={`px-2 py-0.5 rounded-full text-[10px] font-bold border shrink-0 ${phaseClass}`}>
                          {t.phase}
                        </span>
                      </div>
                      <div className="text-xs font-mono text-slate-600 dark:text-slate-300">
                        {t.id === 'MJO' ? (
                          <>
                            Amplitude: <strong>{t.current_value.toFixed(2)}</strong> · Phase:{' '}
                            <strong className="text-slate-900 dark:text-white">{Math.round(t.day_8_14_mean)}</strong>
                          </>
                        ) : t.id === 'SPV' ? (
                          <>
                            60°N U10 Now: <strong>{t.current_value >= 0 ? '+' : ''}{t.current_value.toFixed(1)} m/s</strong> → 10d Min:{' '}
                            <strong className="text-slate-900 dark:text-white">{t.day_8_14_mean >= 0 ? '+' : ''}{t.day_8_14_mean.toFixed(1)} m/s</strong>
                          </>
                        ) : t.id === 'QBO' ? (
                          <>
                            50 hPa Zonal Wind:{' '}
                            <strong className="text-slate-900 dark:text-white">
                              {t.current_value >= 0 ? '+' : ''}{t.current_value.toFixed(1)} m/s
                            </strong>
                          </>
                        ) : t.id === 'PDO' ? (
                          <>
                            ERSSTv5 PDO Index:{' '}
                            <strong className="text-slate-900 dark:text-white">{fmtIdx(t.current_value)}</strong>
                          </>
                        ) : t.id === 'NAWR' ? (
                          <>
                            Central 500 hPa Anomaly:{' '}
                            <strong className="text-slate-900 dark:text-white">
                              {t.current_value >= 0 ? '+' : ''}{t.current_value.toFixed(1)} dam
                            </strong>
                          </>
                        ) : (
                          <>
                            Now: <strong>{fmtIdx(t.current_value)}</strong> → Days 8–14:{' '}
                            <strong className="text-slate-900 dark:text-white">{fmtIdx(t.day_8_14_mean)}</strong>
                          </>
                        )}
                      </div>
                      <p className="text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">
                        {t.arkansas_impact}
                      </p>
                    </div>
                  );
                })}
              </div>
            </>
          )}
          {data.week_3_4_outlook && (
            <div className="rounded-xl border border-indigo-500/30 bg-indigo-500/5 dark:bg-indigo-950/25 p-3.5 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-extrabold text-indigo-800 dark:text-indigo-200">
                  Official NOAA CPC Weeks 3–4 Outlook ({data.week_3_4_outlook.valid_label})
                </span>
                <span className="text-[10px] font-mono text-slate-500 dark:text-slate-400">
                  {data.week_3_4_outlook.issued_label}
                </span>
              </div>
              <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">
                {data.week_3_4_outlook.summary}
              </p>
            </div>
          )}
        </div>
      )}

      {/* Share Graphic Preview & Download Modal (works on Desktop, iOS Safari/PWA, Android & Tauri Desktop) */}
      {sharePreview && (
        <div
          className="fixed inset-0 z-[2000] bg-slate-950/85 backdrop-blur-sm flex items-center justify-center p-3 sm:p-6"
          role="dialog"
          aria-modal="true"
          aria-label="Extended Outlook Share Graphic Preview"
          onClick={closeSharePreview}
        >
          <div
            className="w-full max-w-5xl max-h-[92vh] overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900 text-slate-100 shadow-2xl p-4 sm:p-5 space-y-3"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm sm:text-base font-bold text-white">
                  Extended Outlook Share Graphic (1600×900 PNG)
                </h3>
                <p className="text-[11px] text-slate-400">
                  {shareStatus || 'Download started automatically. On iPhone/iPad, tap Share / Save or press & hold the image to save to Photos.'}
                </p>
              </div>
              <button
                type="button"
                onClick={closeSharePreview}
                aria-label="Close graphic preview"
                className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white transition cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="rounded-xl overflow-hidden border border-slate-700/80 bg-slate-950">
              <img
                src={sharePreview.url}
                alt="Heeler Weather Network Days 6–14 Extended Pattern Outlook Share Graphic"
                className="w-full h-auto block"
              />
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2">
              {sharePreview.blob && typeof navigator !== 'undefined' && 'share' in navigator && (
                <button
                  type="button"
                  onClick={handleNativeShareGraphic}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-sky-500 hover:bg-sky-400 text-slate-950 transition cursor-pointer"
                >
                  <Share2 className="w-3.5 h-3.5" />
                  Share / Save to Photos
                </button>
              )}
              <a
                href={sharePreview.url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-100 transition"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                Open Full Size
              </a>
              <button
                type="button"
                onClick={() => {
                  triggerFileDownload(sharePreview.url, sharePreview.filename);
                  setShareStatus('Download triggered again.');
                }}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold bg-amber-500 hover:bg-amber-400 text-slate-950 transition cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Download PNG
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
