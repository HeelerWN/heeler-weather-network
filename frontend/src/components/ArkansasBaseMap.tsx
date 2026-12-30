import { useEffect, useRef, useState } from 'react';
import { escapeHtml } from '../utils/sanitize';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import type { DomainGeoJson } from '../types';

function haversineMilesAndBearing(
  lat1: number,
  lon1: number,
  lat2: number,
  lon2: number
): { miles: number; dir: string } {
  const toRad = (d: number) => (d * Math.PI) / 180;
  const R = 3958.7613; // Earth radius in statute miles
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  const miles = 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
  const y = Math.sin(dLon) * Math.cos(toRad(lat2));
  const x =
    Math.cos(toRad(lat1)) * Math.sin(toRad(lat2)) -
    Math.sin(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.cos(dLon);
  const brng = ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
  const dirs = [
    'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
    'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW',
  ];
  const dir = dirs[Math.round(brng / 22.5) % 16];
  return { miles, dir };
}

export interface MapOverlayCallback {
  (map: L.Map, layerGroup: L.LayerGroup, dark: boolean): void;
}

export interface MapSyncState {
  center: [number, number];
  zoom: number;
  sourceId: string;
  seq: number;
}

export interface RadarBeamContext {
  siteId: string;
  siteLat: number;
  siteLon: number;
  elevationDeg: number;
}

function computeRadarBeamHeightFt(
  siteLat: number,
  siteLon: number,
  targetLat: number,
  targetLon: number,
  elevationDeg: number
): number {
  const { miles } = haversineMilesAndBearing(siteLat, siteLon, targetLat, targetLon);
  const rKm = miles * 1.609344;
  const theta = (elevationDeg * Math.PI) / 180;
  // Standard NOAA WSR-88D 4/3-Earth effective radius refraction equation (R_eff = 4/3 * 6371 km)
  const heightKm = rKm * Math.sin(theta) + (rKm * rKm) / (2 * (4 / 3) * 6371.0);
  return Math.max(0, Math.round((heightKm * 3280.84) / 100) * 100);
}

export interface SplitCompareConfig {
  enabled: boolean;
  leftLabel: string;
  rightLabel: string;
  leftAccent?: string;
  rightAccent?: string;
}

const spcSvgRendererCache = new WeakMap<L.Map, L.SVG>();
const spcBorderSvgRendererCache = new WeakMap<L.Map, L.SVG>();
const polygonSvgRendererCache = new WeakMap<L.Map, L.SVG>();
const baseBorderCanvasRendererCache = new WeakMap<L.Map, L.Canvas>();
const alertSvgRendererCache = new WeakMap<L.Map, L.SVG>();
const pinSvgRendererCache = new WeakMap<L.Map, L.SVG>();

export function getSpcSvgRenderer(map: L.Map): L.SVG {
  let renderer = spcSvgRendererCache.get(map);
  if (!renderer) {
    renderer = L.svg({ pane: 'spcPane' });
    spcSvgRendererCache.set(map, renderer);
  }
  return renderer;
}

export function getSpcBorderSvgRenderer(map: L.Map): L.SVG {
  let renderer = spcBorderSvgRendererCache.get(map);
  if (!renderer) {
    renderer = L.svg({ pane: 'spcBorderPane' });
    spcBorderSvgRendererCache.set(map, renderer);
  }
  return renderer;
}

export function getPolygonSvgRenderer(map: L.Map): L.SVG {
  let renderer = polygonSvgRendererCache.get(map);
  if (!renderer) {
    renderer = L.svg({ pane: 'polygonPane' });
    polygonSvgRendererCache.set(map, renderer);
  }
  return renderer;
}

function getBaseBorderCanvasRenderer(map: L.Map): L.Canvas {
  let renderer = baseBorderCanvasRendererCache.get(map);
  if (!renderer) {
    renderer = L.canvas({ pane: 'baseBorderPane' });
    baseBorderCanvasRendererCache.set(map, renderer);
  }
  return renderer;
}

export function getAlertSvgRenderer(map: L.Map): L.SVG {
  let renderer = alertSvgRendererCache.get(map);
  if (!renderer) {
    renderer = L.svg({ pane: 'alertPane' });
    alertSvgRendererCache.set(map, renderer);
  }
  return renderer;
}

export function getPinSvgRenderer(map: L.Map): L.SVG {
  let renderer = pinSvgRendererCache.get(map);
  if (!renderer) {
    renderer = L.svg({ pane: 'pinPane' });
    pinSvgRendererCache.set(map, renderer);
  }
  return renderer;
}

interface Props {
  title: string;
  subtitle?: string;
  badgeText: string;
  badgeVariant?: 'ai' | 'failover' | 'official';
  dark: boolean;
  domainGeo: DomainGeoJson | null;
  heightClass?: string;
  initialZoom?: number;
  renderOverlays: MapOverlayCallback;
  deps: unknown[];
  renderStaticOverlays?: MapOverlayCallback;
  staticDeps?: unknown[];
  legend?: React.ReactNode;
  bottomLeftOverlay?: React.ReactNode;
  onSelectPoint?: (lat: number, lon: number) => void;
  selectedPoint?: { lat: number; lon: number; label?: string } | null;
  mapId?: string;
  syncView?: MapSyncState | null;
  onViewChange?: (center: [number, number], zoom: number, sourceId: string) => void;
  scrollWheelZoom?: boolean;
  compact?: boolean;
  showCursorRange?: boolean;
  radarBeamContext?: RadarBeamContext | null;
  showBufferBorder?: boolean;
  monochromeBasemap?: boolean;
  hideTownDots?: boolean;
  fitArkansasBounds?: boolean;
  splitCompare?: SplitCompareConfig | null;
}

const AR_CENTER: [number, number] = [34.80, -92.18];
const AR_FIT_BOUNDS: L.LatLngBoundsExpression = [
  [32.65, -95.05],
  [36.85, -89.18],
];
const DOMAIN_BOUNDS = { minLat: 31.80, maxLat: 37.80, minLon: -96.40, maxLon: -88.20 };

// Well-spaced Arkansas reference towns displayed directly on maps for instant geographic orientation
const AR_REFERENCE_TOWNS: { name: string; lat: number; lon: number; major?: boolean }[] = [
  { name: 'Little Rock', lat: 34.7465, lon: -92.2896, major: true },
  { name: 'Fayetteville', lat: 36.0626, lon: -94.1574, major: true },
  { name: 'Bentonville', lat: 36.3729, lon: -94.2088 },
  { name: 'Fort Smith', lat: 35.3859, lon: -94.3985, major: true },
  { name: 'Jonesboro', lat: 35.8423, lon: -90.7043, major: true },
  { name: 'Beebe', lat: 35.0864, lon: -91.9043, major: true },
  { name: 'Conway', lat: 35.0887, lon: -92.4421 },
  { name: 'Searcy', lat: 35.2506, lon: -91.7363 },
  { name: 'Hot Springs', lat: 34.5037, lon: -93.0552, major: true },
  { name: 'Pine Bluff', lat: 34.2284, lon: -92.0032, major: true },
  { name: 'Russellville', lat: 35.2784, lon: -93.1338, major: true },
  { name: 'Harrison', lat: 36.2298, lon: -93.1077, major: true },
  { name: 'Mountain Home', lat: 36.3353, lon: -92.3852 },
  { name: 'Batesville', lat: 35.7698, lon: -91.6410 },
  { name: 'Paragould', lat: 36.0584, lon: -90.4973 },
  { name: 'Blytheville', lat: 35.9273, lon: -89.9190 },
  { name: 'West Memphis', lat: 35.1465, lon: -90.1848 },
  { name: 'Forrest City', lat: 35.0081, lon: -90.7898 },
  { name: 'Stuttgart', lat: 34.5004, lon: -91.5526 },
  { name: 'Helena', lat: 34.5295, lon: -90.5918 },
  { name: 'Monticello', lat: 33.6290, lon: -91.7910, major: true },
  { name: 'Crossett', lat: 33.1287, lon: -91.9646 },
  { name: 'El Dorado', lat: 33.2076, lon: -92.6663, major: true },
  { name: 'Camden', lat: 33.5846, lon: -92.8343 },
  { name: 'Arkadelphia', lat: 34.1209, lon: -93.0538 },
  { name: 'Texarkana', lat: 33.4418, lon: -94.0377, major: true },
  { name: 'Mena', lat: 34.5862, lon: -94.2397 },
];

export function ArkansasBaseMap({
  title,
  subtitle,
  badgeText,
  badgeVariant = 'ai',
  dark,
  domainGeo,
  heightClass = 'h-[560px]',
  initialZoom = 7.0,
  renderOverlays,
  deps,
  renderStaticOverlays,
  staticDeps = [],
  legend,
  bottomLeftOverlay,
  onSelectPoint,
  selectedPoint,
  mapId,
  syncView,
  onViewChange,
  scrollWheelZoom = false,
  compact = false,
  showCursorRange = false,
  radarBeamContext = null,
  showBufferBorder = true,
  monochromeBasemap = false,
  hideTownDots = false,
  fitArkansasBounds = false,
  splitCompare = null,
}: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const tileRef = useRef<L.TileLayer | null>(null);
  const baseGeoRef = useRef<L.LayerGroup | null>(null);
  const overlayRef = useRef<L.LayerGroup | null>(null);
  const staticOverlayRef = useRef<L.LayerGroup | null>(null);
  const pinRef = useRef<L.LayerGroup | null>(null);
  const onSelectRef = useRef(onSelectPoint);
  const onViewChangeRef = useRef(onViewChange);
  const mapIdRef = useRef(mapId);
  const selectedPointRef = useRef(selectedPoint);
  const showCursorRangeRef = useRef(showCursorRange);
  const radarBeamRef = useRef(radarBeamContext);
  const applyingSyncRef = useRef(false);
  const userMovedRef = useRef(false);
  const programmaticMoveRef = useRef(false);
  const programmaticMoveTimerRef = useRef<number | null>(null);
  const fitArkansasRef = useRef(fitArkansasBounds);
  const minorZoomThreshold = monochromeBasemap ? 7.8 : 6.6;
  const minorZoomThresholdRef = useRef(minorZoomThreshold);
  const [showMinorTowns, setShowMinorTowns] = useState<boolean>(
    () => !fitArkansasBounds && initialZoom >= minorZoomThreshold
  );
  const [splitRatio, setSplitRatio] = useState<number>(0.5);
  const splitRatioRef = useRef(0.5);
  const splitEnabledRef = useRef(Boolean(splitCompare?.enabled));
  const [cursorReadout, setCursorReadout] = useState<{
    text: string;
    beamFt: number | null;
    siteId?: string;
    elevDeg?: number;
  } | null>(null);

  onSelectRef.current = onSelectPoint;
  onViewChangeRef.current = onViewChange;
  mapIdRef.current = mapId;
  selectedPointRef.current = selectedPoint;
  showCursorRangeRef.current = showCursorRange;
  radarBeamRef.current = radarBeamContext;
  fitArkansasRef.current = fitArkansasBounds;
  minorZoomThresholdRef.current = minorZoomThreshold;
  splitRatioRef.current = splitRatio;
  splitEnabledRef.current = Boolean(splitCompare?.enabled);

  const applySplitClip = (map: L.Map) => {
    const heelerPane = map.getPane('heelerPane');
    const heelerBorderPane = map.getPane('heelerBorderPane');
    const spcPane = map.getPane('spcPane');
    const spcBorderPane = map.getPane('spcBorderPane');
    const heelerPillPane = map.getPane('heelerPillPane');
    const spcPillPane = map.getPane('spcPillPane');
    if (!heelerPane || !spcPane || !spcBorderPane || !heelerPillPane || !spcPillPane) return;

    if (!splitEnabledRef.current) {
      heelerPane.style.clip = '';
      if (heelerBorderPane) heelerBorderPane.style.clip = '';
      heelerPillPane.style.clip = '';
      spcPane.style.clip = '';
      spcBorderPane.style.clip = '';
      spcPillPane.style.clip = '';
      return;
    }

    const size = map.getSize();
    const nw = map.containerPointToLayerPoint([0, 0]);
    const se = map.containerPointToLayerPoint(size);
    const clipX = Math.round(nw.x + splitRatioRef.current * (se.x - nw.x));
    // Standard Leaflet pane clipping (rect(top, right, bottom, left)) works identically across
    // Chrome, Firefox, iOS Safari, Linux WebKitGTK (Tauri), and Windows WebView2 even on 0x0 panes.
    const leftClip = `rect(${nw.y}px, ${clipX}px, ${se.y}px, ${nw.x}px)`;
    const rightClip = `rect(${nw.y}px, ${se.x}px, ${se.y}px, ${clipX}px)`;
    heelerPane.style.clip = leftClip;
    if (heelerBorderPane) heelerBorderPane.style.clip = leftClip;
    heelerPillPane.style.clip = leftClip;
    spcPane.style.clip = rightClip;
    spcBorderPane.style.clip = rightClip;
    spcPillPane.style.clip = rightClip;
  };

  const fitMapToArkansas = (map: L.Map, animate = false) => {
    const size = map.getSize();
    const isNarrow = size.x < 460;
    if (programmaticMoveTimerRef.current !== null) {
      window.clearTimeout(programmaticMoveTimerRef.current);
      programmaticMoveTimerRef.current = null;
    }
    programmaticMoveRef.current = true;
    const clearProgrammatic = () => {
      if (programmaticMoveTimerRef.current !== null) {
        window.clearTimeout(programmaticMoveTimerRef.current);
        programmaticMoveTimerRef.current = null;
      }
      queueMicrotask(() => {
        programmaticMoveRef.current = false;
      });
    };
    map.once('moveend', clearProgrammatic);
    map.fitBounds(AR_FIT_BOUNDS, {
      paddingTopLeft: isNarrow ? [14, 26] : [22, 28],
      paddingBottomRight: isNarrow ? [14, 34] : [22, 38],
      animate,
      maxZoom: 7.3,
    });
    setShowMinorTowns(map.getZoom() >= minorZoomThresholdRef.current);
    applySplitClip(map);
    // Fallback clears flag & listener if fitBounds was a no-op (already at exact Arkansas bounds)
    programmaticMoveTimerRef.current = window.setTimeout(() => {
      map.off('moveend', clearProgrammatic);
      programmaticMoveTimerRef.current = null;
      programmaticMoveRef.current = false;
    }, animate ? 450 : 80);
  };

  // Initialize Leaflet map once + attach ResizeObserver for Single/Dual and Desktop/Tablet/Phone resizes
  useEffect(() => {
    const el = containerRef.current;
    if (!el || mapRef.current) return;
    const map = L.map(el, {
      center: AR_CENTER,
      zoom: initialZoom,
      zoomSnap: 0.1,
      zoomDelta: 0.3,
      wheelPxPerZoomLevel: 140,
      minZoom: 5.4,
      maxZoom: 13,
      preferCanvas: true,
      scrollWheelZoom,
      attributionControl: true,
    });
    mapRef.current = map;
    // Surface pane sits above OSM basemap (200) and below county/state borders (400) & town labels (600)
    const surfacePane = map.createPane('surfacePane');
    surfacePane.style.zIndex = '320';
    surfacePane.style.pointerEvents = 'none';

    // Dedicated split-wipe comparison panes for Heeler Model (left) vs Official NWS SPC (right)
    const heelerPane = map.createPane('heelerPane');
    heelerPane.style.zIndex = '315';
    heelerPane.style.pointerEvents = 'none';

    const spcPane = map.createPane('spcPane');
    spcPane.style.zIndex = '325';
    spcPane.style.pointerEvents = 'none';

    // Interactive polygon fill pane (Drought USDM, Wildfire 75-county fills) sits above OSM tiles (200)
    // and surface rasters (320) but strictly below crisp county/state lines in baseBorderPane (410)
    const polygonPane = map.createPane('polygonPane');
    polygonPane.style.zIndex = '350';

    // Non-interactive county/state border pane sits strictly above polygon fills (350) & rasters (320)
    // while passing 100% of hover/tap events straight through to underlying interactive polygons
    const baseBorderPane = map.createPane('baseBorderPane');
    baseBorderPane.style.zIndex = '410';
    baseBorderPane.style.pointerEvents = 'none';

    // Dedicated crisp Heeler Sig border pane sits ABOVE county lines (400) & SPC fill (325) so pink dash-dot is never buried!
    const heelerBorderPane = map.createPane('heelerBorderPane');
    heelerBorderPane.style.zIndex = '452';
    heelerBorderPane.style.pointerEvents = 'none';

    const spcBorderPane = map.createPane('spcBorderPane');
    spcBorderPane.style.zIndex = '455';
    spcBorderPane.style.pointerEvents = 'none';

    // Interactive NWS Warning Polygon pane sits cleanly above county borders (400) and below tooltips (650)
    const alertPane = map.createPane('alertPane');
    alertPane.style.zIndex = '460';

    const heelerPillPane = map.createPane('heelerPillPane');
    heelerPillPane.style.zIndex = '465';
    heelerPillPane.style.pointerEvents = 'none';

    const spcPillPane = map.createPane('spcPillPane');
    spcPillPane.style.zIndex = '470';
    spcPillPane.style.pointerEvents = 'none';

    // Interactive pin / city-dot / gauge / radar-tower SVG pane sits above alert polygons (460) and pills (470)
    // while transparent SVG areas pass pointer events straight through to underlying alerts and basemap
    const pinPane = map.createPane('pinPane');
    pinPane.style.zIndex = '560';

    baseGeoRef.current = L.layerGroup().addTo(map);
    overlayRef.current = L.layerGroup().addTo(map);
    staticOverlayRef.current = L.layerGroup().addTo(map);
    pinRef.current = L.layerGroup().addTo(map);

    if (fitArkansasRef.current) {
      fitMapToArkansas(map, false);
    }

    map.on('dragstart', () => {
      userMovedRef.current = true;
    });

    map.on('click', (e: L.LeafletMouseEvent) => {
      if (!onSelectRef.current) return;
      const { lat, lng } = e.latlng;
      if (
        lat >= DOMAIN_BOUNDS.minLat &&
        lat <= DOMAIN_BOUNDS.maxLat &&
        lng >= DOMAIN_BOUNDS.minLon &&
        lng <= DOMAIN_BOUNDS.maxLon
      ) {
        onSelectRef.current(lat, lng);
      }
    });

    map.on('zoomend', () => {
      if (!programmaticMoveRef.current) {
        userMovedRef.current = true;
      }
      setShowMinorTowns(map.getZoom() >= minorZoomThresholdRef.current);
      applySplitClip(map);
    });

    map.on('move zoom viewreset resize', () => {
      applySplitClip(map);
    });

    map.on('moveend', () => {
      applySplitClip(map);
      if (applyingSyncRef.current || !onViewChangeRef.current || !mapIdRef.current) return;
      const c = map.getCenter();
      onViewChangeRef.current([c.lat, c.lng], map.getZoom(), mapIdRef.current);
    });

    map.on('mousemove', (e: L.LeafletMouseEvent) => {
      if (!showCursorRangeRef.current) return;
      const pt = selectedPointRef.current;
      const beam = radarBeamRef.current;
      const { lat, lng } = e.latlng;
      let text: string;
      if (pt) {
        const { miles, dir } = haversineMilesAndBearing(pt.lat, pt.lon, lat, lng);
        const townName = (pt.label || 'Pin').split(',')[0];
        if (miles < 0.8) {
          text = `Over ${townName} · ${lat.toFixed(2)}°N, ${Math.abs(lng).toFixed(2)}°W`;
        } else {
          text = `${miles.toFixed(1)} mi ${dir} of ${townName} · ${lat.toFixed(2)}°N, ${Math.abs(lng).toFixed(2)}°W`;
        }
      } else {
        text = `${lat.toFixed(2)}°N, ${Math.abs(lng).toFixed(2)}°W`;
      }
      const beamFt = beam
        ? computeRadarBeamHeightFt(beam.siteLat, beam.siteLon, lat, lng, beam.elevationDeg)
        : null;
      setCursorReadout({
        text,
        beamFt,
        siteId: beam?.siteId,
        elevDeg: beam?.elevationDeg,
      });
    });

    map.on('mouseout', () => {
      if (showCursorRangeRef.current) setCursorReadout(null);
    });

    let rafId = 0;
    const ro = new ResizeObserver(() => {
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(() => {
        rafId = 0;
        if (mapRef.current === map) {
          map.invalidateSize({ animate: false });
          if (fitArkansasRef.current && !userMovedRef.current) {
            fitMapToArkansas(map, false);
          } else {
            applySplitClip(map);
          }
        }
      });
    });
    ro.observe(el);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      if (programmaticMoveTimerRef.current !== null) {
        window.clearTimeout(programmaticMoveTimerRef.current);
        programmaticMoveTimerRef.current = null;
      }
      ro.disconnect();
      mapRef.current = null;
      try {
        map.stop();
        map.off();
        map.remove();
      } catch {
        // ignore Leaflet unmount race
      }
      tileRef.current = null;
      baseGeoRef.current = null;
      overlayRef.current = null;
      staticOverlayRef.current = null;
      pinRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Enable mouse-wheel zoom automatically in Full Window / Full Screen 24/7 monitor mode
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (scrollWheelZoom) {
      map.scrollWheelZoom.enable();
    } else {
      map.scrollWheelZoom.disable();
    }
  }, [scrollWheelZoom]);

  // Re-invalidate Leaflet size whenever heightClass or compact monitor layout changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const t = window.setTimeout(() => {
      if (mapRef.current === map) {
        map.invalidateSize({ animate: false });
        if (fitArkansasRef.current && !userMovedRef.current) {
          fitMapToArkansas(map, false);
        } else {
          applySplitClip(map);
        }
      }
    }, 60);
    return () => window.clearTimeout(t);
  }, [heightClass, compact]);

  // Re-apply Split Wipe clip-path whenever split mode or divider ratio changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    applySplitClip(map);
  }, [splitCompare?.enabled, splitRatio]);

  // Apply synchronized pan/zoom updates from sibling radar pane
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !syncView || !mapId || syncView.sourceId === mapId) return;
    applyingSyncRef.current = true;
    map.setView(syncView.center, syncView.zoom, { animate: false });
    window.setTimeout(() => {
      applyingSyncRef.current = false;
    }, 30);
  }, [syncView, mapId]);

  // 100% FOSS OpenStreetMap (ODbL) basemap with meteorological dark/light CSS styling
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (tileRef.current) tileRef.current.remove();

    tileRef.current = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener noreferrer">OpenStreetMap</a> (ODbL) · Heeler Weather Network',
      maxZoom: 18,
      detectRetina: true,
      className: monochromeBasemap
        ? dark
          ? 'heeler-osm-dark-mono'
          : 'heeler-osm-light-mono'
        : dark
        ? 'heeler-osm-dark'
        : 'heeler-osm-light',
    }).addTo(map);
    tileRef.current.bringToBack();
  }, [dark, monochromeBasemap]);

  // Draw crisp, well-defined Arkansas 75 counties + State border + 20-mile warning border ring + AR reference towns
  useEffect(() => {
    const map = mapRef.current;
    const grp = baseGeoRef.current;
    if (!map || !grp || !domainGeo) return;
    grp.clearLayers();
    const borderRenderer = getBaseBorderCanvasRenderer(map);

    if (domainGeo.ar_counties?.features?.length) {
      L.geoJSON(domainGeo.ar_counties, {
        pane: 'baseBorderPane',
        renderer: borderRenderer,
        interactive: false,
        style: {
          color: dark ? '#64748b' : '#475569',
          weight: monochromeBasemap ? 1.0 : 1.35,
          opacity: monochromeBasemap ? (dark ? 0.52 : 0.48) : dark ? 0.9 : 0.82,
          fillOpacity: 0,
        },
      } as L.GeoJSONOptions).addTo(grp);
    }

    if (domainGeo.domain?.features?.length) {
      const isBufId = (id?: string) => id === 'ar_20mi_buffer' || id === 'ar_50mi_buffer';
      const domainFeatures = showBufferBorder
        ? domainGeo.domain
        : {
            ...domainGeo.domain,
            features: domainGeo.domain.features.filter(
              (f: { properties?: { id?: string } }) => !isBufId(f?.properties?.id)
            ),
          };
      if (domainFeatures.features.length) {
        L.geoJSON(domainFeatures, {
          pane: 'baseBorderPane',
          renderer: borderRenderer,
          interactive: false,
          style: (feat) => {
            const isBuffer = isBufId(feat?.properties?.id);
            if (isBuffer) {
              return {
                color: dark ? '#38bdf8' : '#0284c7',
                weight: 2.0,
                dashArray: '7 5',
                fillOpacity: 0,
              };
            }
            return {
              color: dark ? '#f8fafc' : '#0f172a',
              weight: 2.8,
              fillOpacity: 0,
            };
          },
        } as L.GeoJSONOptions).addTo(grp);
      }
    }

    const labelCls = dark ? 'heeler-city-label-dark' : 'heeler-city-label-light';
    const visibleTowns = showMinorTowns
      ? AR_REFERENCE_TOWNS
      : AR_REFERENCE_TOWNS.filter((t) => t.major);
    for (const town of visibleTowns) {
      if (!hideTownDots) {
        L.circleMarker([town.lat, town.lon], {
          pane: 'baseBorderPane',
          renderer: borderRenderer,
          radius: town.major ? 2.6 : 1.8,
          color: dark ? '#e2e8f0' : '#0f172a',
          weight: 1,
          fillColor: dark ? '#38bdf8' : '#0284c7',
          fillOpacity: 0.9,
          interactive: false,
        }).addTo(grp);
      }

      L.marker([town.lat, town.lon], {
        interactive: false,
        icon: L.divIcon({
          className: 'heeler-city-label',
          html: `<span class="${labelCls}" style="margin-left:6px;display:inline-block;${town.major ? 'font-size:11.5px;' : 'font-size:10px;opacity:0.88;'}">${town.name}</span>`,
          iconSize: [0, 0],
          iconAnchor: [0, 7],
        }),
      }).addTo(grp);
    }
  }, [domainGeo, dark, showBufferBorder, showMinorTowns, monochromeBasemap, hideTownDots]);

  // Draw data overlays whenever data or theme updates
  useEffect(() => {
    const map = mapRef.current;
    const grp = overlayRef.current;
    if (!map || !grp) return;
    grp.clearLayers();
    renderOverlays(map, grp, dark);
    applySplitClip(map);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dark, ...deps]);

  // Draw persistent interactive overlays (e.g. NWS Warning Polygons & SPC Storm Reports)
  // in an isolated LayerGroup so radar frame animation never destroys open warning popups!
  useEffect(() => {
    const map = mapRef.current;
    const grp = staticOverlayRef.current;
    if (!map || !grp) return;
    grp.clearLayers();
    if (renderStaticOverlays) {
      renderStaticOverlays(map, grp, dark);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dark, ...staticDeps]);

  // Draw active forecast point pin whenever selectedPoint changes
  useEffect(() => {
    const map = mapRef.current;
    const grp = pinRef.current;
    if (!map || !grp) return;
    grp.clearLayers();
    if (!selectedPoint) return;

    const pinRenderer = getPinSvgRenderer(map);
    L.circleMarker([selectedPoint.lat, selectedPoint.lon], {
      pane: 'pinPane',
      renderer: pinRenderer,
      radius: 13,
      color: '#22d3ee',
      weight: 2,
      fillColor: '#22d3ee',
      fillOpacity: 0.18,
      interactive: false,
    }).addTo(grp);

    const core = L.circleMarker([selectedPoint.lat, selectedPoint.lon], {
      pane: 'pinPane',
      renderer: pinRenderer,
      radius: 5.5,
      color: '#ffffff',
      weight: 2,
      fillColor: '#06b6d4',
      fillOpacity: 1,
    });
    if (selectedPoint.label) {
      core.bindTooltip(
        `<div class="font-bold text-white">${escapeHtml(selectedPoint.label)}</div><div class="text-[11px] text-cyan-300 font-mono">${selectedPoint.lat.toFixed(2)}°N, ${Math.abs(selectedPoint.lon).toFixed(2)}°W</div>`,
        { className: 'heeler-tooltip', direction: 'top' }
      );
    }
    core.addTo(grp);
  }, [selectedPoint]);

  const badgeCls =
    badgeVariant === 'failover'
      ? 'bg-amber-500/15 text-amber-800 dark:text-amber-300 border-amber-500/40'
      : badgeVariant === 'official'
      ? 'bg-indigo-500/15 text-indigo-800 dark:text-indigo-300 border-indigo-500/40'
      : 'bg-cyan-500/15 text-cyan-800 dark:text-cyan-300 border-cyan-500/40';

  return (
    <div
      className={`${
        compact ? 'rounded-lg flex-1 min-h-0 flex flex-col' : 'rounded-2xl'
      } border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 overflow-hidden shadow-sm`}
    >
      {!compact && (
        <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 space-y-1">
          <div className="flex items-start justify-between gap-2">
            <h3 className="font-bold text-sm sm:text-base text-slate-900 dark:text-white leading-snug">{title}</h3>
            <span className={`shrink-0 px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${badgeCls}`}>
              {badgeText}
            </span>
          </div>
          {subtitle && (
            <p className="text-xs text-slate-500 dark:text-slate-400 leading-snug">{subtitle}</p>
          )}
        </div>
      )}
      <div className={compact ? 'relative isolate flex-1 min-h-0' : 'relative isolate'}>
        <div className={`w-full ${compact ? 'h-full' : heightClass} ${onSelectPoint ? 'cursor-crosshair' : ''}`}>
          {/* Never bind a dynamic React className on the Leaflet mount node or React will wipe Leaflet's .leaflet-container classes on resize/mode toggle */}
          <div ref={containerRef} style={{ width: '100%', height: '100%' }} />
        </div>
        {fitArkansasBounds && !compact && (
          <button
            type="button"
            title="Reset map view to fit all of Arkansas"
            onClick={(e) => {
              e.stopPropagation();
              const map = mapRef.current;
              if (!map) return;
              userMovedRef.current = false;
              fitMapToArkansas(map, true);
            }}
            className="absolute top-[76px] left-[10px] z-[420] w-[30px] h-[28px] rounded bg-white/95 hover:bg-slate-100 text-slate-800 border border-slate-400/70 shadow text-[10px] font-extrabold tracking-tight flex items-center justify-center cursor-pointer transition"
          >
            AR
          </button>
        )}
        {splitCompare?.enabled && (
          <div className="pointer-events-none absolute inset-0 z-[450]">
            {/* Left & Right Split Wipe Side Headers */}
            <div
              className="absolute top-2.5 left-12 px-2.5 py-1 rounded-md bg-slate-950/90 text-[10.5px] font-extrabold text-white border shadow backdrop-blur flex items-center gap-1.5"
              style={{ borderColor: splitCompare.leftAccent ?? '#38bdf8' }}
            >
              <span
                className="w-2 h-2 rounded-full inline-block shrink-0"
                style={{ background: splitCompare.leftAccent ?? '#38bdf8' }}
              />
              <span>{splitCompare.leftLabel}</span>
            </div>
            <div
              className="absolute top-2.5 right-2.5 px-2.5 py-1 rounded-md bg-slate-950/90 text-[10.5px] font-extrabold text-white border shadow backdrop-blur flex items-center gap-1.5"
              style={{ borderColor: splitCompare.rightAccent ?? '#facc15' }}
            >
              <span
                className="w-2 h-2 rounded-full inline-block shrink-0"
                style={{ background: splitCompare.rightAccent ?? '#facc15' }}
              />
              <span>{splitCompare.rightLabel}</span>
            </div>

            {/* Draggable Vertical Curtain Divider */}
            <div
              role="slider"
              tabIndex={0}
              aria-label={`Compare ${splitCompare.leftLabel} (left) and ${splitCompare.rightLabel} (right)`}
              aria-valuemin={6}
              aria-valuemax={94}
              aria-valuenow={Math.round(splitRatio * 100)}
              style={{ left: `${splitRatio * 100}%` }}
              onPointerDown={(e) => {
                e.stopPropagation();
                e.currentTarget.setPointerCapture(e.pointerId);
                const parent = e.currentTarget.parentElement;
                if (!parent) return;
                const rect = parent.getBoundingClientRect();
                const next = Math.min(0.94, Math.max(0.06, (e.clientX - rect.left) / rect.width));
                splitRatioRef.current = next;
                setSplitRatio(next);
                if (mapRef.current) applySplitClip(mapRef.current);
              }}
              onPointerMove={(e) => {
                if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
                e.stopPropagation();
                const parent = e.currentTarget.parentElement;
                if (!parent) return;
                const rect = parent.getBoundingClientRect();
                const next = Math.min(0.94, Math.max(0.06, (e.clientX - rect.left) / rect.width));
                splitRatioRef.current = next;
                setSplitRatio(next);
                if (mapRef.current) applySplitClip(mapRef.current);
              }}
              onPointerUp={(e) => {
                if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                  e.currentTarget.releasePointerCapture(e.pointerId);
                }
              }}
              onKeyDown={(e) => {
                if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
                  e.preventDefault();
                  const delta = e.key === 'ArrowLeft' ? -0.05 : 0.05;
                  const next = Math.min(0.94, Math.max(0.06, splitRatioRef.current + delta));
                  splitRatioRef.current = next;
                  setSplitRatio(next);
                  if (mapRef.current) applySplitClip(mapRef.current);
                }
              }}
              className="pointer-events-auto touch-none cursor-ew-resize absolute top-0 bottom-0 -translate-x-1/2 w-11 flex items-center justify-center group focus:outline-none"
            >
              <div className="w-[2.5px] h-full bg-white shadow-[0_0_8px_rgba(0,0,0,0.95)]" />
              <div className="absolute top-1/2 -translate-y-1/2 w-9 h-9 rounded-full bg-slate-950/95 border-2 border-white shadow-[0_2px_12px_rgba(0,0,0,0.75)] flex items-center justify-center text-white text-[11px] font-black select-none group-hover:scale-110 transition-transform">
                ◀▶
              </div>
            </div>
          </div>
        )}
        {!compact && !splitCompare?.enabled && (
          <div className="pointer-events-none absolute top-2.5 right-2.5 z-[400] flex flex-col items-end gap-1">
            {showBufferBorder && (
              <div className="px-2 py-1 rounded bg-slate-950/80 text-[10px] font-mono text-slate-300 border border-white/10">
                Solid = AR · Dashed = +20mi Border
              </div>
            )}
            {onSelectPoint && (
              <div className="px-2 py-0.5 rounded bg-slate-950/85 text-[10px] font-semibold text-cyan-200 border border-cyan-400/35">
                Tap map for forecast
              </div>
            )}
          </div>
        )}
        {bottomLeftOverlay && (
          <div className={`pointer-events-none absolute ${compact ? 'bottom-2 left-2' : 'bottom-3 left-3'} z-[400]`}>
            {bottomLeftOverlay}
          </div>
        )}
        {showCursorRange && cursorReadout && (
          <div className="pointer-events-none absolute bottom-7 right-2 z-[400] px-2 py-0.5 rounded-md bg-slate-950/90 backdrop-blur border border-slate-700/80 text-[10.5px] font-mono text-slate-200 shadow tabular-nums flex flex-wrap items-center gap-x-2">
            <span>{cursorReadout.text}</span>
            {cursorReadout.beamFt != null && (
              <span
                className={
                  cursorReadout.beamFt >= 10000
                    ? 'text-amber-300 font-semibold'
                    : 'text-cyan-300 font-semibold'
                }
              >
                · Beam ~{cursorReadout.beamFt.toLocaleString()} ft AGL
                {cursorReadout.beamFt >= 10000 ? ' (High)' : ''}
              </span>
            )}
          </div>
        )}
      </div>
      {legend && (
        <div
          className={`${
            compact ? 'px-2.5 py-1 shrink-0' : 'px-4 py-3'
          } border-t border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60`}
        >
          {legend}
        </div>
      )}
    </div>
  );
}
