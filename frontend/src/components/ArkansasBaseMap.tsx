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
}

const AR_CENTER: [number, number] = [34.80, -92.18];
const DOMAIN_BOUNDS = { minLat: 32.29, maxLat: 37.21, minLon: -95.52, maxLon: -88.79 };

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
  const [showMinorTowns, setShowMinorTowns] = useState<boolean>(() => initialZoom >= 6.6);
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

    // Interactive NWS Warning Polygon pane sits cleanly above county borders (400) and below tooltips (650)
    const alertPane = map.createPane('alertPane');
    alertPane.style.zIndex = '460';

    baseGeoRef.current = L.layerGroup().addTo(map);
    overlayRef.current = L.layerGroup().addTo(map);
    staticOverlayRef.current = L.layerGroup().addTo(map);
    pinRef.current = L.layerGroup().addTo(map);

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
      setShowMinorTowns(map.getZoom() >= 6.6);
    });

    map.on('moveend', () => {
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
        }
      });
    });
    ro.observe(el);

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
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
      }
    }, 60);
    return () => window.clearTimeout(t);
  }, [heightClass, compact]);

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
      className: dark ? 'heeler-osm-dark' : 'heeler-osm-light',
    }).addTo(map);
    tileRef.current.bringToBack();
  }, [dark]);

  // Draw crisp, well-defined Arkansas 75 counties + State border + 50-mile buffer ring + AR reference towns
  useEffect(() => {
    const grp = baseGeoRef.current;
    if (!grp || !domainGeo) return;
    grp.clearLayers();

    if (domainGeo.ar_counties?.features?.length) {
      L.geoJSON(domainGeo.ar_counties, {
        interactive: false,
        style: {
          color: dark ? '#64748b' : '#475569',
          weight: 1.35,
          opacity: dark ? 0.9 : 0.82,
          fillOpacity: 0,
        },
      }).addTo(grp);
    }

    if (domainGeo.domain?.features?.length) {
      const domainFeatures = showBufferBorder
        ? domainGeo.domain
        : {
            ...domainGeo.domain,
            features: domainGeo.domain.features.filter(
              (f: { properties?: { id?: string } }) => f?.properties?.id !== 'ar_50mi_buffer'
            ),
          };
      if (domainFeatures.features.length) {
        L.geoJSON(domainFeatures, {
          interactive: false,
          style: (feat) => {
            const isBuffer = feat?.properties?.id === 'ar_50mi_buffer';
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
        }).addTo(grp);
      }
    }

    const labelCls = dark ? 'heeler-city-label-dark' : 'heeler-city-label-light';
    const visibleTowns = showMinorTowns
      ? AR_REFERENCE_TOWNS
      : AR_REFERENCE_TOWNS.filter((t) => t.major);
    for (const town of visibleTowns) {
      L.circleMarker([town.lat, town.lon], {
        radius: town.major ? 2.6 : 1.8,
        color: dark ? '#e2e8f0' : '#0f172a',
        weight: 1,
        fillColor: dark ? '#38bdf8' : '#0284c7',
        fillOpacity: 0.9,
        interactive: false,
      }).addTo(grp);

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
  }, [domainGeo, dark, showBufferBorder, showMinorTowns]);

  // Draw data overlays whenever data or theme updates
  useEffect(() => {
    const map = mapRef.current;
    const grp = overlayRef.current;
    if (!map || !grp) return;
    grp.clearLayers();
    renderOverlays(map, grp, dark);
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
    const grp = pinRef.current;
    if (!grp) return;
    grp.clearLayers();
    if (!selectedPoint) return;

    L.circleMarker([selectedPoint.lat, selectedPoint.lon], {
      radius: 13,
      color: '#22d3ee',
      weight: 2,
      fillColor: '#22d3ee',
      fillOpacity: 0.18,
      interactive: false,
    }).addTo(grp);

    const core = L.circleMarker([selectedPoint.lat, selectedPoint.lon], {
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
        <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between gap-2">
          <div className="min-w-0">
            <h3 className="font-bold text-sm sm:text-base text-slate-900 dark:text-white truncate">{title}</h3>
            {subtitle && (
              <p className="text-xs text-slate-500 dark:text-slate-400 truncate" title={subtitle}>{subtitle}</p>
            )}
          </div>
          <span className={`shrink-0 px-2.5 py-0.5 rounded-full text-[11px] font-semibold border ${badgeCls}`}>
            {badgeText}
          </span>
        </div>
      )}
      <div className={compact ? 'relative isolate flex-1 min-h-0' : 'relative isolate'}>
        <div className={`w-full ${compact ? 'h-full' : heightClass} ${onSelectPoint ? 'cursor-crosshair' : ''}`}>
          {/* Never bind a dynamic React className on the Leaflet mount node or React will wipe Leaflet's .leaflet-container classes on resize/mode toggle */}
          <div ref={containerRef} style={{ width: '100%', height: '100%' }} />
        </div>
        {!compact && (
          <div className="pointer-events-none absolute top-2.5 right-2.5 z-[400] flex flex-col items-end gap-1">
            {showBufferBorder && (
              <div className="px-2 py-1 rounded bg-slate-950/80 text-[10px] font-mono text-slate-300 border border-white/10">
                Solid = AR · Dashed = +50mi Buffer
              </div>
            )}
            {onSelectPoint && (
              <div className="px-2 py-0.5 rounded bg-cyan-950/90 text-[10px] font-semibold text-cyan-200 border border-cyan-400/35">
                Click anywhere on map for forecast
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
