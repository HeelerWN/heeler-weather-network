import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BellRing,
  BookOpen,
  CalendarRange,
  Check,
  ChevronDown,
  ChevronUp,
  CloudRain,
  Contrast,
  Flame,
  Heart,
  Home,
  Info,
  Menu,
  MessageSquarePlus,
  Monitor,
  Moon,
  RefreshCw,
  Share2,
  ShieldAlert,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Sun,
  SunMedium,
  Tablet,
  Type,
} from 'lucide-react';
import { api, resolveApiUrl } from './api';
import type { ArPlaceEntry } from './data/arkansasPlaces';
import { isSantaTrackerSeason } from './utils/santaSeason';
import { AlertBar } from './components/AlertBar';
import { DesktopUpdateBanner, DesktopUpdateInfo } from './components/DesktopUpdateBanner';
import { ForecastLoadingCard, ForecastUpdatingBanner } from './components/ForecastLoadingState';
import { LocationSearch } from './components/LocationSearch';
import { alertMatchesLocation, safeStorageGet, safeStorageSet } from './utils/sanitize';
import { usePageWake } from './utils/pageWake';
import {
  buildPublicShareUrl,
  desktopInvoke,
  desktopListen,
  isTauriDesktop,
  setDesktopApiBase,
  syncDesktopMonitorLocation,
} from './desktop';
import { HomePage } from './pages/HomePage';
import { lazyWithRetry } from './utils/lazyWithRetry';

const PrecipPage = lazyWithRetry(() => import('./pages/PrecipPage').then((m) => ({ default: m.PrecipPage })));
const SeverePage = lazyWithRetry(() => import('./pages/SeverePage').then((m) => ({ default: m.SeverePage })));
const LongRangePage = lazyWithRetry(() => import('./pages/LongRangePage').then((m) => ({ default: m.LongRangePage })));
const DroughtPage = lazyWithRetry(() => import('./pages/DroughtPage').then((m) => ({ default: m.DroughtPage })));
const WildfirePage = lazyWithRetry(() => import('./pages/WildfirePage').then((m) => ({ default: m.WildfirePage })));
const SpaceWeatherPage = lazyWithRetry(() => import('./pages/SpaceWeatherPage').then((m) => ({ default: m.SpaceWeatherPage })));
const AboutPage = lazyWithRetry(() => import('./pages/AboutPage').then((m) => ({ default: m.AboutPage })));
const LearnPage = lazyWithRetry(() => import('./pages/LearnPage').then((m) => ({ default: m.LearnPage })));
const FeedbackPage = lazyWithRetry(() => import('./pages/FeedbackPage').then((m) => ({ default: m.FeedbackPage })));
const SantaTrackerPage = lazyWithRetry(() => import('./pages/SantaTrackerPage').then((m) => ({ default: m.SantaTrackerPage })));
const CountiesPage = lazyWithRetry(() => import('./pages/CountiesPage').then((m) => ({ default: m.CountiesPage })));
import type {
  AboutResponse,
  AirQualityResponse,
  AlertItem,
  DomainGeoJson,
  DroughtResponse,
  HomeResponse,
  LocationSpec,
  LongRangeResponse,
  PrecipMapResponse,
  SeasonalOutlookResponse,
  SevereExtendedResponse,
  SevereMapResponse,
  SpaceWeatherResponse,
  ThemeMode,
  ViewMode,
  WildfireResponse,
} from './types';

type TabId = 'home' | 'precip' | 'severe' | 'longrange' | 'drought' | 'wildfire' | 'spaceweather' | 'counties' | 'about' | 'learn' | 'feedback' | 'santa';

type SavedLocation =
  | { kind: 'hub'; hubId: string }
  | { kind: 'coords'; lat: number; lon: number; label?: string; county?: string; state?: string };

const SAVED_LOC_KEY = 'heeler_saved_location_v1';

function readSavedLocation(): SavedLocation | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = localStorage.getItem(SAVED_LOC_KEY);
    if (!raw) return null;
    const p = JSON.parse(raw);
    if (p?.kind === 'hub' && typeof p.hubId === 'string' && p.hubId.trim()) {
      return { kind: 'hub', hubId: p.hubId.trim() };
    }
    if (
      p?.kind === 'coords' &&
      Number.isFinite(Number(p.lat)) &&
      Number.isFinite(Number(p.lon)) &&
      Number(p.lat) >= 31.80 &&
      Number(p.lat) <= 37.80 &&
      Number(p.lon) >= -96.40 &&
      Number(p.lon) <= -88.20
    ) {
      return {
        kind: 'coords',
        lat: Number(p.lat),
        lon: Number(p.lon),
        label: typeof p.label === 'string' && p.label.trim() ? p.label.trim() : undefined,
        county: typeof p.county === 'string' && p.county.trim() ? p.county.trim() : undefined,
        state: typeof p.state === 'string' && p.state.trim() ? p.state.trim().toUpperCase() : undefined,
      };
    }
  } catch {
    // ignore storage errors
  }
  return null;
}

function writeSavedLocation(loc: SavedLocation | null): void {
  if (typeof window === 'undefined') return;
  try {
    if (loc === null) {
      localStorage.removeItem(SAVED_LOC_KEY);
    } else {
      localStorage.setItem(SAVED_LOC_KEY, JSON.stringify(loc));
    }
  } catch {
    // ignore storage errors
  }
}

function slugifyPlace(name: string, state = 'AR'): string {
  const base = name
    .toLowerCase()
    .replace(/&/g, ' and ')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
  const st = state.toLowerCase().trim() || 'ar';
  return base.endsWith(`-${st}`) ? base : `${base}-${st}`;
}

const PATH_TO_TAB: Record<string, TabId> = {
  '/': 'home',
  '/precip': 'precip',
  '/precipitation': 'precip',
  '/severe': 'severe',
  '/severe-weather': 'severe',
  '/long-range': 'longrange',
  '/longrange': 'longrange',
  '/drought': 'drought',
  '/wildfire': 'wildfire',
  '/burn-bans': 'wildfire',
  '/space-weather': 'spaceweather',
  '/spaceweather': 'spaceweather',
  '/aurora': 'spaceweather',
  '/counties': 'counties',
  '/about': 'about',
  '/learn': 'learn',
  '/feedback': 'feedback',
  '/santa': 'santa',
  '/santa-tracker': 'santa',
};

const TAB_TO_PATH: Record<TabId, string> = {
  home: '/',
  precip: '/precip',
  severe: '/severe',
  longrange: '/long-range',
  drought: '/drought',
  wildfire: '/wildfire',
  spaceweather: '/space-weather',
  counties: '/counties',
  about: '/about',
  learn: '/learn',
  feedback: '/feedback',
  santa: '/santa',
};

function parseWeatherPathSlug(): string | null {
  if (typeof window === 'undefined') return null;
  const m = window.location.pathname.toLowerCase().match(/^\/weather\/([a-z0-9-]+)\/?$/);
  return m ? m[1] : null;
}

function parseCountyPathSlug(): string | null {
  if (typeof window === 'undefined') return null;
  const m = window.location.pathname.toLowerCase().match(/^\/county\/([a-z0-9-]+)-county-ar\/?$/);
  return m ? m[1] : null;
}

function normalizeCountySlug(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

function resolveCountyPlaceIn(places: ArPlaceEntry[], countySlug: string): ArPlaceEntry | null {
  const target = countySlug.toLowerCase().trim();
  let best: ArPlaceEntry | null = null;
  for (const p of places) {
    if (p.state !== 'AR') continue;
    if (normalizeCountySlug(p.county) === target) {
      if (!best || p.tier < best.tier || (p.tier === best.tier && Boolean(p.hubId) && !best.hubId)) {
        best = p;
      }
    }
  }
  return best;
}

let cachedPlacesPromise: Promise<ArPlaceEntry[]> | null = null;
function loadArkansasPlaces(): Promise<ArPlaceEntry[]> {
  if (!cachedPlacesPromise) {
    cachedPlacesPromise = import('./data/arkansasPlaces')
      .then((m) => m.ARKANSAS_PLACES)
      .catch(() => {
        cachedPlacesPromise = null;
        return [];
      });
  }
  return cachedPlacesPromise;
}

function resolveSlugPlaceIn(places: ArPlaceEntry[], slug: string): ArPlaceEntry | null {
  const s = slug.toLowerCase().trim();
  const byHub = places.find((p) => p.hubId && p.hubId.toLowerCase() === s);
  if (byHub) return byHub;
  let best: ArPlaceEntry | null = null;
  for (const p of places) {
    if (slugifyPlace(p.name, p.state) === s) {
      if (!best || p.tier < best.tier) best = p;
    }
  }
  return best;
}

// Synced 1:1 with all 61 backend domain_locations() in backend-rs/src/config.rs
const KNOWN_PRIMARY_HUB_SLUGS = new Set([
  'beebe-ar', 'little-rock-ar', 'north-little-rock-ar', 'conway-ar', 'searcy-ar',
  'cabot-ar', 'jacksonville-ar', 'benton-ar', 'heber-springs-ar', 'morrilton-ar',
  'hot-springs-ar', 'malvern-ar', 'arkadelphia-ar', 'mena-ar', 'de-queen-ar',
  'hope-ar', 'texarkana-ar', 'camden-ar', 'magnolia-ar', 'el-dorado-ar',
  'pine-bluff-ar', 'stuttgart-ar', 'monticello-ar', 'crossett-ar', 'helena-ar',
  'forrest-city-ar', 'west-memphis-ar', 'jonesboro-ar', 'paragould-ar', 'blytheville-ar',
  'pocahontas-ar', 'batesville-ar', 'mountain-home-ar', 'harrison-ar', 'russellville-ar',
  'clarksville-ar', 'fort-smith-ar', 'van-buren-ar', 'fayetteville-ar', 'springdale-ar',
  'rogers-ar', 'bentonville-ar', 'siloam-springs-ar',
  'memphis-tn', 'shreveport-la', 'branson-mo', 'springfield-mo', 'greenville-ms', 'muskogee-ok',
  'joplin-mo', 'west-plains-mo', 'poplar-bluff-mo', 'cape-girardeau-mo',
  'jackson-tn', 'tupelo-ms', 'jackson-ms', 'monroe-la',
  'longview-tx', 'paris-tx', 'mcalester-ok', 'tulsa-ok',
]);

function normalizePrimaryHubSlug(slug: string | null): string | null {
  if (!slug) return null;
  if (slug === 'helena-west-helena-ar') return 'helena-ar';
  return KNOWN_PRIMARY_HUB_SLUGS.has(slug) ? slug : null;
}

function hasExplicitUrlLocation(): boolean {
  if (typeof window === 'undefined') return false;
  if (parseWeatherPathSlug() || parseCountyPathSlug()) return true;
  const sp = new URLSearchParams(window.location.search);
  if (sp.get('loc')) return true;
  const lat = Number(sp.get('lat'));
  const lon = Number(sp.get('lon'));
  return (
    sp.has('lat') &&
    sp.has('lon') &&
    Number.isFinite(lat) &&
    Number.isFinite(lon) &&
    lat >= 31.80 &&
    lat <= 37.80 &&
    lon >= -96.40 &&
    lon <= -88.20
  );
}

// Match Cloudflare Edge rough IP coordinates to the closest Arkansas hub or town in our offline directory
async function matchGeoHintToPlace(lat: number, lon: number, city?: string | null): Promise<ArPlaceEntry | null> {
  const places = await loadArkansasPlaces();
  const cosLat = Math.cos((lat * Math.PI) / 180);
  // 1. Check exact city name match within ~35 miles (prefer primary hubs / incorporated cities)
  if (city && city.trim()) {
    const cityLc = city.trim().toLowerCase();
    let bestNamed: ArPlaceEntry | null = null;
    let bestNamedD2 = Infinity;
    for (const p of places) {
      if (p.name.toLowerCase() === cityLc) {
        const d2 = (p.lat - lat) ** 2 + ((p.lon - lon) * cosLat) ** 2;
        if (d2 < 0.25 && d2 < bestNamedD2) {
          bestNamed = p;
          bestNamedD2 = d2;
        }
      }
    }
    if (bestNamed) return bestNamed;
  }
  // 2. Otherwise pick nearest incorporated city/town/hub (tier <= 2) within ~25 miles
  let nearest: ArPlaceEntry | null = null;
  let bestD2 = Infinity;
  for (const p of places) {
    if (p.tier > 2) continue;
    const d2 = (p.lat - lat) ** 2 + ((p.lon - lon) * cosLat) ** 2;
    if (d2 < bestD2) {
      bestD2 = d2;
      nearest = p;
    }
  }
  return bestD2 <= 0.14 ? nearest : null;
}

const DEFAULT_SAVED = readSavedLocation();
const INIT_HAS_URL_LOC = hasExplicitUrlLocation();

export function App() {
  // 3-way color theme (Dark / Medium / Light) — defaults to Medium, persisted in localStorage
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = safeStorageGet('heeler_theme');
    if (saved === 'dark' || saved === 'medium' || saved === 'light') return saved;
    return 'medium';
  });
  const dark = theme !== 'light';
  const isDesktopApp = isTauriDesktop();

  // Website-only Desktop / Tablet / Phone layout switcher (completely hidden in native downloadable desktop app)
  const [viewMode, setViewMode] = useState<ViewMode>(() => {
    if (isDesktopApp) return 'desktop';
    const saved = safeStorageGet('heeler_view_mode');
    if (saved === 'desktop' || saved === 'tablet' || saved === 'phone') return saved;
    if (typeof window !== 'undefined') {
      if (window.innerWidth < 640) return 'phone';
      if (window.innerWidth < 1024) return 'tablet';
    }
    return 'desktop';
  });
  const effectiveViewMode: ViewMode = isDesktopApp ? 'desktop' : viewMode;

  // Tablet-only text size preference (Std 100%, A+ +15% default)
  const [tabletTextSize, setTabletTextSize] = useState<'std' | 'plus'>(() => {
    const saved = safeStorageGet('heeler_tablet_text_size');
    if (saved === 'std') return 'std';
    return 'plus';
  });

  const [activeTab, setActiveTab] = useState<TabId>(() => {
    if (typeof window !== 'undefined') {
      const spTab = new URLSearchParams(window.location.search).get('tab');
      if (
        spTab === 'home' ||
        spTab === 'precip' ||
        spTab === 'severe' ||
        spTab === 'longrange' ||
        spTab === 'drought' ||
        spTab === 'wildfire' ||
        spTab === 'spaceweather' ||
        spTab === 'counties' ||
        spTab === 'about' ||
        spTab === 'learn' ||
        spTab === 'feedback' ||
        (spTab === 'santa' && isSantaTrackerSeason())
      ) {
        return spTab;
      }
      const cleanPath = window.location.pathname.toLowerCase().replace(/\/+$/, '') || '/';
      if (cleanPath.startsWith('/weather/') || cleanPath.startsWith('/county/')) return 'home';
      const mapped = PATH_TO_TAB[cleanPath];
      if (mapped === 'santa' && !isSantaTrackerSeason()) return 'home';
      if (mapped) return mapped;
    }
    return 'home';
  });
  const [locations, setLocations] = useState<LocationSpec[]>([]);
  const [hasSavedLocation, setHasSavedLocation] = useState<boolean>(() => Boolean(DEFAULT_SAVED));
  const [geoInitPending, setGeoInitPending] = useState<boolean>(
    () => !INIT_HAS_URL_LOC && !DEFAULT_SAVED
  );
  const initialWeatherSlugRef = useRef<string | null>(parseWeatherPathSlug());
  const initialCountySlugRef = useRef<string | null>(parseCountyPathSlug());
  const [slugInitPending, setSlugInitPending] = useState<boolean>(() => {
    const slug = initialWeatherSlugRef.current;
    return Boolean((slug && !normalizePrimaryHubSlug(slug)) || initialCountySlugRef.current);
  });
  const [selectedLoc, setSelectedLoc] = useState<string>(() => {
    if (typeof window !== 'undefined') {
      const hub = normalizePrimaryHubSlug(initialWeatherSlugRef.current);
      if (hub) {
        return hub;
      }
      const l = new URLSearchParams(window.location.search).get('loc');
      if (l) {
        const low = l.trim().toLowerCase();
        return normalizePrimaryHubSlug(low) || (/^[a-z0-9-]{2,64}$/.test(low) ? low : 'beebe-ar');
      }
    }
    if (!INIT_HAS_URL_LOC && DEFAULT_SAVED?.kind === 'hub') {
      return normalizePrimaryHubSlug(DEFAULT_SAVED.hubId) || DEFAULT_SAVED.hubId;
    }
    return 'beebe-ar';
  });
  const [customCoords, setCustomCoords] = useState<{
    lat: number;
    lon: number;
    label?: string;
    county?: string;
    state?: string;
  } | null>(() => {
    if (typeof window !== 'undefined') {
      const slug = parseWeatherPathSlug();
      if (slug || parseCountyPathSlug()) return null;
      const sp = new URLSearchParams(window.location.search);
      const lat = Number(sp.get('lat'));
      const lon = Number(sp.get('lon'));
      if (
        sp.has('lat') &&
        sp.has('lon') &&
        Number.isFinite(lat) &&
        Number.isFinite(lon) &&
        lat >= 31.80 &&
        lat <= 37.80 &&
        lon >= -96.40 &&
        lon <= -88.20
      ) {
        const cleanPlace = (raw: string | null): string | undefined => {
          const s = (raw || '').trim();
          return /^[A-Za-z0-9 .,'-]{1,64}$/.test(s) ? s : undefined;
        };
        const rawSt = (sp.get('state') || '').trim().toUpperCase();
        const label = cleanPlace(sp.get('label'));
        const county = cleanPlace(sp.get('county'));
        const state = /^[A-Z]{2}$/.test(rawSt) ? rawSt : undefined;
        return { lat, lon, label, county, state };
      }
      if (sp.get('loc')) return null;
    }
    if (DEFAULT_SAVED?.kind === 'coords') {
      return {
        lat: DEFAULT_SAVED.lat,
        lon: DEFAULT_SAVED.lon,
        label: DEFAULT_SAVED.label,
        county: DEFAULT_SAVED.county,
        state: DEFAULT_SAVED.state,
      };
    }
    return null;
  });
  const [simulateFailover, setSimulateFailover] = useState<boolean>(false);
  const [mapPinNotice, setMapPinNotice] = useState<string | null>(null);
  const [homeRefreshNonce, setHomeRefreshNonce] = useState<number>(0);
  const [copiedLink, setCopiedLink] = useState<boolean>(false);
  const [manualRefreshing, setManualRefreshing] = useState<boolean>(false);
  const [aqiData, setAqiData] = useState<AirQualityResponse | null>(null);
  const [liveAlerts, setLiveAlerts] = useState<AlertItem[] | null>(null);
  const { tabVisible, resumeTick } = usePageWake();
  const lastHomeFetchRef = useRef<number>(0);
  const lastAlertsFetchRef = useRef<number>(0);
  const lastAqiFetchRef = useRef<{ key: string; ts: number }>({ key: '', ts: 0 });
  // Date-scoped anonymous daily ID (auto-rotates at Central midnight; zero cookies, zero cross-day tracking).
  // Survives iOS Home-Screen PWA reopen/reload & browser refresh so one person checking 10× today counts as 1 view.
  const getDailyVisitorId = useCallback((): string => {
    const makeId = () =>
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `d_${Math.random().toString(36).slice(2)}_${Date.now().toString(36)}`;
    let today = '';
    try {
      today = new Intl.DateTimeFormat('en-CA', {
        timeZone: 'America/Chicago',
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
      }).format(new Date());
    } catch {
      const approx = new Date(Date.now() - 6 * 3600_000);
      today = approx.toISOString().slice(0, 10);
    }
    try {
      if (typeof localStorage !== 'undefined') {
        const raw = localStorage.getItem('heeler_day_sid');
        if (raw) {
          const parsed = JSON.parse(raw) as { d?: string; id?: string };
          if (
            parsed &&
            parsed.d === today &&
            typeof parsed.id === 'string' &&
            parsed.id.length >= 6 &&
            parsed.id.length <= 48
          ) {
            return parsed.id;
          }
        }
        const fresh = makeId();
        localStorage.setItem('heeler_day_sid', JSON.stringify({ d: today, id: fresh }));
        return fresh;
      }
    } catch {
      // Fallback to sessionStorage if localStorage is restricted
    }
    try {
      if (typeof sessionStorage !== 'undefined') {
        const existing = sessionStorage.getItem('heeler_tab_sid');
        if (existing && existing.length >= 6 && existing.length <= 48) return existing;
        const fresh = makeId();
        sessionStorage.setItem('heeler_tab_sid', fresh);
        return fresh;
      }
    } catch {
      // ignore
    }
    return makeId();
  }, []);

  // Ephemeral per-tab instance ID so closing 1 tab doesn't knock a user's other open tab off "On Site Now"
  const tabInstanceRef = useRef<string>(
    (() => {
      const makeId = () =>
        typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
          ? crypto.randomUUID()
          : `t_${Math.random().toString(36).slice(2)}_${Date.now().toString(36)}`;
      try {
        if (typeof sessionStorage !== 'undefined') {
          const existing = sessionStorage.getItem('heeler_tab_tid');
          if (existing && existing.length >= 6 && existing.length <= 48) return existing;
          const fresh = makeId();
          sessionStorage.setItem('heeler_tab_tid', fresh);
          return fresh;
        }
      } catch {
        // Fallback to in-memory only
      }
      return makeId();
    })()
  );

  // Owner-device traffic exclusion (persists in this app/PWA's localStorage — toggled solely via 5-tap logo gesture)
  const [ignoreTraffic, setIgnoreTraffic] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    try {
      return localStorage.getItem('heeler_ignore_traffic') === '1';
    } catch {
      return false;
    }
  });

  const activeTabRef = useRef<TabId>(activeTab);
  activeTabRef.current = activeTab;
  const tabVisibleRef = useRef<boolean>(tabVisible);
  tabVisibleRef.current = tabVisible;
  const ignoreTrafficRef = useRef<boolean>(ignoreTraffic);
  ignoreTrafficRef.current = ignoreTraffic;
  const lastPingSentAtRef = useRef<number>(0);

  const detectPingClient = useCallback((): string => {
    if (isTauriDesktop()) return 'desktop_app';
    const isStandalone =
      window.matchMedia?.('(display-mode: standalone)').matches ||
      Boolean((navigator as Navigator & { standalone?: boolean }).standalone);
    if (isStandalone) return 'pwa';
    return window.innerWidth < 768 ? 'mobile_web' : 'desktop_web';
  }, []);

  const sendTrafficPing = useCallback(
    (leaving = false) => {
      if (typeof window === 'undefined') return;
      const host = window.location.hostname.toLowerCase();
      if (!isTauriDesktop() && (host === 'localhost' || host === '127.0.0.1' || host === '::1')) {
        return;
      }
      const payload = JSON.stringify({
        sid: getDailyVisitorId(),
        tid: tabInstanceRef.current,
        tab: activeTabRef.current,
        client: detectPingClient(),
        visible: !leaving && !document.hidden,
        leaving,
      });
      const url = resolveApiUrl('/api/ping');
      if (leaving && typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
        try {
          navigator.sendBeacon(url, payload);
          return;
        } catch {
          // fall through to keepalive fetch
        }
      }
      lastPingSentAtRef.current = Date.now();
      fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: payload,
        keepalive: true,
      }).catch(() => {});
    },
    [detectPingClient, getDailyVisitorId]
  );

  const toggleIgnoreTraffic = useCallback(
    (next?: boolean) => {
      const prev = ignoreTrafficRef.current;
      const target = typeof next === 'boolean' ? next : !prev;
      ignoreTrafficRef.current = target;
      try {
        if (target) {
          localStorage.setItem('heeler_ignore_traffic', '1');
        } else {
          localStorage.removeItem('heeler_ignore_traffic');
        }
      } catch {
        // ignore storage errors
      }
      setIgnoreTraffic(target);
      // If turning exclusion ON, immediately clear active presence on the live monitor
      if (target && !prev) {
        sendTrafficPing(true);
      }
    },
    [sendTrafficPing]
  );

  // Zero-tracker anonymous presence heartbeat (45s steady interval; zero pings when Owner Device Mode is ON)
  useEffect(() => {
    if (typeof window === 'undefined' || ignoreTraffic) return;
    const host = window.location.hostname.toLowerCase();
    if (!isTauriDesktop() && (host === 'localhost' || host === '127.0.0.1' || host === '::1')) {
      return;
    }
    sendTrafficPing(false);
    const id = window.setInterval(() => sendTrafficPing(false), 45_000);
    const onPageHide = () => sendTrafficPing(true);
    window.addEventListener('pagehide', onPageHide);
    return () => {
      window.clearInterval(id);
      window.removeEventListener('pagehide', onPageHide);
    };
  }, [ignoreTraffic, sendTrafficPing]);

  // Gently update active tab / visibility on the live monitor (throttled >=5s so rapid taps never spam pings)
  useEffect(() => {
    if (typeof window === 'undefined' || ignoreTraffic) return;
    if (Date.now() - lastPingSentAtRef.current < 5_000) return;
    sendTrafficPing(false);
  }, [activeTab, tabVisible, ignoreTraffic, sendTrafficPing]);

  const [domainGeo, setDomainGeo] = useState<DomainGeoJson | null>(null);
  const [phoneMoreOpen, setPhoneMoreOpen] = useState(false);
  const [phoneDisplayOpen, setPhoneDisplayOpen] = useState(false);
  const [desktopUpdate, setDesktopUpdate] = useState<DesktopUpdateInfo | null>(null);
  const [dismissedUpdateVer, setDismissedUpdateVer] = useState<string | null>(() => {
    try {
      return sessionStorage.getItem('heeler_dismissed_update_ver');
    } catch {
      return null;
    }
  });
  const [homeData, setHomeData] = useState<HomeResponse | null>(null);
  const [homeLoading, setHomeLoading] = useState<boolean>(true);
  const [homeError, setHomeError] = useState<string | null>(null);

  const [precipTimeframe, setPrecipTimeframe] = useState<string>(() => {
    try {
      const saved = sessionStorage.getItem('heeler_precip_tf');
      if (saved && ['1d', '3d', '7d'].includes(saved)) return saved;
    } catch {
      // ignore storage errors
    }
    return '1d';
  });
  const [precipType, setPrecipType] = useState<string>(() => {
    try {
      const saved = sessionStorage.getItem('heeler_precip_type');
      if (saved && ['all', 'rain', 'snow', 'ice', 'sleet', 'fzfg'].includes(saved)) return saved;
    } catch {
      // ignore storage errors
    }
    return 'all';
  });
  const [precipData, setPrecipData] = useState<PrecipMapResponse | null>(null);
  const [precipLoading, setPrecipLoading] = useState<boolean>(false);
  const [precipError, setPrecipError] = useState<string | null>(null);

  const [severeDay, setSevereDay] = useState<1 | 2 | 3 | '4-8'>(() => {
    try {
      const saved = sessionStorage.getItem('heeler_severe_day');
      if (saved === '1') return 1;
      if (saved === '2') return 2;
      if (saved === '3') return 3;
      if (saved === '4-8') return '4-8';
    } catch {
      // ignore storage errors
    }
    return 1;
  });
  const [severeDataByDay, setSevereDataByDay] = useState<Partial<Record<1 | 2 | 3, SevereMapResponse>>>({});
  const [severeExtendedData, setSevereExtendedData] = useState<SevereExtendedResponse | null>(null);
  const [severeLoading, setSevereLoading] = useState<boolean>(false);
  const [severeError, setSevereError] = useState<string | null>(null);

  const [longRangeData, setLongRangeData] = useState<LongRangeResponse | null>(null);
  const [longRangeLoading, setLongRangeLoading] = useState<boolean>(false);
  const [longRangeError, setLongRangeError] = useState<string | null>(null);
  const [longRangeRetryNonce, setLongRangeRetryNonce] = useState<number>(0);
  const [seasonalData, setSeasonalData] = useState<SeasonalOutlookResponse | null>(null);
  const [seasonalLoading, setSeasonalLoading] = useState<boolean>(false);
  const [seasonalError, setSeasonalError] = useState<string | null>(null);
  const [seasonalRetryNonce, setSeasonalRetryNonce] = useState<number>(0);

  const [droughtData, setDroughtData] = useState<DroughtResponse | null>(null);
  const [droughtLoading, setDroughtLoading] = useState<boolean>(false);
  const [droughtError, setDroughtError] = useState<string | null>(null);

  const [wildfireData, setWildfireData] = useState<WildfireResponse | null>(null);
  const [wildfireLoading, setWildfireLoading] = useState<boolean>(false);
  const [wildfireError, setWildfireError] = useState<string | null>(null);

  const [spaceWeatherData, setSpaceWeatherData] = useState<SpaceWeatherResponse | null>(null);
  const [spaceWeatherLoading, setSpaceWeatherLoading] = useState<boolean>(false);

  const [aboutData, setAboutData] = useState<AboutResponse | null>(null);
  const [tabRetryNonce, setTabRetryNonce] = useState<number>(0);
  const [desktopServerReady, setDesktopServerReady] = useState<boolean>(() => !isDesktopApp);
  const tabLastFetchRef = useRef<Record<string, number>>({});
  const droughtLoadedRef = useRef<boolean>(false);
  const wildfireLoadedRef = useRef<boolean>(false);
  const aboutLoadedRef = useRef<boolean>(false);

  useEffect(() => {
    document.documentElement.classList.add('ui-editorial');
    document.documentElement.classList.toggle('dark', theme !== 'light');
    document.documentElement.classList.toggle('theme-medium', theme === 'medium');
    safeStorageSet('heeler_theme', theme);
  }, [theme]);

  useEffect(() => {
    if (isDesktopApp) return;
    safeStorageSet('heeler_view_mode', viewMode);
  }, [isDesktopApp, viewMode]);

  useEffect(() => {
    const isPlus = effectiveViewMode === 'tablet' && tabletTextSize === 'plus';
    document.documentElement.classList.toggle('tablet-text-plus', isPlus);
    if (!isDesktopApp) {
      safeStorageSet('heeler_tablet_text_size', tabletTextSize);
    }
  }, [effectiveViewMode, tabletTextSize, isDesktopApp]);

  useEffect(() => {
    try {
      sessionStorage.setItem('heeler_severe_day', String(severeDay));
      sessionStorage.setItem('heeler_precip_tf', precipTimeframe);
      sessionStorage.setItem('heeler_precip_type', precipType);
    } catch {
      // ignore restricted storage environments
    }
  }, [severeDay, precipTimeframe, precipType]);

  // Keep browser URL cleanly synced (clean SEO paths on web, query params inside Tauri desktop)
  useEffect(() => {
    if (typeof window === 'undefined') return;
    // Never overwrite the landing URL before lazy /weather/<slug> or Edge geo-hint resolution finishes!
    if (slugInitPending || geoInitPending) return;
    if (isDesktopApp) {
      const sp = new URLSearchParams();
      if (customCoords) {
        sp.set('lat', customCoords.lat.toFixed(4));
        sp.set('lon', customCoords.lon.toFixed(4));
        if (customCoords.label) sp.set('label', customCoords.label);
        if (customCoords.county) sp.set('county', customCoords.county);
        if (customCoords.state) sp.set('state', customCoords.state);
      } else if (selectedLoc !== 'beebe-ar') {
        sp.set('loc', selectedLoc);
      }
      if (activeTab !== 'home') sp.set('tab', activeTab);
      const qs = sp.toString();
      const nextUrl = qs ? `${window.location.pathname}?${qs}` : window.location.pathname;
      window.history.replaceState(null, '', nextUrl);
      return;
    }

    let nextPath = TAB_TO_PATH[activeTab] || '/';
    const sp = new URLSearchParams();

    if (activeTab === 'home') {
      const curCountySlug = parseCountyPathSlug();
      const activeCountyName = customCoords?.county || homeData?.location.county || locations.find((l) => l.id === selectedLoc)?.county || '';
      const activeState = customCoords?.state || homeData?.location.state || locations.find((l) => l.id === selectedLoc)?.state || 'AR';
      if (curCountySlug && activeState === 'AR' && activeCountyName && normalizeCountySlug(activeCountyName) === curCountySlug) {
        nextPath = `/county/${curCountySlug}-county-ar`;
      } else if (customCoords) {
        if (customCoords.label) {
          const slug = slugifyPlace(customCoords.label, customCoords.state || 'AR');
          const curPathSlug = parseWeatherPathSlug();
          if (KNOWN_PRIMARY_HUB_SLUGS.has(slug) || (curPathSlug && curPathSlug === slug)) {
            nextPath = `/weather/${slug}`;
          } else {
            sp.set('lat', customCoords.lat.toFixed(4));
            sp.set('lon', customCoords.lon.toFixed(4));
            sp.set('label', customCoords.label);
            if (customCoords.county) sp.set('county', customCoords.county);
            if (customCoords.state) sp.set('state', customCoords.state);
          }
        } else {
          sp.set('lat', customCoords.lat.toFixed(4));
          sp.set('lon', customCoords.lon.toFixed(4));
        }
      } else if (selectedLoc && selectedLoc !== 'beebe-ar') {
        const canonicalSlug = selectedLoc === 'helena-ar' ? 'helena-west-helena-ar' : selectedLoc;
        nextPath = `/weather/${canonicalSlug}`;
      } else if (window.location.pathname.toLowerCase() === '/weather/beebe-ar') {
        nextPath = '/weather/beebe-ar';
      }
    }

    const qs = sp.toString();
    const nextUrl = qs ? `${nextPath}?${qs}` : nextPath;
    if (`${window.location.pathname}${window.location.search}` !== nextUrl) {
      window.history.replaceState(null, '', nextUrl);
    }

    // Keep document title & canonical URL synchronized with active view for browsers & JS crawlers
    const locName = homeData
      ? `${homeData.location.name}, ${homeData.location.state}`
      : customCoords?.label
      ? `${customCoords.label}, ${customCoords.state || 'AR'}`
      : locations.find((l) => l.id === selectedLoc)
      ? `${locations.find((l) => l.id === selectedLoc)!.name}, ${locations.find((l) => l.id === selectedLoc)!.state}`
      : 'Arkansas';
    const countyTitleName = homeData?.location.county || customCoords?.county || locations.find((l) => l.id === selectedLoc)?.county || '';

    const titleByTab: Record<TabId, string> = {
      home:
        nextPath.startsWith('/county/') && countyTitleName
          ? `${countyTitleName} County, AR Weather Forecast & Live NEXRAD Radar | Heeler Weather Network`
          : nextPath.startsWith('/weather/')
          ? `${locName} Weather Forecast & Live NEXRAD Radar | Heeler Weather Network`
          : 'Heeler Weather Network — Arkansas AI Probabilistic Weather & Live Radar',
      precip: 'Arkansas Precipitation, Rainfall, Snow, Ice & Freezing Fog Maps | Heeler Weather Network',
      severe: 'Arkansas Severe Weather Outlook (SPC Day 1–8 & 3km REFS) | Heeler Weather Network',
      longrange: 'Arkansas Long-Range & Seasonal Outlook (6–10d, 8–14d, 1-Month & 3-Month) | Heeler Weather Network',
      drought: 'Arkansas Drought Monitor Map (USDM D0–D4) | Heeler Weather Network',
      wildfire: 'Arkansas Wildfire Danger & 75-County Burn Ban Map | Heeler Weather Network',
      spaceweather: 'Arkansas Space Weather, Aurora, Moon Phases & Meteor Showers | Heeler Weather Network',
      counties: 'All 75 Arkansas Counties Weather Forecasts, Radar & Alerts | Heeler Weather Network',
      about: 'About Heeler Weather Network — Custom Arkansas AI Weather Models & Free Alerts',
      learn: 'Arkansas Weather & Dual-Pol NEXRAD Radar Learning Guide | Heeler Weather Network',
      feedback: 'Feedback & Suggestions | Heeler Weather Network',
      santa: 'Worldwide Santa Tracker (Dec 23–26) | Heeler Weather Network',
    };
    const descByTab: Record<TabId, string> = {
      home:
        nextPath.startsWith('/county/') && countyTitleName
          ? `Live ${countyTitleName} County, AR weather forecast, 2048px NEXRAD dual radar, 7-day outlook, barometric pressure & free county severe alerts.`
          : nextPath.startsWith('/weather/')
          ? `Live ${locName} weather forecast, 2048px NEXRAD dual radar, hourly & 7-day outlook, barometric pressure & free county severe alerts.`
          : 'Independent 100% free & zero-tracker Arkansas weather across all 75 counties: 10-model blends, 7 custom AI models, 2048px NEXRAD dual radar & free county alerts.',
      precip: 'Arkansas multi-model rainfall, snowfall, freezing rain, sleet & freezing fog / surface visibility maps with WPC ERO/WSSI and live Arkansas river flood gauges.',
      severe: 'Arkansas Days 1–8 severe thunderstorm, tornado, hail & wind probabilities alongside official NOAA SPC outlooks and 3 km REFS.',
      longrange: 'Arkansas 6–10 day, 8–14 day, 1-month and 3-month seasonal temperature & precipitation forecasts compared with Official NOAA CPC.',
      drought: 'Official U.S. Drought Monitor (USDM D0–D4) interactive map across all 75 Arkansas counties and border buffer.',
      wildfire: 'Live Arkansas 75-county burn ban & wildfire danger map, SPC Fire Weather outlooks, GOES-19 thermal hotspots & AirNow smoke AQI.',
      spaceweather: 'Plain-English Arkansas aurora & geomagnetic storm alerts, interactive star dome, Moon phase calendar & meteor shower forecast.',
      counties: 'Browse live 10-model AI weather forecasts, 2048px NEXRAD dual radar, and free severe weather alerts for all 75 Arkansas counties.',
      about: 'Independent 100% free, zero-tracker Arkansas weather powered by 10 models, 7 custom Arkansas AI models & 143+ live weather sensors.',
      learn: 'Plain-English guide to reading NEXRAD dual-pol radar, GOES-19 satellite, severe storm ingredients & multi-model forecasting in Arkansas.',
      feedback: 'Send forecast reports, accuracy observations, or feature ideas directly to Heeler Weather Network.',
      santa: 'Track Santa live worldwide on Christmas Eve with Arkansas arrival countdown and live sleigh flight weather.',
    };
    document.title = titleByTab[activeTab] || titleByTab.home;
    const descEl = document.querySelector('meta[name="description"]');
    if (descEl) {
      descEl.setAttribute('content', descByTab[activeTab] || descByTab.home);
    }
    const canonEl = document.querySelector('link[rel="canonical"]');
    if (canonEl) {
      canonEl.setAttribute('href', `https://heelerwn.com${nextPath}`);
    }
  }, [isDesktopApp, selectedLoc, customCoords, activeTab, homeData, locations]);

  // Fetch lightweight 60-min cached Air Quality Index for active forecast point
  useEffect(() => {
    const lat = homeData?.location.lat ?? customCoords?.lat;
    const lon = homeData?.location.lon ?? customCoords?.lon;
    if (lat == null || lon == null) return;
    let cancelled = false;
    const aqiKey = `${lat.toFixed(2)},${lon.toFixed(2)}`;
    const loadAqi = () => {
      api
        .aqi(lat, lon)
        .then((res) => {
          if (!cancelled) {
            setAqiData(res);
            lastAqiFetchRef.current = { key: aqiKey, ts: Date.now() };
          }
        })
        .catch(() => {});
    };
    const isNewLoc = lastAqiFetchRef.current.key !== aqiKey;
    const isStale = Date.now() - lastAqiFetchRef.current.ts >= 1_800_000;
    if (isNewLoc || isStale) {
      loadAqi();
    }
    if (!tabVisible) return () => { cancelled = true; };
    const id = window.setInterval(loadAqi, 1_800_000); // Silent 30-min AQI refresh
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [homeData?.location.lat, homeData?.location.lon, customCoords?.lat, customCoords?.lon, tabVisible, resumeTick]);

  const handleOpenAlertsSignup = () => {
    setActiveTab('about');
    window.setTimeout(() => {
      document.getElementById('severe-alerts-signup')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 220);
  };

  const handleCopyShareLink = async () => {
    if (typeof window === 'undefined') return;
    const shareSlug = homeData?.location.id && KNOWN_PRIMARY_HUB_SLUGS.has(homeData.location.id)
      ? homeData.location.id
      : !customCoords
      ? selectedLoc
      : null;
    const url = buildPublicShareUrl(shareSlug);
    const loc = homeData
      ? `${homeData.location.name}, ${homeData.location.state}`
      : locationLabel;
    const summaryText = homeData
      ? `${loc} Forecast (Heeler Weather Network): Now ${Math.round(homeData.current.temp_f)}°F (${homeData.current.condition}) · High ${homeData.today.high_min_f}–${homeData.today.high_max_f}° / Low ${homeData.today.low_min_f}–${homeData.today.low_max_f}° · ${homeData.today.precip_chance_pct}% precip.\n${url}`
      : `Heeler Weather Network — ${loc} Forecast\n${url}`;

    // Use native OS Share Sheet on mobile browsers when available; fall back to rich clipboard copy
    const canNativeShare =
      typeof navigator !== 'undefined' &&
      typeof navigator.share === 'function' &&
      !isTauriDesktop() &&
      (effectiveViewMode === 'phone' || effectiveViewMode === 'tablet');

    if (canNativeShare) {
      try {
        await navigator.share({
          title: `Heeler Weather Network — ${loc}`,
          text: summaryText.replace(`\n${url}`, ''),
          url,
        });
        setCopiedLink(true);
        window.setTimeout(() => setCopiedLink(false), 1800);
        return;
      } catch {
        // User dismissed or share unavailable — fall through to clipboard copy
      }
    }

    try {
      await navigator.clipboard?.writeText(summaryText);
    } catch {
      // ignore clipboard restrictions
    }
    setCopiedLink(true);
    window.setTimeout(() => setCopiedLink(false), 1800);
  };

  const handleManualRefresh = async () => {
    if (manualRefreshing) return;
    setManualRefreshing(true);
    try {
      const cleanupTasks: Promise<unknown>[] = [];
      if (typeof navigator !== 'undefined' && 'serviceWorker' in navigator) {
        cleanupTasks.push(
          navigator.serviceWorker
            .getRegistration()
            .then((reg) => reg?.update())
            .catch(() => {})
        );
      }
      if (typeof caches !== 'undefined' && typeof caches.keys === 'function') {
        cleanupTasks.push(
          caches
            .keys()
            .then((keys) => Promise.all(keys.map((k) => caches.delete(k))))
            .catch(() => {})
        );
      }
      // Force the browser/PWA HTTP cache to revalidate HTML from Cloudflare Edge BEFORE reloading
      // so newly deployed site updates appear immediately without closing & reopening the app/tab.
      if (!isDesktopApp && typeof window !== 'undefined') {
        cleanupTasks.push(
          fetch(window.location.href, {
            cache: 'reload',
            credentials: 'same-origin',
            headers: { Accept: 'text/html' },
          }).catch(() => {})
        );
      }
      if (cleanupTasks.length > 0) {
        await Promise.race([
          Promise.all(cleanupTasks),
          new Promise<void>((resolve) => window.setTimeout(resolve, 650)),
        ]);
      }
    } finally {
      // Real full page reload (preserving active tab via URL and Day/Precip selection via sessionStorage)
      window.location.reload();
      // Fallback only if a locked-down environment ignores reload()
      window.setTimeout(() => {
        tabLastFetchRef.current = {};
        setHomeRefreshNonce((n) => n + 1);
        setTabRetryNonce((n) => n + 1);
        setLongRangeRetryNonce((n) => n + 1);
        setSeasonalRetryNonce((n) => n + 1);
        setManualRefreshing(false);
      }, 1800);
    }
  };

  // Native Desktop (Tauri v2) integration: sync hometown to Rust tray monitor & handle tray commands
  useEffect(() => {
    if (!isTauriDesktop()) return;
    let active = true;
    const unsubs: Array<() => void> = [];
    const registerUnlisten = (p: Promise<() => void>) => {
      p.then((u) => {
        if (!active) {
          u();
        } else {
          unsubs.push(u);
        }
      });
    };

    // Pull configured server URL from native config.json BEFORE initial API fetches fire
    desktopInvoke<{ server_url: string }>('get_desktop_config')
      .then((cfg) => {
        if (active && cfg?.server_url) {
          setDesktopApiBase(cfg.server_url);
        }
      })
      .finally(() => {
        if (active) setDesktopServerReady(true);
      });

    registerUnlisten(
      desktopListen<string>('heeler://server-changed', (newUrl) => {
        if (!active || !newUrl) return;
        setDesktopApiBase(newUrl);
        window.location.reload();
      })
    );

    registerUnlisten(
      desktopListen('heeler://open-radar', () => {
        if (!active) return;
        setActiveTab('home');
        window.setTimeout(() => {
          document.getElementById('live-radar-section')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }, 150);
      })
    );

    registerUnlisten(
      desktopListen('heeler://refresh-alerts', () => {
        if (!active) return;
        api
          .alerts()
          .then((res) => {
            if (active && Array.isArray(res.alerts)) setLiveAlerts(res.alerts);
          })
          .catch(() => {});
      })
    );

    // Check GitHub Releases once on desktop startup & listen for tray "Check for Updates" events
    desktopInvoke<DesktopUpdateInfo | null>('get_desktop_update_status').then((info) => {
      if (active && info?.update_available) {
        setDesktopUpdate(info);
      }
    });

    registerUnlisten(
      desktopListen<DesktopUpdateInfo>('heeler://update-available', (info) => {
        if (!active || !info?.update_available) return;
        setDesktopUpdate(info);
        setDismissedUpdateVer(null);
        try {
          sessionStorage.removeItem('heeler_dismissed_update_ver');
        } catch {
          // ignore storage errors
        }
      })
    );

    return () => {
      active = false;
      unsubs.forEach((fn) => fn());
    };
  }, []);

  useEffect(() => {
    if (!isTauriDesktop() || !homeData?.location) return;
    syncDesktopMonitorLocation({
      name: homeData.location.name,
      county: homeData.location.county,
      state: homeData.location.state,
      lat: homeData.location.lat,
      lon: homeData.location.lon,
    });
  }, [homeData?.location.name, homeData?.location.county, homeData?.location.state, homeData?.location.lat, homeData?.location.lon]);

  // Lazily resolve non-hub /weather/<slug> and /county/<county>-county-ar URLs via dynamic arkansasPlaces chunk
  useEffect(() => {
    if (!slugInitPending) return;
    const weatherSlug = initialWeatherSlugRef.current || parseWeatherPathSlug();
    const countySlug = initialCountySlugRef.current || parseCountyPathSlug();
    if (!weatherSlug && !countySlug) {
      setSlugInitPending(false);
      return;
    }
    let cancelled = false;
    loadArkansasPlaces()
      .then((places) => {
        if (cancelled) return;
        const place = weatherSlug
          ? resolveSlugPlaceIn(places, weatherSlug)
          : countySlug
          ? resolveCountyPlaceIn(places, countySlug)
          : null;
        const normalizedHub = place?.hubId ? normalizePrimaryHubSlug(place.hubId) : null;
        if (normalizedHub) {
          setSelectedLoc(normalizedHub);
        } else if (place) {
          setCustomCoords({
            lat: place.lat,
            lon: place.lon,
            label: place.name,
            county: place.county,
            state: place.state,
          });
        }
      })
      .finally(() => {
        if (!cancelled) setSlugInitPending(false);
      });
    return () => {
      cancelled = true;
    };
  }, [slugInitPending]);

  useEffect(() => {
    if (!desktopServerReady) return;
    api.locations().then((r) => setLocations(r.locations)).catch(console.error);
    api.domainGeoJson().then(setDomainGeo).catch(console.error);
  }, [desktopServerReady]);

  // First-time visitor rough location auto-detect via privacy-safe Cloudflare Edge /api/geo-hint
  // (ONLY runs when the visitor has neither a shared URL location nor a saved hometown/map pin).
  useEffect(() => {
    if (!geoInitPending) return;
    let cancelled = false;
    api
      .geoHint()
      .then(async (hint) => {
        if (cancelled) return;
        if (hint.in_domain && hint.lat != null && hint.lon != null) {
          const matched = await matchGeoHintToPlace(hint.lat, hint.lon, hint.city);
          if (cancelled) return;
          if (matched?.hubId) {
            setCustomCoords(null);
            setSelectedLoc(matched.hubId);
          } else if (matched) {
            setCustomCoords({
              lat: matched.lat,
              lon: matched.lon,
              label: matched.name,
              county: matched.county,
              state: matched.state,
            });
          } else {
            setCustomCoords({
              lat: hint.lat,
              lon: hint.lon,
              label: hint.city || undefined,
            });
          }
        }
      })
      .finally(() => {
        if (!cancelled) setGeoInitPending(false);
      });
    return () => {
      cancelled = true;
    };
  }, [geoInitPending]);

  const applyCustomLabel = <T extends { location: LocationSpec }>(
    payload: T,
    coords: typeof customCoords
  ): T => {
    if (!coords || (!coords.label && !coords.county && !coords.state)) return payload;
    return {
      ...payload,
      location: {
        ...payload.location,
        ...(coords.label ? { name: coords.label } : {}),
        ...(coords.county ? { county: coords.county } : {}),
        ...(coords.state ? { state: coords.state } : {}),
      },
    };
  };

  useEffect(() => {
    if (!desktopServerReady || geoInitPending || slugInitPending) return;
    let cancelled = false;
    setHomeLoading(true);
    setHomeError(null);
    const req = customCoords
      ? api.homeByCoords(customCoords.lat, customCoords.lon, simulateFailover, false, customCoords.label, customCoords.county, customCoords.state)
      : api.home(selectedLoc, simulateFailover);
    req
      .then((raw) => {
        if (!cancelled) {
          const d = applyCustomLabel(raw, customCoords);
          setHomeData(d);
          setLiveAlerts(d.alerts);
          const nowMs = Date.now();
          lastHomeFetchRef.current = nowMs;
          lastAlertsFetchRef.current = nowMs;
          // If user saved a clicked map point (no initial label), enrich its saved label/county once resolved
          if (customCoords && !customCoords.label && hasSavedLocation) {
            writeSavedLocation({
              kind: 'coords',
              lat: customCoords.lat,
              lon: customCoords.lon,
              label: d.location.name,
              county: d.location.county,
              state: d.location.state,
            });
          }
        }
      })
      .catch((e) => {
        if (!cancelled) setHomeError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!cancelled) setHomeLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [desktopServerReady, geoInitPending, slugInitPending, selectedLoc, customCoords, simulateFailover, homeRefreshNonce]);

  // Silent 5-minute Home auto-refresh (+ immediate wake catch-up if >= 3m old, matching 180s Edge TTL)
  // NOTE: Uses bypassCache=false so Cloudflare Edge absorbs viral storm-day traffic (180s Edge TTL + browser cache:'no-store').
  useEffect(() => {
    if (!desktopServerReady || !tabVisible) return;
    let cancelled = false;
    const refreshSilent = () => {
      const req = customCoords
        ? api.homeByCoords(customCoords.lat, customCoords.lon, simulateFailover, false, customCoords.label, customCoords.county, customCoords.state)
        : api.home(selectedLoc, simulateFailover, false);
      req
        .then((raw) => {
          if (!cancelled) {
            const d = applyCustomLabel(raw, customCoords);
            setHomeData(d);
            setLiveAlerts(d.alerts);
            const nowMs = Date.now();
            lastHomeFetchRef.current = nowMs;
            lastAlertsFetchRef.current = nowMs;
          }
        })
        .catch(() => {});
    };
    // Catch up promptly on wake/resume if live observations are >= 3 minutes old
    if (lastHomeFetchRef.current > 0 && Date.now() - lastHomeFetchRef.current >= 180_000) {
      refreshSilent();
    }
    const id = window.setInterval(refreshSilent, 300_000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [desktopServerReady, tabVisible, resumeTick, selectedLoc, customCoords, simulateFailover]);

  // Global sticky NWS Warning Bar auto-refresh every 2 minutes (+ immediate wake catch-up if >= 60s old)
  useEffect(() => {
    if (!tabVisible) return;
    let cancelled = false;
    const pollAlerts = () => {
      api
        .alerts()
        .then((res) => {
          if (!cancelled && Array.isArray(res.alerts)) {
            setLiveAlerts(res.alerts);
            lastAlertsFetchRef.current = Date.now();
          }
        })
        .catch(() => {});
    };
    if (lastAlertsFetchRef.current > 0 && Date.now() - lastAlertsFetchRef.current >= 60_000) {
      pollAlerts();
    }
    const id = window.setInterval(pollAlerts, 120_000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [tabVisible, resumeTick]);

  const handleSelectMapPoint = (lat: number, lon: number) => {
    const next = { lat, lon };
    setGeoInitPending(false);
    setCustomCoords(next);
    writeSavedLocation({ kind: 'coords', lat, lon });
    setHasSavedLocation(true);
    if (activeTab !== 'home') {
      setMapPinNotice('pinned');
    }
  };

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'precip') return;
    let cancelled = false;
    const cacheKey = `precip:${precipTimeframe}:${precipType}:${simulateFailover}`;
    const load = (silent: boolean) => {
      if (!silent) {
        setPrecipLoading(true);
        setPrecipError(null);
      }
      api
        .precip(precipTimeframe, precipType, simulateFailover)
        .then((d) => {
          if (!cancelled) {
            setPrecipData(d);
            setPrecipError(null);
            tabLastFetchRef.current[cacheKey] = Date.now();
          }
        })
        .catch((e) => {
          console.error(e);
          if (!cancelled) setPrecipError(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (!cancelled && !silent) setPrecipLoading(false);
        });
    };
    const samePrecipCached = Boolean(
      precipData &&
        precipData.timeframe === precipTimeframe &&
        precipData.precip_type === precipType
    );
    const lastTs = tabLastFetchRef.current[cacheKey] ?? 0;
    if (!samePrecipCached || Date.now() - lastTs >= 300_000) {
      load(samePrecipCached);
    }
    if (!tabVisible) return () => { cancelled = true; setPrecipLoading(false); };
    const id = window.setInterval(() => load(true), 900_000); // Silent 15-min refresh
    return () => {
      cancelled = true;
      setPrecipLoading(false);
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, precipTimeframe, precipType, simulateFailover, tabVisible, resumeTick, tabRetryNonce]);

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'severe') return;
    let cancelled = false;
    const cacheKey = `severe:${severeDay}:${simulateFailover}`;
    const load = (silent: boolean) => {
      if (!silent) {
        setSevereLoading(true);
        setSevereError(null);
      }
      if (severeDay === '4-8') {
        api
          .severeExtended(simulateFailover)
          .then((d) => {
            if (!cancelled) {
              setSevereExtendedData(d);
              setSevereError(null);
              tabLastFetchRef.current[cacheKey] = Date.now();
            }
          })
          .catch((e) => {
            console.error(e);
            if (!cancelled) setSevereError(e instanceof Error ? e.message : String(e));
          })
          .finally(() => {
            if (!cancelled && !silent) setSevereLoading(false);
          });
      } else {
        const reqDay = severeDay;
        api
          .severe(simulateFailover, reqDay)
          .then((d) => {
            if (!cancelled) {
              setSevereDataByDay((prev) => ({ ...prev, [reqDay]: d }));
              setSevereError(null);
              tabLastFetchRef.current[cacheKey] = Date.now();
            }
          })
          .catch((e) => {
            console.error(e);
            if (!cancelled) setSevereError(e instanceof Error ? e.message : String(e));
          })
          .finally(() => {
            if (!cancelled && !silent) setSevereLoading(false);
          });
      }
    };
    const sameDayCached =
      severeDay === '4-8'
        ? Boolean(severeExtendedData && severeExtendedData.days.length > 0)
        : Boolean(severeDataByDay[severeDay]);
    const lastTs = tabLastFetchRef.current[cacheKey] ?? 0;
    if (!sameDayCached || Date.now() - lastTs >= 300_000) {
      load(sameDayCached);
    }
    if (!tabVisible) return () => { cancelled = true; setSevereLoading(false); };
    const severeIntervalMs = severeDay === '4-8' ? 900_000 : 300_000; // 5-min on Days 1-3 (matches 300s Edge TTL), 15-min on Days 4-8
    const id = window.setInterval(() => load(true), severeIntervalMs);
    return () => {
      cancelled = true;
      setSevereLoading(false);
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, simulateFailover, severeDay, tabVisible, resumeTick, tabRetryNonce]);

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'longrange') return;
    let cancelled = false;
    const locKey = customCoords
      ? `${customCoords.lat.toFixed(2)},${customCoords.lon.toFixed(2)}:${customCoords.label || ''}`
      : selectedLoc;
    const cacheKey = `longrange:${locKey}:${simulateFailover}`;
    const load = (silent: boolean) => {
      if (!silent) setLongRangeLoading(true);
      const req = customCoords
        ? api.longRangeByCoords(customCoords.lat, customCoords.lon, simulateFailover, false, customCoords.label, customCoords.county, customCoords.state)
        : api.longRange(selectedLoc, simulateFailover);
      req
        .then((raw) => {
          if (!cancelled) {
            setLongRangeData(applyCustomLabel(raw, customCoords));
            setLongRangeError(null);
            tabLastFetchRef.current[cacheKey] = Date.now();
          }
        })
        .catch((e) => {
          if (!cancelled) setLongRangeError(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (!cancelled && !silent) setLongRangeLoading(false);
        });
    };
    const sameLocCached = Boolean(
      longRangeData &&
        (customCoords
          ? Math.abs(longRangeData.location.lat - customCoords.lat) < 0.08 &&
            Math.abs(longRangeData.location.lon - customCoords.lon) < 0.08
          : longRangeData.location.id === selectedLoc)
    );
    const lastTs = tabLastFetchRef.current[cacheKey] ?? 0;
    if (!sameLocCached || Date.now() - lastTs >= 900_000) {
      load(sameLocCached);
    }
    if (!tabVisible) return () => { cancelled = true; setLongRangeLoading(false); };
    const id = window.setInterval(() => load(true), 1_800_000); // Silent 30-min check for 6-hour global cycle
    return () => {
      cancelled = true;
      setLongRangeLoading(false);
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, selectedLoc, customCoords, simulateFailover, tabVisible, resumeTick, longRangeRetryNonce]);

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'longrange') return;
    let cancelled = false;
    const cacheKey = `seasonal:${simulateFailover}`;
    const load = (silent: boolean) => {
      if (!silent) setSeasonalLoading(true);
      api
        .longRangeSeasonal(simulateFailover)
        .then((d) => {
          if (!cancelled) {
            setSeasonalData(d);
            setSeasonalError(null);
            tabLastFetchRef.current[cacheKey] = Date.now();
          }
        })
        .catch((e) => {
          if (!cancelled) setSeasonalError(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (!cancelled && !silent) setSeasonalLoading(false);
        });
    };
    const lastTs = tabLastFetchRef.current[cacheKey] ?? 0;
    if (!seasonalData || Date.now() - lastTs >= 1_800_000) {
      load(Boolean(seasonalData));
    }
    if (!tabVisible) return () => { cancelled = true; setSeasonalLoading(false); };
    const id = window.setInterval(() => load(true), 3_600_000);
    return () => {
      cancelled = true;
      setSeasonalLoading(false);
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, simulateFailover, tabVisible, resumeTick, seasonalRetryNonce]);

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'drought') return;
    let cancelled = false;
    const load = (silent: boolean) => {
      if (!silent) {
        setDroughtLoading(true);
        setDroughtError(null);
      }
      api
        .drought()
        .then((d) => {
          if (!cancelled) {
            setDroughtData(d);
            setDroughtError(null);
            droughtLoadedRef.current = true;
            tabLastFetchRef.current.drought = Date.now();
          }
        })
        .catch((e) => {
          console.error(e);
          if (!cancelled) setDroughtError(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (!cancelled && !silent) setDroughtLoading(false);
        });
    };
    const lastTs = tabLastFetchRef.current.drought ?? 0;
    if (!droughtLoadedRef.current || Date.now() - lastTs >= 1_800_000) {
      load(droughtLoadedRef.current);
    }
    if (!tabVisible) return () => { cancelled = true; setDroughtLoading(false); };
    const id = window.setInterval(() => load(true), 3_600_000); // Silent 60-min refresh
    return () => {
      cancelled = true;
      setDroughtLoading(false);
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, tabVisible, resumeTick, tabRetryNonce]);

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'wildfire') return;
    let cancelled = false;
    const load = (silent: boolean) => {
      if (!silent) {
        setWildfireLoading(true);
        setWildfireError(null);
      }
      api
        .wildfire()
        .then((d) => {
          if (!cancelled) {
            setWildfireData(d);
            setWildfireError(null);
            wildfireLoadedRef.current = true;
            tabLastFetchRef.current.wildfire = Date.now();
          }
        })
        .catch((e) => {
          console.error(e);
          if (!cancelled) setWildfireError(e instanceof Error ? e.message : String(e));
        })
        .finally(() => {
          if (!cancelled && !silent) setWildfireLoading(false);
        });
    };
    const lastTs = tabLastFetchRef.current.wildfire ?? 0;
    if (!wildfireLoadedRef.current || Date.now() - lastTs >= 1_800_000) {
      load(wildfireLoadedRef.current);
    }
    if (!tabVisible) return () => { cancelled = true; setWildfireLoading(false); };
    const id = window.setInterval(() => load(true), 3_600_000); // Silent 60-min refresh
    return () => {
      cancelled = true;
      setWildfireLoading(false);
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, tabVisible, resumeTick, tabRetryNonce]);

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'spaceweather') return;
    let cancelled = false;
    const cacheKey = `spaceweather:${simulateFailover}`;
    const load = (silent: boolean) => {
      if (!silent) setSpaceWeatherLoading(true);
      api
        .spaceWeather(simulateFailover)
        .then((d) => {
          if (!cancelled) {
            setSpaceWeatherData(d);
            tabLastFetchRef.current[cacheKey] = Date.now();
          }
        })
        .catch(console.error)
        .finally(() => {
          if (!cancelled && !silent) setSpaceWeatherLoading(false);
        });
    };
    const lastTs = tabLastFetchRef.current[cacheKey] ?? 0;
    if (!spaceWeatherData || Date.now() - lastTs >= 300_000) {
      load(Boolean(spaceWeatherData));
    }
    if (!tabVisible) return () => { cancelled = true; setSpaceWeatherLoading(false); };
    const id = window.setInterval(() => load(true), 900_000); // Silent 15-min refresh
    return () => {
      cancelled = true;
      setSpaceWeatherLoading(false);
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, simulateFailover, tabVisible, resumeTick, tabRetryNonce]);

  useEffect(() => {
    if (!desktopServerReady || activeTab !== 'about') return;
    let cancelled = false;
    const load = () => {
      api
        .about()
        .then((d) => {
          if (!cancelled) {
            setAboutData(d);
            aboutLoadedRef.current = true;
            tabLastFetchRef.current.about = Date.now();
          }
        })
        .catch(console.error);
    };
    const lastTs = tabLastFetchRef.current.about ?? 0;
    if (!aboutLoadedRef.current || Date.now() - lastTs >= 1_800_000) {
      load();
    }
    if (!tabVisible) return () => { cancelled = true; };
    const id = window.setInterval(load, 3_600_000); // Silent 60-min scorecard refresh
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [desktopServerReady, activeTab, tabVisible, resumeTick, tabRetryNonce]);

  const formatHubSlugLabel = (slug: string): string => {
    const m = slug.trim().toLowerCase().match(/^([a-z0-9-]+)-([a-z]{2})$/);
    if (!m) return slug;
    const city = m[1]
      .split('-')
      .map((w) => (w === 'mcalester' ? 'McAlester' : w.charAt(0).toUpperCase() + w.slice(1)))
      .join(' ');
    return `${city}, ${m[2].toUpperCase()}`;
  };

  const currentLocObj = locations.find((l) => l.id === selectedLoc);
  const locationLabel = homeData
    ? `${homeData.location.name}, ${homeData.location.state}`
    : currentLocObj
    ? `${currentLocObj.name}, ${currentLocObj.state}`
    : 'Beebe, AR';

  const customCoordsMatchesHome = Boolean(
    customCoords &&
      homeData &&
      Math.abs(homeData.location.lat - customCoords.lat) < 0.002 &&
      Math.abs(homeData.location.lon - customCoords.lon) < 0.002
  );

  const requestedLocationLabel = (() => {
    if (geoInitPending) return 'your area';
    if (slugInitPending) {
      if (initialWeatherSlugRef.current) return formatHubSlugLabel(initialWeatherSlugRef.current);
      if (initialCountySlugRef.current) {
        const countyTitle = initialCountySlugRef.current
          .split('-')
          .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
          .join(' ');
        return `${countyTitle} County, AR`;
      }
    }
    if (customCoords) {
      if (customCoords.label) {
        const st = customCoords.state?.trim().toUpperCase();
        if (st && !customCoords.label.toLowerCase().endsWith(`, ${st.toLowerCase()}`)) {
          return `${customCoords.label}, ${st}`;
        }
        return customCoords.label;
      }
      if (customCoordsMatchesHome && homeData) {
        return `${homeData.location.name}, ${homeData.location.state}`;
      }
      return 'selected location';
    }
    if (currentLocObj) {
      return `${currentLocObj.name}, ${currentLocObj.state}`;
    }
    if (homeData && homeData.location.id === selectedLoc) {
      return `${homeData.location.name}, ${homeData.location.state}`;
    }
    if (selectedLoc) {
      return formatHubSlugLabel(selectedLoc);
    }
    return 'Beebe, AR';
  })();

  const searchPendingNamed =
    homeLoading &&
    !geoInitPending &&
    !slugInitPending &&
    requestedLocationLabel !== 'selected location';
  const searchActiveName = searchPendingNamed
    ? customCoords
      ? customCoords.label
      : currentLocObj?.name
    : homeData?.location.name ?? currentLocObj?.name;
  const searchActiveState = searchPendingNamed
    ? customCoords
      ? customCoords.state
      : currentLocObj?.state
    : homeData?.location.state ?? currentLocObj?.state;
  const searchActiveCounty = searchPendingNamed
    ? customCoords
      ? customCoords.county
      : currentLocObj?.county
    : homeData?.location.county ?? currentLocObj?.county;
  const searchActiveLat = searchPendingNamed
    ? customCoords
      ? customCoords.lat
      : currentLocObj?.lat
    : homeData?.location.lat ?? currentLocObj?.lat;
  const searchActiveLon = searchPendingNamed
    ? customCoords
      ? customCoords.lon
      : currentLocObj?.lon
    : homeData?.location.lon ?? currentLocObj?.lon;
  const searchBaseLabel = searchPendingNamed ? requestedLocationLabel : locationLabel;
  const searchActiveLabel = searchActiveCounty
    ? `${searchBaseLabel} (${searchActiveCounty} ${searchActiveState?.toUpperCase() === 'LA' ? 'Parish' : 'Co.'})`
    : searchBaseLabel;

  const activeMapPin = homeData
    ? {
        lat: homeData.location.lat,
        lon: homeData.location.lon,
        label: `${homeData.location.name}, ${homeData.location.state}`,
      }
    : null;

  const showSantaTab = isSantaTrackerSeason();
  const tabs: { id: TabId; label: string; icon: React.ReactNode }[] = [
    { id: 'home', label: 'Home', icon: <Home className="w-4 h-4" /> },
    { id: 'precip', label: 'Precipitation', icon: <CloudRain className="w-4 h-4" /> },
    { id: 'severe', label: 'Severe Weather', icon: <ShieldAlert className="w-4 h-4" /> },
    { id: 'longrange', label: 'Long Range', icon: <CalendarRange className="w-4 h-4" /> },
    { id: 'drought', label: 'Drought', icon: <SunMedium className="w-4 h-4" /> },
    { id: 'wildfire', label: 'Wildfire & Burn Bans', icon: <Flame className="w-4 h-4" /> },
    { id: 'spaceweather', label: 'Space Weather', icon: <Sparkles className="w-4 h-4" /> },
    { id: 'about', label: 'About', icon: <Info className="w-4 h-4" /> },
    { id: 'learn', label: 'Learn', icon: <BookOpen className="w-4 h-4" /> },
    { id: 'feedback', label: 'Feedback', icon: <MessageSquarePlus className="w-4 h-4" /> },
    ...(showSantaTab
      ? [{ id: 'santa' as TabId, label: 'Santa Tracker', icon: <span aria-hidden="true" className="text-sm leading-none">🎅</span> }]
      : []),
  ];

  const isAiLive = homeData?.meta.ai_active ?? !simulateFailover;
  const isPhone = effectiveViewMode === 'phone';
  const isTablet = effectiveViewMode === 'tablet';
  const shellMaxWidth = isPhone
    ? 'max-w-[440px]'
    : isTablet
    ? tabletTextSize === 'plus'
      ? 'max-w-[940px]'
      : 'max-w-[880px]'
    : 'max-w-[1520px]';

  const deviceOptions: { id: ViewMode; label: string; icon: React.ReactNode }[] = [
    { id: 'desktop', label: 'Desktop', icon: <Monitor className="w-3.5 h-3.5" /> },
    { id: 'tablet', label: 'Tablet', icon: <Tablet className="w-3.5 h-3.5" /> },
    { id: 'phone', label: 'Phone', icon: <Smartphone className="w-3.5 h-3.5" /> },
  ];

  const isMobileOrTablet = isPhone || isTablet;

  const headerElement = (
    <header className="relative z-[900] border-b border-[#e2dcd0] dark:border-[#2b2e35] bg-[#faf8f4]/95 dark:bg-[#181a1e]/95">
        <div
          className={`${shellMaxWidth} mx-auto ${
            isPhone ? 'px-3 py-2.5 gap-2' : 'px-4 py-3 gap-3'
          } flex flex-wrap items-center justify-between transition-all`}
        >
          {/* Top Row: Brand Masthead (Left) + Compact Donate Button (Upper-Right) */}
          <div className="w-full flex items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              <a
                href="/"
                onClick={(e) => {
                  e.preventDefault();
                  setActiveTab('home');
                }}
                aria-label="Heeler Weather Network Home"
                className={`${
                  isPhone ? 'w-9 h-9' : 'w-11 h-11'
                } rounded-full overflow-hidden ring-1 ring-[#ddd4c2] dark:ring-[#343841] shadow-sm shrink-0 hover:opacity-95 transition`}
              >
                <img
                  src="/logo-heelerwn.png"
                  alt="Heeler Weather Network emblem"
                  className="w-full h-full object-cover"
                />
              </a>
              <div className="min-w-0">
                <a
                  href="/"
                  onClick={(e) => {
                    e.preventDefault();
                    setActiveTab('home');
                  }}
                  className={`block font-editorial font-semibold ${
                    isPhone ? 'text-base' : 'text-xl'
                  } leading-tight tracking-tight text-[#1f1d1a] dark:text-[#f5f2eb] hover:opacity-90 transition`}
                >
                  Heeler Weather Network
                </a>
                <p className="text-[11px] text-[#6d665b] dark:text-[#98938a] truncate">
                  {isAiLive
                    ? 'Arkansas Local Weather Desk · Statewide + Border Coverage'
                    : 'Arkansas Weather Desk · Official NWS Backup Active'}
                </p>
              </div>
            </div>

            <div className="shrink-0 flex items-center gap-1.5">
              <button
                type="button"
                onClick={handleManualRefresh}
                disabled={manualRefreshing}
                aria-label="Reload page and live weather data"
                title="Reload page and fetch fresh live weather data, radar, and updates"
                className={`inline-flex items-center gap-1 ${
                  isPhone ? 'px-2.5 py-1 text-[11px]' : 'px-3 py-1.5 text-xs'
                } rounded-xl font-semibold border transition cursor-pointer bg-[#efeae0] hover:bg-[#e5dfd2] dark:bg-[#22252b] dark:hover:bg-[#2c3038] text-[#2c6e91] dark:text-[#82b8d9] border-[#ddd6c8] dark:border-[#343944] shadow-sm disabled:opacity-60`}
              >
                <RefreshCw className={`w-3.5 h-3.5 ${manualRefreshing ? 'animate-spin' : ''}`} />
                <span>{manualRefreshing ? 'Reloading' : 'Refresh'}</span>
              </button>

              <a
                href="https://www.facebook.com/1573147412540180"
                target="_blank"
                rel="noopener noreferrer"
                title="Follow Heeler Weather Network on Facebook"
                className={`shrink-0 inline-flex items-center gap-1.5 ${
                  isPhone ? 'px-2.5 py-1 text-[11px]' : 'px-3 py-1.5 text-xs'
                } rounded-xl font-semibold border transition bg-[#e8f0fe] hover:bg-[#d8e6fd] dark:bg-[#192438] dark:hover:bg-[#22324d] text-[#1877f2] dark:text-[#60a5fa] border-[#bdd4fb] dark:border-[#2c456b] shadow-sm`}
              >
                <svg viewBox="0 0 24 24" className="w-3.5 h-3.5 fill-current shrink-0" aria-hidden="true">
                  <path d="M22 12.06C22 6.505 17.523 2 12 2S2 6.505 2 12.06c0 5.02 3.657 9.183 8.438 9.94v-7.03H7.898v-2.91h2.54V9.845c0-2.522 1.492-3.915 3.777-3.915 1.094 0 2.238.196 2.238.196v2.475h-1.26c-1.243 0-1.63.776-1.63 1.572v1.887h2.773l-.443 2.91h-2.33V22c4.78-.757 8.437-4.92 8.437-9.94Z" />
                </svg>
                <span>{isPhone ? 'FB' : 'Facebook'}</span>
              </a>

              <a
                href="https://www.paypal.com/donate/?hosted_button_id=W68MUXQBX9PRC"
                target="_blank"
                rel="noopener noreferrer"
                title="Support Heeler Weather Network via PayPal (100% free & ad-free)"
                className={`shrink-0 inline-flex items-center gap-1.5 ${
                  isPhone ? 'px-2.5 py-1 text-[11px]' : 'px-3 py-1.5 text-xs'
                } rounded-xl font-semibold border transition bg-[#f5ebd6] hover:bg-[#eddcb8] dark:bg-[#2a2419] dark:hover:bg-[#382f1f] text-[#8a5520] dark:text-[#e5a852] border-[#dfc99e] dark:border-[#52432a] shadow-sm`}
              >
                <Heart className="w-3.5 h-3.5 text-[#c97e35] dark:text-[#e5a852]" />
                <span>Donate</span>
              </a>
            </div>
          </div>

          {/* Right Controls: Theme Mode, Web-Only Device Mode, City Search, Share, Failover Test */}
          <div className={`flex flex-wrap items-center ${isPhone ? 'gap-1.5 w-full' : 'gap-2'}`}>
            {/* On Phone, tuck Theme & Layout switchers inside a compact Display drawer so Search + Forecast stay near the top */}
            {!isPhone && (
              <>
                {/* Dark / Medium / Light Mode Switcher */}
                <div
                  role="group"
                  aria-label="Color theme"
                  className="inline-flex items-center rounded-xl p-0.5 border bg-[#efeae0] dark:bg-[#141517] border-[#ddd6c8] dark:border-[#2f333b]"
                >
                  {(
                    [
                      { id: 'dark', label: 'Dark', icon: <Moon className="w-3.5 h-3.5" /> },
                      { id: 'medium', label: 'Medium', icon: <Contrast className="w-3.5 h-3.5" /> },
                      { id: 'light', label: 'Light', icon: <Sun className="w-3.5 h-3.5" /> },
                    ] as { id: ThemeMode; label: string; icon: React.ReactNode }[]
                  ).map((opt) => {
                    const active = theme === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        aria-pressed={active}
                        title={`Switch to ${opt.label} mode`}
                        onClick={() => setTheme(opt.id)}
                        className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs rounded-lg font-semibold transition cursor-pointer ${
                          active
                            ? 'bg-[#2c6e91] text-white shadow-sm'
                            : 'text-[#5e584e] dark:text-[#98938a] hover:text-[#1f1d1a] dark:hover:text-white'
                        }`}
                      >
                        {opt.icon}
                        <span>{opt.label}</span>
                      </button>
                    );
                  })}
                </div>

                {/* Desktop / Tablet / Phone Mode Switcher — Web Browser Only (hidden in native desktop app) */}
                {!isDesktopApp && (
                  <div
                    role="group"
                    aria-label="Device display mode"
                    className="inline-flex items-center rounded-xl p-0.5 border bg-[#efeae0] dark:bg-[#141517] border-[#ddd6c8] dark:border-[#2f333b]"
                  >
                    {deviceOptions.map((opt) => {
                      const active = effectiveViewMode === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          aria-pressed={active}
                          title={`Switch to ${opt.label} layout`}
                          onClick={() => setViewMode(opt.id)}
                          className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs rounded-lg font-semibold transition cursor-pointer ${
                            active
                              ? 'bg-[#2c6e91] text-white shadow-sm'
                              : 'text-[#5e584e] dark:text-[#98938a] hover:text-[#1f1d1a] dark:hover:text-white'
                          }`}
                        >
                          {opt.icon}
                          <span>{opt.label}</span>
                        </button>
                      );
                    })}
                  </div>
                )}

                {/* Tablet-Only Text Size Switcher — visible strictly in Tablet layout mode */}
                {!isDesktopApp && isTablet && (
                  <div
                    role="group"
                    aria-label="Tablet text size"
                    className="inline-flex items-center rounded-xl p-0.5 border bg-[#efeae0] dark:bg-[#141517] border-[#ddd6c8] dark:border-[#2f333b]"
                  >
                    <span
                      aria-hidden="true"
                      className="inline-flex items-center pl-2 pr-1 text-[#6d665b] dark:text-[#98938a]"
                      title="Tablet text size"
                    >
                      <Type className="w-3.5 h-3.5" />
                    </span>
                    {(
                      [
                        { id: 'std', label: 'Std', title: 'Standard text size (100%)' },
                        { id: 'plus', label: 'A+', title: 'Larger tablet text (+15%)' },
                      ] as { id: 'std' | 'plus'; label: string; title: string }[]
                    ).map((opt) => {
                      const active = tabletTextSize === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          aria-pressed={active}
                          title={opt.title}
                          onClick={() => setTabletTextSize(opt.id)}
                          className={`inline-flex items-center px-2 py-1 text-xs rounded-lg font-semibold transition cursor-pointer ${
                            active
                              ? 'bg-[#2c6e91] text-white shadow-sm'
                              : 'text-[#5e584e] dark:text-[#98938a] hover:text-[#1f1d1a] dark:hover:text-white'
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                )}
              </>
            )}

            <div className={isPhone ? 'flex-1 min-w-0' : ''}>
              <LocationSearch
                activeLabel={searchActiveLabel}
                activeLat={searchActiveLat}
                activeLon={searchActiveLon}
                activeName={searchActiveName}
                activeState={searchActiveState}
                activeCounty={searchActiveCounty}
                activeHubId={!customCoords ? selectedLoc : undefined}
                hasSavedLocation={hasSavedLocation}
                isPhone={isPhone}
                onSelectHub={(hubId) => {
                  setGeoInitPending(false);
                  setCustomCoords(null);
                  setSelectedLoc(hubId);
                  writeSavedLocation({ kind: 'hub', hubId });
                  setHasSavedLocation(true);
                }}
                onSelectCoords={(lat, lon, label, county, state) => {
                  setGeoInitPending(false);
                  setCustomCoords({ lat, lon, label, county, state });
                  writeSavedLocation({ kind: 'coords', lat, lon, label, county, state });
                  setHasSavedLocation(true);
                  if (activeTab !== 'home' && activeTab !== 'longrange') setActiveTab('home');
                }}
                onClearSavedLocation={() => {
                  writeSavedLocation(null);
                  setHasSavedLocation(false);
                  setCustomCoords(null);
                  setSelectedLoc('beebe-ar');
                  setGeoInitPending(true);
                }}
              />
            </div>

            <button
              type="button"
              onClick={handleCopyShareLink}
              title="Share or copy forecast summary + link for this hometown"
              aria-label="Share forecast summary and link"
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer bg-[#efeae0] dark:bg-[#141517] text-[#5e584e] dark:text-[#b4afa5] border-[#ddd6c8] dark:border-[#2f333b] hover:border-[#2c6e91] dark:hover:border-[#82b8d9]"
            >
              {copiedLink ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-500" />
                  {!isPhone && <span className="text-emerald-600 dark:text-emerald-400">Copied</span>}
                </>
              ) : (
                <>
                  <Share2 className="w-3.5 h-3.5" />
                  {!isPhone && <span>Share</span>}
                </>
              )}
            </button>

            {isPhone && (
              <button
                type="button"
                aria-expanded={phoneDisplayOpen}
                onClick={() => {
                  setPhoneDisplayOpen((v) => !v);
                  setPhoneMoreOpen(false);
                }}
                title="Theme & display mode"
                aria-label="Theme and display mode"
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  phoneDisplayOpen
                    ? 'bg-[#2c6e91] text-white border-[#2c6e91]'
                    : 'bg-[#efeae0] dark:bg-[#141517] text-[#5e584e] dark:text-[#b4afa5] border-[#ddd6c8] dark:border-[#2f333b]'
                }`}
              >
                <SlidersHorizontal className="w-3.5 h-3.5" />
              </button>
            )}

            {import.meta.env.DEV && (
              <button
                type="button"
                onClick={() => setSimulateFailover((v) => !v)}
                title="Toggle simulated AI outage to verify automatic NWS failover"
                className={`px-2.5 py-1.5 rounded-xl text-xs font-semibold border transition cursor-pointer ${
                  simulateFailover
                    ? 'bg-[#c97e35] text-white border-[#c97e35]'
                    : 'bg-[#efeae0] dark:bg-[#141517] text-[#5e584e] dark:text-[#b4afa5] border-[#ddd6c8] dark:border-[#2f333b] hover:border-[#c97e35]/60'
                }`}
              >
                {simulateFailover ? 'Exit Failover' : isPhone ? 'Failover' : 'Test NWS Failover'}
              </button>
            )}

            {isPhone && phoneDisplayOpen && (
              <div className="w-full pt-1.5 flex flex-wrap items-center justify-between gap-1.5 border-t border-[#e2dcd0] dark:border-[#2b2e35]">
                <div
                  role="group"
                  aria-label="Color theme"
                  className="inline-flex items-center rounded-xl p-0.5 border bg-[#efeae0] dark:bg-[#141517] border-[#ddd6c8] dark:border-[#2f333b]"
                >
                  {(
                    [
                      { id: 'dark', label: 'Dark', icon: <Moon className="w-3.5 h-3.5" /> },
                      { id: 'medium', label: 'Medium', icon: <Contrast className="w-3.5 h-3.5" /> },
                      { id: 'light', label: 'Light', icon: <Sun className="w-3.5 h-3.5" /> },
                    ] as { id: ThemeMode; label: string; icon: React.ReactNode }[]
                  ).map((opt) => {
                    const active = theme === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        aria-pressed={active}
                        onClick={() => setTheme(opt.id)}
                        className={`inline-flex items-center gap-1 px-2 py-1 text-[11px] rounded-lg font-semibold transition cursor-pointer ${
                          active
                            ? 'bg-[#2c6e91] text-white shadow-sm'
                            : 'text-[#5e584e] dark:text-[#98938a]'
                        }`}
                      >
                        {opt.icon}
                        <span>{opt.label}</span>
                      </button>
                    );
                  })}
                </div>

                {!isDesktopApp && (
                  <div
                    role="group"
                    aria-label="Device display mode"
                    className="inline-flex items-center rounded-xl p-0.5 border bg-[#efeae0] dark:bg-[#141517] border-[#ddd6c8] dark:border-[#2f333b]"
                  >
                    {deviceOptions.map((opt) => {
                      const active = effectiveViewMode === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          aria-pressed={active}
                          onClick={() => {
                            setViewMode(opt.id);
                            setPhoneDisplayOpen(false);
                          }}
                          className={`inline-flex items-center gap-1 px-2 py-1 text-[11px] rounded-lg font-semibold transition cursor-pointer ${
                            active
                              ? 'bg-[#2c6e91] text-white shadow-sm'
                              : 'text-[#5e584e] dark:text-[#98938a]'
                          }`}
                        >
                          {opt.icon}
                          <span>{opt.label}</span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Navigation: Compact 4-Slot Bar + Expandable "More" Menu on Phone; Full Bar on Tablet & Desktop */}
        <div className={`${shellMaxWidth} mx-auto ${isPhone ? 'px-3 py-1.5' : isTablet ? 'px-3.5 py-1' : 'px-4'} transition-all`}>
          {isPhone ? (
            <nav aria-label="Primary navigation" className="space-y-1.5">
              {(() => {
                const primaryIds: TabId[] = ['home', 'severe', 'precip'];
                const primaryTabs = primaryIds
                  .map((id) => tabs.find((t) => t.id === id))
                  .filter((t): t is (typeof tabs)[number] => Boolean(t));
                const moreTabs = tabs.filter((t) => !primaryIds.includes(t.id));
                const activeInMore = moreTabs.find((t) => t.id === activeTab);
                const shortLabel = (t: (typeof tabs)[number]) =>
                  t.id === 'severe' ? 'Severe' : t.id === 'precip' ? 'Precip' : t.label;
                return (
                  <>
                    <div className="grid grid-cols-4 gap-1">
                      {primaryTabs.map((t) => {
                        const active = activeTab === t.id;
                        return (
                          <button
                            key={t.id}
                            type="button"
                            onClick={() => {
                              setActiveTab(t.id);
                              setPhoneMoreOpen(false);
                              setPhoneDisplayOpen(false);
                            }}
                            className={`inline-flex items-center justify-center gap-1 px-2 py-1.5 text-xs rounded-lg border font-medium transition cursor-pointer ${
                              active
                                ? 'bg-[#2c6e91] text-white border-[#2c6e91] font-semibold shadow-sm'
                                : 'bg-[#f3efe6] dark:bg-[#22252b] text-[#5e584e] dark:text-[#c7c2b8] border-[#e2dcd0] dark:border-[#2f333b]'
                            }`}
                          >
                            {t.icon}
                            <span className="truncate">{shortLabel(t)}</span>
                          </button>
                        );
                      })}
                      <button
                        type="button"
                        aria-expanded={phoneMoreOpen}
                        onClick={() => {
                          setPhoneMoreOpen((v) => !v);
                          setPhoneDisplayOpen(false);
                        }}
                        className={`inline-flex items-center justify-center gap-1 px-2 py-1.5 text-xs rounded-lg border font-medium transition cursor-pointer ${
                          activeInMore || phoneMoreOpen
                            ? 'bg-[#2c6e91] text-white border-[#2c6e91] font-semibold shadow-sm'
                            : 'bg-[#f3efe6] dark:bg-[#22252b] text-[#5e584e] dark:text-[#c7c2b8] border-[#e2dcd0] dark:border-[#2f333b]'
                        }`}
                      >
                        <Menu className="w-3.5 h-3.5 shrink-0" />
                        <span className="truncate">
                          {activeInMore
                            ? activeInMore.id === 'wildfire'
                              ? 'Wildfire'
                              : activeInMore.id === 'spaceweather'
                              ? 'Space'
                              : activeInMore.label
                            : 'More'}
                        </span>
                        {phoneMoreOpen ? (
                          <ChevronUp className="w-3 h-3 shrink-0" />
                        ) : (
                          <ChevronDown className="w-3 h-3 shrink-0" />
                        )}
                      </button>
                    </div>

                    {phoneMoreOpen && (
                      <div className="grid grid-cols-2 gap-1 pt-1 border-t border-[#e2dcd0] dark:border-[#2b2e35]">
                        {moreTabs.map((t) => {
                          const active = activeTab === t.id;
                          return (
                            <button
                              key={t.id}
                              type="button"
                              onClick={() => {
                                setActiveTab(t.id);
                                setPhoneMoreOpen(false);
                              }}
                              className={`inline-flex items-center justify-center gap-1.5 px-2 py-1.5 text-xs rounded-lg border font-medium transition cursor-pointer ${
                                active
                                  ? 'bg-[#2c6e91] text-white border-[#2c6e91] font-semibold shadow-sm'
                                  : 'bg-[#f3efe6] dark:bg-[#22252b] text-[#5e584e] dark:text-[#c7c2b8] border-[#e2dcd0] dark:border-[#2f333b]'
                              }`}
                            >
                              {t.icon}
                              <span className="truncate">{t.label}</span>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </>
                );
              })()}
            </nav>
          ) : (
            <nav
              className="flex flex-wrap items-center gap-1"
              aria-label="Primary navigation"
            >
              {tabs.map((t) => {
                const active = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setActiveTab(t.id)}
                    className={`inline-flex items-center gap-1.5 ${
                      isTablet ? 'px-2.5 py-2 text-xs' : 'px-3.5 py-2.5 text-sm'
                    } font-medium whitespace-nowrap border-b-2 transition cursor-pointer ${
                      active
                        ? 'border-[#2c6e91] dark:border-[#e5a852] text-[#1f1d1a] dark:text-[#f5f2eb] font-semibold'
                        : 'border-transparent text-[#6d665b] dark:text-[#98938a] hover:text-[#1f1d1a] dark:hover:text-[#e6e2da]'
                    }`}
                  >
                    {t.icon}
                    <span className="truncate">{t.label}</span>
                  </button>
                );
              })}
            </nav>
          )}
        </div>
      </header>
  );

  // Resolve the active county immediately from the matching forecast, searched coords, or hub list
  // so switching counties never briefly flashes alerts from the previously selected county.
  const homeMatchesActive = Boolean(
    homeData &&
      (customCoords
        ? Math.abs(homeData.location.lat - customCoords.lat) < 0.08 &&
          Math.abs(homeData.location.lon - customCoords.lon) < 0.08
        : homeData.location.id === selectedLoc)
  );
  const activeCountyName = homeMatchesActive
    ? homeData?.location.county
    : customCoords
    ? customCoords.county
    : currentLocObj?.county;
  const activeTownName = homeMatchesActive
    ? homeData?.location.name
    : customCoords
    ? customCoords.label
    : currentLocObj?.name;
  const activeStateCode = homeMatchesActive
    ? homeData?.location.state ?? 'AR'
    : customCoords
    ? customCoords.state ?? 'AR'
    : currentLocObj?.state ?? 'AR';
  const activeCountyLabel = activeCountyName
    ? /\b(county|parish)$/i.test(activeCountyName)
      ? activeCountyName
      : `${activeCountyName} ${activeStateCode.toUpperCase() === 'LA' ? 'Parish' : 'County'}`
    : undefined;

  const activeWfo = homeMatchesActive
    ? homeData?.location.wfo
    : currentLocObj?.wfo;

  // Recompute local_match against the user's active county/state so the top AlertBar ONLY shows
  // messages including the selected county while LiveRadarPanel still receives all domain polygons.
  const effectiveAlerts = useMemo<AlertItem[]>(() => {
    const raw = liveAlerts ?? homeData?.alerts ?? [];
    return raw.map((a) => ({
      ...a,
      local_match: alertMatchesLocation(
        a.area_desc,
        activeCountyName,
        activeTownName,
        activeStateCode,
        a.sender_name,
        a.ugc_codes,
        activeWfo,
        a.local_match
      ),
    }));
  }, [liveAlerts, homeData?.alerts, activeCountyName, activeTownName, activeStateCode, activeWfo]);
  const hasLocalAlert = useMemo(() => effectiveAlerts.some((a) => a.local_match), [effectiveAlerts]);

  // Website-only blank top bar when no county alert is active, so phone OS/browser top-edge blur
  // never covers the Heeler Weather Network header (never rendered in the native desktop app).
  const webBlankTopBar =
    !isDesktopApp && !hasLocalAlert ? (
      <div
        aria-hidden="true"
        className={`heeler-web-top-spacer ${
          isMobileOrTablet ? 'heeler-web-top-spacer-force' : ''
        } w-full border-b border-[#e2dcd0]/70 dark:border-[#2b2e35]/80 bg-[#faf8f4]/95 dark:bg-[#181a1e]/95`}
      />
    ) : null;

  return (
    <div className="min-h-screen overflow-x-clip bg-[#f6f3ec] dark:bg-[#141517] text-[#1f1d1a] dark:text-[#edeae3] transition-colors flex flex-col">
      {/* Desktop: Warning Bar + Header stay sticky together. Phone/Tablet: ONLY Warning Bar stays sticky; Header stays at page top so it never blocks half the screen. */}
      {isMobileOrTablet ? (
        <>
          <div className="sticky top-0 z-[1000] backdrop-blur-md heeler-safe-top-bar bg-[#faf8f4]/95 dark:bg-[#181a1e]/95">
            <AlertBar
              alerts={effectiveAlerts}
              locationLabel={locationLabel}
              countyLabel={activeCountyLabel}
            />
          </div>
          {webBlankTopBar}
          {headerElement}
        </>
      ) : (
        <div className="sticky top-0 z-[1000] backdrop-blur-md heeler-safe-top-bar bg-[#faf8f4]/95 dark:bg-[#181a1e]/95">
          <AlertBar
            alerts={effectiveAlerts}
            locationLabel={locationLabel}
            countyLabel={activeCountyLabel}
          />
          {webBlankTopBar}
          {headerElement}
        </div>
      )}

      {/* Slim Desktop-Only Update Notice Banner (never shown in web browsers) */}
      {isTauriDesktop() &&
        desktopUpdate?.update_available &&
        dismissedUpdateVer !== desktopUpdate.latest_version && (
          <DesktopUpdateBanner
            update={desktopUpdate}
            onDownload={() => {
              void desktopInvoke('open_update_download');
            }}
            onDismiss={() => {
              setDismissedUpdateVer(desktopUpdate.latest_version);
              try {
                sessionStorage.setItem('heeler_dismissed_update_ver', desktopUpdate.latest_version);
              } catch {
                // ignore storage errors
              }
            }}
          />
        )}

      {/* Main Content */}
      <main
        className={`flex-1 ${shellMaxWidth} w-full mx-auto ${
          isPhone
            ? 'px-3 py-4 border-x border-[#e2dcd0]/70 dark:border-[#2b2e35]/80 shadow-xl'
            : isTablet
            ? 'px-3.5 py-5 border-x border-[#e2dcd0]/50 dark:border-[#2b2e35]/60'
            : 'px-4 py-6'
        } transition-all`}
      >
        {mapPinNotice && activeTab !== 'home' && (
          <div className="mb-4 rounded-xl border border-cyan-500/40 bg-cyan-500/10 dark:bg-cyan-950/40 px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-medium text-slate-800 dark:text-slate-100">
              {homeLoading
                ? 'Updating your local forecast for the tapped location…'
                : `Local forecast pinned to ${locationLabel}.`}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setMapPinNotice(null);
                  setActiveTab('home');
                }}
                className="px-3 py-1 rounded-lg bg-[#2c6e91] hover:bg-[#367fa6] text-white font-semibold cursor-pointer transition"
              >
                View Home Forecast →
              </button>
              <button
                type="button"
                onClick={() => setMapPinNotice(null)}
                className="px-2 py-1 rounded-lg text-slate-600 dark:text-slate-300 hover:underline cursor-pointer"
              >
                Dismiss
              </button>
            </div>
          </div>
        )}
        {activeTab === 'home' && (
          <>
            {homeLoading && !homeData ? (
              <ForecastLoadingCard
                accent="sky"
                title={`Preparing local forecast for ${requestedLocationLabel}...`}
                detail="Combining 10 major weather models, live Arkansas weather stations, and your plain-English briefing..."
              />
            ) : homeError && !homeData ? (
              <div className="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-6 text-sm text-rose-700 dark:text-rose-300">
                Failed to load forecast: {homeError}
              </div>
            ) : (
              homeData && (
                <div className="space-y-4">
                  {homeLoading && (
                    <ForecastUpdatingBanner
                      accent="sky"
                      message={`Updating forecast for ${requestedLocationLabel}...`}
                      detail="Loading live local station readings & multi-model forecast..."
                    />
                  )}
                  <HomePage
                    data={homeData}
                    liveAlerts={effectiveAlerts}
                    aqi={aqiData}
                    dark={dark}
                    viewMode={effectiveViewMode}
                    domainGeo={domainGeo}
                    onSelectPoint={handleSelectMapPoint}
                    onOpenSevereTab={() => setActiveTab('severe')}
                    onOpenFreezingFogTab={() => {
                      setPrecipType('fzfg');
                      setPrecipTimeframe('1d');
                      setActiveTab('precip');
                    }}
                    onOpenAlertsSignup={handleOpenAlertsSignup}
                  />
                </div>
              )
            )}
          </>
        )}

        {activeTab !== 'home' && (
          <Suspense
            fallback={
              <ForecastLoadingCard
                accent="sky"
                title="Loading forecast view..."
                detail="Initializing Arkansas weather map and live model overlays..."
              />
            }
          >
            {activeTab === 'precip' && (
              <PrecipPage
                data={precipData}
                loading={precipLoading}
                error={precipError}
                onRetry={() => setTabRetryNonce((n) => n + 1)}
                timeframe={precipTimeframe}
                precipType={precipType}
                onChangeTimeframe={setPrecipTimeframe}
                onChangePrecipType={setPrecipType}
                dark={dark}
                viewMode={effectiveViewMode}
                domainGeo={domainGeo}
                onSelectPoint={handleSelectMapPoint}
                selectedPoint={activeMapPin}
              />
            )}

            {activeTab === 'severe' && (
              <SeverePage
                data={severeDay === '4-8' ? null : (severeDataByDay[severeDay] ?? null)}
                extendedData={severeExtendedData}
                loading={severeLoading}
                error={severeError}
                onRetry={() => setTabRetryNonce((n) => n + 1)}
                outlookDay={severeDay}
                onChangeOutlookDay={setSevereDay}
                dark={dark}
                viewMode={effectiveViewMode}
                domainGeo={domainGeo}
                onSelectPoint={handleSelectMapPoint}
                selectedPoint={activeMapPin}
              />
            )}

            {activeTab === 'longrange' && (
              <LongRangePage
                data={longRangeData}
                loading={longRangeLoading}
                error={longRangeError}
                seasonalData={seasonalData}
                seasonalLoading={seasonalLoading}
                seasonalError={seasonalError}
                domainGeo={domainGeo}
                theme={theme}
                viewMode={effectiveViewMode}
                onRetry={() => setLongRangeRetryNonce((n) => n + 1)}
                onRetrySeasonal={() => setSeasonalRetryNonce((n) => n + 1)}
                onOpenLearnLongRange={() => {
                  setActiveTab('learn');
                  window.setTimeout(() => {
                    document.getElementById('learn-long-range')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                  }, 180);
                }}
              />
            )}

            {activeTab === 'drought' && (
              <DroughtPage
                data={droughtData}
                loading={droughtLoading}
                error={droughtError}
                onRetry={() => setTabRetryNonce((n) => n + 1)}
                dark={dark}
                viewMode={effectiveViewMode}
                domainGeo={domainGeo}
                onSelectPoint={handleSelectMapPoint}
                selectedPoint={activeMapPin}
              />
            )}

            {activeTab === 'wildfire' && (
              <WildfirePage
                data={wildfireData}
                aqi={aqiData}
                locationLabel={locationLabel}
                loading={wildfireLoading}
                error={wildfireError}
                onRetry={() => setTabRetryNonce((n) => n + 1)}
                dark={dark}
                viewMode={effectiveViewMode}
                domainGeo={domainGeo}
                onSelectPoint={handleSelectMapPoint}
                selectedPoint={activeMapPin}
              />
            )}

            {activeTab === 'spaceweather' && (
              <SpaceWeatherPage
                data={spaceWeatherData}
                loading={spaceWeatherLoading}
                onRetry={() => setTabRetryNonce((n) => n + 1)}
                viewMode={effectiveViewMode}
                homeData={homeData}
              />
            )}

            {activeTab === 'counties' && (
              <CountiesPage
                viewMode={effectiveViewMode}
                onSelectCounty={(countySlug) => {
                  const baseCounty = countySlug.replace(/-county-ar$/i, '');
                  if (typeof window !== 'undefined' && !isDesktopApp) {
                    window.history.replaceState(null, '', `/county/${countySlug}`);
                  }
                  loadArkansasPlaces().then((places) => {
                    const place = resolveCountyPlaceIn(places, baseCounty);
                    const normalizedHub = place?.hubId ? normalizePrimaryHubSlug(place.hubId) : null;
                    if (normalizedHub) {
                      setCustomCoords(null);
                      setSelectedLoc(normalizedHub);
                    } else if (place) {
                      setCustomCoords({
                        lat: place.lat,
                        lon: place.lon,
                        label: place.name,
                        county: place.county,
                        state: place.state,
                      });
                    }
                    setActiveTab('home');
                    window.scrollTo({ top: 0, behavior: 'smooth' });
                  });
                }}
              />
            )}

            {activeTab === 'about' && (
              <AboutPage
                data={aboutData}
                viewMode={effectiveViewMode}
                activeCounty={homeData?.location.county ?? currentLocObj?.county ?? 'White'}
                activeState={activeStateCode}
                locationLabel={locationLabel}
                ignoreTraffic={ignoreTraffic}
                onToggleIgnoreTraffic={toggleIgnoreTraffic}
              />
            )}

            {activeTab === 'learn' && <LearnPage viewMode={effectiveViewMode} />}

            {activeTab === 'feedback' && <FeedbackPage defaultLocation={locationLabel} viewMode={effectiveViewMode} />}

            {activeTab === 'santa' && isSantaTrackerSeason() && (
              <SantaTrackerPage dark={dark} viewMode={effectiveViewMode} homeData={homeData} />
            )}
          </Suspense>
        )}
      </main>

      {/* Footer with semantic crawlable links for users, search engines & all 75 Arkansas counties */}
      <footer className="border-t border-[#e2dcd0] dark:border-[#2b2e35] py-5 px-4 text-xs text-[#6d665b] dark:text-[#98938a]">
        <div className={`${shellMaxWidth} mx-auto space-y-3`}>
          {!isTauriDesktop() && (
            <div className="space-y-2 pb-3 border-b border-[#e2dcd0]/70 dark:border-[#2b2e35]/80">
              <nav aria-label="Forecast Sections" className="flex flex-wrap items-center gap-x-3.5 gap-y-1.5">
                <span className="font-semibold text-[#474239] dark:text-[#c7c2b8]">Explore:</span>
                {(
                  [
                    ['/counties', 'counties', 'All 75 Arkansas Counties'],
                    ['/severe', 'severe', 'Severe Weather (Days 1–8)'],
                    ['/precip', 'precip', 'Rain, Snow & River Flood'],
                    ['/long-range', 'longrange', 'Long-Range & Seasonal'],
                    ['/wildfire', 'wildfire', 'Wildfire & Burn Bans'],
                    ['/drought', 'drought', 'Drought Monitor'],
                    ['/space-weather', 'spaceweather', 'Space Weather & Aurora'],
                    ['/learn', 'learn', 'Meteorology FAQ'],
                    ['/about', 'about', 'About & Verification'],
                  ] as const
                ).map(([href, tabKey, label]) => (
                  <a
                    key={href}
                    href={href}
                    onClick={(e) => {
                      if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && e.button === 0) {
                        e.preventDefault();
                        setActiveTab(tabKey);
                        window.scrollTo({ top: 0, behavior: 'smooth' });
                      }
                    }}
                    className="text-[#2c6e91] dark:text-[#82b8d9] hover:underline"
                  >
                    {label}
                  </a>
                ))}
                <a href="/rss.xml" className="text-[#2c6e91] dark:text-[#82b8d9] hover:underline">
                  RSS Alerts Feed
                </a>
              </nav>
              <nav aria-label="Arkansas City Weather" className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]">
                <span className="font-semibold text-[#474239] dark:text-[#c7c2b8]">Arkansas Cities:</span>
                {(
                  [
                    ['little-rock-ar', 'Little Rock'],
                    ['fayetteville-ar', 'Fayetteville'],
                    ['fort-smith-ar', 'Fort Smith'],
                    ['jonesboro-ar', 'Jonesboro'],
                    ['conway-ar', 'Conway'],
                    ['bentonville-ar', 'Bentonville'],
                    ['rogers-ar', 'Rogers'],
                    ['springdale-ar', 'Springdale'],
                    ['hot-springs-ar', 'Hot Springs'],
                    ['pine-bluff-ar', 'Pine Bluff'],
                    ['texarkana-ar', 'Texarkana'],
                    ['el-dorado-ar', 'El Dorado'],
                    ['searcy-ar', 'Searcy'],
                    ['beebe-ar', 'Beebe'],
                    ['cabot-ar', 'Cabot'],
                    ['benton-ar', 'Benton'],
                    ['russellville-ar', 'Russellville'],
                    ['harrison-ar', 'Harrison'],
                    ['mountain-home-ar', 'Mountain Home'],
                    ['batesville-ar', 'Batesville'],
                  ] as const
                ).map(([slug, label]) => (
                  <a
                    key={slug}
                    href={`/weather/${slug}`}
                    onClick={(e) => {
                      if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && e.button === 0) {
                        e.preventDefault();
                        setCustomCoords(null);
                        setSelectedLoc(slug);
                        setActiveTab('home');
                        window.scrollTo({ top: 0, behavior: 'smooth' });
                      }
                    }}
                    className="hover:text-[#2c6e91] dark:hover:text-[#82b8d9] hover:underline"
                  >
                    {label}
                  </a>
                ))}
              </nav>
            </div>
          )}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span>
              Heeler Weather Network · 100% Free &amp; Ad-Free Arkansas Weather Desk
            </span>
            <div className="flex flex-wrap items-center gap-3">
              {!isTauriDesktop() && (
                <button
                  type="button"
                  onClick={handleOpenAlertsSignup}
                  className="inline-flex items-center gap-1 font-semibold text-[#2c6e91] dark:text-[#82b8d9] hover:underline cursor-pointer"
                >
                  <BellRing className="w-3.5 h-3.5" />
                  Free Lock-Screen Severe Alerts
                </button>
              )}
              <span>
                Independent forecast guidance — always follow official NWS warnings for life-safety actions.
              </span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
