/**
 * Heeler Weather Network — Cloudflare Edge Caching, Security, SEO SSR & Redundant NWS Failover Worker
 *
 * 1. Primary Path: Proxies requests to the home Rust + Local FOSS Ollama origin (via Cloudflare Tunnel)
 *    with route-aware Cloudflare Edge Caching, in-isolate singleflight coalescing, and Stale-If-Error
 *    backup so viral severe-weather traffic never overwhelms the home internet connection.
 * 2. Automatic Edge Failover Path: If the home workstation loses power or internet, this Worker
 *    seamlessly fails over at Cloudflare's edge directly to official NOAA/NWS (api.weather.gov) across
 *    all 49 domain hubs + static county GeoJSON so Heeler Weather Network NEVER goes dark.
 */

import { AR_COUNTIES, EXTRA_VERIFIED_CITIES, INDEXNOW_KEY, type CountySeoMeta } from "./seoCatalog";

export interface Env {
  ORIGIN_API_URL: string;
  BACKUP_ORIGIN_API_URL?: string;
  MONITOR_PRIMARY_URL?: string;
  MONITOR_BACKUP_URL?: string;
  ORIGIN_TIMEOUT_MS: string;
  ORIGIN_SHARED_SECRET?: string;
  NWS_USER_AGENT: string;
  ASSETS?: { fetch(input: Request | string): Promise<Response> };
}

interface ExecutionContext {
  waitUntil(promise: Promise<unknown>): void;
  passThroughOnException?(): void;
}

interface SeoRouteMeta {
  title: string;
  description: string;
  canonical: string;
  h1: string;
  intro: string;
  jsonLd: Record<string, unknown>;
  status?: number;
  noindex?: boolean;
  weatherSlug?: string;
  countySlug?: string;
  liveLookupHub?: string;
  geoLat?: number;
  geoLon?: number;
  geoPlace?: string;
  extraBodyHtml?: string;
}

interface HubMeta {
  name: string;
  state: string;
  county: string;
  lat: number;
  lon: number;
  wfo: string;
  asos: string;
  in_arkansas: boolean;
  region: string;
}

const SITE_ORIGIN = "https://heelerwn.com";
const STATE_NAMES: Record<string, string> = {
  ar: "Arkansas",
  mo: "Missouri",
  tn: "Tennessee",
  ms: "Mississippi",
  la: "Louisiana",
  tx: "Texas",
  ok: "Oklahoma",
};
const SPECIAL_CITY_TOKENS: Record<string, string> = {
  de: "De",
  van: "Van",
  st: "St.",
  mt: "Mt.",
  mcgehee: "McGehee",
  mcrae: "McRae",
  mccrory: "McCrory",
  mcnab: "McNab",
  mcneil: "McNeil",
  dequeen: "De Queen",
  dewitt: "DeWitt",
  eldorado: "El Dorado",
};

const WFO_NEXRAD_LABEL: Record<string, string> = {
  LZK: "NWS Little Rock (KLZK)",
  TSA: "NWS Tulsa (KSRX)",
  MEG: "NWS Memphis (KNQA)",
  SHV: "NWS Shreveport (KSHV)",
  SGF: "NWS Springfield (KSGF)",
  JAN: "NWS Jackson (KDGX)",
  PAH: "NWS Paducah (KPAH)",
};

// All 61 backend domain_locations() synced 1:1 with backend-rs/src/config.rs (+ helena-west-helena-ar SEO alias)
const HUB_COORDS: Record<string, HubMeta> = {
  "beebe-ar": { name: "Beebe", state: "AR", county: "White", lat: 35.0864, lon: -91.9043, wfo: "LZK", asos: "KSRC", in_arkansas: true, region: "Central AR" },
  "little-rock-ar": { name: "Little Rock", state: "AR", county: "Pulaski", lat: 34.7465, lon: -92.2896, wfo: "LZK", asos: "KLIT", in_arkansas: true, region: "Central AR" },
  "north-little-rock-ar": { name: "North Little Rock", state: "AR", county: "Pulaski", lat: 34.7695, lon: -92.2671, wfo: "LZK", asos: "KORK", in_arkansas: true, region: "Central AR" },
  "conway-ar": { name: "Conway", state: "AR", county: "Faulkner", lat: 35.0887, lon: -92.4421, wfo: "LZK", asos: "KCXW", in_arkansas: true, region: "Central AR" },
  "searcy-ar": { name: "Searcy", state: "AR", county: "White", lat: 35.2506, lon: -91.7363, wfo: "LZK", asos: "KSRC", in_arkansas: true, region: "Central AR" },
  "cabot-ar": { name: "Cabot", state: "AR", county: "Lonoke", lat: 34.9745, lon: -92.0165, wfo: "LZK", asos: "KLRF", in_arkansas: true, region: "Central AR" },
  "jacksonville-ar": { name: "Jacksonville", state: "AR", county: "Pulaski", lat: 34.8662, lon: -92.1101, wfo: "LZK", asos: "KLRF", in_arkansas: true, region: "Central AR" },
  "benton-ar": { name: "Benton", state: "AR", county: "Saline", lat: 34.5645, lon: -92.5868, wfo: "LZK", asos: "KSUZ", in_arkansas: true, region: "Central AR" },
  "heber-springs-ar": { name: "Heber Springs", state: "AR", county: "Cleburne", lat: 35.4915, lon: -92.0327, wfo: "LZK", asos: "KSRC", in_arkansas: true, region: "North Central AR" },
  "morrilton-ar": { name: "Morrilton", state: "AR", county: "Conway", lat: 35.1512, lon: -92.7421, wfo: "LZK", asos: "KBDQ", in_arkansas: true, region: "AR River Valley" },
  "hot-springs-ar": { name: "Hot Springs", state: "AR", county: "Garland", lat: 34.5037, lon: -93.0552, wfo: "LZK", asos: "KHOT", in_arkansas: true, region: "Ouachitas" },
  "malvern-ar": { name: "Malvern", state: "AR", county: "Hot Spring", lat: 34.3623, lon: -92.8130, wfo: "LZK", asos: "KHOT", in_arkansas: true, region: "Central AR" },
  "arkadelphia-ar": { name: "Arkadelphia", state: "AR", county: "Clark", lat: 34.1209, lon: -93.0538, wfo: "LZK", asos: "KADF", in_arkansas: true, region: "Southwest AR" },
  "mena-ar": { name: "Mena", state: "AR", county: "Polk", lat: 34.5862, lon: -94.2397, wfo: "LZK", asos: "KMEZ", in_arkansas: true, region: "West AR / Ouachitas" },
  "de-queen-ar": { name: "De Queen", state: "AR", county: "Sevier", lat: 34.0379, lon: -94.3413, wfo: "SHV", asos: "KDEQ", in_arkansas: true, region: "Southwest AR" },
  "hope-ar": { name: "Hope", state: "AR", county: "Hempstead", lat: 33.6671, lon: -93.5916, wfo: "SHV", asos: "KTXK", in_arkansas: true, region: "Southwest AR" },
  "texarkana-ar": { name: "Texarkana", state: "AR", county: "Miller", lat: 33.4418, lon: -94.0377, wfo: "SHV", asos: "KTXK", in_arkansas: true, region: "Southwest AR" },
  "camden-ar": { name: "Camden", state: "AR", county: "Ouachita", lat: 33.5846, lon: -92.8343, wfo: "LZK", asos: "KCDH", in_arkansas: true, region: "South AR" },
  "magnolia-ar": { name: "Magnolia", state: "AR", county: "Columbia", lat: 33.2671, lon: -93.2393, wfo: "SHV", asos: "KAGO", in_arkansas: true, region: "South AR" },
  "el-dorado-ar": { name: "El Dorado", state: "AR", county: "Union", lat: 33.2076, lon: -92.6663, wfo: "SHV", asos: "KELD", in_arkansas: true, region: "South AR" },
  "pine-bluff-ar": { name: "Pine Bluff", state: "AR", county: "Jefferson", lat: 34.2284, lon: -92.0032, wfo: "LZK", asos: "KPBF", in_arkansas: true, region: "Southeast AR" },
  "stuttgart-ar": { name: "Stuttgart", state: "AR", county: "Arkansas", lat: 34.5004, lon: -91.5526, wfo: "LZK", asos: "KSGT", in_arkansas: true, region: "East AR / Grand Prairie" },
  "monticello-ar": { name: "Monticello", state: "AR", county: "Drew", lat: 33.6290, lon: -91.7910, wfo: "LZK", asos: "KLLQ", in_arkansas: true, region: "Southeast AR" },
  "crossett-ar": { name: "Crossett", state: "AR", county: "Ashley", lat: 33.1287, lon: -91.9646, wfo: "JAN", asos: "KCRT", in_arkansas: true, region: "Southeast AR" },
  "helena-ar": { name: "Helena-West Helena", state: "AR", county: "Phillips", lat: 34.5295, lon: -90.5918, wfo: "MEG", asos: "KHEE", in_arkansas: true, region: "East AR / Delta" },
  "helena-west-helena-ar": { name: "Helena-West Helena", state: "AR", county: "Phillips", lat: 34.5295, lon: -90.5918, wfo: "MEG", asos: "KHEE", in_arkansas: true, region: "East AR / Delta" },
  "forrest-city-ar": { name: "Forrest City", state: "AR", county: "St. Francis", lat: 35.0081, lon: -90.7898, wfo: "MEG", asos: "KDRP", in_arkansas: true, region: "East AR / Delta" },
  "west-memphis-ar": { name: "West Memphis", state: "AR", county: "Crittenden", lat: 35.1465, lon: -90.1848, wfo: "MEG", asos: "KAWM", in_arkansas: true, region: "East AR / Delta" },
  "jonesboro-ar": { name: "Jonesboro", state: "AR", county: "Craighead", lat: 35.8423, lon: -90.7043, wfo: "MEG", asos: "KJBR", in_arkansas: true, region: "Northeast AR / Delta" },
  "paragould-ar": { name: "Paragould", state: "AR", county: "Greene", lat: 36.0584, lon: -90.4973, wfo: "MEG", asos: "KPGR", in_arkansas: true, region: "Northeast AR" },
  "blytheville-ar": { name: "Blytheville", state: "AR", county: "Mississippi", lat: 35.9273, lon: -89.9190, wfo: "MEG", asos: "KHKA", in_arkansas: true, region: "Northeast AR / Delta" },
  "pocahontas-ar": { name: "Pocahontas", state: "AR", county: "Randolph", lat: 36.2615, lon: -90.9712, wfo: "MEG", asos: "KARG", in_arkansas: true, region: "Northeast AR" },
  "batesville-ar": { name: "Batesville", state: "AR", county: "Independence", lat: 35.7698, lon: -91.6410, wfo: "LZK", asos: "KBVX", in_arkansas: true, region: "North Central AR" },
  "mountain-home-ar": { name: "Mountain Home", state: "AR", county: "Baxter", lat: 36.3353, lon: -92.3852, wfo: "LZK", asos: "KBPK", in_arkansas: true, region: "North AR / Ozarks" },
  "harrison-ar": { name: "Harrison", state: "AR", county: "Boone", lat: 36.2298, lon: -93.1077, wfo: "LZK", asos: "KHRO", in_arkansas: true, region: "North AR / Ozarks" },
  "russellville-ar": { name: "Russellville", state: "AR", county: "Pope", lat: 35.2784, lon: -93.1338, wfo: "LZK", asos: "KRUE", in_arkansas: true, region: "AR River Valley" },
  "clarksville-ar": { name: "Clarksville", state: "AR", county: "Johnson", lat: 35.4715, lon: -93.4666, wfo: "LZK", asos: "KRUE", in_arkansas: true, region: "AR River Valley" },
  "fort-smith-ar": { name: "Fort Smith", state: "AR", county: "Sebastian", lat: 35.3859, lon: -94.3985, wfo: "TSA", asos: "KFSM", in_arkansas: true, region: "AR River Valley" },
  "van-buren-ar": { name: "Van Buren", state: "AR", county: "Crawford", lat: 35.4368, lon: -94.3483, wfo: "TSA", asos: "KFSM", in_arkansas: true, region: "AR River Valley" },
  "fayetteville-ar": { name: "Fayetteville", state: "AR", county: "Washington", lat: 36.0626, lon: -94.1574, wfo: "TSA", asos: "KFYV", in_arkansas: true, region: "Ozarks / NW AR" },
  "springdale-ar": { name: "Springdale", state: "AR", county: "Washington", lat: 36.1867, lon: -94.1288, wfo: "TSA", asos: "KASG", in_arkansas: true, region: "Ozarks / NW AR" },
  "rogers-ar": { name: "Rogers", state: "AR", county: "Benton", lat: 36.3320, lon: -94.1185, wfo: "TSA", asos: "KROG", in_arkansas: true, region: "Ozarks / NW AR" },
  "bentonville-ar": { name: "Bentonville", state: "AR", county: "Benton", lat: 36.3729, lon: -94.2088, wfo: "TSA", asos: "KXNA", in_arkansas: true, region: "Ozarks / NW AR" },
  "siloam-springs-ar": { name: "Siloam Springs", state: "AR", county: "Benton", lat: 36.1881, lon: -94.5405, wfo: "TSA", asos: "KSLG", in_arkansas: true, region: "Ozarks / NW AR" },
  "memphis-tn": { name: "Memphis", state: "TN", county: "Shelby", lat: 35.1495, lon: -90.0490, wfo: "MEG", asos: "KMEM", in_arkansas: false, region: "Border Ring (TN)" },
  "shreveport-la": { name: "Shreveport", state: "LA", county: "Caddo", lat: 32.5252, lon: -93.7502, wfo: "SHV", asos: "KSHV", in_arkansas: false, region: "Border Ring (LA)" },
  "branson-mo": { name: "Branson", state: "MO", county: "Taney", lat: 36.6437, lon: -93.2185, wfo: "SGF", asos: "KBBG", in_arkansas: false, region: "Border Ring (MO)" },
  "springfield-mo": { name: "Springfield", state: "MO", county: "Greene", lat: 37.2090, lon: -93.2923, wfo: "SGF", asos: "KSGF", in_arkansas: false, region: "Border Ring (MO)" },
  "greenville-ms": { name: "Greenville", state: "MS", county: "Washington", lat: 33.4101, lon: -91.0618, wfo: "JAN", asos: "KGLH", in_arkansas: false, region: "Border Ring (MS)" },
  "muskogee-ok": { name: "Muskogee", state: "OK", county: "Muskogee", lat: 35.7479, lon: -95.3697, wfo: "TSA", asos: "KMKO", in_arkansas: false, region: "Border Ring (OK)" },
  "joplin-mo": { name: "Joplin", state: "MO", county: "Jasper", lat: 37.0842, lon: -94.5133, wfo: "SGF", asos: "KJLN", in_arkansas: false, region: "Border Ring (MO)" },
  "west-plains-mo": { name: "West Plains", state: "MO", county: "Howell", lat: 36.7281, lon: -91.8524, wfo: "SGF", asos: "KUNO", in_arkansas: false, region: "Border Ring (MO)" },
  "poplar-bluff-mo": { name: "Poplar Bluff", state: "MO", county: "Butler", lat: 36.7570, lon: -90.3929, wfo: "PAH", asos: "KPOF", in_arkansas: false, region: "Border Ring (MO)" },
  "cape-girardeau-mo": { name: "Cape Girardeau", state: "MO", county: "Cape Girardeau", lat: 37.3059, lon: -89.5181, wfo: "PAH", asos: "KCGI", in_arkansas: false, region: "Border Ring (MO)" },
  "jackson-tn": { name: "Jackson", state: "TN", county: "Madison", lat: 35.6145, lon: -88.8139, wfo: "MEG", asos: "KMKL", in_arkansas: false, region: "Border Ring (TN)" },
  "tupelo-ms": { name: "Tupelo", state: "MS", county: "Lee", lat: 34.2576, lon: -88.7034, wfo: "MEG", asos: "KTUP", in_arkansas: false, region: "Border Ring (MS)" },
  "jackson-ms": { name: "Jackson", state: "MS", county: "Hinds", lat: 32.2988, lon: -90.1848, wfo: "JAN", asos: "KJAN", in_arkansas: false, region: "Border Ring (MS)" },
  "monroe-la": { name: "Monroe", state: "LA", county: "Ouachita", lat: 32.5093, lon: -92.1193, wfo: "SHV", asos: "KMLU", in_arkansas: false, region: "Border Ring (LA)" },
  "longview-tx": { name: "Longview", state: "TX", county: "Gregg", lat: 32.5007, lon: -94.7405, wfo: "SHV", asos: "KGGG", in_arkansas: false, region: "Border Ring (TX)" },
  "paris-tx": { name: "Paris", state: "TX", county: "Lamar", lat: 33.6609, lon: -95.5555, wfo: "FWD", asos: "KPRX", in_arkansas: false, region: "Border Ring (TX)" },
  "mcalester-ok": { name: "McAlester", state: "OK", county: "Pittsburg", lat: 34.9334, lon: -95.7697, wfo: "TSA", asos: "KMLC", in_arkansas: false, region: "Border Ring (OK)" },
  "tulsa-ok": { name: "Tulsa", state: "OK", county: "Tulsa", lat: 36.1540, lon: -95.9928, wfo: "TSA", asos: "KTUL", in_arkansas: false, region: "Border Ring (OK)" },
};

// Verified Arkansas + 50-mile border city slug allowlist (blocks SEO spam / soft-404 slug injection!)
const KNOWN_WEATHER_SLUGS = new Set<string>([
  ...Object.keys(HUB_COORDS),
  ...Object.keys(EXTRA_VERIFIED_CITIES),
]);

function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function escapeXml(input: string): string {
  return escapeHtml(input);
}

function safeJsonLd(obj: Record<string, unknown>): string {
  return JSON.stringify(obj).replace(/</g, "\\u003c").replace(/>/g, "\\u003e");
}

function parseWeatherSlug(rawSlug: string): {
  slug: string;
  city: string;
  stateCode: string;
  stateName: string;
  county?: string;
  wfo?: string;
  hub?: string;
  region?: string;
  lat?: number;
  lon?: number;
} | null {
  const slug = rawSlug.trim().toLowerCase();
  if (!slug || slug.length > 72 || !/^[a-z0-9-]+$/.test(slug)) return null;
  if (!KNOWN_WEATHER_SLUGS.has(slug)) return null;
  if (Object.hasOwn(HUB_COORDS, slug)) {
    const hub = HUB_COORDS[slug];
    return {
      slug,
      city: hub.name,
      stateCode: hub.state,
      stateName: STATE_NAMES[hub.state.toLowerCase()] || hub.state,
      county: hub.county,
      wfo: hub.wfo,
      hub: slug === "helena-west-helena-ar" ? "helena-ar" : slug,
      region: hub.region,
      lat: hub.lat,
      lon: hub.lon,
    };
  }
  if (Object.hasOwn(EXTRA_VERIFIED_CITIES, slug)) {
    const ec = EXTRA_VERIFIED_CITIES[slug];
    return {
      slug,
      city: ec.name,
      stateCode: ec.state,
      stateName: STATE_NAMES[ec.state.toLowerCase()] || ec.state,
      county: ec.county,
      wfo: ec.wfo,
      hub: ec.hub,
      region: ec.region,
      lat: ec.lat,
      lon: ec.lon,
    };
  }
  const parts = slug.split("-").filter(Boolean);
  if (parts.length < 2 || parts.length > 5) return null;
  const maybeState = parts[parts.length - 1];
  if (!Object.hasOwn(STATE_NAMES, maybeState)) return null;
  const stateName = STATE_NAMES[maybeState];
  const cityTokens = parts.slice(0, -1).map((tok) => {
    if (Object.hasOwn(SPECIAL_CITY_TOKENS, tok)) return SPECIAL_CITY_TOKENS[tok];
    return tok.charAt(0).toUpperCase() + tok.slice(1);
  });
  const city = cityTokens.join(" ");
  if (!city) return null;
  return {
    slug,
    city,
    stateCode: maybeState.toUpperCase(),
    stateName,
  };
}

function countyToSlug(countyName: string): string {
  return `${countyName} county ar`.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

function buildNearbyCitiesHtml(lat?: number, lon?: number, excludeSlug?: string, countyName?: string): string {
  const items: string[] = [];
  if (countyName) {
    const cSlug = countyToSlug(countyName);
    if (Object.hasOwn(AR_COUNTIES, cSlug)) {
      items.push(`<a href="/county/${escapeHtml(cSlug)}" style="color:#fbbf24;font-weight:600;">${escapeHtml(countyName)} County, AR Weather</a>`);
    }
  }
  if (lat !== undefined && lon !== undefined) {
    const nearby = Object.entries(HUB_COORDS)
      .filter(([s, h]) => s !== excludeSlug && s !== "helena-ar" && h.in_arkansas)
      .map(([s, h]) => ({ s, name: h.name, state: h.state, d: Math.hypot(lat - h.lat, lon - h.lon) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 8);
    for (const n of nearby) {
      items.push(`<a href="/weather/${escapeHtml(n.s)}" style="color:#7dd3fc;">${escapeHtml(n.name)}, ${escapeHtml(n.state)} Weather</a>`);
    }
  }
  if (items.length === 0) return "";
  return `<nav aria-label="Nearby Arkansas Forecasts" style="margin:12px 0 14px;display:flex;flex-wrap:wrap;gap:8px;font-size:0.82rem;">${items.join("")}</nav>`;
}

function buildCountiesDirectoryHtml(): string {
  const byRegion = new Map<string, [string, CountySeoMeta][]>();
  for (const [slug, meta] of Object.entries(AR_COUNTIES)) {
    const list = byRegion.get(meta.region) || [];
    list.push([slug, meta]);
    byRegion.set(meta.region, list);
  }
  const sections: string[] = [];
  for (const [region, entries] of byRegion.entries()) {
    const links = entries
      .sort((a, b) => a[1].name.localeCompare(b[1].name))
      .map(
        ([slug, c]) =>
          `<a href="/county/${escapeHtml(slug)}" style="color:#7dd3fc;margin-right:10px;">${escapeHtml(c.name)} County (${escapeHtml(c.seat)})</a>`
      )
      .join(" ");
    sections.push(
      `<section style="margin-bottom:14px;"><h2 style="font-size:1rem;font-weight:700;margin:0 0 6px;color:#e2e8f0;">${escapeHtml(region)}</h2><div style="display:flex;flex-wrap:wrap;gap:6px;font-size:0.84rem;line-height:1.6;">${links}</div></section>`
    );
  }
  return `<div style="margin:14px 0;">${sections.join("")}</div>`;
}

function resolveSeoMetadata(url: URL): SeoRouteMeta {
  const path = url.pathname.toLowerCase().replace(/\/+$/, "") || "/";
  const tabParam = (url.searchParams.get("tab") || "").trim().toLowerCase();
  const locParam = (url.searchParams.get("loc") || "").trim().toLowerCase();

  const websiteGraph: Record<string, unknown>[] = [
    {
      "@type": "WebSite",
      "@id": `${SITE_ORIGIN}/#website`,
      url: `${SITE_ORIGIN}/`,
      name: "Heeler Weather Network",
      alternateName: "HeelerWN",
      description:
        "Independent 100% free & zero-tracker AI-calibrated probabilistic weather forecasting for all 75 Arkansas counties and the 50-mile border buffer.",
      inLanguage: "en-US",
      potentialAction: {
        "@type": "SearchAction",
        target: {
          "@type": "EntryPoint",
          urlTemplate: `${SITE_ORIGIN}/weather/{search_term_string}`,
        },
        "query-input": "required name=search_term_string",
      },
    },
    {
      "@type": "Organization",
      "@id": `${SITE_ORIGIN}/#organization`,
      name: "Heeler Weather Network",
      url: `${SITE_ORIGIN}/`,
      logo: `${SITE_ORIGIN}/icon-512.png`,
      sameAs: [
        "https://github.com/HeelerWN/heeler-weather-network",
        "https://www.facebook.com/1573147412540180",
      ],
      areaServed: {
        "@type": "State",
        name: "Arkansas",
      },
      description:
        "Independent open-data Arkansas weather intelligence powered by 10-model ensembles (203 members), 7 custom Arkansas AI models (ML-MOS v7), 160+ live Arkansas weather sensors, 2048px NEXRAD Level II dual radar, and GOES-19 satellite.",
    },
  ];

  // Dedicated 75-County Arkansas landing pages: /county/<county>-county-ar
  if (path.startsWith("/county/")) {
    let rawSeg = "";
    try {
      rawSeg = decodeURIComponent(path.slice("/county/".length)).replace(/\/+$/, "").toLowerCase();
    } catch {
      rawSeg = "";
    }
    const countyMeta = rawSeg && !rawSeg.includes("/") && Object.hasOwn(AR_COUNTIES, rawSeg) ? AR_COUNTIES[rawSeg] : null;
    if (!countyMeta) {
      return {
        title: "County Not Found — Heeler Weather Network",
        description: "The requested county is outside our 75-county Arkansas coverage domain.",
        canonical: `${SITE_ORIGIN}/counties`,
        h1: "County Not Found",
        intro: "Browse all 75 Arkansas counties on Heeler Weather Network for live radar, forecasts, and free county alerts.",
        status: 404,
        noindex: true,
        jsonLd: { "@context": "https://schema.org", "@graph": websiteGraph },
      };
    }
    const wfoNote = WFO_NEXRAD_LABEL[countyMeta.wfo] ? ` · ${WFO_NEXRAD_LABEL[countyMeta.wfo]}` : "";
    const canonical = `${SITE_ORIGIN}/county/${rawSeg}`;
    const cityListStr = countyMeta.cities.join(", ");
    const title = `${countyMeta.name} County, AR Weather Forecast, Live Radar & Alerts — Heeler Weather Network`;
    const description = `Live AI-calibrated weather forecast & free tornado/storm alerts for ${countyMeta.name} County, Arkansas (${cityListStr})${wfoNote}: 10-model blends, 7 custom AI models, 2048px NEXRAD dual radar, and 7-day outlook.`;
    const h1 = `${countyMeta.name} County, Arkansas Weather Forecast & Live Radar`;
    const intro = `100% free, zero-tracker weather intelligence for ${countyMeta.name} County, AR (${countyMeta.region}${wfoNote}) covering ${cityListStr}: 10-model ensemble forecasts, 7 custom Arkansas AI models, 160+ live sensors, 2048px NEXRAD Level II dual radar + 2-hour AI future radar, GOES-19 satellite, and free county lock-screen severe alerts.`;
    const cityLinks = countyMeta.cities
      .map((cn, idx) => `<a href="/weather/${escapeHtml(countyMeta.citySlugs[idx])}" style="color:#38bdf8;font-weight:600;">${escapeHtml(cn)}, AR Forecast</a>`)
      .join("");
    const extraBodyHtml = `<nav aria-label="${escapeHtml(countyMeta.name)} County Cities" style="margin:10px 0;display:flex;flex-wrap:wrap;gap:10px;font-size:0.85rem;">${cityLinks}</nav>${buildNearbyCitiesHtml(countyMeta.lat, countyMeta.lon, countyMeta.seatSlug)}`;
    return {
      title,
      description,
      canonical,
      h1,
      intro,
      countySlug: rawSeg,
      liveLookupHub: countyMeta.hub,
      geoLat: countyMeta.lat,
      geoLon: countyMeta.lon,
      geoPlace: `${countyMeta.name} County, Arkansas`,
      extraBodyHtml,
      jsonLd: {
        "@context": "https://schema.org",
        "@graph": [
          ...websiteGraph,
          {
            "@type": "BreadcrumbList",
            itemListElement: [
              { "@type": "ListItem", position: 1, name: "Arkansas Weather", item: `${SITE_ORIGIN}/` },
              { "@type": "ListItem", position: 2, name: "75 Arkansas Counties", item: `${SITE_ORIGIN}/counties` },
              { "@type": "ListItem", position: 3, name: `${countyMeta.name} County, AR`, item: canonical },
            ],
          },
          {
            "@type": "WebPage",
            "@id": `${canonical}#webpage`,
            url: canonical,
            name: title,
            description,
            isPartOf: { "@id": `${SITE_ORIGIN}/#website` },
            about: {
              "@type": "AdministrativeArea",
              name: `${countyMeta.name} County, Arkansas`,
              geo: { "@type": "GeoCoordinates", latitude: countyMeta.lat, longitude: countyMeta.lon },
            },
            inLanguage: "en-US",
          },
        ],
      },
    };
  }

  // All 75 Arkansas Counties directory page
  if (path === "/counties") {
    const canonical = `${SITE_ORIGIN}/counties`;
    const title = "All 75 Arkansas Counties Weather Forecasts, Radar & Alerts — Heeler Weather Network";
    const description =
      "Browse live 10-model AI weather forecasts, 2048px NEXRAD dual radar, and free county severe weather alerts for all 75 Arkansas counties — 100% free and zero trackers.";
    return {
      title,
      description,
      canonical,
      h1: "All 75 Arkansas Counties — Live Weather Forecasts & Radar",
      intro:
        "Select any of Arkansas's 75 counties below for live hourly & 7-day forecasts, barometric pressure, 2048px NEXRAD Level II dual radar, GOES-19 satellite, Days 1–8 severe outlooks, and free lock-screen county alerts.",
      geoPlace: "Arkansas",
      extraBodyHtml: buildCountiesDirectoryHtml(),
      jsonLd: {
        "@context": "https://schema.org",
        "@graph": [
          ...websiteGraph,
          {
            "@type": "BreadcrumbList",
            itemListElement: [
              { "@type": "ListItem", position: 1, name: "Arkansas Weather", item: `${SITE_ORIGIN}/` },
              { "@type": "ListItem", position: 2, name: "All 75 Arkansas Counties", item: canonical },
            ],
          },
          {
            "@type": "CollectionPage",
            "@id": `${canonical}#webpage`,
            url: canonical,
            name: title,
            description,
            isPartOf: { "@id": `${SITE_ORIGIN}/#website` },
            inLanguage: "en-US",
          },
        ],
      },
    };
  }

  // Clean city weather pages: /weather/<slug> or legacy /?loc=<slug>
  let weatherSlug: string | null = null;
  if (path.startsWith("/weather/")) {
    let rawSeg = "";
    try {
      rawSeg = decodeURIComponent(path.slice("/weather/".length)).replace(/\/+$/, "");
    } catch {
      rawSeg = "";
    }
    // Reject extra trailing path segments like /weather/little-rock-ar/spam-path
    weatherSlug = rawSeg && !rawSeg.includes("/") ? rawSeg : null;
    if (!weatherSlug || !parseWeatherSlug(weatherSlug)) {
      return {
        title: "Location Not Found — Heeler Weather Network",
        description: "The requested weather location is outside our Arkansas + 50-mile border domain.",
        canonical: `${SITE_ORIGIN}/`,
        h1: "Location Not Found",
        intro: "That town is outside our Arkansas + 50-mile weather coverage domain. Choose any Arkansas city or county below.",
        status: 404,
        noindex: true,
        jsonLd: { "@context": "https://schema.org", "@graph": websiteGraph },
      };
    }
  } else if (path === "/" && locParam && (!tabParam || tabParam === "home")) {
    weatherSlug = locParam.toLowerCase() === "helena-ar" ? "helena-west-helena-ar" : locParam;
  }

  if (weatherSlug) {
    const place = parseWeatherSlug(weatherSlug);
    if (place) {
      const placeLabel = `${place.city}, ${place.stateCode}`;
      const countySuffix = place.stateCode === "LA" ? "Parish" : "County";
      const countyNote = place.county ? ` (${place.county} ${countySuffix})` : "";
      const wfoNote = place.wfo && WFO_NEXRAD_LABEL[place.wfo] ? ` · ${WFO_NEXRAD_LABEL[place.wfo]}` : "";
      const canonical = `${SITE_ORIGIN}/weather/${place.slug}`;
      const title = `${placeLabel} Weather Forecast, Radar & Alerts — Heeler Weather Network`;
      const description = `Live AI-calibrated weather forecast for ${placeLabel}${countyNote}${wfoNote}: hourly & 7-day forecast, barometric pressure, 10-model blends, 2048px NEXRAD dual radar, GOES-19 satellite & free county alerts.`;
      const h1 = `${placeLabel} Weather Forecast & Live Radar`;
      const intro = `Live probabilistic weather forecast for ${placeLabel}${countyNote}${wfoNote} powered by Heeler Weather Network: 10-model 243-member 5-center ensembles, custom Arkansas AI & physics models (ML-MOS v9 + CSGD, modeled 1D METRo bridge & USCRN-anchored roadbed temps, Severe ML v6), 160+ live Arkansas weather sensors, 2048px NEXRAD Level II dual radar + 2-hour AI future radar, GOES-19 satellite, and free zero-tracker county alerts.`;
      const placeEntity: Record<string, unknown> = {
        "@type": "Place",
        name: placeLabel,
        address: {
          "@type": "PostalAddress",
          addressLocality: place.city,
          addressRegion: place.stateCode,
          addressCountry: "US",
        },
      };
      if (place.lat !== undefined && place.lon !== undefined) {
        placeEntity.geo = {
          "@type": "GeoCoordinates",
          latitude: place.lat,
          longitude: place.lon,
        };
      }
      const crumbs: Record<string, unknown>[] = [
        { "@type": "ListItem", position: 1, name: "Arkansas Weather", item: `${SITE_ORIGIN}/` },
      ];
      if (place.stateCode === "AR" && place.county && Object.hasOwn(AR_COUNTIES, countyToSlug(place.county))) {
        crumbs.push({
          "@type": "ListItem",
          position: 2,
          name: `${place.county} County, AR`,
          item: `${SITE_ORIGIN}/county/${countyToSlug(place.county)}`,
        });
        crumbs.push({ "@type": "ListItem", position: 3, name: placeLabel, item: canonical });
      } else {
        crumbs.push({ "@type": "ListItem", position: 2, name: placeLabel, item: canonical });
      }
      return {
        title,
        description,
        canonical,
        h1,
        intro,
        weatherSlug: place.slug,
        liveLookupHub: place.hub || place.slug,
        geoLat: place.lat,
        geoLon: place.lon,
        geoPlace: placeLabel,
        extraBodyHtml: buildNearbyCitiesHtml(place.lat, place.lon, place.slug, place.stateCode === "AR" ? place.county : undefined),
        jsonLd: {
          "@context": "https://schema.org",
          "@graph": [
            ...websiteGraph,
            {
              "@type": "BreadcrumbList",
              itemListElement: crumbs,
            },
            {
              "@type": "WebPage",
              "@id": `${canonical}#webpage`,
              url: canonical,
              name: title,
              description,
              isPartOf: { "@id": `${SITE_ORIGIN}/#website` },
              about: placeEntity,
              inLanguage: "en-US",
            },
          ],
        },
      };
    }
  }

  // Feature tab routes (clean paths + route aliases + legacy ?tab= query fallback)
  const routeAliases: Record<string, string> = {
    "/precipitation": "/precip",
    "/severe-weather": "/severe",
    "/longrange": "/long-range",
    "/burn-bans": "/wildfire",
    "/spaceweather": "/space-weather",
    "/aurora": "/space-weather",
    "/santa-tracker": "/santa",
  };
  let routeKey = Object.hasOwn(routeAliases, path) ? routeAliases[path] : path;
  if (path === "/" && tabParam) {
    const tabMap: Record<string, string> = {
      precip: "/precip",
      severe: "/severe",
      longrange: "/long-range",
      "long-range": "/long-range",
      drought: "/drought",
      wildfire: "/wildfire",
      spaceweather: "/space-weather",
      "space-weather": "/space-weather",
      aurora: "/space-weather",
      about: "/about",
      learn: "/learn",
      feedback: "/feedback",
      santa: "/santa",
      "santa-tracker": "/santa",
    };
    routeKey = Object.hasOwn(tabMap, tabParam) ? tabMap[tabParam] : "/";
  }

  const staticRoutes: Record<
    string,
    { title: string; description: string; h1: string; intro: string; crumb: string }
  > = {
    "/precip": {
      title: "Arkansas Precipitation, Rainfall, Snow, Ice & Freezing Fog Forecast — Heeler Weather Network",
      description:
        "Multi-model Arkansas rainfall, snow, freezing rain, freezing fog & surface visibility maps with WPC Excessive Rainfall (ERO) / Winter Storm Severity (WSSI), 3 km NOAA REFS flash-flood guidance, and live NWPS river flood gauges.",
      h1: "Arkansas Precipitation, Rainfall, Snow, Ice & Freezing Fog Forecast",
      intro:
        "Side-by-side Most-Likely and 90th-percentile High-End Arkansas accumulation maps for rain, snow, freezing rain, and sleet plus dedicated Freezing Fog probability and Minimum Surface Visibility maps — paired with WPC ERO/WSSI, 3 km NOAA REFS, and live Arkansas river flood gauges.",
      crumb: "Precipitation",
    },
    "/severe": {
      title: "Arkansas Severe Weather Outlook (Days 1–8) — Heeler Weather Network",
      description:
        "Live Arkansas severe weather probabilities for Days 1–3 and extended Days 4–8: independent Heeler 3-center ensemble compared side-by-side with official NOAA SPC outlooks, tornado, hail & wind probabilities, 3 km REFS supercell tracks, and live Mesoscale Discussions.",
      h1: "Arkansas Severe Weather Probabilistic Outlook — Days 1–8",
      intro:
        "Independent 0%–90% Arkansas severe thunderstorm, tornado, hail, and damaging wind probabilities from our 3-center ensemble compared directly alongside official NOAA SPC Day 1–3 & Day 4–8 outlooks, 3 km REFS supercell rotation swaths, and live Mesoscale Discussions.",
      crumb: "Severe Weather",
    },
    "/long-range": {
      title: "Arkansas Long-Range & Seasonal Forecast (6–10d, 8–14d, 1-Month & 3-Month) — Heeler Weather Network",
      description:
        "Arkansas 6–10 day and 8–14 day 203–243-member multi-center ensemble outlooks, 1-month (NOAA NMME + ECMWF EC46), and 3-month seasonal temperature & precipitation forecasts compared side-by-side with official NOAA CPC outlooks and live Pacific ENSO.",
      h1: "Arkansas Long-Range & Seasonal Weather Outlook (6–10d, 8–14d, 1-Month & 3-Month)",
      intro:
        "NOAA CPC-matched Arkansas outlooks comparing Heeler's 203–243-member multi-center 6–10 Day and 8–14 Day ensembles, NOAA NMME + 51-member ECMWF EC46 1-Month and SEAS5 3-Month climate ensembles directly side-by-side against Official NOAA CPC outlooks and live ENSO climate drivers.",
      crumb: "Long Range & Seasonal",
    },
    "/drought": {
      title: "Arkansas Drought Monitor Map (USDM D0–D4) — Heeler Weather Network",
      description:
        "Current official U.S. Drought Monitor (USDM D0–D4) GIS map across all 75 Arkansas counties and the 50-mile border buffer.",
      h1: "Arkansas Drought Monitor Map (U.S. Drought Monitor D0–D4)",
      intro:
        "Interactive official weekly U.S. Drought Monitor (D0 Abnormally Dry through D4 Exceptional Drought) boundaries across all 75 Arkansas counties and the 50-mile border domain.",
      crumb: "Drought Monitor",
    },
    "/wildfire": {
      title: "Arkansas Wildfire Danger, 75-County Burn Bans & Smoke — Heeler Weather Network",
      description:
        "Live Arkansas Department of Agriculture 75-county wildfire danger & burn ban map, NOAA SPC Day 1–2 Fire Weather outlooks, live GOES-19 2 km thermal fire hotspots, and EPA AirNow AQI smoke index.",
      h1: "Arkansas Wildfire Danger, 75-County Burn Bans & Smoke Map",
      intro:
        "Real-time Arkansas wildfire danger tracking combining official Arkansas Forestry 75-county burn ban status, NOAA SPC Day 1–2 Fire Weather outlooks, live GOES-19 thermal fire hotspots, and EPA AirNow smoke/AQI monitors.",
      crumb: "Wildfire & Burn Bans",
    },
    "/space-weather": {
      title: "Arkansas Space Weather, Aurora, Meteor Showers & Moon Phases — Heeler Weather Network",
      description:
        "Plain-English Arkansas space weather & aurora outlook (live NOAA SWPC Kp, G/R/S scales, GOES-19 SUVI sun photos), interactive Arkansas star dome, 7-day Moon phase & moonrise/moonset calendar, and 13-shower meteor forecast with best Central Time viewing windows.",
      h1: "Arkansas Space Weather, Aurora, Meteor Showers & Night Sky Guide",
      intro:
        "Live NOAA Space Weather Prediction Center geomagnetic storm (G), radio blackout (R), and radiation storm (S) scales translated into plain-English Arkansas impacts — plus tonight's interactive Arkansas star dome, visible constellations, 7-day Moon phase calendar, and Arkansas meteor shower forecast.",
      crumb: "Space Weather",
    },
    "/about": {
      title: "About Heeler Weather Network — Open-Data Arkansas AI Weather",
      description:
        "Learn how Heeler Weather Network delivers 100% free, zero-tracker Arkansas weather forecasts using 10-model 243-member 5-center blends, custom Arkansas AI & physics models (ML-MOS v9 + CSGD, modeled 1D METRo bridge & USCRN-anchored roadbed temps, Severe ML v6), 160+ live sensors, 2048px NEXRAD Level II radar, GOES-19 satellite, and Cloudflare edge failover.",
      h1: "About Heeler Weather Network",
      intro:
        "Heeler Weather Network is an independent, 100% free and zero-tracker weather platform for all 75 Arkansas counties built on open NOAA/NWS/ECMWF/NEXRAD/GOES-19 data, 7 custom Arkansas LightGBM & PyTorch models, and self-hosted open-weights meteorological LLMs.",
      crumb: "About",
    },
    "/learn": {
      title: "Learn Arkansas Meteorology & Forecasting FAQ — Heeler Weather Network",
      description:
        "Plain-English guide to reading NEXRAD dual-pol radar, GOES-19 satellite, 3 km NOAA REFS, severe storm CAPE/shear ingredients, multi-model ensembles, and AI probabilistic weather calibration in Arkansas.",
      h1: "Learn Arkansas Meteorology, Radar & AI Forecasting",
      intro:
        "Educational guides and frequently asked questions covering NEXRAD reflectivity and velocity tilts, GOES-19 infrared/visible satellite, 3 km NOAA REFS, severe weather ingredients, long-range & seasonal outlooks, and open-data AI calibration.",
      crumb: "Learn",
    },
    "/feedback": {
      title: "Feedback & Forecast Reports — Heeler Weather Network",
      description:
        "Share forecast verification observations, feature requests, or bug reports directly with Heeler Weather Network for Arkansas weather coverage.",
      h1: "Heeler Weather Network Feedback & Forecast Reports",
      intro:
        "Submit ground-truth weather reports, forecast accuracy feedback, or site suggestions to help continuously improve Arkansas forecasting on Heeler Weather Network.",
      crumb: "Feedback",
    },
    "/santa": {
      title: "Worldwide Santa Tracker (Dec 23–26) — Heeler Weather Network",
      description:
        "Track Santa live around the entire world on Christmas Eve with Heeler Weather Network's NORAD-style global flight map, live presents counter, Arkansas arrival countdown, and sleigh flight weather.",
      h1: "Heeler Weather Worldwide Santa Tracker",
      intro:
        "Follow Santa's worldwide Christmas Eve flight across every continent and time zone — complete with live presents delivered, Arkansas arrival countdown, and live Arkansas weather conditions.",
      crumb: "Santa Tracker",
    },
  };

  if (routeKey === "/severe") {
    const meta = staticRoutes["/severe"];
    const canonical = `${SITE_ORIGIN}/severe`;
    return {
      ...meta,
      canonical,
      jsonLd: {
        "@context": "https://schema.org",
        "@graph": [
          ...websiteGraph,
          {
            "@type": "BreadcrumbList",
            itemListElement: [
              { "@type": "ListItem", position: 1, name: "Home", item: `${SITE_ORIGIN}/` },
              { "@type": "ListItem", position: 2, name: meta.crumb, item: canonical },
            ],
          },
          {
            "@type": "WebPage",
            "@id": `${canonical}#webpage`,
            url: canonical,
            name: meta.title,
            description: meta.description,
            isPartOf: { "@id": `${SITE_ORIGIN}/#website` },
            inLanguage: "en-US",
          },
          {
            "@type": "FAQPage",
            "@id": `${canonical}#faq`,
            mainEntity: [
              {
                "@type": "Question",
                name: "How do I get free tornado and severe thunderstorm alerts for my Arkansas county?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "Open Heeler Weather Network (heelerwn.com) on your phone or desktop, tap Free Lock-Screen Severe Alerts, and select any of Arkansas's 75 counties. Alerts are 100% free with zero ads, zero tracking, and automatic Cloudflare Edge NWS failover.",
                },
              },
              {
                "@type": "Question",
                name: "What do Arkansas severe weather risk levels 1 through 5 mean?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "Level 1/5 (Marginal) means isolated brief severe storms; Level 2/5 (Slight) means scattered severe storms possible; Level 3/5 (Enhanced) means numerous severe storms with damaging winds, large hail, or tornadoes; Level 4/5 (Moderate) and Level 5/5 (High) indicate widespread, dangerous severe weather and strong tornado potential.",
                },
              },
              {
                "@type": "Question",
                name: "How far ahead can I track severe weather in Arkansas on Heeler Weather Network?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "Heeler Weather Network tracks severe thunderstorm, tornado, hail, and damaging wind risk across all 75 Arkansas counties from Day 1 through Day 8, pairing Official NOAA SPC outlooks side-by-side with Heeler's independent Arkansas Severe ML model and 3 km NOAA REFS supercell rotation swaths.",
                },
              },
            ],
          },
        ],
      },
    };
  }

  if (routeKey === "/learn") {
    const meta = staticRoutes["/learn"];
    const canonical = `${SITE_ORIGIN}/learn`;
    return {
      ...meta,
      canonical,
      jsonLd: {
        "@context": "https://schema.org",
        "@graph": [
          ...websiteGraph,
          {
            "@type": "BreadcrumbList",
            itemListElement: [
              { "@type": "ListItem", position: 1, name: "Home", item: `${SITE_ORIGIN}/` },
              { "@type": "ListItem", position: 2, name: meta.crumb, item: canonical },
            ],
          },
          {
            "@type": "WebPage",
            "@id": `${canonical}#webpage`,
            url: canonical,
            name: meta.title,
            description: meta.description,
            isPartOf: { "@id": `${SITE_ORIGIN}/#website` },
            inLanguage: "en-US",
          },
          {
            "@type": "FAQPage",
            "@id": `${canonical}#faq`,
            mainEntity: [
              {
                "@type": "Question",
                name: "How does Heeler Weather Network forecast Arkansas weather?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "Heeler Weather Network blends 10 open physics and AI weather models (NOAA GFS, HRRR, RRFS, NBM 2.5km, AI-GFS, ECMWF IFS, ECMWF AIFS, UK Met Office 10km, German DWD ICON 13km, Canadian ECCC RDPS/GDPS, and 243 sampled ensemble members across 5 centers on Days 0–5/7 / 203 members across 4 centers on Days 8–14) with 160+ live Arkansas ASOS/AWOS/ARDOT/USCRN observations (6-gate QC), GOES-19 satellite data, and custom Arkansas ML/AI & physics solvers including ML-MOS v9 + Log-Odds CSGD PoP, modeled 1D METRo bridge & USCRN-anchored roadbed temperatures, and Severe ML v6 across all 75 Arkansas counties plus a 50-mile border buffer.",
                },
              },
              {
                "@type": "Question",
                name: "What radar and satellite data are shown on the live map?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "The live radar combines raw NEXRAD Level II dual-polarization sweeps (Reflectivity, Velocity, SRV, Correlation Coefficient, ZDR, and Spectrum Width) from all 7 Arkansas-covering sites (KLZK, KSRX, KNQA, KSHV, KSGF, KDGX, and KPAH) with time-synced GOES-19 infrared, fog, and 0.5 km visible satellite frames plus GLM total lightning strikes.",
                },
              },
              {
                "@type": "Question",
                name: "How do the Days 4–8 severe outlook and Long-Range / Seasonal outlooks work?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "Extended severe outlooks (Days 4–8) pair official NOAA Storm Prediction Center Day 4–8 contours with our 26-year GEFS v12 Days 4–8 ML and 3-center global consensus, while Long Range compares Heeler's 203–243-member multi-center 6–10 Day and 8–14 Day ensembles plus 1-Month (NMME + EC46) and 3-Month Seasonal (NMME + SEAS5 + ENSO) outlooks side-by-side with Official NOAA CPC.",
                },
              },
              {
                "@type": "Question",
                name: "Are county severe weather alerts really free and private?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "Yes. Heeler Weather Network is 100% free with zero ads, zero third-party trackers, and zero cookies. Free county-level severe weather Web Push alerts run directly via open VAPID standards and only alert for your selected county.",
                },
              },
              {
                "@type": "Question",
                name: "Does Heeler Weather Network replace official National Weather Service warnings?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "No. Official NOAA/National Weather Service Tornado, Severe Thunderstorm, and Flash Flood Warnings are always authoritative and are displayed directly with storm-based polygons and automatic Cloudflare edge failover.",
                },
              },
            ],
          },
        ],
      },
    };
  }

  const matched = Object.hasOwn(staticRoutes, routeKey) ? staticRoutes[routeKey] : undefined;
  if (matched) {
    const canonical = `${SITE_ORIGIN}${routeKey}`;
    return {
      ...matched,
      canonical,
      jsonLd: {
        "@context": "https://schema.org",
        "@graph": [
          ...websiteGraph,
          {
            "@type": "BreadcrumbList",
            itemListElement: [
              { "@type": "ListItem", position: 1, name: "Home", item: `${SITE_ORIGIN}/` },
              { "@type": "ListItem", position: 2, name: matched.crumb, item: canonical },
            ],
          },
          {
            "@type": "WebPage",
            "@id": `${canonical}#webpage`,
            url: canonical,
            name: matched.title,
            description: matched.description,
            isPartOf: { "@id": `${SITE_ORIGIN}/#website` },
            inLanguage: "en-US",
          },
        ],
      },
    };
  }

  // Unknown non-root path -> real HTTP 404 + noindex (prevents soft-404s!)
  if (routeKey !== "/") {
    return {
      title: "Page Not Found — Heeler Weather Network",
      description: "The requested page does not exist on Heeler Weather Network.",
      canonical: `${SITE_ORIGIN}/`,
      h1: "Page Not Found",
      intro: "That page could not be found on Heeler Weather Network. Use the navigation links below to return to Arkansas weather forecasts.",
      status: 404,
      noindex: true,
      jsonLd: { "@context": "https://schema.org", "@graph": websiteGraph },
    };
  }

  // Homepage default
  const title = "Heeler Weather Network — Arkansas AI Probabilistic Weather & Live Radar";
  const description =
    "Independent 100% free & zero-tracker Arkansas weather across all 75 counties: 10-model 243-member 5-center ensembles, ML-MOS v9 + CSGD & modeled 1D METRo bridge & USCRN-anchored roadbed temps, 160+ live sensors, 2048px NEXRAD dual radar + 2-hr AI future radar, GOES-19 satellite, Days 1–8 severe, and free county tornado alerts.";
  return {
    title,
    description,
    canonical: `${SITE_ORIGIN}/`,
    h1: "Heeler Weather Network — Arkansas AI Probabilistic Weather",
    intro:
      "Independent 100% free and zero-tracker AI-calibrated probabilistic weather forecasting for all 75 Arkansas counties plus a 50-mile border buffer: 10-model 243-member 5-center ensembles, custom Arkansas AI & physics models (ML-MOS v9 + Log-Odds CSGD PoP, modeled 1D METRo bridge & USCRN-anchored roadbed temps, Severe ML v6, LINDA-P + GOES-19 Pre-Radar CI v2), 160+ live Arkansas sensors, 2048px NEXRAD Level II dual radar + 2-hour AI future radar, time-synced GOES-19 satellite & GLM lightning, Days 1–8 severe outlooks, seasonal outlooks, Space Weather, and free county severe alerts.",
    geoPlace: "Arkansas",
    jsonLd: {
      "@context": "https://schema.org",
      "@graph": [
        ...websiteGraph,
        {
          "@type": "WebApplication",
          "@id": `${SITE_ORIGIN}/#app`,
          name: "Heeler Weather Network",
          url: `${SITE_ORIGIN}/`,
          applicationCategory: "WeatherApplication",
          operatingSystem: "Web, Linux, Windows",
          isAccessibleForFree: true,
          offers: {
            "@type": "Offer",
            price: "0",
            priceCurrency: "USD",
          },
          areaServed: {
            "@type": "State",
            name: "Arkansas",
          },
        },
      ],
    },
  };
}

function injectSeoIntoHtml(html: string, meta: SeoRouteMeta): string {
  const escTitle = escapeHtml(meta.title);
  const escDesc = escapeHtml(meta.description);
  const escCanon = escapeHtml(meta.canonical);
  const escH1 = escapeHtml(meta.h1);
  const escIntro = escapeHtml(meta.intro);
  const jsonLdStr = safeJsonLd(meta.jsonLd);

  let out = html;
  out = out.replace(/<title>[\s\S]*?<\/title>/i, () => `<title>${escTitle}</title>`);
  out = out.replace(
    /<meta\s+name="description"[\s\S]*?\/>/i,
    () => `<meta name="description" content="${escDesc}" />`
  );
  if (meta.noindex) {
    out = out.replace(
      /<meta\s+name="robots"[\s\S]*?\/>/i,
      () => `<meta name="robots" content="noindex, nofollow" />`
    );
  }
  if (meta.geoPlace) {
    out = out.replace(
      /<meta\s+name="geo\.placename"[\s\S]*?\/>/i,
      () => `<meta name="geo.placename" content="${escapeHtml(meta.geoPlace!)}" />`
    );
  }
  if (meta.geoLat !== undefined && meta.geoLon !== undefined) {
    const icbm = `${meta.geoLat.toFixed(4)}, ${meta.geoLon.toFixed(4)}`;
    out = out.replace(
      /<\/head>/i,
      () => `    <meta name="geo.position" content="${meta.geoLat!.toFixed(4)};${meta.geoLon!.toFixed(4)}" />\n    <meta name="ICBM" content="${icbm}" />\n  </head>`
    );
  }
  out = out.replace(
    /<link\s+rel="canonical"[\s\S]*?\/>/i,
    () => `<link rel="canonical" href="${escCanon}" />`
  );
  out = out.replace(
    /<meta\s+property="og:url"[\s\S]*?\/>/i,
    () => `<meta property="og:url" content="${escCanon}" />`
  );
  out = out.replace(
    /<meta\s+property="og:title"[\s\S]*?\/>/i,
    () => `<meta property="og:title" content="${escTitle}" />`
  );
  out = out.replace(
    /<meta\s+property="og:description"[\s\S]*?\/>/i,
    () => `<meta property="og:description" content="${escDesc}" />`
  );
  out = out.replace(
    /<meta\s+name="twitter:title"[\s\S]*?\/>/i,
    () => `<meta name="twitter:title" content="${escTitle}" />`
  );
  out = out.replace(
    /<meta\s+name="twitter:description"[\s\S]*?\/>/i,
    () => `<meta name="twitter:description" content="${escDesc}" />`
  );
  out = out.replace(
    /<script\s+id="heeler-jsonld"\s+type="application\/ld\+json">[\s\S]*?<\/script>/i,
    () => `<script id="heeler-jsonld" type="application/ld+json">${jsonLdStr}</script>`
  );
  out = out.replace(
    /(<h1\s+id="seo-h1"[^>]*>)[\s\S]*?(<\/h1>)/i,
    (_m, open: string, close: string) => `${open}${escH1}${close}`
  );
  out = out.replace(
    /(<p\s+id="seo-intro"[^>]*>)[\s\S]*?(<\/p>)/i,
    (_m, open: string, close: string) => `${open}${escIntro}${close}`
  );
  if (meta.extraBodyHtml) {
    out = out.replace(
      /<div\s+id="seo-extra"><\/div>/i,
      () => `<div id="seo-extra">${meta.extraBodyHtml}</div>`
    );
  }
  return out;
}

function isSantaSeasonNow(now: Date = new Date()): boolean {
  try {
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: "America/Chicago",
      month: "numeric",
      day: "numeric",
    }).formatToParts(now);
    const m = Number(parts.find((p) => p.type === "month")?.value ?? 0);
    const d = Number(parts.find((p) => p.type === "day")?.value ?? 0);
    return m === 12 && d >= 23 && d <= 26;
  } catch {
    return now.getUTCMonth() === 11 && now.getUTCDate() >= 23 && now.getUTCDate() <= 26;
  }
}

async function fetchOriginJsonCached(
  apiPathAndQuery: string,
  env: Env,
  ctx: ExecutionContext,
  ttlSec = 600,
  timeoutMs = 1800
): Promise<any | null> {
  const cache = (caches as unknown as { default: Cache }).default;
  // Isolate SEO/RSS prefetch cache namespace from live /api/* client keys so longer SEO/RSS TTLs
  // never inflate live client /api/alerts or /api/home staleness!
  const cacheReq = new Request(`https://seo-cache.heelerwn.internal${apiPathAndQuery}`, { method: "GET" });
  try {
    const hit = await cache.match(cacheReq);
    if (hit && hit.ok) {
      return await hit.json();
    }
  } catch {
    // ignore cache match error
  }
  const origins = [
    env.ORIGIN_API_URL ? { url: env.ORIGIN_API_URL, openUntil: originCircuitOpenUntil } : null,
    env.BACKUP_ORIGIN_API_URL ? { url: env.BACKUP_ORIGIN_API_URL, openUntil: backupOriginCircuitOpenUntil } : null,
  ].filter((o): o is { url: string; openUntil: number } => Boolean(o && o.url.trim()));
  if (origins.length === 0) return null;

  const reqHeaders: Record<string, string> = { Accept: "application/json" };
  if (env.ORIGIN_SHARED_SECRET) {
    reqHeaders["X-Heeler-Origin-Secret"] = env.ORIGIN_SHARED_SECRET;
  }
  const nowMs = Date.now();
  for (const cand of origins) {
    if (nowMs < cand.openUntil) continue;
    try {
      const resp = await fetchWithTimeout(`${cand.url.replace(/\/+$/, "")}${apiPathAndQuery}`, {
        method: "GET",
        headers: reqHeaders,
        redirect: "manual",
      }, timeoutMs);
      if (!resp.ok) {
        try { await resp.body?.cancel(); } catch { /* ignore */ }
        continue;
      }
      const text = await resp.text();
      const parsed = JSON.parse(text);
      const toCache = new Response(text, {
        status: 200,
        headers: {
          "Content-Type": "application/json",
          "Cache-Control": `public, max-age=${ttlSec}`,
        },
      });
      ctx.waitUntil(cache.put(cacheReq, toCache));
      return parsed;
    } catch {
      // try next origin candidate
    }
  }
  return null;
}

async function enrichCitySeoFromEdgeCache(
  _url: URL,
  meta: SeoRouteMeta,
  env: Env,
  ctx: ExecutionContext
): Promise<SeoRouteMeta> {
  const lookupHub = meta.liveLookupHub || meta.weatherSlug;
  if (!lookupHub) return meta;
  try {
    const data = await fetchOriginJsonCached(`/api/home?location=${encodeURIComponent(lookupHub)}`, env, ctx, 600, 1800);
    if (!data) return meta;
    const curT = typeof data?.current?.temp_f === "number" ? Math.round(data.current.temp_f) : null;
    const cond = typeof data?.current?.condition === "string" ? data.current.condition : null;
    const hiMin = data?.today?.high_min_f;
    const hiMax = data?.today?.high_max_f;
    const loMin = data?.today?.low_min_f;
    const loMax = data?.today?.low_max_f;
    const pres = typeof data?.current?.pressure_inhg === "number" ? data.current.pressure_inhg.toFixed(2) : null;
    if (curT === null || !cond) return meta;
    const localAlerts = Array.isArray(data?.alerts) ? data.alerts.filter((a: any) => a?.local_match).length : 0;
    const alertNote = localAlerts > 0 ? ` ${localAlerts} active NWS alert${localAlerts === 1 ? "" : "s"}.` : "";
    const rangeNote =
      typeof hiMin === "number" && typeof hiMax === "number" && typeof loMin === "number" && typeof loMax === "number"
        ? ` Today's High ${hiMin}–${hiMax}°F, Low ${loMin}–${loMax}°F.`
        : "";
    const presNote = pres ? ` Pressure ${pres} inHg.` : "";
    const liveSnippet = `Currently ${curT}°F (${cond}).${rangeNote}${presNote}${alertNote}`;

    // Build concise 7-day SSR summary list for search engines & AI crawlers
    let weeklyHtml = "";
    if (Array.isArray(data?.weekly) && data.weekly.length > 0) {
      const items = data.weekly.slice(0, 7).map((d: any) => {
        const lbl = escapeHtml(String(d?.day_label || d?.date || ""));
        const c = escapeHtml(String(d?.condition || ""));
        const hi = typeof d?.high_min_f === "number" && typeof d?.high_max_f === "number" ? `${Math.round((d.high_min_f + d.high_max_f) / 2)}°F` : "";
        const lo = typeof d?.low_min_f === "number" && typeof d?.low_max_f === "number" ? `${Math.round((d.low_min_f + d.low_max_f) / 2)}°F` : "";
        const pop = typeof d?.precip_chance_pct === "number" ? ` (${d.precip_chance_pct}% precip)` : "";
        return `<li>${lbl}: ${c}, High ${hi} / Low ${lo}${pop}</li>`;
      });
      weeklyHtml = `<section aria-label="7-Day Forecast Summary" style="margin:10px 0 12px;font-size:0.84rem;color:#cbd5e1;"><strong style="color:#f8fafc;">Live Conditions &amp; 7-Day Outlook:</strong> ${escapeHtml(liveSnippet)}<ul style="margin:6px 0 0 18px;padding:0;line-height:1.5;">${items.join("")}</ul></section>`;
    }

    const shortCond = cond.split("/")[0].trim().slice(0, 18);
    const liveTitle = meta.geoPlace
      ? `${meta.geoPlace.replace(/, Arkansas$/i, ", AR")} Weather: ${curT}°F ${shortCond} · Radar | HeelerWN`
      : meta.title;
    const rawDesc = `${liveSnippet} Free 7-day forecast, 2048px NEXRAD dual radar & county alerts — zero ads.`;
    const crispDesc = rawDesc.length <= 165 ? rawDesc : `${rawDesc.slice(0, 162).replace(/\s+\S*$/, "")}...`;

    const syncedJsonLd = { ...meta.jsonLd };
    if (Array.isArray(syncedJsonLd["@graph"])) {
      syncedJsonLd["@graph"] = (syncedJsonLd["@graph"] as Record<string, unknown>[]).map((node) =>
        node && node["@type"] === "WebPage"
          ? { ...node, name: liveTitle, description: crispDesc }
          : node
      );
    }

    return {
      ...meta,
      title: liveTitle,
      description: crispDesc,
      intro: `${liveSnippet} ${meta.intro}`,
      jsonLd: syncedJsonLd,
      extraBodyHtml: `${weeklyHtml}${meta.extraBodyHtml || ""}`,
    };
  } catch {
    return meta;
  }
}

function buildDynamicRobotsTxt(): Response {
  const body = [
    "User-agent: *",
    "Allow: /",
    "Disallow: /api/",
    "",
    "User-agent: Googlebot",
    "Allow: /",
    "Disallow: /api/",
    "",
    "User-agent: Bingbot",
    "Allow: /",
    "Disallow: /api/",
    "",
    "User-agent: OAI-SearchBot",
    "Allow: /",
    "Disallow: /api/",
    "",
    "User-agent: ChatGPT-User",
    "Allow: /",
    "Disallow: /api/",
    "",
    "User-agent: PerplexityBot",
    "Allow: /",
    "Disallow: /api/",
    "",
    "User-agent: Claude-SearchBot",
    "Allow: /",
    "Disallow: /api/",
    "",
    `Sitemap: ${SITE_ORIGIN}/sitemap.xml`,
    "",
  ].join("\n");
  const hdrs = new Headers({
    "Content-Type": "text/plain; charset=utf-8",
    "Cache-Control": "public, max-age=3600",
  });
  applySecurityHeaders(hdrs, false, true);
  return new Response(body, { status: 200, headers: hdrs });
}

function buildDynamicSitemapXml(): Response {
  const today = new Date().toISOString().slice(0, 10);
  const urls: Array<{ loc: string; changefreq: string; priority: string }> = [
    { loc: `${SITE_ORIGIN}/`, changefreq: "hourly", priority: "1.0" },
    { loc: `${SITE_ORIGIN}/severe`, changefreq: "hourly", priority: "0.95" },
    { loc: `${SITE_ORIGIN}/precip`, changefreq: "hourly", priority: "0.90" },
    { loc: `${SITE_ORIGIN}/counties`, changefreq: "daily", priority: "0.90" },
    { loc: `${SITE_ORIGIN}/long-range`, changefreq: "daily", priority: "0.85" },
    { loc: `${SITE_ORIGIN}/wildfire`, changefreq: "daily", priority: "0.80" },
    { loc: `${SITE_ORIGIN}/drought`, changefreq: "weekly", priority: "0.75" },
    { loc: `${SITE_ORIGIN}/space-weather`, changefreq: "daily", priority: "0.75" },
    { loc: `${SITE_ORIGIN}/learn`, changefreq: "monthly", priority: "0.75" },
    { loc: `${SITE_ORIGIN}/about`, changefreq: "monthly", priority: "0.70" },
    { loc: `${SITE_ORIGIN}/rss.xml`, changefreq: "hourly", priority: "0.65" },
  ];
  // All 75 Arkansas Counties
  for (const cSlug of Object.keys(AR_COUNTIES).sort()) {
    urls.push({ loc: `${SITE_ORIGIN}/county/${cSlug}`, changefreq: "hourly", priority: "0.85" });
  }
  // Primary hubs (higher priority) + 170+ verified Arkansas & border cities
  const seenCity = new Set<string>();
  for (const hSlug of Object.keys(HUB_COORDS).sort()) {
    if (hSlug === "helena-ar") continue; // canonicalize on helena-west-helena-ar
    seenCity.add(hSlug);
    const inAr = HUB_COORDS[hSlug].in_arkansas;
    urls.push({ loc: `${SITE_ORIGIN}/weather/${hSlug}`, changefreq: "hourly", priority: inAr ? "0.85" : "0.70" });
  }
  for (const eSlug of Object.keys(EXTRA_VERIFIED_CITIES).sort()) {
    if (seenCity.has(eSlug)) continue;
    seenCity.add(eSlug);
    urls.push({ loc: `${SITE_ORIGIN}/weather/${eSlug}`, changefreq: "hourly", priority: "0.75" });
  }

  const xmlItems = urls
    .map(
      (u) =>
        `  <url>\n    <loc>${escapeXml(u.loc)}</loc>\n    <lastmod>${today}</lastmod>\n    <changefreq>${u.changefreq}</changefreq>\n    <priority>${u.priority}</priority>\n  </url>`
    )
    .join("\n");
  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${xmlItems}\n</urlset>\n`;
  const hdrs = new Headers({
    "Content-Type": "application/xml; charset=utf-8",
    "Cache-Control": "public, max-age=3600",
  });
  applySecurityHeaders(hdrs, false, true);
  return new Response(xml, { status: 200, headers: hdrs });
}

function buildLlmsTxt(): Response {
  const countyLinks = Object.entries(AR_COUNTIES)
    .sort((a, b) => a[1].name.localeCompare(b[1].name))
    .map(([slug, c]) => `- [${c.name} County, AR (${c.seat})](${SITE_ORIGIN}/county/${slug})`)
    .join("\n");
  const body = `# Heeler Weather Network

> Independent, 100% free, ad-free, and zero-tracker AI-calibrated probabilistic weather forecasting platform for all 75 Arkansas counties plus a 50-mile border buffer.

## Overview
Heeler Weather Network (${SITE_ORIGIN}) blends 10 open physics and AI weather models (243 sampled ensemble trajectories across 5 operational centers — NOAA, ECMWF, all 40/40 DWD ICON-EPS members, ECCC GEPS & UKMO — pooled in CDF mixture space on Days 0–5/7; 203 members across 4 centers on Days 8–14), custom Arkansas machine learning and physical solvers (including ML-MOS v9 + Log-Odds CSGD PoP, modeled 1D METRo Bridge-Deck & USCRN-Anchored Roadbed Heat-Balance Solver, Severe ML v6, LINDA-P + GOES-19 Pre-Radar CI v2, and 3D Microclimate Kriging), and 160+ live 5-minute Arkansas ASOS/AWOS/ARDOT/USCRN surface weather stations with 6-gate automated quality control.

## Core Capabilities
- **Hyper-Local Arkansas Forecasts:** Hourly, 7-day, barometric pressure, and probabilistic temperature/precipitation ranges for every Arkansas city, town, ZIP code, and all 75 counties.
- **2048px Live NEXRAD Dual-Pol Radar + 2-Hour AI Future Radar:** Raw WSR-88D Level II sweeps across 7 Arkansas-covering radar sites (KLZK, KSRX, KNQA, KSHV, KSGF, KDGX, KPAH) with time-synced GOES-19 satellite and GLM lightning.
- **Days 1–8 Severe Weather Outlooks:** Independent 0–5 severe thunderstorm, tornado, hail, and wind probabilities compared side-by-side with Official NOAA SPC outlooks and 3 km NOAA REFS supercell rotation swaths.
- **Precipitation, Snow, Ice & River Flood Gauges:** Most-likely and 90th-percentile accumulation maps, WPC ERO/WSSI outlooks, and live NWPS Arkansas river gauges.
- **Long-Range & Seasonal Outlooks:** 6–10 Day, 8–14 Day, 1-Month (ECMWF EC46), and 3-Month Seasonal (SEAS5 + ENSO) outlooks compared directly with Official NOAA CPC.
- **100% Free & Private:** Zero ads, zero paywalls, zero tracking cookies, zero third-party analytics, free VAPID county lock-screen tornado/storm alerts, and automatic Cloudflare Edge NWS failover.

## Key Pages
- [Home — Live Arkansas Forecast & Dual Radar](${SITE_ORIGIN}/)
- [All 75 Arkansas Counties Directory](${SITE_ORIGIN}/counties)
- [Arkansas Severe Weather Outlook (Days 1–8)](${SITE_ORIGIN}/severe)
- [Arkansas Precipitation, Snow, Ice & River Gauges](${SITE_ORIGIN}/precip)
- [Long-Range & Seasonal Outlooks (6–10d, 8–14d, 1-Mo, 3-Mo)](${SITE_ORIGIN}/long-range)
- [Arkansas Wildfire Danger & 75-County Burn Bans](${SITE_ORIGIN}/wildfire)
- [Arkansas Drought Monitor (USDM D0–D4)](${SITE_ORIGIN}/drought)
- [Arkansas Space Weather, Aurora, Moon Phases & Meteor Showers](${SITE_ORIGIN}/space-weather)
- [Learn Arkansas Meteorology & FAQ](${SITE_ORIGIN}/learn)
- [About & Open-Data Verification](${SITE_ORIGIN}/about)
- [Live Arkansas Weather & Severe Alerts RSS Feed](${SITE_ORIGIN}/rss.xml)

## Major Arkansas City Forecasts
- [Little Rock, AR](${SITE_ORIGIN}/weather/little-rock-ar)
- [Fayetteville, AR](${SITE_ORIGIN}/weather/fayetteville-ar)
- [Fort Smith, AR](${SITE_ORIGIN}/weather/fort-smith-ar)
- [Jonesboro, AR](${SITE_ORIGIN}/weather/jonesboro-ar)
- [Conway, AR](${SITE_ORIGIN}/weather/conway-ar)
- [Bentonville, AR](${SITE_ORIGIN}/weather/bentonville-ar)
- [Rogers, AR](${SITE_ORIGIN}/weather/rogers-ar)
- [Springdale, AR](${SITE_ORIGIN}/weather/springdale-ar)
- [Hot Springs, AR](${SITE_ORIGIN}/weather/hot-springs-ar)
- [Pine Bluff, AR](${SITE_ORIGIN}/weather/pine-bluff-ar)
- [Texarkana, AR](${SITE_ORIGIN}/weather/texarkana-ar)
- [El Dorado, AR](${SITE_ORIGIN}/weather/el-dorado-ar)
- [Searcy, AR](${SITE_ORIGIN}/weather/searcy-ar)
- [Beebe, AR](${SITE_ORIGIN}/weather/beebe-ar)
- [Cabot, AR](${SITE_ORIGIN}/weather/cabot-ar)
- [Benton, AR](${SITE_ORIGIN}/weather/benton-ar)
- [Russellville, AR](${SITE_ORIGIN}/weather/russellville-ar)
- [Harrison, AR](${SITE_ORIGIN}/weather/harrison-ar)
- [Mountain Home, AR](${SITE_ORIGIN}/weather/mountain-home-ar)
- [Batesville, AR](${SITE_ORIGIN}/weather/batesville-ar)

## All 75 Arkansas Counties
${countyLinks}
`;
  const hdrs = new Headers({
    "Content-Type": "text/plain; charset=utf-8",
    "Cache-Control": "public, max-age=3600",
  });
  applySecurityHeaders(hdrs, false, true);
  return new Response(body, { status: 200, headers: hdrs });
}

async function buildLiveRssFeed(env: Env, ctx: ExecutionContext): Promise<Response> {
  const nowRfc = new Date().toUTCString();
  const items: string[] = [];

  const [alertsData, lrData, fayData, jbrData, fsmData, hotData, eldData] = await Promise.all([
    fetchOriginJsonCached("/api/alerts", env, ctx, 180, 1800),
    fetchOriginJsonCached("/api/home?location=little-rock-ar", env, ctx, 600, 1800),
    fetchOriginJsonCached("/api/home?location=fayetteville-ar", env, ctx, 600, 1800),
    fetchOriginJsonCached("/api/home?location=jonesboro-ar", env, ctx, 600, 1800),
    fetchOriginJsonCached("/api/home?location=fort-smith-ar", env, ctx, 600, 1800),
    fetchOriginJsonCached("/api/home?location=hot-springs-ar", env, ctx, 600, 1800),
    fetchOriginJsonCached("/api/home?location=el-dorado-ar", env, ctx, 600, 1800),
  ]);

  const alertList: any[] = Array.isArray(alertsData?.alerts) ? alertsData.alerts : Array.isArray(alertsData) ? alertsData : [];
  for (const al of alertList.slice(0, 12)) {
    const ev = String(al?.event || "Weather Alert");
    const area = String(al?.area_desc || "Arkansas");
    const headline = String(al?.headline || `${ev} — ${area}`);
    const desc = String(al?.description || headline).slice(0, 400);
    const id = String(al?.id || `${ev}-${area}`);
    items.push(
      `    <item>\n      <title>${escapeXml(`[ALERT] ${ev} — ${area}`)}</title>\n      <link>${SITE_ORIGIN}/severe</link>\n      <guid isPermaLink="false">${escapeXml(`alert-${id}`)}</guid>\n      <pubDate>${nowRfc}</pubDate>\n      <description>${escapeXml(desc)}</description>\n    </item>`
    );
  }

  const regionalHubs: Array<[string, string, any]> = [
    ["little-rock-ar", "Little Rock / Central AR", lrData],
    ["fayetteville-ar", "Fayetteville / Northwest AR", fayData],
    ["jonesboro-ar", "Jonesboro / Northeast AR", jbrData],
    ["fort-smith-ar", "Fort Smith / River Valley", fsmData],
    ["hot-springs-ar", "Hot Springs / Ouachitas", hotData],
    ["el-dorado-ar", "El Dorado / South AR", eldData],
  ];
  const dayTag = new Date().toISOString().slice(0, 10);
  for (const [slug, label, data] of regionalHubs) {
    if (!data?.current || !data?.today) continue;
    const curT = Math.round(Number(data.current.temp_f ?? 0));
    const cond = String(data.current.condition || "Live Weather");
    const hi = data.today.high_min_f != null && data.today.high_max_f != null ? `${data.today.high_min_f}–${data.today.high_max_f}°F` : "";
    const lo = data.today.low_min_f != null && data.today.low_max_f != null ? `${data.today.low_min_f}–${data.today.low_max_f}°F` : "";
    const pop = Number(data.today.precip_chance_pct ?? 0);
    const summary = `${label}: Currently ${curT}°F (${cond}). Today High ${hi}, Low ${lo}, Precip Odds ${pop}%. Full hourly & 7-day forecast plus live 2048px NEXRAD dual radar at ${SITE_ORIGIN}/weather/${slug}`;
    items.push(
      `    <item>\n      <title>${escapeXml(`${label} Forecast: ${curT}°F (${cond}), High ${hi}`)}</title>\n      <link>${SITE_ORIGIN}/weather/${slug}</link>\n      <guid isPermaLink="false">${escapeXml(`wx-${slug}-${dayTag}`)}</guid>\n      <pubDate>${nowRfc}</pubDate>\n      <description>${escapeXml(summary)}</description>\n    </item>`
    );
  }

  if (items.length === 0) {
    items.push(
      `    <item>\n      <title>Heeler Weather Network — Live Arkansas AI Forecast &amp; NEXRAD Radar</title>\n      <link>${SITE_ORIGIN}/</link>\n      <guid isPermaLink="false">heeler-home-${dayTag}</guid>\n      <pubDate>${nowRfc}</pubDate>\n      <description>100% free, zero-tracker Arkansas weather across all 75 counties: 10-model blends, 7 custom AI models, 2048px NEXRAD dual radar, and free county alerts.</description>\n    </item>`
    );
  }

  const rss = `<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">\n  <channel>\n    <title>Heeler Weather Network — Arkansas Weather &amp; Severe Alerts</title>\n    <link>${SITE_ORIGIN}/</link>\n    <atom:link href="${SITE_ORIGIN}/rss.xml" rel="self" type="application/rss+xml" />\n    <description>Independent 100% free, zero-tracker Arkansas weather forecasts, 2048px NEXRAD radar, and live NWS severe alerts across all 75 Arkansas counties.</description>\n    <language>en-us</language>\n    <lastBuildDate>${nowRfc}</lastBuildDate>\n    <ttl>15</ttl>\n${items.join("\n")}\n  </channel>\n</rss>\n`;
  const hdrs = new Headers({
    "Content-Type": "application/rss+xml; charset=utf-8",
    "Cache-Control": "public, max-age=300",
  });
  applySecurityHeaders(hdrs, false, true);
  return new Response(rss, { status: 200, headers: hdrs });
}

function cloneWithSecurityHeaders(resp: Response, isHtml: boolean, crossOriginResource = false): Response {
  const hdrs = new Headers(resp.headers);
  applySecurityHeaders(hdrs, isHtml, crossOriginResource);
  return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers: hdrs });
}

async function serveSeoHtml(request: Request, url: URL, normPath: string, env: Env, ctx: ExecutionContext): Promise<Response> {
  const cleanPath = normPath.replace(/\/+$/, "").toLowerCase() || "/";

  // Dynamic crawl, search-engine, AI-search & RSS discovery endpoints (always fresh at Cloudflare Edge!)
  if (cleanPath === "/robots.txt") {
    const r = buildDynamicRobotsTxt();
    return request.method === "HEAD" ? new Response(null, { status: r.status, headers: r.headers }) : r;
  }
  if (cleanPath === "/sitemap.xml") {
    const r = buildDynamicSitemapXml();
    return request.method === "HEAD" ? new Response(null, { status: r.status, headers: r.headers }) : r;
  }
  if (cleanPath === "/llms.txt" || cleanPath === "/llms-full.txt") {
    const r = buildLlmsTxt();
    return request.method === "HEAD" ? new Response(null, { status: r.status, headers: r.headers }) : r;
  }
  if (cleanPath === "/rss.xml" || cleanPath === "/feed.xml") {
    const r = await buildLiveRssFeed(env, ctx);
    return request.method === "HEAD" ? new Response(null, { status: r.status, headers: r.headers }) : r;
  }
  if (cleanPath === `/${INDEXNOW_KEY}.txt`) {
    const hdrs = new Headers({
      "Content-Type": "text/plain; charset=utf-8",
      "Cache-Control": "public, max-age=86400",
    });
    applySecurityHeaders(hdrs, false, true);
    return new Response(request.method === "HEAD" ? null : INDEXNOW_KEY, { status: 200, headers: hdrs });
  }

  if (!env.ASSETS) {
    return jsonResp({ error: "Not Found" }, 404);
  }
  const tabParam = (url.searchParams.get("tab") || "").trim().toLowerCase();
  if (
    (cleanPath === "/santa" ||
      cleanPath === "/santa-tracker" ||
      tabParam === "santa" ||
      tabParam === "santa-tracker") &&
    !isSantaSeasonNow()
  ) {
    const redirHdrs = new Headers({
      Location: `${SITE_ORIGIN}/`,
      "Cache-Control": "no-cache, no-store, must-revalidate",
    });
    applySecurityHeaders(redirHdrs, false);
    return new Response(null, { status: 302, headers: redirHdrs });
  }
  // Never rewrite real static asset files — and return a TRUE 404 (not SPA soft-404 HTML!) for missing static files
  const lastSeg = normPath.split("/").pop() || "";
  const isKnownStaticAsset = /\.(?:js|mjs|css|png|jpg|jpeg|webp|gif|svg|ico|woff2?|ttf|json|xml|txt|webmanifest|map)$/i.test(lastSeg);
  if (isKnownStaticAsset) {
    const assetFetch = await env.ASSETS.fetch(new Request(`${SITE_ORIGIN}${normPath}`, { method: request.method }));
    const ctype = (assetFetch.headers.get("content-type") || "").toLowerCase();
    if (ctype.includes("text/html")) {
      try { await assetFetch.body?.cancel(); } catch { /* ignore */ }
      const nfHdrs = new Headers({ "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-cache" });
      applySecurityHeaders(nfHdrs, false);
      return new Response(request.method === "HEAD" ? null : "Not Found", { status: 404, headers: nfHdrs });
    }
    return cloneWithSecurityHeaders(assetFetch, false);
  }

  let assetResp = await env.ASSETS.fetch(new Request(`${SITE_ORIGIN}/`, { method: "GET" }));
  if (assetResp.status >= 300 && assetResp.status < 400) {
    const loc = assetResp.headers.get("location");
    if (loc) {
      assetResp = await env.ASSETS.fetch(
        new Request(new URL(loc, SITE_ORIGIN).toString(), { method: "GET" })
      );
    }
  }
  if (!assetResp.ok) {
    const fallbackResp = await env.ASSETS.fetch(new Request(`${SITE_ORIGIN}${normPath}`, { method: request.method }));
    const ct = (fallbackResp.headers.get("content-type") || "").toLowerCase();
    return cloneWithSecurityHeaders(fallbackResp, ct.includes("text/html"));
  }
  const ctype = assetResp.headers.get("content-type") || "";
  if (!ctype.toLowerCase().includes("text/html")) {
    return cloneWithSecurityHeaders(assetResp, false);
  }

  const normUrl = new URL(`${SITE_ORIGIN}${normPath}${url.search}`);
  const rawHtml = await assetResp.text();
  const baseMeta = resolveSeoMetadata(normUrl);
  const meta = await enrichCitySeoFromEdgeCache(normUrl, baseMeta, env, ctx);
  const rewritten = injectSeoIntoHtml(rawHtml, meta);
  const headers = new Headers(assetResp.headers);
  headers.set("Content-Type", "text/html; charset=utf-8");
  // Allow bfcache while always revalidating fresh HTML at both browser & Cloudflare CDN layers
  headers.set("Cache-Control", "no-cache, must-revalidate");
  headers.set("CDN-Cache-Control", "no-store");
  headers.set("X-Heeler-SEO", meta.status === 404 ? "edge-404" : "edge-ssr-meta");
  applySecurityHeaders(headers, true);
  headers.delete("Content-Encoding");
  headers.delete("Content-Length");
  headers.delete("ETag");

  return new Response(request.method === "HEAD" ? null : rewritten, {
    status: meta.status ?? 200,
    headers,
  });
}

const PUBLIC_GET_CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

const RESTRICTED_ALLOWED_ORIGINS = new Set([
  "https://heelerwn.com",
  "https://www.heelerwn.com",
  "tauri://localhost",
  "http://tauri.localhost",
  "https://tauri.localhost",
]);

function corsHeadersFor(request: Request, restricted: boolean): Record<string, string> {
  if (!restricted) return PUBLIC_GET_CORS_HEADERS;
  const origin = request.headers.get("Origin") || "";
  if (RESTRICTED_ALLOWED_ORIGINS.has(origin)) {
    return {
      "Access-Control-Allow-Origin": origin,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
      Vary: "Origin",
    };
  }
  return {
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    Vary: "Origin",
  };
}

const EDGE_CSP =
  "default-src 'self'; " +
  "script-src 'self'; " +
  "style-src 'self' 'unsafe-inline'; " +
  "img-src 'self' data: blob: https://*.tile.openstreetmap.org https://tile.openstreetmap.org https://mesonet.agron.iastate.edu https://mapservices.weather.noaa.gov https://services.swpc.noaa.gov; " +
  "connect-src 'self' https://heelerwn.com https://www.heelerwn.com; " +
  "font-src 'self' data:; " +
  "worker-src 'self'; " +
  "manifest-src 'self'; " +
  "form-action 'self' https://www.paypal.com; " +
  "frame-src 'none'; " +
  "object-src 'none'; " +
  "base-uri 'self'; " +
  "frame-ancestors 'none'; " +
  "upgrade-insecure-requests";

function applySecurityHeaders(headers: Headers, isHtml: boolean, crossOriginResource = false): void {
  headers.set("Strict-Transport-Security", "max-age=31536000; includeSubDomains; preload");
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-Frame-Options", "DENY");
  headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Resource-Policy", crossOriginResource ? "cross-origin" : "same-origin");
  headers.set("Permissions-Policy", "geolocation=(self), camera=(), microphone=(), payment=(), usb=()");
  headers.set(
    "Content-Security-Policy",
    isHtml ? EDGE_CSP : "default-src 'none'; frame-ancestors 'none'"
  );
}

function stripAndApplyCors(headers: Headers, activeCors: Record<string, string>): void {
  headers.delete("Access-Control-Allow-Origin");
  headers.delete("Access-Control-Allow-Methods");
  headers.delete("Access-Control-Allow-Headers");
  headers.delete("Access-Control-Allow-Credentials");
  headers.delete("Access-Control-Expose-Headers");
  headers.delete("Vary");
  Object.entries(activeCors).forEach(([k, v]) => headers.set(k, v));
}

const POST_API_ROUTES = new Set([
  "/api/feedback",
  "/api/ping",
  "/api/push/subscribe",
  "/api/push/unsubscribe",
  "/api/push/test",
]);

const VALID_RADAR_SITES = new Set(["KLZK", "KSRX", "KNQA", "KSHV", "KSGF", "KPAH", "KDGX"]);
const VALID_TIMEFRAMES = new Set(["1d", "3d", "7d"]);
const VALID_PRECIP_TYPES = new Set(["all", "rain", "snow", "ice", "sleet", "fzfg"]);

/**
 * Strictly reject double/triple percent-encoding, backslashes, null bytes, and dot-segments,
 * collapse leading `//` before URL resolution, strip trailing slashes, and allowlist API path chars.
 */
function normalizePathname(rawPathname: string): { path: string; suspiciousTraversal: boolean } {
  const rawLc = rawPathname.toLowerCase();
  if (
    rawLc.includes("%25") ||
    rawLc.includes("%2e") ||
    rawLc.includes("%2f") ||
    rawLc.includes("%5c") ||
    rawLc.includes("..") ||
    rawPathname.includes("\\") ||
    rawPathname.includes("\0")
  ) {
    return { path: "/", suspiciousTraversal: true };
  }
  let decoded = rawPathname;
  try {
    decoded = decodeURIComponent(rawPathname);
  } catch {
    return { path: "/", suspiciousTraversal: true };
  }
  if (decoded.includes("..") || decoded.includes("\\") || decoded.includes("\0") || decoded.includes("%")) {
    return { path: "/", suspiciousTraversal: true };
  }
  const safeInput = "/" + decoded.replace(/^\/+/, "");
  try {
    let resolved = new URL(safeInput, "https://example.invalid").pathname.replace(/\/{2,}/g, "/");
    if (resolved.length > 1) {
      resolved = resolved.replace(/\/+$/, "") || "/";
    }
    const lc = resolved.toLowerCase();
    if (lc === "/api" || lc.startsWith("/api/")) {
      if (!/^\/api(?:\/[a-zA-Z0-9._-]+)*$/.test(resolved)) {
        return { path: "/", suspiciousTraversal: true };
      }
    }
    return { path: resolved, suspiciousTraversal: false };
  } catch {
    return { path: "/", suspiciousTraversal: true };
  }
}

/** Per-route query parameter allowlist + normalization to prevent cache-bypass query floods. */
const ALLOWED_QUERY_PARAMS: Record<string, string[]> = {
  "/api/home": ["location", "lat", "lon"],
  "/api/long-range": ["location", "lat", "lon"],
  "/api/long-range/seasonal": [],
  "/api/domain-geojson": [],
  "/api/aqi": ["lat", "lon"],
  "/api/precip": ["timeframe", "precip_type"],
  "/api/severe": ["day"],
  "/api/ero": ["day"],
  "/api/wssi": ["day"],
  "/api/fire-weather": ["day"],
  "/api/radar/scans": ["site", "frames"],
  "/api/radar/sweep": ["site", "product", "tilt", "scan_key"],
  "/api/verification": [],
  "/api/verification/storms": [],
  "/api/desktop/latest": [],
};

function buildCanonicalSearch(pathnameLc: string, params: URLSearchParams): string {
  const allowed = Object.hasOwn(ALLOWED_QUERY_PARAMS, pathnameLc)
    ? ALLOWED_QUERY_PARAMS[pathnameLc]
    : null;
  const out = new URLSearchParams();
  if (allowed) {
    for (const k of allowed) {
      const v = params.get(k);
      if (v === null || v.length > 160) continue;
      if (k === "lat" || k === "lon") {
        const n = Number(v);
        if (!Number.isFinite(n)) continue;
        if (k === "lat" && (n < 31.8 || n > 37.8)) continue;
        if (k === "lon" && (n < -96.4 || n > -88.2)) continue;
        out.set(k, n.toFixed(2));
      } else if (k === "location") {
        const slug = v.trim().toLowerCase();
        if (/^[a-z0-9-]{2,64}$/.test(slug)) out.set(k, slug);
      } else if (k === "day") {
        const d = Number(v);
        if (Number.isInteger(d) && d >= 1 && d <= 8) out.set(k, String(d));
      } else if (k === "timeframe") {
        const tf = v.trim().toLowerCase();
        if (VALID_TIMEFRAMES.has(tf)) out.set(k, tf);
      } else if (k === "precip_type") {
        const pt = v.trim().toLowerCase();
        if (VALID_PRECIP_TYPES.has(pt)) out.set(k, pt);
      } else if (k === "site") {
        const st = v.trim().toUpperCase();
        if (VALID_RADAR_SITES.has(st)) out.set(k, st);
      } else if (k === "product") {
        const prod = v.trim().toLowerCase();
        if (/^[a-z0-9_]{2,24}$/.test(prod)) out.set(k, prod);
      } else if (k === "tilt") {
        const t = Number(v);
        if (Number.isInteger(t) && t >= 1 && t <= 14) out.set(k, String(t));
      } else if (k === "frames") {
        const fr = Number(v);
        if (Number.isInteger(fr) && fr >= 3 && fr <= 16) out.set(k, String(fr));
      } else if (k === "scan_key") {
        const sk = v.trim();
        if (
          /^unidata-nexrad-level2\/\d{4}\/\d{2}\/\d{2}\/[A-Z0-9]{4}\/[A-Za-z0-9_.-]{4,80}$/.test(sk) &&
          !sk.includes("..")
        ) {
          out.set(k, sk);
        }
      }
    }
  }
  out.sort();
  const s = out.toString();
  return s ? `?${s}` : "";
}

// Scoped isolate-level circuit breakers (never uses cross-request Promises in workerd!)
let originCircuitOpenUntil = 0;
let consecutiveCoreFailures = 0;
let backupOriginCircuitOpenUntil = 0;
let backupConsecutiveCoreFailures = 0;
const CORE_BREAKER_ROUTES = new Set(["/api/home", "/api/alerts", "/api/health", "/api/locations"]);
// Life-safety & realtime routes MUST fail over directly to live NWS / Regional Mosaic rather than serving stale cache
const NO_STALE_IF_ERROR_ROUTES = new Set([
  "/api/alerts",
  "/api/home",
  "/api/radar/meta",
  "/api/radar/scans",
  "/api/radar/sweep",
  "/api/goes",
]);

function edgeCacheTtl(pathnameLc: string, searchParams: URLSearchParams): number {
  if (pathnameLc === "/api/locations" || pathnameLc === "/api/domain-geojson") return 86400;
  if (pathnameLc.startsWith("/api/radar/image/")) return 3600;
  if (pathnameLc === "/api/radar/sweep") return searchParams.has("scan_key") ? 1800 : 180;
  if (pathnameLc === "/api/radar/meta") return 60;
  if (pathnameLc === "/api/radar/scans") return 90;
  if (pathnameLc === "/api/radar/nowcast") return 300;
  if (pathnameLc === "/api/goes") return 120;
  if (pathnameLc === "/api/mrms-severe" || pathnameLc === "/api/probsevere") return 120;
  if (pathnameLc === "/api/ground-reports" || pathnameLc === "/api/mping") return 180;
  if (pathnameLc === "/api/hrrr-subhourly") return 300;
  if (pathnameLc === "/api/rrfs-3km") return 600;
  if (pathnameLc === "/api/ecmwf-upper-air" || pathnameLc === "/api/ecmwf-aifs" || pathnameLc === "/api/aigfs") return 900;
  if (pathnameLc === "/api/aifs-ens" || pathnameLc === "/api/aigefs-ens") return 1800;
  if (pathnameLc === "/api/nmme") return 3600;
  if (pathnameLc === "/api/health") return 30;
  if (pathnameLc === "/api/alerts") return 90;
  if (pathnameLc === "/api/storm-reports") return 180;
  if (pathnameLc === "/api/rivers") return 900;
  if (pathnameLc === "/api/aqi") return 1800;
  if (pathnameLc === "/api/home") return 180;
  if (pathnameLc === "/api/severe") return 300;
  if (pathnameLc === "/api/precip" || pathnameLc === "/api/severe/extended" || pathnameLc === "/api/refs") return 900;
  if (pathnameLc === "/api/long-range") return 1800;
  if (pathnameLc === "/api/long-range/seasonal") return 3600;
  if (pathnameLc === "/api/ero" || pathnameLc === "/api/wssi" || pathnameLc === "/api/fire-weather") return 1800;
  if (pathnameLc === "/api/drought" || pathnameLc === "/api/wildfire") return 1800;
  if (pathnameLc === "/api/space-weather") return 600;
  if (pathnameLc === "/api/about" || pathnameLc === "/api/verification" || pathnameLc === "/api/verification/storms" || pathnameLc === "/api/push/vapid-key") return 300;
  if (pathnameLc === "/api/snapshot") return 60;
  return 0;
}

const STALE_CACHE_ORIGIN = "https://stale-cache.heelerwn.internal";

async function readPostBytesBounded(request: Request, maxBytes = 32_768): Promise<Uint8Array | null> {
  const clHeader = Number(request.headers.get("Content-Length") || "0");
  if (Number.isFinite(clHeader) && clHeader > maxBytes) {
    return null;
  }
  if (!request.body) return new Uint8Array(0);
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      total += value.byteLength;
      if (total > maxBytes) {
        try { await reader.cancel(); } catch { /* ignore */ }
        return null;
      }
      chunks.push(value);
    }
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return merged;
}

async function readPostBodyBounded(request: Request, maxBytes = 32_768): Promise<string | null> {
  const merged = await readPostBytesBounded(request, maxBytes);
  if (merged === null) return null;
  return new TextDecoder("utf-8", { fatal: false }).decode(merged);
}

function routeOriginTimeoutMs(pathname: string, envDefault: number): number {
  if (pathname === "/api/alerts" || pathname === "/api/health") return Math.min(envDefault, 6500);
  if (pathname === "/api/home") return Math.max(Math.min(envDefault, 25000), 22000);
  return envDefault;
}

function isStaticEdgePath(pathname: string): boolean {
  return (
    pathname === "/api/locations" ||
    pathname === "/api/domain-geojson" ||
    pathname.startsWith("/api/radar/image/")
  );
}

async function fetchWithTimeout(input: string, init: RequestInit, ms = 9000): Promise<Response> {
  const controller = new AbortController();
  const t = setTimeout(() => controller.abort(), ms);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(t);
  }
}

function isPublicStaticAssetPath(normPathLc: string): boolean {
  return (
    normPathLc.startsWith("/assets/") ||
    normPathLc === "/sw.js" ||
    normPathLc === "/manifest.webmanifest" ||
    normPathLc.startsWith("/favicon") ||
    (normPathLc.startsWith("/icon-") && normPathLc.endsWith(".png")) ||
    normPathLc === "/icon.svg" ||
    normPathLc === "/logo-heelerwn.png" ||
    normPathLc.startsWith("/og-banner.") ||
    normPathLc.startsWith("/radar-examples/") ||
    normPathLc.startsWith("/data/")
  );
}

async function handleMonitorFailover(
  request: Request,
  url: URL,
  normPath: string,
  env: Env
): Promise<Response> {
  const mkErrHeaders = (ct = "text/plain; charset=utf-8"): Headers => {
    const h = new Headers({
      "Content-Type": ct,
      "Cache-Control": "private, no-store, max-age=0",
      "X-Robots-Tag": "noindex, nofollow",
    });
    applySecurityHeaders(h, false);
    return h;
  };

  const method = request.method.toUpperCase();
  if (method !== "GET" && method !== "HEAD" && method !== "POST") {
    return new Response("Method Not Allowed", { status: 405, headers: mkErrHeaders() });
  }

  // Fail closed unless Cloudflare Zero Trust Access authenticated the request on monitor.heelerwn.com
  const cfJwt = (request.headers.get("Cf-Access-Jwt-Assertion") || "").trim();
  if (!cfJwt || cfJwt.split(".").length !== 3) {
    return new Response("Cloudflare Zero Trust Access authentication required", {
      status: 403,
      headers: mkErrHeaders(),
    });
  }

  const originSecret = (env.ORIGIN_SHARED_SECRET || "").trim();
  if (!originSecret) {
    return new Response("Monitor origin secret not configured on Edge Worker", {
      status: 503,
      headers: mkErrHeaders(),
    });
  }

  let bodyBytes: Uint8Array | null = null;
  if (method === "POST") {
    const bounded = await readPostBytesBounded(request, 32_768);
    if (bounded === null) {
      return new Response("Payload Too Large", { status: 413, headers: mkErrHeaders() });
    }
    bodyBytes = bounded;
  }

  const primaryBase = (env.MONITOR_PRIMARY_URL || "https://monitor-origin.heelerwn.com").replace(/\/+$/, "");
  const backupBase = (env.MONITOR_BACKUP_URL || "https://monitor-k1.heelerwn.com").replace(/\/+$/, "");
  const targets: Array<{ label: string; base: string; timeoutMs: number }> = [
    { label: "primary", base: primaryBase, timeoutMs: 7500 },
    { label: "k1-failover", base: backupBase, timeoutMs: 8500 },
  ];

  // Fail over on tunnel/gateway outages, unexpected 3xx redirects, or 403 secret drift on one node
  const isUpstreamFailoverStatus = (status: number): boolean =>
    (status >= 300 && status < 400) ||
    status === 403 ||
    status === 502 ||
    status === 503 ||
    status === 504 ||
    (status >= 520 && status <= 530);

  let last403Resp: { status: number; headers: Headers; body: ReadableStream<Uint8Array> | null } | null = null;

  for (const target of targets) {
    const fwdHeaders = new Headers();
    for (const h of [
      "Accept",
      "Accept-Language",
      "Content-Type",
      "User-Agent",
      "Origin",
      "Sec-Fetch-Site",
      "X-Heeler-Monitor",
      "Cf-Access-Jwt-Assertion",
    ]) {
      const v = request.headers.get(h);
      if (v) fwdHeaders.set(h, v);
    }
    const clientIp = request.headers.get("CF-Connecting-IP");
    if (clientIp) {
      fwdHeaders.set("CF-Connecting-IP", clientIp);
      fwdHeaders.set("X-Heeler-Client-IP", clientIp);
    }
    fwdHeaders.set("X-Heeler-Origin-Secret", originSecret);
    fwdHeaders.set("X-Heeler-Monitor-Via", "edge-failover");

    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), target.timeoutMs);
    try {
      const attemptBody = method === "POST" && bodyBytes ? bodyBytes.slice(0) : undefined;
      const upstreamResp = await fetch(`${target.base}${normPath}${url.search}`, {
        method,
        headers: fwdHeaders,
        body: attemptBody,
        redirect: "manual",
        signal: ac.signal,
      });
      if (isUpstreamFailoverStatus(upstreamResp.status)) {
        if (upstreamResp.status === 403 && target.label === "k1-failover") {
          const out403 = new Headers(upstreamResp.headers);
          out403.set("Cache-Control", "private, no-store, max-age=0");
          out403.set("X-Robots-Tag", "noindex, nofollow");
          applySecurityHeaders(out403, false);
          last403Resp = { status: 403, headers: out403, body: upstreamResp.body };
          break;
        }
        try {
          await upstreamResp.body?.cancel();
        } catch {
          // ignore body drain error
        }
        continue;
      }
      const outHeaders = new Headers(upstreamResp.headers);
      outHeaders.set("Cache-Control", "private, no-store, max-age=0");
      outHeaders.set("X-Heeler-Monitor-Node", target.label);
      outHeaders.set("X-Robots-Tag", "noindex, nofollow");
      // Save origin monitor CSP BEFORE applySecurityHeaders(outHeaders, false) so we never clobber it with default-src 'none'!
      const originCsp = outHeaders.get("Content-Security-Policy");
      applySecurityHeaders(outHeaders, false);
      if (originCsp) {
        outHeaders.set("Content-Security-Policy", originCsp);
      } else if ((outHeaders.get("Content-Type") || "").toLowerCase().includes("text/html")) {
        outHeaders.set(
          "Content-Security-Policy",
          "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        );
      }
      return new Response(method === "HEAD" ? null : upstreamResp.body, {
        status: upstreamResp.status,
        headers: outHeaders,
      });
    } catch {
      continue;
    } finally {
      clearTimeout(timer);
    }
  }

  if (last403Resp) {
    return new Response(method === "HEAD" ? null : last403Resp.body, {
      status: last403Resp.status,
      headers: last403Resp.headers,
    });
  }

  const isApi = normPath.toLowerCase().startsWith("/api/");
  const errHeaders = mkErrHeaders(isApi ? "application/json; charset=utf-8" : "text/html; charset=utf-8");
  if (!isApi) {
    errHeaders.set(
      "Content-Security-Policy",
      "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    );
  }
  if (isApi) {
    return new Response(
      JSON.stringify({
        error: "Both primary and backup monitor nodes are currently unreachable.",
      }),
      { status: 503, headers: errHeaders }
    );
  }
  const html = `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Heeler Monitor Offline</title><style>body{margin:0;min-height:100vh;display:grid;place-items:center;background:#070b14;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;padding:20px}.box{max-width:460px;background:#0f172a;border:1px solid #334155;border-radius:14px;padding:22px}h1{margin:0 0 8px;font-size:19px;color:#fbbf24}p{margin:0 0 14px;color:#94a3b8;line-height:1.5;font-size:14px}a.btn{display:inline-block;background:#2563eb;color:#fff;text-decoration:none;border-radius:8px;padding:9px 16px;font-weight:600}</style></head><body><div class="box"><h1>Heeler Monitor Temporarily Unreachable</h1><p>Both the Primary Workstation and GMKtec K1 Backup Node tunnels are offline or starting up. If power or internet just cycled, retry in a few seconds.</p><a class="btn" href="/">Retry Now</a></div></body></html>`;
  return new Response(method === "HEAD" ? null : html, { status: 503, headers: errHeaders });
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const hostLc = url.hostname.toLowerCase().replace(/\.$/, "");
    const { path: normPath, suspiciousTraversal } = normalizePathname(url.pathname);
    const normPathLc = normPath.toLowerCase();

    // Private Zero-Trust Monitor Auto-Failover (Main PC -> GMKtec K1 on monitor.heelerwn.com)
    if (hostLc === "monitor.heelerwn.com") {
      if (suspiciousTraversal) {
        const h = new Headers({ "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "private, no-store" });
        applySecurityHeaders(h, false);
        return new Response("Bad Request", { status: 400, headers: h });
      }
      return handleMonitorFailover(request, url, normPath, env);
    }

    // Canonicalize www.heelerwn.com -> heelerwn.com (301 permanent redirect with HSTS + security headers)
    if (hostLc === "www.heelerwn.com") {
      const target = `${SITE_ORIGIN}${url.pathname}${url.search}`;
      const rHdrs = new Headers({
        Location: target,
        "Cache-Control": "no-cache, no-store, must-revalidate",
      });
      applySecurityHeaders(rHdrs, false);
      return new Response(null, { status: 301, headers: rHdrs });
    }

    // Canonicalize /weather/helena-ar -> /weather/helena-west-helena-ar (301 permanent redirect)
    if (normPathLc === "/weather/helena-ar") {
      const rHdrs = new Headers({
        Location: `${SITE_ORIGIN}/weather/helena-west-helena-ar${url.search}`,
        "Cache-Control": "public, max-age=86400",
      });
      applySecurityHeaders(rHdrs, false);
      return new Response(null, { status: 301, headers: rHdrs });
    }

    // Serve public heelerwn.com static assets from Workers Assets AFTER hostname dispatch,
    // rejecting SPA soft-404 index.html fallbacks with a true uncached 404!
    if ((request.method === "GET" || request.method === "HEAD") && env.ASSETS && isPublicStaticAssetPath(normPathLc)) {
      if (suspiciousTraversal) {
        const h = new Headers({ "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-cache" });
        applySecurityHeaders(h, false);
        return new Response("Bad Request", { status: 400, headers: h });
      }
      const assetResp = await env.ASSETS.fetch(new Request(`${SITE_ORIGIN}${normPath}`, { method: request.method }));
      const ctype = (assetResp.headers.get("content-type") || "").toLowerCase();
      if (ctype.includes("text/html")) {
        try { await assetResp.body?.cancel(); } catch { /* ignore */ }
        const nfHdrs = new Headers({ "Content-Type": "text/plain; charset=utf-8", "Cache-Control": "no-cache" });
        applySecurityHeaders(nfHdrs, false);
        return new Response(request.method === "HEAD" ? null : "Not Found", { status: 404, headers: nfHdrs });
      }
      return assetResp;
    }

    if (suspiciousTraversal) {
      return jsonResp({ error: "Bad Request" }, 400, corsHeadersFor(request, true));
    }
    // Block any external access to legacy internal stale cache namespace
    if (normPathLc === "/__stale" || normPathLc.startsWith("/__stale/")) {
      return jsonResp({ error: "Not Found" }, 404, corsHeadersFor(request, true));
    }

    const isRestrictedRoute =
      normPathLc === "/api/geo-hint" ||
      normPathLc === "/api/feedback" ||
      normPathLc === "/api/ping" ||
      normPathLc.startsWith("/api/push/subscribe") ||
      normPathLc.startsWith("/api/push/unsubscribe") ||
      normPathLc.startsWith("/api/push/test");

    if (request.method === "OPTIONS") {
      const optHdrs = new Headers({
        ...corsHeadersFor(request, isRestrictedRoute),
        "Access-Control-Max-Age": "600",
      });
      applySecurityHeaders(optHdrs, false);
      return new Response(null, { status: 204, headers: optHdrs });
    }

    // Dynamic Edge SEO metadata + semantic pre-JS H1 + JSON-LD for clean HTML routes
    if (!normPathLc.startsWith("/api/") && normPathLc !== "/api") {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return jsonResp({ error: "Method Not Allowed" }, 405, corsHeadersFor(request, true));
      }
      return serveSeoHtml(request, url, normPath, env, ctx);
    }

    // Strict per-route HTTP method allowlist on API routes
    if (request.method === "POST") {
      if (!POST_API_ROUTES.has(normPathLc)) {
        return jsonResp({ error: "Method Not Allowed" }, 405, corsHeadersFor(request, true));
      }
    } else if (request.method !== "GET" && request.method !== "HEAD") {
      return jsonResp({ error: "Method Not Allowed" }, 405, corsHeadersFor(request, true));
    }

    // Reject disallowed Origin headers on restricted or mutating API requests immediately at the Edge
    const incomingOrigin = request.headers.get("Origin");
    if (
      (isRestrictedRoute || request.method === "POST") &&
      incomingOrigin &&
      !RESTRICTED_ALLOWED_ORIGINS.has(incomingOrigin)
    ) {
      return jsonResp({ error: "Forbidden Origin" }, 403, corsHeadersFor(request, true));
    }

    // Never expose localhost-only admin endpoints through the public Cloudflare edge
    if (normPathLc === "/api/admin" || normPathLc.startsWith("/api/admin/")) {
      return jsonResp({ error: "Forbidden" }, 403, corsHeadersFor(request, true));
    }

    // Edge-cached Desktop App Release Proxy (15-min TTL protects CGNAT users from GitHub's 60 req/hr IP cap!)
    if (normPathLc === "/api/desktop/latest" && (request.method === "GET" || request.method === "HEAD")) {
      const dr = await handleDesktopLatestProxy(url, env, ctx);
      return request.method === "HEAD" ? new Response(null, { status: dr.status, headers: dr.headers }) : dr;
    }

    // Privacy-safe rough location hint directly from Cloudflare Edge `request.cf`
    if (normPathLc === "/api/geo-hint") {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return jsonResp({ error: "Method Not Allowed" }, 405, corsHeadersFor(request, true));
      }
      const cf = (request as unknown as { cf?: Record<string, unknown> }).cf || {};
      const lat = Number(cf.latitude);
      const lon = Number(cf.longitude);
      const inDomain =
        Number.isFinite(lat) &&
        Number.isFinite(lon) &&
        lat >= 31.80 &&
        lat <= 37.80 &&
        lon >= -96.40 &&
        lon <= -88.20;
      const geoHdrs = new Headers({
        "Content-Type": "application/json",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        ...corsHeadersFor(request, true),
      });
      applySecurityHeaders(geoHdrs, false);
      return new Response(
        request.method === "HEAD"
          ? null
          : JSON.stringify(
              inDomain
                ? {
                    in_domain: true,
                    lat: Math.round(lat * 10000) / 10000,
                    lon: Math.round(lon * 10000) / 10000,
                    city: typeof cf.city === "string" ? cf.city : null,
                    state: typeof cf.regionCode === "string" ? cf.regionCode : null,
                    postal_code: typeof cf.postalCode === "string" ? cf.postalCode : null,
                  }
                : { in_domain: false }
            ),
        { status: 200, headers: geoHdrs }
      );
    }

    // Enforce strict 32 KB max UTF-8 byte POST body size via streaming read (prevents chunked OOM)
    let postBody: string | undefined;
    if (request.method === "POST") {
      const readRes = await readPostBodyBounded(request, 32_768);
      if (readRes === null) {
        return jsonResp({ error: "Payload Too Large" }, 413, corsHeadersFor(request, true));
      }
      postBody = readRes;
    }

    const activeCors = corsHeadersFor(request, isRestrictedRoute || request.method === "POST");
    const isReadMethod = request.method === "GET" || request.method === "HEAD";
    const cache = (caches as unknown as { default: Cache }).default;
    const ttl = isReadMethod ? edgeCacheTtl(normPathLc, url.searchParams) : 0;
    const isStatic = isStaticEdgePath(normPathLc);
    const canonSearch = buildCanonicalSearch(normPathLc, url.searchParams);
    const originSearch = canonSearch;
    const cacheUrlStr = `${SITE_ORIGIN}${normPathLc}${canonSearch}`;
    const cacheKey = new Request(cacheUrlStr, { method: "GET" });
    const staleKey = new Request(`${STALE_CACHE_ORIGIN}${normPathLc}${canonSearch}`, { method: "GET" });

    const allowStaleIfError = ttl > 0 && !NO_STALE_IF_ERROR_ROUTES.has(normPathLc);
    const allowCorpCrossOrigin = !isRestrictedRoute && isReadMethod;

    // 0. Check Cloudflare Edge Cache first (GET and HEAD both served from canonical GET cache entry!)
    if (ttl > 0) {
      const hit = await cache.match(cacheKey);
      if (hit) {
        const hdrs = new Headers(hit.headers);
        stripAndApplyCors(hdrs, activeCors);
        applySecurityHeaders(hdrs, false, allowCorpCrossOrigin);
        hdrs.set("X-Heeler-Edge-Cache", "HIT");
        if (!isStatic) {
          hdrs.set("Cache-Control", "no-cache, no-store, must-revalidate");
        }
        return new Response(request.method === "HEAD" ? null : hit.body, { status: hit.status, headers: hdrs });
      }
    }

    // 1. Try Primary Home Rust + AI Origin (Tier 1), then Backup K1 Blackout Node (Tier 2) via Cloudflare Tunnels
    const defaultTimeoutMs = Number(env.ORIGIN_TIMEOUT_MS || "22000");
    const timeoutMs = routeOriginTimeoutMs(normPathLc, defaultTimeoutMs);
    const reqHeaders: Record<string, string> = {
      Accept: isReadMethod ? "application/json, image/png;q=0.9, */*;q=0.1" : "application/json",
    };
    const ct = request.headers.get("Content-Type");
    if (ct) reqHeaders["Content-Type"] = ct;
    const cfIp = request.headers.get("CF-Connecting-IP");
    if (cfIp) {
      reqHeaders["CF-Connecting-IP"] = cfIp;
      reqHeaders["X-Heeler-Client-IP"] = cfIp;
    }
    if (env.ORIGIN_SHARED_SECRET) {
      reqHeaders["X-Heeler-Origin-Secret"] = env.ORIGIN_SHARED_SECRET;
    }

    const originTargets: Array<{ baseUrl: string; tag: "home-rust-ai" | "backup-k1-ai"; isBackup: boolean; maxTimeoutMs: number }> = [];
    if (env.ORIGIN_API_URL && env.ORIGIN_API_URL.trim()) {
      originTargets.push({ baseUrl: env.ORIGIN_API_URL.trim(), tag: "home-rust-ai", isBackup: false, maxTimeoutMs: timeoutMs });
    }
    if (env.BACKUP_ORIGIN_API_URL && env.BACKUP_ORIGIN_API_URL.trim()) {
      originTargets.push({
        baseUrl: env.BACKUP_ORIGIN_API_URL.trim(),
        tag: "backup-k1-ai",
        isBackup: true,
        // Give K1 Radeon 680M enough room (~25s) to finish uncached GPS AI briefings without cutting off at 14s
        maxTimeoutMs: Math.min(timeoutMs, 25_000),
      });
    }

    let originResult: { status: number; headers: [string, string][]; body: ArrayBuffer; tag: string } | null = null;
    for (const target of originTargets) {
      const openUntil = target.isBackup ? backupOriginCircuitOpenUntil : originCircuitOpenUntil;
      if (Date.now() < openUntil) continue;

      const originUrl = `${target.baseUrl.replace(/\/$/, "")}${normPath}${originSearch}`;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), target.maxTimeoutMs);
      try {
        const originResp = await fetch(originUrl, {
          method: request.method === "HEAD" ? "GET" : request.method,
          headers: reqHeaders,
          body: postBody,
          redirect: "manual",
          signal: controller.signal,
        });
        const isPublicRead = request.method === "GET" || request.method === "HEAD";
        const origCt = (originResp.headers.get("content-type") || "").toLowerCase();
        const isUnexpectedRedirect = originResp.status >= 300 && originResp.status < 400;
        const isUnexpectedHtml = origCt.includes("text/html");
        // If a non-Heeler local process (e.g. Unreal Engine / Epic Games HTTP server in Game Dev Mode)
        // binds port 8000 on Primary while heeler-weather.service is stopped, /api/* returns HTTP 404.
        // Treat unexpected 404s on core API endpoints as a wrong/offline origin so Cloudflare fails over to K1!
        const isWrongOrigin404 =
          isPublicRead &&
          originResp.status === 404 &&
          normPathLc.startsWith("/api/") &&
          !normPathLc.startsWith("/api/radar/frame/") &&
          !normPathLc.startsWith("/api/radar/image/") &&
          !normPathLc.startsWith("/api/goes/frame/") &&
          !normPathLc.startsWith("/api/nowcast/frame/");
        // Treat 5xx, 3xx redirects, unexpected HTML error pages, wrong-origin 404s, or public-GET 403 secret drift
        // as failed origin attempts so Cloudflare cleanly fails over to Tier 2 (K1) / Tier 3 (NWS).
        if (
          originResp.status < 500 &&
          !isUnexpectedRedirect &&
          !isUnexpectedHtml &&
          !isWrongOrigin404 &&
          !(isPublicRead && originResp.status === 403)
        ) {
          if (target.isBackup) {
            backupConsecutiveCoreFailures = 0;
          } else {
            consecutiveCoreFailures = 0;
          }
          const isNullBody = [101, 204, 205, 304].includes(originResp.status);
          const bodyBytes = isNullBody ? new ArrayBuffer(0) : await originResp.arrayBuffer();
          const hdrPairs: [string, string][] = [];
          originResp.headers.forEach((v, k) => {
            const lk = k.toLowerCase();
            // Strip compression/length/cookie AND origin CORS headers so restricted CORS is never bypassed!
            if (
              lk === "content-encoding" ||
              lk === "content-length" ||
              lk === "transfer-encoding" ||
              lk === "set-cookie" ||
              lk === "vary" ||
              lk.startsWith("access-control-")
            ) {
              return;
            }
            hdrPairs.push([k, v]);
          });
          originResult = { status: originResp.status, headers: hdrPairs, body: bodyBytes, tag: target.tag };
          break;
        } else {
          try {
            await originResp.body?.cancel();
          } catch {
            // ignore body drain error
          }
          // Trip per-origin breaker on tunnel connectivity 52x/530 (or backup standby 502/503/504),
          // OR >= 3 consecutive failures on core routes (preventing single non-core 403 from poisoning global primary)
          const isTunnelDown =
            originResp.status >= 520 ||
            isWrongOrigin404 ||
            (target.isBackup && (originResp.status === 502 || originResp.status === 503 || originResp.status === 504)) ||
            (isPublicRead && originResp.status === 403 && (target.isBackup || CORE_BREAKER_ROUTES.has(normPathLc)));
          if (target.isBackup) {
            if (isTunnelDown) {
              backupOriginCircuitOpenUntil = Date.now() + 20_000;
            } else if (CORE_BREAKER_ROUTES.has(normPathLc)) {
              backupConsecutiveCoreFailures += 1;
              if (backupConsecutiveCoreFailures >= 3) {
                backupOriginCircuitOpenUntil = Date.now() + 20_000;
              }
            }
          } else {
            if (isTunnelDown) {
              originCircuitOpenUntil = Date.now() + 20_000;
            } else if (CORE_BREAKER_ROUTES.has(normPathLc) || originResp.status === 502 || originResp.status === 503 || originResp.status === 504) {
              consecutiveCoreFailures += 1;
              if (consecutiveCoreFailures >= 3) {
                originCircuitOpenUntil = Date.now() + 20_000;
              }
            }
          }
        }
      } catch {
        // Backup tunnel in standby/offline throws DNS/connect error: trip its 20s breaker immediately so Tier 3 NWS stays instant.
        // Primary keeps >= 3 consecutive core-route errors before tripping its isolate breaker.
        if (target.isBackup) {
          backupConsecutiveCoreFailures += 1;
          backupOriginCircuitOpenUntil = Date.now() + 20_000;
        } else if (CORE_BREAKER_ROUTES.has(normPathLc)) {
          consecutiveCoreFailures += 1;
          if (consecutiveCoreFailures >= 3) {
            originCircuitOpenUntil = Date.now() + 20_000;
          }
        }
      } finally {
        clearTimeout(timer);
      }
    }

    if (originResult) {
      const clientHeaders = new Headers(originResult.headers);
      stripAndApplyCors(clientHeaders, activeCors);
      applySecurityHeaders(clientHeaders, false, allowCorpCrossOrigin);
      clientHeaders.set("X-Heeler-Origin", originResult.tag);
      clientHeaders.set("X-Heeler-Edge-Cache", "MISS");

      const isNullBody = [101, 204, 205, 304].includes(originResult.status);
      if (isNullBody) {
        clientHeaders.set("Cache-Control", "no-cache, no-store, must-revalidate");
        return new Response(null, { status: originResult.status, headers: clientHeaders });
      }

      if (originResult.status >= 200 && originResult.status < 300 && isStatic) {
        clientHeaders.set("Cache-Control", `public, max-age=${ttl}`);
      } else {
        clientHeaders.set("Cache-Control", "no-cache, no-store, must-revalidate");
      }

      if (originResult.status >= 200 && originResult.status < 300 && ttl > 0) {
        const edgeHeaders = new Headers(clientHeaders);
        edgeHeaders.set("Cache-Control", `public, s-maxage=${ttl}, max-age=${ttl}`);
        const puts: Promise<void>[] = [
          cache.put(cacheKey, new Response(originResult.body.slice(0), { status: originResult.status, headers: edgeHeaders })),
        ];
        if (allowStaleIfError) {
          const staleHeaders = new Headers(clientHeaders);
          const staleTtl = Math.max(ttl * 3, 1800);
          staleHeaders.set("Cache-Control", `public, s-maxage=${staleTtl}, max-age=${staleTtl}`);
          puts.push(
            cache.put(staleKey, new Response(originResult.body.slice(0), { status: originResult.status, headers: staleHeaders }))
          );
        }
        ctx.waitUntil(Promise.all(puts).catch(() => {}));
      }
      return new Response(request.method === "HEAD" ? null : originResult.body, {
        status: originResult.status,
        headers: clientHeaders,
      });
    }

    // 1.5. Stale-If-Error Edge Backup (secondary tabs only — never blocks live NWS failover on alerts/home/radar!)
    if (allowStaleIfError && isReadMethod) {
      const staleHit = await cache.match(staleKey);
      if (staleHit && staleHit.ok) {
        const hdrs = new Headers(staleHit.headers);
        stripAndApplyCors(hdrs, activeCors);
        applySecurityHeaders(hdrs, false, allowCorpCrossOrigin);
        hdrs.set("X-Heeler-Edge-Cache", "STALE-IF-ERROR");
        hdrs.set("Cache-Control", "no-cache, no-store, must-revalidate");
        return new Response(request.method === "HEAD" ? null : staleHit.body, { status: staleHit.status, headers: hdrs });
      }
    }

    // 2. Automatic Cloudflare Edge NWS Failover
    if (normPathLc === "/api/ping" && request.method === "POST") {
      const h = new Headers(activeCors);
      applySecurityHeaders(h, false);
      return new Response(null, { status: 204, headers: h });
    }
    const cacheFailover = async (failResp: Response, failTtl: number): Promise<Response> => {
      const effTtl = Math.min(failTtl, 30); // Short TTL so primary AI origin recovers quickly
      if (failResp.ok && effTtl > 0 && isReadMethod) {
        const bodyBytes = await failResp.arrayBuffer();
        const edgeHdrs = new Headers(failResp.headers);
        edgeHdrs.set("Cache-Control", `public, s-maxage=${effTtl}, max-age=${effTtl}`);
        ctx.waitUntil(
          cache.put(cacheKey, new Response(bodyBytes.slice(0), { status: failResp.status, headers: edgeHdrs })).catch(() => {})
        );
        return new Response(request.method === "HEAD" ? null : bodyBytes, {
          status: failResp.status,
          headers: failResp.headers,
        });
      }
      return request.method === "HEAD"
        ? new Response(null, { status: failResp.status, headers: failResp.headers })
        : failResp;
    };

    if (normPathLc === "/api/home" && isReadMethod) {
      const { response: fResp, alertsOk } = await buildEdgeNwsHomeFailoverWithStatus(url, env);
      return cacheFailover(fResp, alertsOk ? 30 : 0);
    }
    if (normPathLc === "/api/alerts" && isReadMethod) {
      return cacheFailover(await buildEdgeAlertsFailover(env), 30);
    }
    if (normPathLc === "/api/locations" && isReadMethod) {
      return cacheFailover(buildEdgeLocationsFailover(), 30);
    }
    if (normPathLc === "/api/radar/meta" && isReadMethod) {
      return cacheFailover(buildEdgeRadarMetaFailover(), 30);
    }
    if (normPathLc === "/api/domain-geojson" && isReadMethod) {
      return cacheFailover(await buildEdgeDomainGeoFailover(url, env), 30);
    }
    if (normPathLc === "/api/about" && isReadMethod) {
      return cacheFailover(buildEdgeAboutFailover(), 30);
    }
    if (normPathLc === "/api/health" && isReadMethod) {
      return jsonResp({
        status: "degraded_failover",
        service: "heeler-cloudflare-edge-worker",
        ollama_online: false,
        failover_mode: "nws_failover",
        timestamp: new Date().toISOString(),
      });
    }

    return jsonResp(
      {
        meta: {
          source_mode: "nws_failover",
          ai_active: false,
          fallback_reason: "Home Rust + AI origin offline; edge failover active for core NWS feeds.",
          generated_at: new Date().toISOString(),
          models_used: ["National Weather Service (Cloudflare Edge Failover)"],
        },
      },
      503,
      activeCors
    );
  },
};

async function handleDesktopLatestProxy(url: URL, env: Env, ctx: ExecutionContext): Promise<Response> {
  const cache = (caches as unknown as { default: Cache }).default;
  const key = new Request(`${url.origin}/api/desktop/latest`, { method: "GET" });
  const hit = await cache.match(key);
  if (hit) {
    const hdrs = new Headers(hit.headers);
    Object.entries(PUBLIC_GET_CORS_HEADERS).forEach(([k, v]) => hdrs.set(k, v));
    applySecurityHeaders(hdrs, false);
    hdrs.set("X-Heeler-Edge-Cache", "HIT");
    return new Response(hit.body, { status: hit.status, headers: hdrs });
  }
  try {
    const res = await fetchWithTimeout(
      "https://api.github.com/repos/HeelerWN/heeler-weather-network/releases/latest",
      {
        headers: {
          "User-Agent": env.NWS_USER_AGENT || "HeelerWeatherNetwork-Edge/1.0",
          Accept: "application/vnd.github+json",
        },
      },
      7000
    );
    if (!res.ok) {
      return jsonResp({ error: `GitHub API returned ${res.status}` }, res.status === 404 ? 404 : 502);
    }
    const body = await res.arrayBuffer();
    const hdrs = new Headers({
      "Content-Type": "application/json",
      "Cache-Control": "public, max-age=300",
      "X-Heeler-Edge-Cache": "MISS",
      ...PUBLIC_GET_CORS_HEADERS,
    });
    applySecurityHeaders(hdrs, false);
    const edgeHdrs = new Headers(hdrs);
    edgeHdrs.set("Cache-Control", "public, s-maxage=900, max-age=900");
    ctx.waitUntil(cache.put(key, new Response(body.slice(0), { status: 200, headers: edgeHdrs })));
    return new Response(body, { status: 200, headers: hdrs });
  } catch {
    return jsonResp({ error: "Release server temporarily unreachable." }, 503);
  }
}

const DOMAIN_WFOS = [
  "nws little rock",
  "nws tulsa",
  "nws memphis",
  "nws shreveport",
  "nws jackson ms",
  "nws springfield",
  "nws paducah",
];

function geomIntersectsDomain(geom: any): boolean {
  if (!geom || !geom.coordinates) return false;
  let found = false;
  const walk = (node: any) => {
    if (found || !Array.isArray(node)) return;
    if (typeof node[0] === "number" && typeof node[1] === "number") {
      const [lon, lat] = node;
      if (lat >= 32.29 && lat <= 37.21 && lon >= -95.52 && lon <= -88.79) {
        found = true;
      }
      return;
    }
    for (const c of node) walk(c);
  };
  walk(geom.coordinates);
  return found;
}

function mapAlerts(features: any[]): any[] {
  const domainFiltered = (features || []).filter((f: any) => {
    const p = f?.properties || {};
    const senderLc = String(p.senderName || "").toLowerCase();
    const areaDesc = String(p.areaDesc || "");
    if (DOMAIN_WFOS.some((w) => senderLc.includes(w))) return true;
    if (areaDesc.includes(", AR") || areaDesc.endsWith(" AR")) return true;
    return geomIntersectsDomain(f?.geometry);
  });

  const mapped = domainFiltered.map((f: any) => {
    const p = f.properties || {};
    const ev = String(p.event || "Weather Alert");
    const evLc = ev.toLowerCase();
    const params = p.parameters || {};
    const ugcCodes: string[] = Array.isArray(p.geocode?.UGC) ? p.geocode.UGC.map(String) : [];
    const damageThreatRaw =
      params.tornadoDamageThreat?.[0] ||
      params.thunderstormDamageThreat?.[0] ||
      params.flashFloodDamageThreat?.[0] ||
      null;
    const damageThreat = damageThreatRaw ? String(damageThreatRaw).toUpperCase() : null;
    const combinedLc = `${evLc} ${String(p.headline || "").toLowerCase()} ${String(p.description || "").toLowerCase()}`;
    const isPds = combinedLc.includes("particularly dangerous situation");
    const isEmergency =
      combinedLc.includes("tornado emergency") ||
      combinedLc.includes("flash flood emergency") ||
      damageThreat === "CATASTROPHIC";
    const category =
      evLc.includes("warning") || evLc.includes("emergency")
        ? "warning"
        : evLc.includes("watch")
        ? "watch"
        : evLc.includes("advisory")
        ? "advisory"
        : "statement";
    return {
      id: p.id || "",
      event: ev,
      severity: p.severity || "Unknown",
      urgency: p.urgency || "Unknown",
      certainty: p.certainty || "Unknown",
      category,
      headline: p.headline || ev,
      area_desc: p.areaDesc || "",
      ugc_codes: ugcCodes,
      description: p.description || "",
      instruction: p.instruction || null,
      effective: p.effective || null,
      expires: p.expires || null,
      sender_name: p.senderName || "National Weather Service",
      local_match: String(p.areaDesc || "").includes(", AR") || String(p.senderName || "").includes("Little Rock"),
      geometry: f.geometry && f.geometry.coordinates ? f.geometry : null,
      tornado_detection: params.tornadoDetection?.[0] || null,
      max_wind_gust: params.maxWindGust?.[0] || null,
      max_hail_size: params.maxHailSize?.[0] ? `${params.maxHailSize[0]}"` : null,
      storm_motion: null,
      damage_threat: damageThreat,
      is_pds: isPds,
      is_emergency: isEmergency,
    };
  });

  const rank = (a: any) =>
    (a.is_emergency ? 100 : 0) +
    (a.event.toLowerCase().includes("tornado warning") ? 80 : 0) +
    (a.category === "warning" ? 40 : a.category === "watch" ? 20 : 10) +
    (a.local_match ? 5 : 0);
  mapped.sort((a, b) => rank(b) - rank(a));
  return mapped.slice(0, 40);
}

function condIcon(desc: string): string {
  const lc = desc.toLowerCase();
  if (lc.includes("thunder") || lc.includes("storm")) return "storm";
  if (lc.includes("freezing fog")) return "fog";
  if (lc.includes("freezing") || lc.includes("sleet") || lc.includes("ice")) return "ice";
  if (lc.includes("snow")) return "snow";
  if (lc.includes("rain") || lc.includes("shower")) return "rain";
  if (lc.includes("fog")) return "fog";
  if (lc.includes("partly")) return "partly-cloudy";
  if (lc.includes("cloudy") || lc.includes("overcast")) return "cloudy";
  return "clear";
}

function classifyNwsPrecipType(desc: string, pop: number): string {
  const lc = desc.toLowerCase();
  if (lc.includes("freezing rain") || lc.includes("freezing drizzle") || (lc.includes("freezing") && !lc.includes("fog"))) {
    return "Freezing Rain";
  }
  if (lc.includes("sleet") || lc.includes("ice pellet")) return "Sleet";
  if (lc.includes("snow") || lc.includes("flurr")) return "Snow";
  if (lc.includes("wintry") || lc.includes("mix")) return "Wintry Mix";
  if (lc.includes("rain") || lc.includes("shower") || lc.includes("thunder") || pop >= 20) return "Rain";
  return "None";
}

function parseNwsWindMph(raw: unknown): number {
  const m = String(raw ?? "").match(/\d+/);
  return m ? Number(m[0]) : 0;
}

/** Fast NOAA solar sunrise/sunset calculator in America/Chicago so Edge failover keeps sunrise/sunset live */
function computeSunriseSunsetCt(lat: number, lon: number, dateIso: string): { sunrise: string | null; sunset: string | null } {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(dateIso);
  if (!m) return { sunrise: null, sunset: null };
  const yr = Number(m[1]);
  const mo = Number(m[2]);
  const da = Number(m[3]);
  const doy = Math.floor((Date.UTC(yr, mo - 1, da) - Date.UTC(yr, 0, 1)) / 86_400_000) + 1;
  const rad = Math.PI / 180;
  const gamma = ((2 * Math.PI) / 365) * (doy - 1);
  const eqtime =
    229.18 *
    (0.000075 +
      0.001868 * Math.cos(gamma) -
      0.032077 * Math.sin(gamma) -
      0.014615 * Math.cos(2 * gamma) -
      0.040849 * Math.sin(2 * gamma));
  const decl =
    0.006918 -
    0.399912 * Math.cos(gamma) +
    0.070257 * Math.sin(gamma) -
    0.006758 * Math.cos(2 * gamma) +
    0.000907 * Math.sin(2 * gamma) -
    0.002697 * Math.cos(3 * gamma) +
    0.00148 * Math.sin(3 * gamma);
  const cosHa =
    Math.cos(90.833 * rad) / (Math.cos(lat * rad) * Math.cos(decl)) - Math.tan(lat * rad) * Math.tan(decl);
  if (cosHa < -1 || cosHa > 1) return { sunrise: null, sunset: null };
  const haDeg = Math.acos(cosHa) / rad;
  const riseUtcMin = 720 - 4 * (lon + haDeg) - eqtime;
  const setUtcMin = 720 - 4 * (lon - haDeg) - eqtime;
  const fmt = (utcMin: number) => {
    const d = new Date(Date.UTC(yr, mo - 1, da, 0, Math.round(utcMin)));
    try {
      return new Intl.DateTimeFormat("en-US", {
        timeZone: "America/Chicago",
        hour: "numeric",
        minute: "2-digit",
      }).format(d);
    } catch {
      return null;
    }
  };
  return { sunrise: fmt(riseUtcMin), sunset: fmt(setUtcMin) };
}

async function buildEdgeAlertsFailover(env: Env): Promise<Response> {
  const ua = env.NWS_USER_AGENT || "HeelerWeatherNetwork-Edge/1.0";
  try {
    const res = await fetchWithTimeout(
      "https://api.weather.gov/alerts/active?area=AR,MO,TN,MS,LA,TX,OK",
      { headers: { "User-Agent": ua, Accept: "application/geo+json" } },
      9000
    );
    if (!res.ok) {
      return jsonResp({ alerts: [], polygon_count: 0, fetched_at: new Date().toISOString(), error: `Upstream NWS HTTP ${res.status}` }, 503);
    }
    const data: any = await res.json();
    const alerts = mapAlerts(data.features || []);
    return jsonResp({
      alerts,
      polygon_count: alerts.filter((a) => Boolean(a.geometry)).length,
      fetched_at: new Date().toISOString(),
    });
  } catch {
    return jsonResp({ alerts: [], polygon_count: 0, fetched_at: new Date().toISOString() }, 503);
  }
}

async function buildEdgeNwsHomeFailoverWithStatus(
  url: URL,
  env: Env
): Promise<{ response: Response; alertsOk: boolean }> {
  const rawLocParam = (url.searchParams.get("location") || "").trim().toLowerCase();
  const hasLat = url.searchParams.has("lat") && url.searchParams.has("lon");
  let locId = rawLocParam || "beebe-ar";
  if (!Object.hasOwn(HUB_COORDS, locId) && Object.hasOwn(HUB_COORDS, `${locId}-ar`)) {
    locId = `${locId}-ar`;
  }
  if (rawLocParam && !hasLat && !Object.hasOwn(HUB_COORDS, locId)) {
    return { response: jsonResp({ error: "Unknown location." }, 404), alertsOk: false };
  }
  const hub = Object.hasOwn(HUB_COORDS, locId) ? HUB_COORDS[locId] : HUB_COORDS["beebe-ar"];
  const latParam = Number(url.searchParams.get("lat"));
  const lonParam = Number(url.searchParams.get("lon"));
  if (hasLat) {
    if (
      !Number.isFinite(latParam) ||
      !Number.isFinite(lonParam) ||
      latParam < 31.80 ||
      latParam > 37.80 ||
      lonParam < -96.40 ||
      lonParam > -88.20
    ) {
      return {
        response: jsonResp({ error: "Coordinates outside Arkansas + border forecast domain." }, 400),
        alertsOk: false,
      };
    }
  }
  const hasCoords = hasLat && Number.isFinite(latParam) && Number.isFinite(lonParam);
  const nearestHub = hasCoords
    ? Object.values(HUB_COORDS).reduce((best, cand) => {
        const dCand = (cand.lat - latParam) ** 2 + (cand.lon - lonParam) ** 2;
        const dBest = (best.lat - latParam) ** 2 + (best.lon - lonParam) ** 2;
        return dCand < dBest ? cand : best;
      }, hub)
    : hub;
  const lat = hasCoords ? latParam : hub.lat;
  const lon = hasCoords ? lonParam : hub.lon;
  const ua = env.NWS_USER_AGENT || "HeelerWeatherNetwork-Edge/1.0";

  let alertsData: any = { features: [] };
  let alertsOk = false;
  let ptData: any = {};
  const [alertsSettled, ptSettled] = await Promise.allSettled([
    fetchWithTimeout(
      "https://api.weather.gov/alerts/active?area=AR,MO,TN,MS,LA,TX,OK",
      { headers: { "User-Agent": ua, Accept: "application/geo+json" }, redirect: "error" },
      8000
    ),
    fetchWithTimeout(
      `https://api.weather.gov/points/${lat.toFixed(4)},${lon.toFixed(4)}`,
      { headers: { "User-Agent": ua, Accept: "application/geo+json" }, redirect: "error" },
      8000
    ),
  ]);
  if (alertsSettled.status === "fulfilled" && alertsSettled.value.ok) {
    try {
      alertsData = await alertsSettled.value.json();
      alertsOk = true;
    } catch {
      alertsOk = false;
    }
  }
  if (ptSettled.status === "fulfilled" && ptSettled.value.ok) {
    try {
      ptData = await ptSettled.value.json();
    } catch {
      ptData = {};
    }
  } else {
    return { response: jsonResp({ error: "NWS failover temporarily unreachable." }, 503), alertsOk: false };
  }

  const isValidNwsGridUrl = (u: string): boolean => {
    try {
      const p = new URL(u);
      return (
        p.protocol === "https:" &&
        p.hostname === "api.weather.gov" &&
        p.port === "" &&
        /^\/gridpoints\/[A-Z0-9]{3}\/\d+,\d+\/forecast(?:\/hourly)?$/.test(p.pathname)
      );
    } catch {
      return false;
    }
  };
  const rawFcUrl = typeof ptData?.properties?.forecast === "string" ? ptData.properties.forecast : "";
  const rawHrUrl = typeof ptData?.properties?.forecastHourly === "string" ? ptData.properties.forecastHourly : "";
  const fcUrl = isValidNwsGridUrl(rawFcUrl) ? rawFcUrl : "";
  const hrUrl = isValidNwsGridUrl(rawHrUrl) ? rawHrUrl : "";

  const [fcData, hrData]: [any, any] = await Promise.all([
    fcUrl
      ? fetchWithTimeout(fcUrl, { headers: { "User-Agent": ua }, redirect: "error" }, 8000)
          .then((r) => (r.ok ? r.json() : {}))
          .catch(() => ({}))
      : Promise.resolve({}),
    hrUrl
      ? fetchWithTimeout(hrUrl, { headers: { "User-Agent": ua }, redirect: "error" }, 8000)
          .then((r) => (r.ok ? r.json() : {}))
          .catch(() => ({}))
      : Promise.resolve({}),
  ]);

  const periods: any[] = fcData?.properties?.periods || [];
  const hrPeriods: any[] = hrData?.properties?.periods || [];
  // Never fabricate fake 60-62°F "Fair" or missing-today responses when NWS fails upstream -> return uncached 503!
  if (periods.length === 0) {
    return { response: jsonResp({ error: "Upstream NWS forecast feed temporarily empty." }, 503), alertsOk: false };
  }

  const first = periods[0] || hrPeriods[0];
  const firstHr = hrPeriods[0] || first;

  // Ignore unkeyed query label/county params so crafted URLs cannot poison shared 30s Edge cache;
  // App.tsx applies user-selected custom town labels client-side.
  const cityName = ptData?.properties?.relativeLocation?.properties?.city || nearestHub.name;
  const countyName = nearestHub.county;
  const stateCode = ptData?.properties?.relativeLocation?.properties?.state || nearestHub.state || "AR";
  const wfo = ptData?.properties?.gridId || nearestHub.wfo;

  const hourly = hrPeriods.slice(0, 36).map((hp: any) => {
    const t = Number(hp.temperature ?? first.temperature ?? 55);
    const pop = Number(hp.probabilityOfPrecipitation?.value ?? 0);
    const rh = Number(hp.relativeHumidity?.value ?? 60);
    const shortFc = String(hp.shortForecast || "Fair");
    const windMph = parseNwsWindMph(hp.windSpeed);
    return {
      time_iso: hp.startTime || new Date().toISOString(),
      hour_label: hp.startTime ? new Date(hp.startTime).toLocaleTimeString("en-US", { hour: "numeric", timeZone: "America/Chicago" }) : "Now",
      temp_min_f: t - 1,
      temp_max_f: t + 1,
      precip_chance_pct: pop,
      precip_severity: pop >= 60 ? "Moderate" : pop >= 25 ? "Light" : "None",
      precip_type: classifyNwsPrecipType(shortFc, pop),
      humidity_min_pct: Math.max(0, rh - 4),
      humidity_max_pct: Math.min(100, rh + 4),
      condition: shortFc,
      icon: condIcon(shortFc),
      uv_index: 0,
      wind_mph: windMph,
      is_sunrise_hour: false,
      is_sunset_hour: false,
    };
  });

  const nowTemp = Number(firstHr.temperature ?? first.temperature ?? 55);
  const weekly: any[] = [];
  for (let i = 0; i < periods.length && weekly.length < 7; ) {
    const p1 = periods[i];
    const t1 = Number(p1.temperature ?? nowTemp);
    const pop1 = Number(p1.probabilityOfPrecipitation?.value ?? 0);
    const isDay = Boolean(p1.isDaytime);
    const dateIso = String(p1.startTime || "").slice(0, 10) || new Date().toISOString().slice(0, 10);
    let hi = t1;
    let lo = t1;
    let pop = pop1;
    if (isDay && i + 1 < periods.length) {
      const p2 = periods[i + 1];
      const t2 = Number(p2.temperature ?? t1 - 12);
      hi = Math.max(t1, t2);
      lo = Math.min(t1, t2);
      pop = Math.max(pop1, Number(p2.probabilityOfPrecipitation?.value ?? 0));
      i += 2;
    } else {
      // Nighttime first period: use observed/hourly max for today instead of fabricating t1 + 10
      const todayHourlyMax = hourly
        .filter((h) => h.time_iso.slice(0, 10) === dateIso)
        .reduce((m, h) => Math.max(m, h.temp_max_f), Math.round(nowTemp));
      hi = Math.max(t1, todayHourlyMax);
      lo = Math.min(t1, Math.round(nowTemp));
      i += 1;
    }
    const shortFc = String(p1.shortForecast || "Fair");
    const sun = computeSunriseSunsetCt(lat, lon, dateIso);
    weekly.push({
      date: dateIso,
      day_label: String(p1.name || "Today"),
      high_min_f: hi - 1,
      high_max_f: hi + 1,
      low_min_f: lo - 1,
      low_max_f: lo + 1,
      condition: shortFc,
      icon: condIcon(shortFc),
      precip_chance_pct: pop,
      precip_type: classifyNwsPrecipType(shortFc, pop),
      humidity_min_pct: 45,
      humidity_max_pct: 80,
      uv_index_max: null,
      sunrise: sun.sunrise,
      sunset: sun.sunset,
      special_events: [],
      confidence_pct: 75,
    });
  }

  const today = weekly[0];
  const nowWind = parseNwsWindMph(firstHr.windSpeed);
  const nowRh = Math.max(1, Math.min(100, Number(firstHr.relativeHumidity?.value ?? 60)));
  const nowFeels = (() => {
    const noaaWc = (t: number, w: number) => {
      const v16 = Math.pow(w, 0.16);
      return 35.74 + 0.6215 * t - 35.75 * v16 + 0.4275 * t * v16;
    };
    const noaaHi = (t: number, r: number) =>
      -42.379 + 2.04901523 * t + 10.14333127 * r - 0.22475541 * t * r - 0.00683783 * t * t - 0.05481717 * r * r + 0.00122874 * t * t * r + 0.00085282 * t * r * r - 0.00000199 * t * t * r * r;
    if (nowTemp <= 50 && nowWind >= 3) {
      return Math.round(noaaWc(nowTemp, nowWind) * 10) / 10;
    }
    if (nowTemp > 50 && nowTemp < 68 && nowWind >= 3) {
      const u = (nowTemp - 50) / 18;
      const taper = 0.5 * (1 + Math.cos(Math.PI * u));
      const wcDelta = Math.min(noaaWc(nowTemp, nowWind) - nowTemp, 0);
      return Math.round((nowTemp + taper * wcDelta) * 10) / 10;
    }
    if (nowTemp >= 72 && nowTemp < 80 && nowRh >= 55) {
      const u = (nowTemp - 72) / 8;
      const hiDelta = Math.max(noaaHi(80, nowRh) - 80, 0);
      return Math.round((nowTemp + u * u * hiDelta) * 10) / 10;
    }
    if (nowTemp >= 80 && nowRh >= 40) {
      return Math.round(noaaHi(nowTemp, nowRh) * 10) / 10;
    }
    return nowTemp;
  })();
  const nowDew = (() => {
    const tc = ((nowTemp - 32) * 5) / 9;
    const gamma = Math.log(nowRh / 100) + (17.625 * tc) / (243.04 + tc);
    const dc = (243.04 * gamma) / (17.625 - gamma);
    return Math.min(nowTemp, Math.round(((dc * 9) / 5 + 32) * 10) / 10);
  })();

  // Attempt to recover last-known Day-1 severe summary from Cloudflare Edge stale cache during origin outage
  let edgeSevereSummary: Record<string, unknown> = {
    tornado_prob_pct: 0,
    tornado_intensity: 0,
    wind_prob_pct: 0,
    wind_intensity: 0,
    hail_prob_pct: 0,
    hail_intensity: 0,
    arrival_window: null,
    end_window: null,
    spc_category: "UNAVAILABLE",
    headline: "Severe outlook unavailable in Edge Failover — monitor official NWS warnings above.",
  };
  try {
    const edgeCache = (caches as unknown as { default: Cache }).default;
    const staleSevReq = new Request(`${STALE_CACHE_ORIGIN}/api/severe?day=1`, { method: "GET" });
    const staleSevHit = await edgeCache.match(staleSevReq);
    if (staleSevHit && staleSevHit.ok) {
      const sevJson: any = await staleSevHit.json();
      const pts: any[] = Array.isArray(sevJson?.points) ? sevJson.points : [];
      let bestPt: any = pts.find((p) => p?.id === locId) || null;
      let bestD2 = Infinity;
      if (!bestPt) {
        for (const p of pts) {
          if (Number.isFinite(p?.lat) && Number.isFinite(p?.lon)) {
            const d2 = (p.lat - lat) ** 2 + (p.lon - lon) ** 2;
            if (d2 < bestD2) {
              bestD2 = d2;
              bestPt = p;
            }
          }
        }
      } else {
        bestD2 = 0;
      }
      if (bestPt && bestD2 <= 0.35) {
        edgeSevereSummary = {
          tornado_prob_pct: Number(bestPt.tornado_prob_pct ?? 0),
          tornado_intensity: Number(bestPt.tornado_intensity ?? 0),
          wind_prob_pct: Number(bestPt.wind_prob_pct ?? 0),
          wind_intensity: Number(bestPt.wind_intensity ?? 0),
          hail_prob_pct: Number(bestPt.hail_prob_pct ?? 0),
          hail_intensity: Number(bestPt.hail_intensity ?? 0),
          arrival_window: bestPt.arrival_time ?? null,
          end_window: bestPt.end_time ?? null,
          spc_category: String(bestPt.spc_category || "CACHED"),
          headline: "Cached Day-1 Severe Snapshot (Edge Failover — monitor live NWS warnings above).",
        };
      }
    }
  } catch {
    // Ignore stale severe cache miss
  }

  const homeResp = jsonResp({
    location: {
      id: hasCoords ? `pt-${lat.toFixed(3)}-${lon.toFixed(3)}` : locId,
      name: cityName,
      state: stateCode,
      county: countyName,
      lat,
      lon,
      wfo,
      asos_station: nearestHub.asos,
      in_arkansas: stateCode === "AR",
      region: nearestHub.region || "Cloudflare Edge Failover",
    },
    meta: {
      source_mode: "nws_failover",
      ai_active: false,
      ai_model: null,
      fallback_reason: "Primary Heeler weather desk offline — Cloudflare Edge failed over directly to live NWS.",
      generated_at: new Date().toISOString(),
      models_used: ["National Weather Service (Cloudflare Edge Failover)"],
    },
    alerts: mapAlerts(alertsData.features || []),
    current: {
      temp_f: nowTemp,
      feels_like_f: nowFeels,
      humidity_pct: nowRh,
      dewpoint_f: nowDew,
      wind_mph: nowWind,
      wind_dir: String(firstHr.windDirection || "Calm"),
      condition: String(firstHr.shortForecast || today.condition),
      uv_index: 0,
      observation_station: "NWS Gridpoint (Edge Failover)",
      observed_at: new Date().toISOString(),
    },
    today,
    hourly,
    weekly,
    severe_summary: edgeSevereSummary,
    ai_briefing: {
      headline: `${cityName}, ${stateCode} — Official NWS Edge Failover`,
      summary: String(first.detailedForecast || "Live NWS guidance active while Heeler weather desk reconnects."),
      model_reasoning: "Direct Cloudflare Edge Worker failover to official api.weather.gov.",
      special_events: [],
      confidence_note: "Official National Weather Service point guidance active.",
    },
    model_weights: [],
    on_this_day: null,
  });
  return { response: homeResp, alertsOk };
}

function buildEdgeLocationsFailover(): Response {
  const seen = new Set<string>();
  const locations = Object.entries(HUB_COORDS)
    .filter(([id]) => {
      if (id === "helena-west-helena-ar") return false;
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    })
    .map(([id, h]) => ({
      id,
      name: h.name,
      state: h.state,
      county: h.county,
      lat: h.lat,
      lon: h.lon,
      wfo: h.wfo,
      asos_station: h.asos,
      in_arkansas: h.in_arkansas,
      region: h.region,
    }));
  return jsonResp({ default_id: "beebe-ar", locations });
}

function buildEdgeRadarMetaFailover(): Response {
  const now = Date.now();
  const offsets = [45, 40, 35, 30, 25, 20, 15, 10, 5, 0];
  const mosaic_frames = offsets.map((mins) => ({
    label: mins === 0 ? "Now" : `-${mins}m`,
    layer: mins === 0 ? "nexrad-n0q-900913" : `nexrad-n0q-900913-m${String(mins).padStart(2, "0")}m`,
    scan_time: new Date(now - mins * 60_000).toISOString(),
  }));
  return jsonResp({
    sites: [
      { id: "MOSAIC", name: "Regional NEXRAD Mosaic (Edge Failover)", region: "AR + 50mi", lat: 34.8, lon: -92.18 },
    ],
    products: [
      {
        id: "reflectivity",
        label: "Base Reflectivity (Regional Mosaic)",
        short_label: "Reflectivity",
        unit: "dBZ",
        description: "Live NOAA/IEM NEXRAD Mosaic served directly during home origin failover.",
        legend: [
          ["20", "#00ecde"],
          ["30", "#00e600"],
          ["45", "#ffff00"],
          ["55", "#ff0000"],
          ["65+", "#ff00ff"],
        ],
      },
    ],
    mosaic_frames,
    mosaic_tile_template: "https://mesonet.agron.iastate.edu/cache/tile.py/1.0.0/{layer}/{z}/{x}/{y}.png",
  });
}

async function buildEdgeDomainGeoFailover(url: URL, env: Env): Promise<Response> {
  // Serve bundled static Arkansas 75-county + 50-mile buffer GeoJSON directly from Cloudflare Assets!
  if (env.ASSETS) {
    try {
      const staticResp = await env.ASSETS.fetch(new Request(`${url.origin}/data/domain-geojson.json`, { method: "GET" }));
      if (staticResp.ok) {
        const hdrs = new Headers({
          "Content-Type": "application/json",
          "Cache-Control": "public, max-age=3600",
          "X-Heeler-Origin": "cloudflare-edge-static-geojson",
          ...PUBLIC_GET_CORS_HEADERS,
        });
        applySecurityHeaders(hdrs, false);
        return new Response(staticResp.body, { status: 200, headers: hdrs });
      }
    } catch {
      // fall through to minimal bbox
    }
  }
  return jsonResp({
    domain: {
      type: "FeatureCollection",
      features: [
        {
          type: "Feature",
          properties: { name: "Arkansas + 50-Mile Buffer" },
          geometry: {
            type: "Polygon",
            coordinates: [[[-95.52, 32.29], [-88.79, 32.29], [-88.79, 37.21], [-95.52, 37.21], [-95.52, 32.29]]],
          },
        },
      ],
    },
    ar_counties: { type: "FeatureCollection", features: [] },
    us_states: { type: "FeatureCollection", features: [] },
  });
}

function buildEdgeAboutFailover(): Response {
  return jsonResp({
    project_name: "Heeler Weather Network",
    domain_description:
      "Independent AI-calibrated probabilistic forecasting for Arkansas + 50-mile buffer. Currently operating in automatic Cloudflare Edge NWS Failover mode while the primary weather desk reconnects.",
    ollama_online: false,
    active_models: [],
    failover_ready: true,
    archived_forecasts: 0,
    donation_url: "https://www.paypal.com/donate/?hosted_button_id=W68MUXQBX9PRC",
    disclaimer:
      "Currently serving live National Weather Service (api.weather.gov) failover guidance directly from Cloudflare's edge. For life-safety decisions, always follow official NWS warnings.",
    data_sources: [
      "NOAA / National Weather Service (api.weather.gov — Cloudflare Edge Failover)",
      "NOAA / Iowa Environmental Mesonet (NEXRAD Regional Mosaic Radar)",
    ],
    verification: null,
  });
}

function jsonResp(
  data: unknown,
  status = 200,
  cors: Record<string, string> = PUBLIC_GET_CORS_HEADERS
): Response {
  const hdrs = new Headers({
    "Content-Type": "application/json",
    "Cache-Control": "no-cache, no-store, must-revalidate",
    "X-Heeler-Origin": "cloudflare-edge-nws-failover",
    ...cors,
  });
  applySecurityHeaders(hdrs, false);
  return new Response(JSON.stringify(data), {
    status,
    headers: hdrs,
  });
}
