/**
 * Heeler Weather Network — Cloudflare Edge Caching & Redundant NWS Failover Worker
 *
 * 1. Primary Path: Proxies requests to your home Fedora 45 Rust + Local FOSS Ollama origin
 *    (via Cloudflare Tunnel) with route-aware Cloudflare Edge Caching so viral severe-weather
 *    traffic never overwhelms your home internet connection.
 * 2. Automatic Edge Failover Path: If your home workstation loses power, internet, or Ollama
 *    stalls, this Worker seamlessly fails over at Cloudflare's edge directly to official
 *    NOAA/NWS (api.weather.gov) with full location resolution, hourly/7-day forecasts, and
 *    storm-based GeoJSON warning polygons so Heeler Weather Network NEVER goes dark.
 */

export interface Env {
  ORIGIN_API_URL: string;
  ORIGIN_TIMEOUT_MS: string;
  NWS_USER_AGENT: string;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
};

const HUB_COORDS: Record<string, { name: string; county: string; lat: number; lon: number; wfo: string; asos: string }> = {
  "beebe-ar": { name: "Beebe", county: "White", lat: 35.0726, lon: -91.8915, wfo: "LZK", asos: "KSRC" },
  "little-rock-ar": { name: "Little Rock", county: "Pulaski", lat: 34.7465, lon: -92.2896, wfo: "LZK", asos: "KLIT" },
  "fayetteville-ar": { name: "Fayetteville", county: "Washington", lat: 36.0626, lon: -94.1574, wfo: "TSA", asos: "KXNA" },
  "fort-smith-ar": { name: "Fort Smith", county: "Sebastian", lat: 35.3859, lon: -94.3985, wfo: "TSA", asos: "KFSM" },
  "jonesboro-ar": { name: "Jonesboro", county: "Craighead", lat: 35.8423, lon: -90.7043, wfo: "MEG", asos: "KJBR" },
  "hot-springs-ar": { name: "Hot Springs", county: "Garland", lat: 34.5037, lon: -93.0552, wfo: "LZK", asos: "KHOT" },
  "pine-bluff-ar": { name: "Pine Bluff", county: "Jefferson", lat: 34.2284, lon: -92.0032, wfo: "LZK", asos: "KPBF" },
  "texarkana-ar": { name: "Texarkana", county: "Miller", lat: 33.4418, lon: -94.0377, wfo: "SHV", asos: "KTXK" },
  "el-dorado-ar": { name: "El Dorado", county: "Union", lat: 33.2076, lon: -92.6663, wfo: "SHV", asos: "KELD" },
  "harrison-ar": { name: "Harrison", county: "Boone", lat: 36.2298, lon: -93.1077, wfo: "LZK", asos: "KHRO" },
  "conway-ar": { name: "Conway", county: "Faulkner", lat: 35.0887, lon: -92.4421, wfo: "LZK", asos: "KCXW" },
  "bentonville-ar": { name: "Bentonville", county: "Benton", lat: 36.3729, lon: -94.2088, wfo: "TSA", asos: "KXNA" },
  "russellville-ar": { name: "Russellville", county: "Pope", lat: 35.2784, lon: -93.1338, wfo: "LZK", asos: "KRUE" },
  "searcy-ar": { name: "Searcy", county: "White", lat: 35.2506, lon: -91.7363, wfo: "LZK", asos: "KSRC" },
};

function edgeCacheTtl(url: URL): number {
  const pathname = url.pathname;
  if (pathname === "/api/locations" || pathname === "/api/domain-geojson") return 86400;
  if (pathname.startsWith("/api/radar/image/")) return 3600;
  if (pathname === "/api/radar/sweep") return url.searchParams.has("scan_key") ? 1800 : 180;
  if (pathname === "/api/radar/meta") return 60;
  if (pathname === "/api/radar/scans") return 90;
  if (pathname === "/api/radar/nowcast") return 300;
  if (pathname === "/api/goes") return 120;
  if (pathname === "/api/alerts") return 90;
  if (pathname === "/api/storm-reports") return 180;
  if (pathname === "/api/rivers") return 900;
  if (pathname === "/api/aqi") return 1800;
  if (pathname === "/api/home") return 180;
  if (pathname === "/api/precip" || pathname === "/api/severe" || pathname === "/api/severe/extended" || pathname === "/api/refs") return 900;
  if (pathname === "/api/long-range") return 1800;
  if (pathname === "/api/ero" || pathname === "/api/wssi" || pathname === "/api/fire-weather") return 1800;
  if (pathname === "/api/drought" || pathname === "/api/wildfire") return 1800;
  if (pathname === "/api/about" || pathname === "/api/verification" || pathname === "/api/push/vapid-key") return 300;
  if (pathname === "/api/snapshot") return 60;
  return 0;
}

function isStaticEdgePath(pathname: string): boolean {
  return (
    pathname === "/api/locations" ||
    pathname === "/api/domain-geojson" ||
    pathname.startsWith("/api/radar/image/")
  );
}

function sanitizeLabel(raw: string | null): string {
  return (raw || "")
    .replace(/[<>"'`\x00-\x1f\x7f]/g, "")
    .trim()
    .slice(0, 60);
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

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);

    // Never expose localhost-only admin endpoints through the public Cloudflare edge
    if (url.pathname.startsWith("/api/admin/")) {
      return jsonResp({ error: "Forbidden" }, 403);
    }

    // Privacy-safe rough location hint directly from Cloudflare Edge `request.cf`
    // (zero IP logging, zero cookies, zero third-party GeoIP, never cached across visitors)
    if (url.pathname === "/api/geo-hint") {
      const cf = (request as unknown as { cf?: Record<string, unknown> }).cf || {};
      const lat = Number(cf.latitude);
      const lon = Number(cf.longitude);
      const inDomain =
        Number.isFinite(lat) &&
        Number.isFinite(lon) &&
        lat >= 32.29 &&
        lat <= 37.21 &&
        lon >= -95.52 &&
        lon <= -88.79;
      return new Response(
        JSON.stringify(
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
        {
          status: 200,
          headers: {
            "Content-Type": "application/json",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            ...CORS_HEADERS,
          },
        }
      );
    }

    const cache = (caches as unknown as { default: Cache }).default;
    const ttl = request.method === "GET" ? edgeCacheTtl(url) : 0;
    const isStatic = isStaticEdgePath(url.pathname);
    const isManualRefresh =
      url.searchParams.has("live_refresh") || url.searchParams.has("force_refresh");
    // Canonicalize cache key by stripping transient cache-bust params & sorting remaining query keys
    const canonParams = new URLSearchParams(url.search);
    canonParams.delete("live_refresh");
    canonParams.delete("force_refresh");
    canonParams.delete("simulate_ai_down");
    canonParams.delete("_t");
    canonParams.sort();
    const canonSearch = canonParams.toString() ? `?${canonParams.toString()}` : "";
    const cacheKey = new Request(`${url.origin}${url.pathname}${canonSearch}`, { method: "GET" });

    // 0. Check Cloudflare Edge Cache first (absorbs viral storm-day traffic!)
    if (ttl > 0 && !isManualRefresh) {
      const hit = await cache.match(cacheKey);
      if (hit) {
        const hdrs = new Headers(hit.headers);
        hdrs.set("X-Heeler-Edge-Cache", "HIT");
        // Never allow Cloudflare's 4-hour default Browser Cache TTL (14400s) to hold stale
        // live temps, alerts, or NEXRAD radar scans in a visitor's phone/desktop disk cache!
        if (!isStatic) {
          hdrs.set("Cache-Control", "no-cache, no-store, must-revalidate");
        }
        return new Response(hit.body, { status: hit.status, headers: hdrs });
      }
    }

    // 1. Try Primary Home Rust + Local FOSS AI Origin via Cloudflare Tunnel
    const timeoutMs = Number(env.ORIGIN_TIMEOUT_MS || "26000");
    try {
      // Strip cache-bust and admin-only bypass params before forwarding to Rust origin
      const fwdSearch = canonSearch;
      const originUrl = `${env.ORIGIN_API_URL.replace(/\/$/, "")}${url.pathname}${fwdSearch}`;
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      const reqHeaders: Record<string, string> = {
        Accept: request.headers.get("Accept") || "*/*",
      };
      const ct = request.headers.get("Content-Type");
      if (ct) reqHeaders["Content-Type"] = ct;
      const cfIp = request.headers.get("CF-Connecting-IP");
      if (cfIp) reqHeaders["CF-Connecting-IP"] = cfIp;

      let originResp: Response;
      try {
        originResp = await fetch(originUrl, {
          method: request.method,
          headers: reqHeaders,
          body: request.method === "POST" ? await request.text() : undefined,
          signal: controller.signal,
        });
      } finally {
        clearTimeout(timer);
      }

      // Pass through all 2xx/3xx/4xx responses from healthy origin (only failover on 5xx or network failure!)
      if (originResp.status < 500) {
        const clientHeaders = new Headers(originResp.headers);
        Object.entries(CORS_HEADERS).forEach(([k, v]) => clientHeaders.set(k, v));
        clientHeaders.set("X-Heeler-Origin", "home-rust-ai");
        clientHeaders.set("X-Heeler-Edge-Cache", isManualRefresh ? "BYPASS" : "MISS");

        const isNullBody = [101, 204, 205, 304].includes(originResp.status);
        if (isNullBody) {
          clientHeaders.set("Cache-Control", "no-cache, no-store, must-revalidate");
          return new Response(null, { status: originResp.status, headers: clientHeaders });
        }

        const bodyBytes = await originResp.arrayBuffer();
        if (originResp.ok && isStatic && !isManualRefresh) {
          clientHeaders.set("Cache-Control", `public, max-age=${ttl}`);
        } else {
          clientHeaders.set("Cache-Control", "no-cache, no-store, must-revalidate");
        }

        if (originResp.ok && ttl > 0 && !isManualRefresh) {
          const edgeHeaders = new Headers(clientHeaders);
          edgeHeaders.set("Cache-Control", `public, s-maxage=${ttl}, max-age=${ttl}`);
          ctx.waitUntil(
            cache.put(
              cacheKey,
              new Response(bodyBytes.slice(0), { status: originResp.status, headers: edgeHeaders })
            )
          );
        }
        return new Response(bodyBytes, { status: originResp.status, headers: clientHeaders });
      }
    } catch {
      // Origin unreachable or timed out — fall through to live Cloudflare Edge NWS Failover
    }

    // 2. Automatic Cloudflare Edge NWS Failover (works even during home power/internet outage)
    if (url.pathname === "/api/ping") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }
    if (url.pathname === "/api/home") {
      return buildEdgeNwsHomeFailover(url, env);
    }
    if (url.pathname === "/api/alerts") {
      return buildEdgeAlertsFailover(env);
    }
    if (url.pathname === "/api/locations") {
      return buildEdgeLocationsFailover();
    }
    if (url.pathname === "/api/radar/meta") {
      return buildEdgeRadarMetaFailover();
    }
    if (url.pathname === "/api/domain-geojson") {
      return buildEdgeDomainGeoFailover();
    }
    if (url.pathname === "/api/about") {
      return buildEdgeAboutFailover();
    }
    if (url.pathname === "/api/health") {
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
      503
    );
  },
};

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
  if (lc.includes("freezing") || lc.includes("sleet") || lc.includes("ice")) return "ice";
  if (lc.includes("snow")) return "snow";
  if (lc.includes("rain") || lc.includes("shower")) return "rain";
  if (lc.includes("fog")) return "fog";
  if (lc.includes("cloudy") || lc.includes("overcast")) return "cloudy";
  if (lc.includes("partly")) return "partly-cloudy";
  return "clear";
}

async function buildEdgeAlertsFailover(env: Env): Promise<Response> {
  const ua = env.NWS_USER_AGENT || "HeelerWeatherNetwork-Edge/1.0";
  try {
    const res = await fetchWithTimeout(
      "https://api.weather.gov/alerts/active?area=AR,MO,TN,MS,LA,TX,OK",
      { headers: { "User-Agent": ua, Accept: "application/geo+json" } },
      9000
    );
    const data: any = res.ok ? await res.json() : { features: [] };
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

async function buildEdgeNwsHomeFailover(url: URL, env: Env): Promise<Response> {
  const locId = url.searchParams.get("location") || "beebe-ar";
  const hub = HUB_COORDS[locId] || HUB_COORDS["beebe-ar"];
  const hasLat = url.searchParams.has("lat") && url.searchParams.has("lon");
  const latParam = Number(url.searchParams.get("lat"));
  const lonParam = Number(url.searchParams.get("lon"));
  if (hasLat) {
    if (
      !Number.isFinite(latParam) ||
      !Number.isFinite(lonParam) ||
      latParam < 32.29 ||
      latParam > 37.21 ||
      lonParam < -95.52 ||
      lonParam > -88.79
    ) {
      return jsonResp({ error: "Coordinates outside Arkansas + 50-mile domain." }, 400);
    }
  }
  const hasCoords = hasLat && Number.isFinite(latParam) && Number.isFinite(lonParam);
  const lat = hasCoords ? latParam : hub.lat;
  const lon = hasCoords ? lonParam : hub.lon;
  const ua = env.NWS_USER_AGENT || "HeelerWeatherNetwork-Edge/1.0";

  let alertsData: any = { features: [] };
  let ptData: any = {};
  try {
    const [alertsRes, ptRes] = await Promise.all([
      fetchWithTimeout(
        "https://api.weather.gov/alerts/active?area=AR,MO,TN,MS,LA,TX,OK",
        { headers: { "User-Agent": ua, Accept: "application/geo+json" } },
        9000
      ),
      fetchWithTimeout(
        `https://api.weather.gov/points/${lat.toFixed(4)},${lon.toFixed(4)}`,
        { headers: { "User-Agent": ua, Accept: "application/geo+json" } },
        9000
      ),
    ]);
    if (alertsRes.ok) alertsData = await alertsRes.json();
    if (ptRes.ok) ptData = await ptRes.json();
  } catch {
    return jsonResp({ error: "NWS failover temporarily unreachable." }, 503);
  }

  const rawFcUrl = typeof ptData?.properties?.forecast === "string" ? ptData.properties.forecast : "";
  const rawHrUrl = typeof ptData?.properties?.forecastHourly === "string" ? ptData.properties.forecastHourly : "";
  const fcUrl = rawFcUrl.startsWith("https://api.weather.gov/") ? rawFcUrl : "";
  const hrUrl = rawHrUrl.startsWith("https://api.weather.gov/") ? rawHrUrl : "";

  const [fcData, hrData]: [any, any] = await Promise.all([
    fcUrl
      ? fetchWithTimeout(fcUrl, { headers: { "User-Agent": ua } }, 9000)
          .then((r) => (r.ok ? r.json() : {}))
          .catch(() => ({}))
      : Promise.resolve({}),
    hrUrl
      ? fetchWithTimeout(hrUrl, { headers: { "User-Agent": ua } }, 9000)
          .then((r) => (r.ok ? r.json() : {}))
          .catch(() => ({}))
      : Promise.resolve({}),
  ]);

  const periods: any[] = fcData?.properties?.periods || [];
  const hrPeriods: any[] = hrData?.properties?.periods || [];
  const first = periods[0] || {};
  const firstHr = hrPeriods[0] || first;

  const labelParam = sanitizeLabel(url.searchParams.get("label"));
  const countyParam = sanitizeLabel(url.searchParams.get("county"));
  const cityName = labelParam || ptData?.properties?.relativeLocation?.properties?.city || hub.name;
  const countyName = countyParam || hub.county;
  const stateCode = ptData?.properties?.relativeLocation?.properties?.state || "AR";
  const wfo = ptData?.properties?.gridId || hub.wfo;

  const hourly = hrPeriods.slice(0, 24).map((hp: any) => {
    const t = Number(hp.temperature ?? 60);
    const pop = Number(hp.probabilityOfPrecipitation?.value ?? 0);
    const rh = Number(hp.relativeHumidity?.value ?? 60);
    const shortFc = String(hp.shortForecast || "Fair");
    const windMph = parseInt(String(hp.windSpeed || "5"), 10) || 5;
    return {
      time_iso: hp.startTime || new Date().toISOString(),
      hour_label: hp.startTime ? new Date(hp.startTime).toLocaleTimeString("en-US", { hour: "numeric", timeZone: "America/Chicago" }) : "Now",
      temp_min_f: t - 1,
      temp_max_f: t + 1,
      precip_chance_pct: pop,
      precip_severity: pop >= 60 ? "Moderate" : pop >= 25 ? "Light" : "None",
      precip_type: shortFc.toLowerCase().includes("snow") ? "Snow" : pop >= 20 ? "Rain" : "None",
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

  const weekly: any[] = [];
  for (let i = 0; i < periods.length && weekly.length < 7; ) {
    const p1 = periods[i];
    const t1 = Number(p1.temperature ?? 60);
    const pop1 = Number(p1.probabilityOfPrecipitation?.value ?? 0);
    const isDay = Boolean(p1.isDaytime);
    let hi = t1;
    let lo = t1 - 12;
    let pop = pop1;
    if (isDay && i + 1 < periods.length) {
      const p2 = periods[i + 1];
      const t2 = Number(p2.temperature ?? t1 - 15);
      hi = Math.max(t1, t2);
      lo = Math.min(t1, t2);
      pop = Math.max(pop1, Number(p2.probabilityOfPrecipitation?.value ?? 0));
      i += 2;
    } else {
      hi = t1 + 10;
      lo = t1;
      i += 1;
    }
    const shortFc = String(p1.shortForecast || "Fair");
    weekly.push({
      date: String(p1.startTime || "").slice(0, 10) || new Date().toISOString().slice(0, 10),
      day_label: String(p1.name || "Today"),
      high_min_f: hi - 1,
      high_max_f: hi + 1,
      low_min_f: lo - 1,
      low_max_f: lo + 1,
      condition: shortFc,
      icon: condIcon(shortFc),
      precip_chance_pct: pop,
      precip_type: shortFc.toLowerCase().includes("snow") ? "Snow" : pop >= 20 ? "Rain" : "None",
      humidity_min_pct: 45,
      humidity_max_pct: 80,
      uv_index_max: null,
      sunrise: null,
      sunset: null,
      special_events: [],
      confidence_pct: 75,
    });
  }

  const today = weekly[0] || {
    date: new Date().toISOString().slice(0, 10),
    day_label: "Today",
    high_min_f: 60,
    high_max_f: 62,
    low_min_f: 42,
    low_max_f: 44,
    condition: String(first.shortForecast || "Fair"),
    icon: condIcon(String(first.shortForecast || "Fair")),
    precip_chance_pct: Number(first.probabilityOfPrecipitation?.value ?? 10),
    precip_type: "None",
    humidity_min_pct: 45,
    humidity_max_pct: 80,
    uv_index_max: null,
    sunrise: null,
    sunset: null,
    special_events: [],
    confidence_pct: 75,
  };

  const nowTemp = Number(firstHr.temperature ?? today.high_max_f);
  const nowWind = parseInt(String(firstHr.windSpeed || "5"), 10) || 5;
  const nowRh = Math.max(1, Math.min(100, Number(firstHr.relativeHumidity?.value ?? 60)));
  // Smooth zero-cliff NOAA Wind Chill / Heat Index & Magnus Dewpoint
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

  return jsonResp({
    location: {
      id: hasCoords ? `pt-${lat.toFixed(2)}-${lon.toFixed(2)}` : locId,
      name: cityName,
      state: stateCode,
      county: countyName,
      lat,
      lon,
      wfo,
      asos_station: hub.asos,
      in_arkansas: stateCode === "AR",
      region: "Cloudflare Edge Failover",
    },
    meta: {
      source_mode: "nws_failover",
      ai_active: false,
      ai_model: null,
      fallback_reason: "Home workstation offline — Cloudflare Edge failed over directly to live NWS.",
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
      wind_dir: String(firstHr.windDirection || "S"),
      condition: String(firstHr.shortForecast || today.condition),
      uv_index: 0,
      observation_station: hub.asos,
      observed_at: new Date().toISOString(),
    },
    today,
    hourly,
    weekly,
    severe_summary: {
      tornado_prob_pct: 0,
      tornado_intensity: 0,
      wind_prob_pct: 0,
      wind_intensity: 0,
      hail_prob_pct: 0,
      hail_intensity: 0,
      arrival_window: null,
      end_window: null,
      spc_category: "NONE",
      headline: "Cloudflare Edge NWS Failover — monitor official NWS warnings above.",
    },
    ai_briefing: {
      headline: `${cityName}, ${stateCode} — Official NWS Edge Failover`,
      summary: String(first.detailedForecast || "Live NWS guidance active while Heeler AI workstation reconnects."),
      model_reasoning: "Direct Cloudflare Edge Worker failover to official api.weather.gov.",
      special_events: [],
      confidence_note: "Official National Weather Service point guidance active.",
    },
    model_weights: [],
    on_this_day: null,
  });
}

function buildEdgeLocationsFailover(): Response {
  const locations = Object.entries(HUB_COORDS).map(([id, h]) => ({
    id,
    name: h.name,
    state: "AR",
    county: h.county,
    lat: h.lat,
    lon: h.lon,
    wfo: h.wfo,
    asos_station: h.asos,
    in_arkansas: true,
    region: "Arkansas",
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

function buildEdgeDomainGeoFailover(): Response {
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
      "Independent AI-calibrated probabilistic forecasting for Arkansas + 50-mile buffer. Currently operating in automatic Cloudflare Edge NWS Failover mode while the home AI workstation reconnects.",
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

function jsonResp(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-cache, no-store, must-revalidate",
      "X-Heeler-Origin": "cloudflare-edge-nws-failover",
      ...CORS_HEADERS,
    },
  });
}
