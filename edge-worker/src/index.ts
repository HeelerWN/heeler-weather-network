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
  ASSETS?: { fetch(input: Request | string): Promise<Response> };
}

interface SeoRouteMeta {
  title: string;
  description: string;
  canonical: string;
  h1: string;
  intro: string;
  jsonLd: Record<string, unknown>;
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

function escapeHtml(input: string): string {
  return input
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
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
  lat?: number;
  lon?: number;
} | null {
  const slug = rawSlug.trim().toLowerCase();
  if (!slug || slug.length > 72 || !/^[a-z0-9-]+$/.test(slug)) return null;
  if (Object.hasOwn(HUB_COORDS, slug)) {
    const hub = HUB_COORDS[slug];
    return {
      slug,
      city: hub.name,
      stateCode: "AR",
      stateName: "Arkansas",
      county: hub.county,
      lat: hub.lat,
      lon: hub.lon,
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

function resolveSeoMetadata(url: URL): SeoRouteMeta {
  const path = url.pathname.replace(/\/+$/, "") || "/";
  const tabParam = (url.searchParams.get("tab") || "").trim().toLowerCase();
  const locParam = (url.searchParams.get("loc") || "").trim().toLowerCase();

  const websiteGraph: Record<string, unknown>[] = [
    {
      "@type": "WebSite",
      "@id": `${SITE_ORIGIN}/#website`,
      url: `${SITE_ORIGIN}/`,
      name: "Heeler Weather Network",
      description:
        "Independent 100% free & zero-tracker AI-calibrated probabilistic weather forecasting for Arkansas and the 50-mile border buffer.",
      inLanguage: "en-US",
    },
    {
      "@type": "Organization",
      "@id": `${SITE_ORIGIN}/#organization`,
      name: "Heeler Weather Network",
      url: `${SITE_ORIGIN}/`,
      logo: `${SITE_ORIGIN}/icon-512.png`,
      description:
        "Independent open-data Arkansas weather intelligence powered by local FOSS meteorological AI, multi-center ensembles, NEXRAD Level II dual radar, and GOES-19 satellite.",
    },
  ];

  // Clean city weather pages: /weather/<slug> or legacy /?loc=<slug> (when no explicit non-home tab)
  let weatherSlug: string | null = null;
  if (path.startsWith("/weather/")) {
    try {
      weatherSlug = decodeURIComponent(path.slice("/weather/".length)).split("/")[0] || null;
    } catch {
      weatherSlug = null;
    }
  } else if (path === "/" && locParam && (!tabParam || tabParam === "home")) {
    weatherSlug = locParam;
  }

  if (weatherSlug) {
    const place = parseWeatherSlug(weatherSlug);
    if (place) {
      const placeLabel = `${place.city}, ${place.stateCode}`;
      const countyNote = place.county ? ` (${place.county} County)` : "";
      const canonical = `${SITE_ORIGIN}/weather/${place.slug}`;
      const title = `${placeLabel} Weather Forecast, Radar & Alerts — Heeler Weather Network`;
      const description = `Live AI-calibrated probabilistic weather forecast for ${placeLabel}${countyNote}: hour-by-hour & 7-day forecast, NEXRAD Level II dual radar, GOES-19 satellite & lightning, severe weather risk, and free NWS county alerts.`;
      const h1 = `${placeLabel} Weather Forecast & Live Radar`;
      const intro = `Live probabilistic weather forecast for ${placeLabel}${countyNote} powered by Heeler Weather Network: 8-model multi-center ensembles, local AI bias calibration, live NEXRAD Level II dual radar, time-synced GOES-19 satellite and GLM lightning, and zero-tracker severe weather alerts.`;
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
      return {
        title,
        description,
        canonical,
        h1,
        intro,
        jsonLd: {
          "@context": "https://schema.org",
          "@graph": [
            ...websiteGraph,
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

  // Feature tab routes (clean paths + legacy ?tab= query fallback)
  let routeKey = path;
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
  if (routeKey === "/santa-tracker") routeKey = "/santa";

  const staticRoutes: Record<
    string,
    { title: string; description: string; h1: string; intro: string }
  > = {
    "/precip": {
      title: "Arkansas Precipitation & QPF Forecast — Heeler Weather Network",
      description:
        "Multi-model Arkansas rainfall, winter precipitation, and WPC Excessive Rainfall Outlook (ERO) with 8-model QPF consensus, radar accumulation, and probabilistic rain timing.",
      h1: "Arkansas Precipitation, Rainfall & QPF Forecast",
      intro:
        "Hourly and multi-day Arkansas precipitation probabilities, quantitative precipitation forecasts (QPF), WPC Excessive Rainfall Outlooks, and multi-model rain/snow spread across all 75 Arkansas counties.",
    },
    "/severe": {
      title: "Arkansas Severe Weather Outlook (Days 1–8) — Heeler Weather Network",
      description:
        "Live Arkansas severe weather probabilities for Days 1–3 and extended Days 4–8: independent Heeler 3-center ensemble compared side-by-side with official NOAA SPC outlooks, tornado, hail & wind probabilities, and live Mesoscale Discussions.",
      h1: "Arkansas Severe Weather Probabilistic Outlook — Days 1–8",
      intro:
        "Independent 0%–90% Arkansas severe thunderstorm, tornado, hail, and damaging wind probabilities from our 3-center ensemble compared directly alongside official NOAA SPC Day 1–3 & Day 4–8 outlooks, 3 km REFS supercell rotation swaths, and live Mesoscale Discussions.",
    },
    "/long-range": {
      title: "Arkansas Long-Range & Seasonal Forecast (6–10d, 8–14d, 1-Month & 3-Month) — Heeler Weather Network",
      description:
        "Arkansas 6–10 day and 8–14 day 203-member ensemble outlooks, 1-month (ECMWF EC46 + SEAS5), and 3-month seasonal temperature & precipitation forecasts compared side-by-side with official NOAA CPC outlooks and live Pacific ENSO.",
      h1: "Arkansas Long-Range & Seasonal Weather Outlook (6–10d, 8–14d, 1-Month & 3-Month)",
      intro:
        "NOAA CPC-matched Arkansas outlooks comparing Heeler's 203-member 6–10 Day and 8–14 Day ensembles, 51-member ECMWF EC46 1-Month and SEAS5 3-Month climate ensembles directly side-by-side against Official NOAA CPC outlooks and live ENSO climate drivers.",
    },
    "/drought": {
      title: "Arkansas Drought Monitor & Soil Moisture — Heeler Weather Network",
      description:
        "Current U.S. Drought Monitor conditions across all 75 Arkansas counties, precipitation departures, river stage context, and long-range drought relief probabilities.",
      h1: "Arkansas Drought Monitor & Precipitation Departure",
      intro:
        "County-by-county Arkansas drought severity classifications, rainfall deficits, soil moisture trends, and multi-week precipitation outlook from open federal meteorological archives.",
    },
    "/wildfire": {
      title: "Arkansas Wildfire Risk, Fire Weather & Smoke — Heeler Weather Network",
      description:
        "Live Arkansas fire weather outlooks, SPC critical fire zones, wind and relative humidity risk, AirNow smoke/AQI alerts, and prescribed burn awareness across Arkansas.",
      h1: "Arkansas Wildfire Risk, Fire Weather & Smoke Outlook",
      intro:
        "Real-time Arkansas wildfire danger tracking combining NOAA SPC Fire Weather outlooks, surface wind and humidity forecasts, live Air Quality Index (AQI) smoke monitors, and active Red Flag Warnings.",
    },
    "/space-weather": {
      title: "Arkansas Space Weather, Aurora, Meteor Showers & Moon Phases — Heeler Weather Network",
      description:
        "Plain-English Arkansas space weather & aurora outlook (live NOAA SWPC Kp, G/R/S scales, GOES-19 SUVI sun photos), interactive Arkansas star dome, 7-day Moon phase & moonrise/moonset calendar, and 13-shower meteor forecast with best Central Time viewing windows.",
      h1: "Arkansas Space Weather, Aurora, Meteor Showers & Night Sky Guide",
      intro:
        "Live NOAA Space Weather Prediction Center geomagnetic storm (G), radio blackout (R), and radiation storm (S) scales translated into plain-English Arkansas impacts — plus tonight's interactive Arkansas star dome, visible constellations, 7-day Moon phase calendar, and Arkansas meteor shower forecast with optimal Central Time viewing windows.",
    },
    "/about": {
      title: "About Heeler Weather Network — Open-Data Arkansas AI Weather",
      description:
        "Learn how Heeler Weather Network delivers 100% free, zero-tracker, open-data Arkansas weather forecasts using local FOSS AI models, NEXRAD Level II radar, GOES-19 satellite, and Cloudflare edge failover.",
      h1: "About Heeler Weather Network",
      intro:
        "Heeler Weather Network is an independent, 100% free and zero-tracker weather platform for Arkansas built on open NOAA/NWS/ECMWF/NEXRAD/GOES-19 data and locally hosted open-weights meteorological AI.",
    },
    "/learn": {
      title: "Learn Arkansas Meteorology & Forecasting FAQ — Heeler Weather Network",
      description:
        "Plain-English guide to reading NEXRAD dual-pol radar, GOES-19 satellite, severe storm CAPE/shear ingredients, multi-model ensembles, and AI probabilistic weather calibration in Arkansas.",
      h1: "Learn Arkansas Meteorology, Radar & AI Forecasting",
      intro:
        "Educational guides and frequently asked questions covering NEXRAD reflectivity and velocity tilts, GOES-19 infrared/visible satellite, severe weather ingredients, ensemble snow probabilities, and open-data AI calibration.",
    },
    "/feedback": {
      title: "Feedback & Bug Reports — Heeler Weather Network",
      description:
        "Share forecast verification observations, feature requests, or bug reports directly with Heeler Weather Network for Arkansas weather coverage.",
      h1: "Heeler Weather Network Feedback & Forecast Reports",
      intro:
        "Submit ground-truth weather reports, forecast accuracy feedback, or site suggestions to help continuously improve Arkansas forecasting on Heeler Weather Network.",
    },
    "/santa": {
      title: "Worldwide Santa Tracker (Dec 23–26) — Heeler Weather Network",
      description:
        "Track Santa live around the entire world on Christmas Eve with Heeler Weather Network's NORAD-style global flight map, live presents counter, Arkansas arrival countdown, and sleigh flight weather.",
      h1: "Heeler Weather Worldwide Santa Tracker",
      intro:
        "Follow Santa's worldwide Christmas Eve flight across every continent and time zone — complete with live presents delivered, Arkansas arrival countdown, and live Arkansas weather conditions.",
    },
  };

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
                  text: "Heeler Weather Network blends 8 open numerical weather prediction models (including HRRR, NAM, GFS, ECMWF, GEM, and NBM) with live NOAA/NWS observations, GOES-19 satellite data, and local open-weights meteorological AI calibration to output probabilistic forecasts for all 75 Arkansas counties plus a 50-mile border buffer.",
                },
              },
              {
                "@type": "Question",
                name: "What radar and satellite data are shown on the live map?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "The live radar combines raw NEXRAD Level II dual-polarization sweeps (Reflectivity, Velocity, SRV, Correlation Coefficient, ZDR, and Spectrum Width) from Arkansas-covering sites (KLZK, KSRX, KNQA, KSHV, KSGF) with time-synced GOES-19 infrared, fog, and 0.5 km visible satellite frames plus GLM lightning strikes.",
                },
              },
              {
                "@type": "Question",
                name: "How do the Days 4–8 severe outlook and Days 8–14 snow potential work?",
                acceptedAnswer: {
                  "@type": "Answer",
                  text: "Extended severe outlooks (Days 4–8) pair official NOAA Storm Prediction Center Day 4–8 contours with a 3-center global consensus (ECMWF IFS, NOAA GFS, and Canadian GEM), while Days 8–14 snow potential tracks multi-member winter ensemble odds and North vs. South Arkansas spread with clear uncertainty badges.",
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

  // Homepage default
  const title = "Heeler Weather Network — Arkansas AI Probabilistic Weather";
  const description =
    "Independent 100% free & zero-tracker AI-calibrated probabilistic weather forecasting for Arkansas + 50-mile border buffer: live NEXRAD Level II dual radar, time-synced GOES-19 satellite & GLM lightning, 8-model ensembles, Days 4–8 severe & Days 8–14 snow outlooks, and free county severe alerts.";
  return {
    title,
    description,
    canonical: `${SITE_ORIGIN}/`,
    h1: "Heeler Weather Network — Arkansas AI Probabilistic Weather",
    intro:
      "Independent 100% free and zero-tracker AI-calibrated probabilistic weather forecasting for all 75 Arkansas counties plus a 50-mile border buffer: live NEXRAD Level II dual radar, time-synced GOES-19 satellite and GLM lightning, 8-model ensembles, Days 1–8 severe outlooks, Days 8–14 winter snow probabilities, and free county severe alerts.",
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

async function serveSeoHtml(request: Request, url: URL, env: Env): Promise<Response> {
  if (!env.ASSETS) {
    return new Response("Not Found", { status: 404 });
  }
  // Hide /santa completely outside December 23–26 (Central Time) every year
  const cleanPath = url.pathname.replace(/\/+$/, "").toLowerCase() || "/";
  const tabParam = (url.searchParams.get("tab") || "").trim().toLowerCase();
  if ((cleanPath === "/santa" || cleanPath === "/santa-tracker" || tabParam === "santa") && !isSantaSeasonNow()) {
    return Response.redirect(`${SITE_ORIGIN}/`, 302);
  }
  // Never rewrite static asset files (JS, CSS, images, XML, TXT, manifests)
  const lastSeg = url.pathname.split("/").pop() || "";
  if (lastSeg.includes(".") || (request.method !== "GET" && request.method !== "HEAD")) {
    return env.ASSETS.fetch(request);
  }

  let assetResp = await env.ASSETS.fetch(new Request(`${url.origin}/`, { method: "GET" }));
  if (assetResp.status >= 300 && assetResp.status < 400) {
    const loc = assetResp.headers.get("location");
    if (loc) {
      assetResp = await env.ASSETS.fetch(
        new Request(new URL(loc, url.origin).toString(), { method: "GET" })
      );
    }
  }
  if (!assetResp.ok) {
    return env.ASSETS.fetch(request);
  }
  const ctype = assetResp.headers.get("content-type") || "";
  if (!ctype.toLowerCase().includes("text/html")) {
    return assetResp;
  }

  const rawHtml = await assetResp.text();
  const meta = resolveSeoMetadata(url);
  const rewritten = injectSeoIntoHtml(rawHtml, meta);
  const headers = new Headers(assetResp.headers);
  headers.set("Content-Type", "text/html; charset=utf-8");
  headers.set("Cache-Control", "no-cache, no-store, must-revalidate");
  headers.set("X-Heeler-SEO", "edge-ssr-meta");
  applySecurityHeaders(headers, true);
  headers.delete("Content-Length");
  headers.delete("ETag");

  return new Response(request.method === "HEAD" ? null : rewritten, {
    status: 200,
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
  "img-src 'self' data: blob: https://*.tile.openstreetmap.org https://tile.openstreetmap.org https://*.basemaps.cartocdn.com https://mesonet.agron.iastate.edu https://services.swpc.noaa.gov https://mapservices.weather.noaa.gov https://www.cpc.ncep.noaa.gov https://www.wpc.ncep.noaa.gov https://www.spc.noaa.gov https://droughtmonitor.unl.edu https://cdn.star.nesdis.noaa.gov; " +
  "connect-src 'self' https://heelerwn.com https://www.heelerwn.com https://nominatim.openstreetmap.org; " +
  "font-src 'self' data:; " +
  "worker-src 'self'; " +
  "manifest-src 'self'; " +
  "form-action 'self' https://www.paypal.com; " +
  "object-src 'none'; " +
  "base-uri 'self'; " +
  "frame-ancestors 'none'; " +
  "upgrade-insecure-requests";

function applySecurityHeaders(headers: Headers, isHtml: boolean): void {
  headers.set("Strict-Transport-Security", "max-age=31536000; includeSubDomains; preload");
  headers.set("X-Content-Type-Options", "nosniff");
  headers.set("X-Frame-Options", "DENY");
  headers.set("Referrer-Policy", "strict-origin-when-cross-origin");
  headers.set("Permissions-Policy", "geolocation=(self), camera=(), microphone=(), payment=(), usb=()");
  if (isHtml) {
    headers.set("Content-Security-Policy", EDGE_CSP);
  }
}

/** Normalize and percent-decode path safely so `/api/%61dmin/`, `/api//admin/`, `/api/Admin` cannot bypass guards. */
function normalizePathname(rawPathname: string): string {
  let decoded = rawPathname;
  try {
    decoded = decodeURIComponent(rawPathname);
  } catch {
    decoded = rawPathname;
  }
  return decoded.replace(/\/{2,}/g, "/");
}

/** Per-route query parameter allowlist to prevent cache-bypass query floods (`?fbclid=...`, `?rand=...`). */
const ALLOWED_QUERY_PARAMS: Record<string, string[]> = {
  "/api/home": ["location", "lat", "lon", "label", "county"],
  "/api/long-range": ["location", "lat", "lon", "label", "county"],
  "/api/long-range/seasonal": [],
  "/api/aqi": ["lat", "lon"],
  "/api/precip": ["timeframe", "precip_type"],
  "/api/severe": ["day"],
  "/api/ero": ["day"],
  "/api/wssi": ["day"],
  "/api/fire-weather": ["day"],
  "/api/radar/scans": ["site", "frames"],
  "/api/radar/sweep": ["site", "product", "tilt", "scan_key"],
  "/api/verification": ["days"],
  "/api/verification/storms": ["days"],
};

function buildCanonicalSearch(pathname: string, params: URLSearchParams): string {
  const allowed = Object.hasOwn(ALLOWED_QUERY_PARAMS, pathname)
    ? ALLOWED_QUERY_PARAMS[pathname]
    : null;
  const out = new URLSearchParams();
  if (allowed) {
    for (const k of allowed) {
      const v = params.get(k);
      if (v !== null && v.length <= 160) {
        out.set(k, v);
      }
    }
  }
  out.sort();
  const s = out.toString();
  return s ? `?${s}` : "";
}

// Isolate-level 20s circuit breaker so an origin outage doesn't stall every visitor for 26s
let originCircuitOpenUntil = 0;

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

function edgeCacheTtl(pathname: string, searchParams: URLSearchParams): number {
  if (pathname === "/api/locations" || pathname === "/api/domain-geojson") return 86400;
  if (pathname.startsWith("/api/radar/image/")) return 3600;
  if (pathname === "/api/radar/sweep") return searchParams.has("scan_key") ? 1800 : 180;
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
  if (pathname === "/api/long-range/seasonal") return 3600;
  if (pathname === "/api/ero" || pathname === "/api/wssi" || pathname === "/api/fire-weather") return 1800;
  if (pathname === "/api/drought" || pathname === "/api/wildfire") return 1800;
  if (pathname === "/api/space-weather") return 600;
  if (pathname === "/api/about" || pathname === "/api/verification" || pathname === "/api/verification/storms" || pathname === "/api/push/vapid-key") return 300;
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
    const url = new URL(request.url);
    const normPath = normalizePathname(url.pathname);
    const normPathLc = normPath.toLowerCase();
    const isRestrictedRoute =
      normPathLc === "/api/geo-hint" ||
      normPathLc === "/api/feedback" ||
      normPathLc === "/api/ping" ||
      normPathLc.startsWith("/api/push/subscribe") ||
      normPathLc.startsWith("/api/push/unsubscribe") ||
      normPathLc.startsWith("/api/push/test");

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeadersFor(request, isRestrictedRoute) });
    }

    // Dynamic Edge SEO metadata + semantic pre-JS H1 + JSON-LD for clean HTML routes
    if (!normPathLc.startsWith("/api/") && normPathLc !== "/api") {
      return serveSeoHtml(request, url, env);
    }

    // Reject unsupported HTTP methods on API routes
    if (request.method !== "GET" && request.method !== "HEAD" && request.method !== "POST") {
      return jsonResp({ error: "Method Not Allowed" }, 405, corsHeadersFor(request, true));
    }

    // Never expose localhost-only admin endpoints through the public Cloudflare edge
    if (normPathLc === "/api/admin" || normPathLc.startsWith("/api/admin/")) {
      return jsonResp({ error: "Forbidden" }, 403, corsHeadersFor(request, true));
    }

    // Privacy-safe rough location hint directly from Cloudflare Edge `request.cf`
    // (restricted to first-party origins so third-party sites cannot abuse it as a free GeoIP oracle)
    if (normPathLc === "/api/geo-hint") {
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
      const geoHdrs = new Headers({
        "Content-Type": "application/json",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        ...corsHeadersFor(request, true),
      });
      applySecurityHeaders(geoHdrs, false);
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
          headers: geoHdrs,
        }
      );
    }

    // Enforce 32 KB max POST body size before forwarding to origin
    let postBody: string | undefined;
    if (request.method === "POST") {
      const clHeader = Number(request.headers.get("Content-Length") || "0");
      if (Number.isFinite(clHeader) && clHeader > 32_768) {
        return jsonResp({ error: "Payload Too Large" }, 413, corsHeadersFor(request, true));
      }
      postBody = await request.text();
      if (postBody.length > 32_768) {
        return jsonResp({ error: "Payload Too Large" }, 413, corsHeadersFor(request, true));
      }
    }

    const activeCors = corsHeadersFor(request, isRestrictedRoute || request.method === "POST");
    const cache = (caches as unknown as { default: Cache }).default;
    const ttl = request.method === "GET" ? edgeCacheTtl(normPath, url.searchParams) : 0;
    const isStatic = isStaticEdgePath(normPath);
    const isManualRefresh =
      url.searchParams.has("live_refresh") || url.searchParams.has("force_refresh");
    // Allowlist query parameters per route so random tracking/spam params cannot bypass Edge cache
    const canonSearch = buildCanonicalSearch(normPath, url.searchParams);
    const cacheKey = new Request(`${url.origin}${normPath}${canonSearch}`, { method: "GET" });

    // 0. Check Cloudflare Edge Cache first (absorbs viral storm-day traffic!)
    if (ttl > 0 && !isManualRefresh) {
      const hit = await cache.match(cacheKey);
      if (hit) {
        const hdrs = new Headers(hit.headers);
        Object.entries(activeCors).forEach(([k, v]) => hdrs.set(k, v));
        applySecurityHeaders(hdrs, false);
        hdrs.set("X-Heeler-Edge-Cache", "HIT");
        if (!isStatic) {
          hdrs.set("Cache-Control", "no-cache, no-store, must-revalidate");
        }
        return new Response(hit.body, { status: hit.status, headers: hdrs });
      }
    }

    // 1. Try Primary Home Rust + Local FOSS AI Origin via Cloudflare Tunnel (guarded by 20s circuit breaker)
    const timeoutMs = Number(env.ORIGIN_TIMEOUT_MS || "26000");
    if (Date.now() >= originCircuitOpenUntil) {
      try {
        const originUrl = `${env.ORIGIN_API_URL.replace(/\/$/, "")}${normPath}${canonSearch}`;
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
            body: postBody,
            signal: controller.signal,
          });
        } finally {
          clearTimeout(timer);
        }

        // Pass through all 2xx/3xx/4xx responses from healthy origin (only failover on 5xx or network failure!)
        if (originResp.status < 500) {
          const clientHeaders = new Headers(originResp.headers);
          Object.entries(activeCors).forEach(([k, v]) => clientHeaders.set(k, v));
          applySecurityHeaders(clientHeaders, false);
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
        // 5xx from origin -> open circuit briefly for 20s so failover stays instant
        originCircuitOpenUntil = Date.now() + 20_000;
      } catch {
        originCircuitOpenUntil = Date.now() + 20_000;
      }
    }

    // 2. Automatic Cloudflare Edge NWS Failover (briefly cached 60-300s to protect NWS from rate-limiting during outages)
    if (normPath === "/api/ping") {
      return new Response(null, { status: 204, headers: activeCors });
    }
    const cacheFailover = async (failResp: Response, failTtl: number): Promise<Response> => {
      if (failResp.ok && failTtl > 0 && request.method === "GET") {
        const bodyBytes = await failResp.arrayBuffer();
        const edgeHdrs = new Headers(failResp.headers);
        edgeHdrs.set("Cache-Control", `public, s-maxage=${failTtl}, max-age=${failTtl}`);
        ctx.waitUntil(
          cache.put(cacheKey, new Response(bodyBytes.slice(0), { status: failResp.status, headers: edgeHdrs }))
        );
        return new Response(bodyBytes, { status: failResp.status, headers: failResp.headers });
      }
      return failResp;
    };

    if (normPath === "/api/home") {
      return cacheFailover(await buildEdgeNwsHomeFailover(url, env), 120);
    }
    if (normPath === "/api/alerts") {
      return cacheFailover(await buildEdgeAlertsFailover(env), 60);
    }
    if (normPath === "/api/locations") {
      return cacheFailover(buildEdgeLocationsFailover(), 300);
    }
    if (normPath === "/api/radar/meta") {
      return cacheFailover(buildEdgeRadarMetaFailover(), 60);
    }
    if (normPath === "/api/domain-geojson") {
      return cacheFailover(buildEdgeDomainGeoFailover(), 300);
    }
    if (normPath === "/api/about") {
      return cacheFailover(buildEdgeAboutFailover(), 300);
    }
    if (normPath === "/api/health") {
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
  const hub = Object.hasOwn(HUB_COORDS, locId) ? HUB_COORDS[locId] : HUB_COORDS["beebe-ar"];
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
  const cityName = labelParam || ptData?.properties?.relativeLocation?.properties?.city || nearestHub.name;
  const countyName = countyParam || nearestHub.county;
  const stateCode = ptData?.properties?.relativeLocation?.properties?.state || "AR";
  const wfo = ptData?.properties?.gridId || nearestHub.wfo;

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
      asos_station: nearestHub.asos,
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
      observation_station: nearestHub.asos,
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
