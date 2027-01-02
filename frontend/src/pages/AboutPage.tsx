import { useRef, useState } from 'react';
import {
  Cpu,
  Heart,
  ShieldCheck,
  Database,
  AlertTriangle,
  ExternalLink,
  Trophy,
  CheckCircle2,
  Clock,
  Monitor,
  BellRing,
  Download,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { MobileInstallAndPushCard } from '../components/MobileInstallAndPushCard';
import { safeExternalUrl } from '../utils/sanitize';
import { getApiBase, isTauriDesktop } from '../desktop';
import type { AboutResponse, ViewMode } from '../types';

interface Props {
  data: AboutResponse | null;
  viewMode: ViewMode;
  activeCounty: string;
  activeState?: string;
  locationLabel: string;
  ignoreTraffic?: boolean;
  onToggleIgnoreTraffic?: (next?: boolean) => void;
}

function fmtDeg(v?: number | null, signed = false): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  const prefix = signed && v > 0 ? '+' : '';
  return `${prefix}${v.toFixed(2)}°F`;
}

function fmtPct(v?: number | null): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return `${v.toFixed(1)}%`;
}

function fmtBrier(v?: number | null): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  return v.toFixed(3);
}

function fmtBss(v?: number | null): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  const pct = Math.round(v * 100);
  if (pct === 0) return '0%';
  return `${pct > 0 ? '+' : ''}${pct}%`;
}

function fmtDmTag(pVal?: number | null): string | null {
  if (pVal === null || pVal === undefined || Number.isNaN(pVal)) return null;
  if (pVal < 0.01) return 'p<0.01';
  if (pVal < 0.05) return 'p<0.05';
  return null;
}

export function AboutPage({
  data,
  viewMode,
  activeCounty,
  activeState,
  locationLabel,
  ignoreTraffic = false,
  onToggleIgnoreTraffic,
}: Props) {
  const isCompact = viewMode !== 'desktop';
  const [showTechDetails, setShowTechDetails] = useState(false);
  const logoTapsRef = useRef<number[]>([]);
  const [ownerNotice, setOwnerNotice] = useState<string | null>(null);

  const handleLogoTap = () => {
    if (!onToggleIgnoreTraffic) return;
    const now = Date.now();
    const recent = logoTapsRef.current.filter((t) => now - t <= 3000);
    recent.push(now);
    logoTapsRef.current = recent;
    if (recent.length >= 5) {
      logoTapsRef.current = [];
      const next = !ignoreTraffic;
      onToggleIgnoreTraffic(next);
      setOwnerNotice(
        next
          ? 'Owner Device Mode ON — this device will not ping as a view (Wi-Fi or cellular).'
          : 'Owner Device Mode OFF — this device will count normally again.'
      );
      window.setTimeout(() => setOwnerNotice(null), 6000);
    }
  };
  const DEFAULT_PAYPAL_URL = 'https://www.paypal.com/donate/?hosted_button_id=W68MUXQBX9PRC';
  const rawDonationUrl =
    safeExternalUrl(
      (import.meta.env.VITE_DONATION_URL as string | undefined) || data?.donation_url
    ) || DEFAULT_PAYPAL_URL;

  const isTrustedPaypal = (() => {
    try {
      const u = new URL(rawDonationUrl);
      const host = u.hostname.toLowerCase();
      return u.protocol === 'https:' && (host === 'paypal.com' || host.endsWith('.paypal.com'));
    } catch {
      return false;
    }
  })();
  const donationUrl = isTrustedPaypal ? rawDonationUrl : DEFAULT_PAYPAL_URL;

  const paypalButtonId = (() => {
    try {
      const u = new URL(donationUrl);
      return u.searchParams.get('hosted_button_id') || 'W68MUXQBX9PRC';
    } catch {
      return 'W68MUXQBX9PRC';
    }
  })();

  const ver = data?.verification ?? null;

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 sm:p-8 shadow-sm">
        <div className="flex items-center gap-4">
          <img
            src="/logo-heelerwn.png"
            alt="Heeler Weather Network official emblem"
            onClick={handleLogoTap}
            className="w-14 h-14 sm:w-16 sm:h-16 rounded-full object-cover ring-1 ring-slate-200 dark:ring-slate-700 shadow-sm shrink-0 select-none"
          />
          <div className="min-w-0">
            <p className="text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
              About the Project
            </p>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-slate-900 dark:text-white mt-0.5">
              Heeler Weather Network
            </h1>
          </div>
        </div>
        {(ignoreTraffic || ownerNotice) && (
          <div className="mt-3 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2 flex flex-wrap items-center justify-between gap-2 text-xs text-emerald-800 dark:text-emerald-200">
            <span className="font-semibold">
              {ownerNotice ?? 'Owner Device Mode Active — This device is excluded from view & traffic counts.'}
            </span>
            {ignoreTraffic && onToggleIgnoreTraffic && (
              <button
                type="button"
                onClick={() => {
                  onToggleIgnoreTraffic(false);
                  setOwnerNotice('Owner Device Mode OFF — this device will count normally again.');
                  window.setTimeout(() => setOwnerNotice(null), 5000);
                }}
                className="text-[11px] font-bold underline hover:opacity-80"
              >
                Re-enable counting
              </button>
            )}
          </div>
        )}
        <p className="text-sm text-slate-600 dark:text-slate-300 mt-3 leading-relaxed">
          {data?.domain_description ??
            'Independent local weather forecasting for the entire State of Arkansas and bordering communities — 100% free, ad-free, and built for everyday Arkansans.'}
        </p>
        <div className="mt-3 space-y-2.5 text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
          <p>
            Rather than repackaging single-source forecasts from ad-heavy weather portals, Heeler Weather Network is an
            independent, free &amp; ad-free Arkansas weather desk running on dedicated local hardware:
          </p>
          <ul className="list-disc pl-5 space-y-1.5 text-xs sm:text-sm">
            <li>
              <strong>Built for All 3,605 Arkansas Towns:</strong> Blends 10 major U.S., European, German (DWD), Canadian (ECCC) &amp; U.K.
              weather models plus a <strong>243-member 5-center Grand Ensemble</strong> down to a 2–3 km grid so every hometown—and any spot you tap on the map—gets local
              temperatures, calibrated point rainfall exceedance odds (CSGD), snow/ice guidance, physics-solved elevated bridge-deck vs. highway roadbed pavement temperatures (METRo), and early/most-likely/late arrival windows adjusted for Arkansas hills, valleys, and cold hollows.
            </li>
            <li>
              <strong>5-Minute Live Stations &amp; High-Detail Radar:</strong> Checks 160+ live Arkansas airport,
              highway &amp; quality-controlled citizen weather stations every 5 minutes, paired with live NEXRAD dual-pol
              radar (including automated Tornado Debris, QVP melting-layer bright-band descent, -10°C wet-bulb 3D ZDR columns &amp; lightning-jump tracking), 2-hour AI Future Radar with LINDA-P storm exceedance probabilities, GOES-19
              satellite with pre-radar convective initiation (CI), wildfire heat spots, 1 km flash-flood hydrology, and official river flood gauges.
            </li>
            <li>
              <strong>Severe, Long-Range &amp; Night Sky Guides:</strong> Shows Heeler&apos;s independent severe weather
              odds (on the same 0–5 Risk Level scale as the National Weather Service, plus ice-cyan hatched{' '}
              <strong>Heeler Sig</strong> stronger-storm zones) alongside Official NWS SPC &amp; CIG1–3 tiers, along with
              6–14 Day, Weeks 3–4, 1-Month, 3-Month, Wildfire, Flash Drought, Aurora, Moon Phase &amp; Meteor Shower guides.
            </li>
            <li>
              <strong>Plain-English Arkansas Briefings:</strong> Clear local summaries written specifically for Arkansas
              weather—with zero ad trackers and automatic Official National Weather Service backup if our live engine
              ever restarts.
            </li>
          </ul>
        </div>

        {/* Live System & Redundancy Health */}
        <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-3'} gap-3 mt-6`}>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4">
            <div className="flex items-center gap-2 text-xs font-bold text-slate-500 dark:text-slate-400">
              <Cpu className="w-4 h-4 text-cyan-500" /> AI Forecast Writer
            </div>
            <p className="text-lg font-extrabold mt-1 text-slate-900 dark:text-white">
              {!data ? 'Checking status...' : data.ollama_online ? 'Online' : 'Backup Standby'}
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 font-mono mt-0.5 truncate">
              {!data ? 'Connecting...' : data.ollama_online ? 'Custom Arkansas AI active' : 'Official NWS Backup Active'}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4">
            <div className="flex items-center gap-2 text-xs font-bold text-slate-500 dark:text-slate-400">
              <ShieldCheck className="w-4 h-4 text-emerald-500" /> Automatic Backup
            </div>
            <p className="text-lg font-extrabold mt-1 text-emerald-600 dark:text-emerald-400">
              4-Tier Auto-Backup
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Direct NWS, global models &amp; Cloudflare edge backup
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4">
            <div className="flex items-center gap-2 text-xs font-bold text-slate-500 dark:text-slate-400">
              <Database className="w-4 h-4 text-violet-500" /> Accuracy Archive
            </div>
            <p className="text-lg font-extrabold font-mono mt-1 text-slate-900 dark:text-white">
              {data ? data.archived_forecasts.toLocaleString() : '—'}
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Forecasts saved to check daily accuracy
            </p>
          </div>
        </div>

        {/* Expandable Under-the-Hood Technical & AI Architecture (Collapsed by Default for Everyday Visitors) */}
        <div className="mt-6 pt-5 border-t border-slate-200 dark:border-slate-800">
          <button
            type="button"
            onClick={() => setShowTechDetails((v) => !v)}
            aria-expanded={showTechDetails}
            className="w-full rounded-xl border border-violet-500/30 bg-violet-500/5 dark:bg-violet-950/20 px-4 py-3 flex items-center justify-between gap-3 text-left hover:bg-violet-500/10 transition cursor-pointer"
          >
            <div>
              <div className="text-xs font-bold uppercase tracking-wider text-violet-700 dark:text-violet-300">
                Under the Hood: Technical &amp; AI Architecture
              </div>
              <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                For weather enthusiasts &amp; developers — full model pipeline, LightGBM/PyTorch specs, holdout benchmarks &amp; Rust stack
              </p>
            </div>
            <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200 shrink-0">
              {showTechDetails ? 'Hide' : 'Expand'}
              {showTechDetails ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </span>
          </button>

          {showTechDetails && (
            <div className="mt-3 space-y-4">
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 p-4 text-xs text-slate-600 dark:text-slate-300 space-y-2 leading-relaxed">
                <p>
                  <strong>10-Model Physics &amp; Dual-AI + Direct Zero-Quota 5-Center Open-Data Feeds:</strong> True 24-hour calendar-day NOAA NBM v5.1 2.5 km,
                  NOAA HRRR 3 km + 15-min sub-hourly (incl. exact 0–3 km &amp; 0–1 km shear, SHERBS3 &amp; HSLC MOSH), Operational NOAA RRFS v1 3 km CONUS (84h) &amp; 14-member time-lagged REFS v1 (60h via AWS S3),
                  ECMWF IFS 0.1° (~9 km) Open Data (925/850/700/500 hPa pressure-aware wet-bulb Birk warm-nose/ice-nucleation, exact 0–3 km shear, 700 hPa omega ascent, 850 hPa LLJ, 7–5 km lapse rates &amp; PWAT),
                  ECMWF AIFS v2 &amp; AIFS-ENS v2 (CRPS-trained AI ensemble), Operational NOAA AIGFS v1.1 &amp; EAGLE AIGEFS / HGEFS ensembles,
                  Direct Zero-Quota DWD Open Data v1 (ICON Global 13 km + 40-member ICON-EPS 20 km) &amp; ECCC MSC Datamart (RDPS 10 km + GDPS 15 km + full 21-member GEPS),
                  Operational NOAA GEFS v12 Days 4–8 ensemble features, hindcast-debiased NOAA NMME seasonal multi-model ensemble,
                  NOAA RTMA &amp; URMA 2.5 km (with 2DVar uncertainty &amp; 1 km MRMS Gauge-Corrected QPE Pass2 spatial verification), 2-min NSSL MRMS 1 km severe + Dual-Pol Specific Attenuation PrecipRate + 1 km NSSL FLASH hydrology, and 2-min NOAA/CIMSS ProbSevere v3 —
                  decoded in parallel into native 128×128 statewide Arkansas rasters plus a <strong>243-member 5-center Grand Ensemble</strong> (with 100% of Open-Meteo, NWS, MET Norway, IEM, Node 2 &amp; Cloudflare Edge backups preserved), UK Met Office IMPROVER
                  seamless 0–2 hr radar-to-NWP blending, 1D Crank–Nicolson METRo elevated concrete bridge-deck vs. highway roadbed heat-balance physics, multi-model [t10, t50, t90] arrival-time quantiles, live U.S. Public-Domain NOAA PSL Convective ROMI MJO, CPC 50 hPa QBO, NCEI ERSSTv5 PDO, EP/CP ENSO Diversity, North American Weather Regimes (NAWR), Official CPC Weeks 3–4 &amp; 30-year ERA5-standardized 10/100/150 hPa stratospheric SSW coupling,
                  NOAA SOLAR-1 (SWFO-L1) propagated solar wind, physical Liljegren outdoor WBGT + Excess Heat Factor (EHF), Srock Hot-Dry-Windy (HDW) wildfire &amp; 3-Tier Flash Drought indices, WSR-88D Dual-Pol QVP bright-band descent + TDS + Schultz 2σ GLM Lightning Jump detection, 1 km
                  USGS DEM/PCAPS cold-pool downscaling, MET Norway titanlib SCT + CrowdQC+ station QC, and front-aware Kalman bias persistence.
                </p>
                {data && data.active_models.length > 0 && (
                  <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    Active local LLMs: {data.active_models.join(', ')}
                  </p>
                )}
              </div>
              <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-3`}>
                <div className="rounded-xl border border-cyan-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-cyan-600 dark:text-cyan-400">
                    Phase 1 · Hybrid Multi-Horizon ML-MOS v8 + CSGD + METRo Pavement Physics
                  </div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                    Quantile p10/p50/p90, CSGD Point Rainfall Odds, Radiative-Inversion Lows &amp; 1D Bridge Physics
                  </p>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                    Scientifically matched multi-horizon training across modern 4-year (2022–2026) 0.1°C precision ASOS &amp; 28-airport Arkansas METARs + 1 km USGS DEM Cold-Drainage topography + 20 full Arkansas winters (2006–2026, 8,542 verified ASOS ice/snow obs), upgraded in v8 with Censored Shifted Gamma Distributions (CSGD; Scheuerer &amp; Hamill 2015 + ecPoint convective-spread conditioning: untouched ≥0.01&quot; Wet Brier 0.0929→0.0914 [+1.65% BSS], ≥0.50&quot; Brier −15.0%, CRPS 0.0671&quot;), valley radiative-inversion Daily Low refinement (untouched Low MAE 2.965→2.910°F), 4-season Mondrian Scaled CQR-r + Conformal PID, and implicit Crank–Nicolson 1D METRo multi-layer heat-balance solving for elevated concrete bridge decks vs. highway asphalt roadbeds.
                  </p>
                </div>
                <div className="rounded-xl border border-emerald-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-emerald-600 dark:text-emerald-400">
                    Phase 2 · 3D Neural Terrain Kriging + 16,384-Pixel URMA/MRMS Verification
                  </div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                    Arkansas Microclimate Spatial Model
                  </p>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                    PyTorch atmospheric-regime hyper-network compiled to &lt;25 µs pure Rust across 487,433 3-year Arkansas station-hours. Adapts 3D wind/elevation/hollow covariance live — beating both raw IDW (2.09→1.92°F) and IDW+Topo (radiative-inversion holdout 2.512→2.503°F) across 8 completely unseen Arkansas stations, continuously scored across all 16,384 statewide 2.5 km NOAA URMA &amp; 1 km MRMS Pass2 pixels.
                  </p>
                </div>
                <div className="rounded-xl border border-violet-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-violet-600 dark:text-violet-400">
                    Phase 3 v4 + LINDA-P + GOES-19 Pre-Radar CI · 0–2 Hr Storm Nowcaster
                  </div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                    Multi-Sensor NEXRAD + Pre-Radar CI + LINDA-P Anisotropic Exceedance + QVP Melting Layer
                  </p>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                    3-member semi-Lagrangian + GOES-19 IR/GLM residual fusion ensemble trained on 90 Arkansas storm days, upgraded with a 12-feature calibrated GOES-19 Pre-Radar Convective Initiation model (13.7M pre-radar cumulus tiles; unseen storm-birth AUC 0.531→0.781, PR-AUC 4.68×), LINDA-P flow-aligned anisotropic storm probabilities (unseen ≥35 dBZ BSS +32.0% / AUC 0.955; ≥45 dBZ BSS +47.2% / AUC 0.949), WSR-88D 360° QVP melting-layer bright-band descent tracking, and hail-immune Dual-Pol MRMS Specific Attenuation QPF.
                  </p>
                </div>
                <div className="rounded-xl border border-rose-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-rose-600 dark:text-rose-400">
                    Arkansas Severe ML v6 (5-Yr HRRR v4 + MRMS + QLCS/DCAPE + REFS) &amp; 26-Year GEFS Days 4–8 ML
                  </div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                    Zero-Lat/Lon 25-Mile Severe Probabilities + QLCS/Downdraft Physics + 26-Year GEFS Days 4–8 + Heeler Sig
                  </p>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                    Trained across 78,518 5-window diurnal + nocturnal 06Z/09Z HRRR v4 Arkansas station-days (2021–2025) against NOAA SPC WCM reports + MRMS 24h MESH &amp; 0–2 km RotationTrack, upgraded in v6 with physical downdraft DCAPE, QLCS rear-inflow-jet shear-balance, and HSLC SHERBS3 predictors plus live 3 km 14-member NOAA REFS storm-scale fusion (unseen 2025: Tornado AUC 0.973, EF2+ Sig Tornado 0.988 [BSS +0.065], Wind 0.919 [BSS +0.141], ≥75 mph Sig Wind 0.945, Hail 0.925 [BSS +0.126], ≥2&quot; Sig Hail 0.953, Combined 0.924 [BSS +0.218]) — paired with our 26-Year GEFS v12 Days 4–8 ML (unseen 2025 AUC 0.862 / LSR 0.880 / BSS +0.149).
                  </p>
                </div>
                <div className="rounded-xl border border-amber-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-amber-600 dark:text-amber-400">
                    Dual Arkansas Meteorologist LLMs (14B + 7B Surge)
                  </div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                    heeler-met:14b-v6 &amp; heeler-met-surge:7b-v4
                  </p>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                    Both custom QLoRA fine-tuned at full 2048-token context (0% truncation, 0% prompt leakage) across all live Arkansas forecast tasks, all 7 bordering WFO AFDs (LZK, TSA, MEG, SHV, JAN, SGF, PAH), SPC MDs, 50 curated playbooks &amp; live RAOB soundings — paired with strict JSON Schema enforcement and dedicated precipitation/severe prompt routing. Verified on our 72-case Arkansas meteorological eval suite at 97.2% closed-book / 98.6% RAG on 14B (100% on Severe D1–3, Extended Severe, Precip, Seasonal, Space Weather, Long-Range &amp; Facebook) and 95.8% on 7B Surge (0 CJK leaks, 0 JSON errors). Primary 14.8B Q8_0 serves 6× parallel slots while dedicated 7.6B Q6_K surge analyst adds 4× overflow slots (10 concurrent GPU AI slots total).
                  </p>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Support / Donate CTA */}
      <section className="rounded-2xl border border-cyan-500/30 bg-gradient-to-br from-slate-900 to-cyan-950/50 text-white p-6 sm:p-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-cyan-300 text-xs font-bold uppercase tracking-wider">
            <Heart className="w-4 h-4 text-rose-400" /> Community-Supported Independent Weather
          </div>
          <h2 className="text-xl font-extrabold mt-1">Support Heeler Weather Network</h2>
          <p className="text-xs sm:text-sm text-slate-300 mt-1 max-w-xl">
            Heeler Weather Network is independently built and hosted on self-owned hardware with zero ads or trackers.
            Contributions help cover electricity, servers, and hosting.
          </p>
        </div>
        {paypalButtonId && !isTauriDesktop() ? (
          <form
            action="https://www.paypal.com/donate"
            method="post"
            target="_blank"
            rel="noopener noreferrer"
            className="shrink-0"
          >
            <input type="hidden" name="hosted_button_id" value={paypalButtonId} />
            <button
              type="submit"
              title="PayPal - The safer, easier way to pay online!"
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-sm transition shadow-lg shadow-cyan-500/20 cursor-pointer"
            >
              Donate with PayPal
              <ExternalLink className="w-4 h-4" />
            </button>
          </form>
        ) : (
          <a
            href={donationUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="shrink-0 inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-sm transition shadow-lg shadow-cyan-500/20"
          >
            Donate via PayPal
            <ExternalLink className="w-4 h-4" />
          </a>
        )}
      </section>

      {/* Head-to-Head Accuracy Scorecard (Heeler vs. NWS) */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400">
              <Trophy className="w-4 h-4" /> Head-to-Head Verification
            </div>
            <h2 className="font-bold text-lg text-slate-900 dark:text-white mt-0.5">
              Arkansas Forecast Accuracy Scorecard (Rolling {ver?.window_days ?? 30}-Day)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Automated daily grading across <strong>{ver?.stations_tracked ?? 32} official Arkansas airport weather stations</strong>{' '}
              — ranked by <strong>exact same-day, same-station, same-lead Head-to-Head comparison vs. Heeler</strong> so newly added
              models can&apos;t skip tougher weather days. Lower Avg Temp Miss is better; Rain Accuracy (Brier) runs 0.00 (perfect) to 0.25 (coin flip).
            </p>
          </div>
          {ver?.last_verification_run && (
            <span className="shrink-0 inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-950/70 px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-800">
              <Clock className="w-3.5 h-3.5 text-cyan-500" />
              Last graded: {new Date(ver.last_verification_run).toLocaleString()}
            </span>
          )}
        </div>

        {/* Telemetry Summary Pills */}
        <div className={`grid ${viewMode === 'phone' ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-4'} gap-2.5 mb-4`}>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">AR Airport Stations</div>
            <div className="text-base font-extrabold font-mono text-slate-900 dark:text-white mt-0.5">
              {ver?.stations_tracked ?? 32}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">Days Graded</div>
            <div className="text-base font-extrabold font-mono text-slate-900 dark:text-white mt-0.5">
              {ver?.observed_station_days ?? 0}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">
              {ver?.long_range_verified_samples && ver.long_range_verified_samples > 0
                ? 'Days 6–14 Avg Miss'
                : 'Waiting to Grade'}
            </div>
            <div className="text-base font-extrabold font-mono text-slate-900 dark:text-white mt-0.5">
              {ver?.long_range_verified_samples && ver.long_range_verified_samples > 0
                ? `${fmtDeg(ver.long_range_combined_mae_f)} (${ver.long_range_verified_samples})`
                : (ver?.pending_forecasts ?? 0)}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">Auto-Tuning</div>
            <div className="flex items-center gap-1.5 text-sm font-extrabold mt-1">
              <CheckCircle2
                className={`w-4 h-4 shrink-0 ${
                  ver?.adaptive_calibration_active ? 'text-emerald-500' : 'text-amber-500'
                }`}
              />
              <span
                className={
                  ver?.adaptive_calibration_active
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : 'text-amber-600 dark:text-amber-400'
                }
              >
                {ver?.adaptive_calibration_active ? 'Active' : 'Collecting'}
              </span>
            </div>
          </div>
        </div>

        {ver && ver.providers.some((p) => p.samples > 0) ? (
          isCompact ? (
            <div className={`grid ${viewMode === 'tablet' ? 'grid-cols-2' : 'grid-cols-1'} gap-2.5 text-xs`}>
              {ver.providers.map((p, idx) => {
                const isHeeler = p.provider_id === 'heeler_ai';
                const isNws = p.provider_id === 'nws_official';
                const delta = p.matched_delta_f;
                const matchedLabel = isHeeler
                  ? 'Baseline'
                  : delta === null || delta === undefined
                  ? '—'
                  : Math.abs(delta) < 0.005
                  ? 'Tied (0.00°F)'
                  : delta > 0
                  ? `Heeler ${delta.toFixed(2)}°F better`
                  : `${Math.abs(delta).toFixed(2)}°F ahead`;
                const matchedTone = isHeeler
                  ? 'text-cyan-700 dark:text-cyan-300'
                  : delta !== null && delta !== undefined && delta > 0.005
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : delta !== null && delta !== undefined && delta < -0.005
                  ? 'text-amber-600 dark:text-amber-400'
                  : 'text-slate-500 dark:text-slate-400';
                const dmTag = !isHeeler ? fmtDmTag(p.matched_dm_p_value) : null;
                const dmPillCls =
                  delta !== null && delta !== undefined && delta > 0.005
                    ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                    : delta !== null && delta !== undefined && delta < -0.005
                    ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                    : 'bg-slate-500/15 text-slate-600 dark:text-slate-300';
                return (
                  <div
                    key={p.provider_id}
                    className={`rounded-xl border p-3 space-y-1.5 ${
                      isHeeler
                        ? 'border-cyan-500/40 bg-cyan-500/10'
                        : isNws
                        ? 'border-amber-500/35 bg-amber-500/5'
                        : 'border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="font-bold text-slate-900 dark:text-white">
                        {p.samples > 0 && <span className="font-mono text-slate-400 mr-1.5">#{idx + 1}</span>}
                        {p.label}
                      </span>
                      {isHeeler && (
                        <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-700 dark:text-cyan-300">
                          Hybrid AI
                        </span>
                      )}
                      {isNws && (
                        <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-700 dark:text-amber-300">
                          Benchmark
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] text-slate-700 dark:text-slate-300">
                      <div>
                        Same Days:{' '}
                        <strong className={matchedTone}>{matchedLabel}</strong>
                        {dmTag && (
                          <span className={`ml-1 text-[9px] px-1 py-0.5 rounded font-bold ${dmPillCls}`}>
                            {dmTag}
                          </span>
                        )}
                      </div>
                      <div>
                        Avg Miss: <strong>{fmtDeg(p.combined_mae_f)}</strong>
                        {!isHeeler && p.matched_heeler_mae_f != null && (
                          <span className="text-[10px] text-slate-500"> (Hlr {p.matched_heeler_mae_f.toFixed(2)}°)</span>
                        )}
                      </div>
                      <div>High / Low Miss: {fmtDeg(p.high_mae_f)} / {fmtDeg(p.low_mae_f)}</div>
                      <div>Within ±3°F: <strong className="text-emerald-600 dark:text-emerald-400">{fmtPct(p.within_3f_pct)}</strong></div>
                      <div>Rain Score: {fmtBrier(p.precip_brier)}{p.precip_bss != null ? ` (BSS ${fmtBss(p.precip_bss)})` : ''}</div>
                      <div>{p.temp_crps_f != null ? `CRPS ${fmtDeg(p.temp_crps_f)} · ` : ''}{p.samples} checks</div>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
          <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="bg-slate-100/80 dark:bg-slate-950/70 text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                  <th className="py-2.5 px-3 font-bold">Rank · Provider</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="Apples-to-apples error difference on the exact same stations, dates, and lead times as Heeler">vs. Heeler (Same Days)</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="Overall average temperature miss in °F across all available checks (lower is better)">Avg Temp Miss</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="Strictly proper Continuous Ranked Probability Score (CRPS °F; lower is better). Hover cells for extreme heat/cold twCRPS.">CRPS</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="Average daytime high miss in °F">High Miss</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="Average overnight low miss in °F">Low Miss</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="Percent of highs & lows within 3°F (higher is better)">Within ±3°F</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="Rain probability Brier score (0.00 = perfect) & Brier Skill Score (BSS vs sample climatology; hover for CORP miscalibration/discrimination)">Rain Brier (BSS)</th>
                  <th className="py-2.5 px-3 font-bold text-right" title="+ means ran warm, - means ran cool">Warm / Cool Lean</th>
                  <th className="py-2.5 px-3 font-bold text-right">Checks</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
                {ver.providers.map((p, idx) => {
                  const isHeeler = p.provider_id === 'heeler_ai';
                  const isNws = p.provider_id === 'nws_official';
                  const delta = p.matched_delta_f;
                  const matchedText = isHeeler
                    ? 'Baseline'
                    : delta === null || delta === undefined
                    ? '—'
                    : Math.abs(delta) < 0.005
                    ? 'Tied'
                    : delta > 0
                    ? `Heeler ${delta.toFixed(2)}°F better`
                    : `${Math.abs(delta).toFixed(2)}°F ahead`;
                  const matchedCls = isHeeler
                    ? 'text-cyan-700 dark:text-cyan-300 font-bold'
                    : delta !== null && delta !== undefined && delta > 0.005
                    ? 'text-emerald-600 dark:text-emerald-400 font-semibold'
                    : delta !== null && delta !== undefined && delta < -0.005
                    ? 'text-amber-600 dark:text-amber-400 font-semibold'
                    : 'text-slate-500 dark:text-slate-400';
                  const dmTag = !isHeeler ? fmtDmTag(p.matched_dm_p_value) : null;
                  const dmPillCls =
                    delta !== null && delta !== undefined && delta > 0.005
                      ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                      : delta !== null && delta !== undefined && delta < -0.005
                      ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                      : 'bg-slate-500/15 text-slate-600 dark:text-slate-300';
                  const crpsTitle =
                    p.twcrps_heat_f != null || p.twcrps_cold_f != null
                      ? `All-days Threshold-Weighted CRPS — Heat ≥92°F: ${fmtDeg(p.twcrps_heat_f)} · Hard Freeze ≤28°F: ${fmtDeg(p.twcrps_cold_f)}`
                      : undefined;
                  const brierTitle =
                    p.precip_mcb != null && p.precip_dsc != null
                      ? `CORP PAV Decomposition (Dimitriadis et al. 2021) — Miscalibration (MCB): ${p.precip_mcb.toFixed(3)}, Discrimination (DSC): ${p.precip_dsc.toFixed(3)}`
                      : undefined;
                  const matchedTitle =
                    !isHeeler && p.matched_heeler_mae_f != null && p.matched_provider_mae_f != null
                      ? `Exact match on ${p.matched_samples ?? p.samples} same-station/day/lead checks: Heeler ${p.matched_heeler_mae_f.toFixed(2)}°F vs ${p.label} ${p.matched_provider_mae_f.toFixed(2)}°F${p.matched_dm_p_value != null ? ` (Diebold-Mariano HAC p=${p.matched_dm_p_value.toFixed(3)})` : ''}`
                      : undefined;
                  return (
                    <tr
                      key={p.provider_id}
                      className={
                        isHeeler
                          ? 'bg-cyan-500/10 dark:bg-cyan-500/10 font-semibold'
                          : isNws
                          ? 'bg-amber-500/5 dark:bg-amber-500/5'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-800/40'
                      }
                    >
                      <td className="py-2.5 px-3 text-slate-900 dark:text-slate-100 whitespace-nowrap">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-[11px] text-slate-400 w-5 text-right shrink-0">
                            {p.samples > 0 ? `#${idx + 1}` : '—'}
                          </span>
                          <span>{p.label}</span>
                          {isHeeler && (
                            <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-700 dark:text-cyan-300">
                              Hybrid AI
                            </span>
                          )}
                          {isNws && (
                            <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-700 dark:text-amber-300">
                              Benchmark
                            </span>
                          )}
                        </div>
                      </td>
                      <td className={`py-2.5 px-3 text-right font-mono whitespace-nowrap ${matchedCls}`} title={matchedTitle}>
                        {matchedText}
                        {dmTag && (
                          <span className={`ml-1 text-[9px] px-1 py-0.5 rounded font-bold ${dmPillCls}`}>
                            {dmTag}
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono font-bold text-slate-900 dark:text-white">
                        {fmtDeg(p.combined_mae_f)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono text-slate-700 dark:text-slate-300" title={crpsTitle}>
                        {fmtDeg(p.temp_crps_f)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono text-slate-700 dark:text-slate-300">
                        {fmtDeg(p.high_mae_f)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono text-slate-700 dark:text-slate-300">
                        {fmtDeg(p.low_mae_f)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono text-emerald-600 dark:text-emerald-400">
                        {fmtPct(p.within_3f_pct)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono text-slate-700 dark:text-slate-300 whitespace-nowrap" title={brierTitle}>
                        {fmtBrier(p.precip_brier)}
                        {p.precip_bss != null && (
                          <span className="ml-1 text-[10px] text-slate-500 dark:text-slate-400">
                            ({fmtBss(p.precip_bss)})
                          </span>
                        )}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono text-slate-500 dark:text-slate-400 whitespace-nowrap">
                        {fmtDeg(p.high_bias_f, true)} / {fmtDeg(p.low_bias_f, true)}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono text-slate-500 dark:text-slate-400">
                        {p.samples}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          )
        ) : (
          <div className="rounded-xl border border-dashed border-slate-300 dark:border-slate-700 bg-slate-50/70 dark:bg-slate-950/40 p-4 text-xs text-slate-600 dark:text-slate-300 space-y-2">
            <p className="font-semibold text-slate-800 dark:text-slate-100">
              Baseline Verification Cycle Active — Grading Begins as Day 1 Targets Complete
            </p>
            <p className="leading-relaxed">
              Every 6 hours, Heeler logs Day 1–3 high/low and precipitation probability forecasts for{' '}
              <span className="font-semibold">Heeler Weather Network</span>,{' '}
              <span className="font-semibold">National Weather Service (NWS)</span>, all 10 ensemble models, and direct
              zero-quota AWS S3/Open-Data <span className="font-semibold">NOAA NBM v5.1</span> &amp;{' '}
              <span className="font-semibold">ECMWF AIFS v2</span> across <strong>32 Arkansas ASOS/AWOS hubs</strong>{' '}
              spanning every region of the state. As each target date finishes and official IEM{' '}
              <span className="font-mono">AR_ASOS</span> + 1 km MRMS observations publish, head-to-head MAE, ±3°F hit
              rate, Brier scores, and hierarchical per-station Empirical Bayes skill weights populate automatically here.
            </p>
          </div>
        )}

        {/* Statewide 16,384-Pixel (128x128) NOAA URMA 2.5 km + 1 km MRMS Pass2 Spatial Verification */}
        {ver?.spatial_urma_mrms && ver.spatial_urma_mrms.verified_days > 0 ? (
          <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                  Statewide 16,384-Pixel Spatial Verification (2.5 km NOAA URMA &amp; 1 km MRMS Pass2)
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Every rural hollow, ridge, and town across {ver.spatial_urma_mrms.grid_resolution} ({ver.spatial_urma_mrms.verified_days} days · {ver.spatial_urma_mrms.total_pixel_samples.toLocaleString()} pixel checks
                  {ver.spatial_urma_mrms.latest_verified_date ? ` · Latest ${ver.spatial_urma_mrms.latest_verified_date}` : ''})
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
                <span className="px-2.5 py-1 rounded-lg bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30 font-bold">
                  Statewide MAE: {fmtDeg(ver.spatial_urma_mrms.statewide_combined_mae_f)}
                </span>
                {ver.spatial_urma_mrms.statewide_fss_010_25km != null && (
                  <span className="px-2.5 py-1 rounded-lg bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 font-bold">
                    25 km FSS ≥0.10&quot;: {(ver.spatial_urma_mrms.statewide_fss_010_25km * 100).toFixed(1)}%
                  </span>
                )}
              </div>
            </div>
            <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-2 sm:grid-cols-4'} gap-2 text-xs`}>
              {ver.spatial_urma_mrms.regions.map((rg) => (
                <div
                  key={rg.region}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2 space-y-0.5"
                >
                  <div className="font-bold text-slate-900 dark:text-white truncate" title={rg.region}>
                    {rg.region}
                  </div>
                  <div className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                    MAE: <strong>{fmtDeg(rg.combined_mae_f)}</strong> ({fmtDeg(rg.tmax_mae_f)} / {fmtDeg(rg.tmin_mae_f)})
                  </div>
                  <div className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                    {rg.qpe_mae_in != null ? `QPE MAE ${rg.qpe_mae_in.toFixed(2)}"` : `${rg.pixel_count.toLocaleString()} px`}
                    {rg.fss_010_25km != null ? ` · FSS ${(rg.fss_010_25km * 100).toFixed(0)}%` : ''}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="mt-5 pt-4 border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div>
              <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                Statewide 16,384-Pixel Spatial Verification (2.5 km NOAA URMA &amp; 1 km MRMS Pass2)
              </h3>
              <p className="text-slate-500 dark:text-slate-400">
                Lead-locking daily 128×128 Arkansas forecast rasters for automated 24-hour scoring against NOAA URMA 2.5 km &amp; 1 km Gauge-Corrected MRMS Pass2 QPE across all 6 Arkansas physiographic provinces.
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-lg bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 border border-cyan-500/30 font-mono text-[11px] font-semibold">
              128×128 Grid Active · Locking Day 1–2 Rasters
            </span>
          </div>
        )}
      </section>

      {/* Phone & Tablet Home Screen Install Guide + Free Web Push Severe Alerts */}
      <div id="severe-alerts-signup" className="scroll-mt-28">
        <MobileInstallAndPushCard
          activeCounty={activeCounty}
          activeState={activeState}
          locationLabel={locationLabel}
          viewMode={viewMode}
        />
      </div>

      {/* Native Desktop App (Linux & Windows) */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
              <Monitor className="w-4 h-4" /> Free Desktop App · Windows &amp; Linux
            </div>
            <h3 className="font-bold text-lg text-slate-900 dark:text-white mt-0.5">
              Heeler Weather Network for Windows &amp; Linux
            </h3>
            <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 mt-1 max-w-2xl leading-relaxed">
              Run Heeler Weather Network right from your desktop with{' '}
              <span className="font-semibold">24/7 background monitoring</span> and{' '}
              <span className="font-semibold">instant desktop severe weather warning pop-ups</span> — with automatic
              direct National Weather Service backup if the server is ever unreachable.
            </p>
          </div>
          {isTauriDesktop() ? (
            <span className="shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-emerald-500/15 border border-emerald-500/30 text-emerald-700 dark:text-emerald-300 text-xs font-bold">
              <BellRing className="w-4 h-4" /> Running Native Desktop ({getApiBase().replace(/^https?:\/\//, '')})
            </span>
          ) : (
            <a
              href="https://github.com/HeelerWN/heeler-weather-network/releases/latest"
              target="_blank"
              rel="noopener noreferrer"
              className="shrink-0 inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-xs transition shadow-sm"
            >
              <Download className="w-4 h-4" />
              Download Desktop App
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          )}
        </div>
        <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-2'} gap-3 mt-4 text-xs`}>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3.5 flex flex-col justify-between gap-2.5">
            <div>
              <div className="font-bold text-slate-900 dark:text-white">Linux Installers</div>
              <p className="text-slate-600 dark:text-slate-400 mt-1">
                Works on Fedora, Ubuntu, Debian, Arch, and KDE/GNOME desktops (<span className="font-mono">.rpm</span>,{' '}
                <span className="font-mono">.deb</span>, and <span className="font-mono">.AppImage</span>) with system
                tray and desktop severe alerts.
              </p>
            </div>
            <a
              href="https://github.com/HeelerWN/heeler-weather-network/releases/latest"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 font-semibold text-cyan-700 dark:text-cyan-400 hover:underline"
            >
              <Download className="w-3.5 h-3.5" /> Get Linux Installer (.rpm / .deb / .AppImage)
            </a>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-3.5 flex flex-col justify-between gap-2.5">
            <div>
              <div className="font-bold text-slate-900 dark:text-white">Windows 10 / 11 Installers</div>
              <p className="text-slate-600 dark:text-slate-400 mt-1">
                Lightweight Windows installers (<span className="font-mono">.exe</span> &amp;{' '}
                <span className="font-mono">.msi</span>) with taskbar tray mode, start-at-login, and Windows Action
                Center tornado &amp; severe thunderstorm alerts.
              </p>
            </div>
            <a
              href="https://github.com/HeelerWN/heeler-weather-network/releases/latest"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 font-semibold text-cyan-700 dark:text-cyan-400 hover:underline"
            >
              <Download className="w-3.5 h-3.5" /> Get Windows Installer (.exe / .msi)
            </a>
          </div>
        </div>
        <div className="mt-3 pt-3 border-t border-slate-200/70 dark:border-slate-800/70 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
          <span>100% Free &amp; Open-Source (MIT License) · Automatic Update Alerts</span>
          <a
            href="https://github.com/HeelerWN/heeler-weather-network"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 font-semibold text-slate-700 dark:text-slate-300 hover:underline"
          >
            github.com/HeelerWN/heeler-weather-network <ExternalLink className="w-3 h-3" />
          </a>
        </div>
      </section>

      {/* Data Sources */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 shadow-sm">
        <h3 className="font-bold text-base text-slate-900 dark:text-white mb-3">
          Official Weather &amp; Map Data Sources
        </h3>
        <ul className="space-y-2 text-xs sm:text-sm text-slate-600 dark:text-slate-300 list-disc pl-5">
          {(data?.data_sources ?? []).map((src) => (
            <li key={src}>{src}</li>
          ))}
        </ul>
      </section>

      {/* Life-Safety Disclaimer */}
      <section className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 flex items-start gap-3 text-xs text-amber-900 dark:text-amber-200">
        <AlertTriangle className="w-5 h-5 text-amber-500 shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          <strong>Life-Safety Reminder:</strong> For life-safety decisions during tornadoes, flash floods, or severe
          weather, always follow official National Weather Service warnings and local emergency management.
        </p>
      </section>
    </div>
  );
}
