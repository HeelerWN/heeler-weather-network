import { useRef, useState } from 'react';
import {
  Cpu,
  Heart,
  ShieldCheck,
  Database,
  AlertTriangle,
  ExternalLink,
  Scale,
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

function fmtDmTag(pVal?: number | null, matchedSamples?: number | null): string | null {
  if (pVal === null || pVal === undefined || Number.isNaN(pVal)) {
    return matchedSamples && matchedSamples > 0 ? 'Low n (<8d)' : null;
  }
  if (pVal < 0.01) return 'p<0.01';
  if (pVal < 0.05) return 'p<0.05';
  return `Tied (p=${pVal.toFixed(2)})`;
}

function shortProviderName(label: string): string {
  if (label.includes('National Weather Service')) return 'NWS';
  if (label.includes('Direct S3')) return 'NBM S3';
  if (label.includes('NBM 2.5km')) return 'NBM';
  if (label.includes('HRRR')) return 'HRRR';
  if (label.includes('RRFS')) return 'RRFS';
  if (label.includes('IFS 9km')) return 'ECMWF';
  if (label.includes('AIFS')) return 'AIFS';
  if (label.includes('UK Met')) return 'UKMO';
  return label.split(' ')[0] || 'Model';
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
    <div className="max-w-5xl mx-auto space-y-6">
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
              weather models plus a <strong>243-member 5-center Grand Ensemble (40/40 ICON-EPS + 21/21 GEPS + 182 Dual-AI)</strong> down to a 2–3 km grid so every hometown—and any spot you tap on the map—gets local
              temperatures, calibrated point rainfall exceedance odds (CSGD + log-odds PoP), snow/ice guidance, modeled 1D elevated bridge-deck ([steel-girder, concrete-deck] structural bounds) vs. USCRN-anchored highway roadbed pavement temperatures (METRo), and early/most-likely/late arrival windows adjusted for Arkansas hills, valleys, and cold hollows.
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
                  decoded in parallel into native 128×128 statewide Arkansas rasters plus a <strong>243-member sampled 5-center Grand Ensemble (all 40/40 DWD ICON-EPS + 21/21 ECCC GEPS + 182 Dual-AI via CDF-space Gaussian mixture pooling &amp; Ashman&apos;s D bimodal frontal-split detection; 203-member 4-center pool on Days 8–14)</strong> (with 100% of Open-Meteo, NWS, MET Norway, IEM, Node 2 &amp; Cloudflare Edge backups preserved), UK Met Office IMPROVER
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
                    Phase 1 · Hybrid Multi-Horizon ML-MOS v9 + Log-Odds CSGD PoP + USCRN METRo Physics
                  </div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                    31-Feature Sub-Daily Nocturnal Lows, Log-Odds CSGD PoP + CORP PAV &amp; USCRN-Anchored 1D Bridge Bounds
                  </p>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                    Scientifically matched multi-horizon training across modern 4-year (2022–2026) 0.1°C precision ASOS &amp; 28-airport Arkansas METARs (with 7 spatial-holdout airports permanently quarantined) + 1 km USGS DEM Cold-Drainage topography + 20 full Arkansas winters (2006–2026), upgraded in v9 with a 31-feature sub-daily pre-dawn radiative-decoupling &amp; evening cold-front Daily Low head (untouched Low MAE 2.910→2.491°F, −14.4%), Ranjan &amp; Gneiting (2010) log-odds extremized CSGD PoP + causal CORP PAV recalibration (untouched ≥0.01&quot; Wet Brier 0.0940→0.0907 [+3.54% BSS], ≥0.50&quot; Brier −15.0%), 4-season Mondrian Scaled CQR-r + Conformal PID, and implicit Crank–Nicolson 1D METRo multi-layer solving ([0.14 m steel-girder, 0.24 m concrete-girder] bridge envelope + Chapman &amp; Thornes highway traffic heat flux) anchored to live NOAA USCRN Batesville 50 cm subsurface soil thermistors and verified against NIST IR skin temperatures.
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
                    PyTorch atmospheric-regime hyper-network compiled to &lt;25 µs pure Rust across 487,433 3-year Arkansas station-hours. Adapts 3D wind/elevation/hollow covariance live — reducing unseen holdout MAE vs. raw IDW (2.09→1.92°F) and IDW+Topo (radiative-inversion holdout 2.512→2.503°F) across 8 completely unseen Arkansas stations, continuously scored across all 16,384 statewide 2.5 km NOAA URMA &amp; 1 km MRMS Pass2 pixels.
                  </p>
                </div>
                <div className="rounded-xl border border-violet-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
                  <div className="text-[11px] font-bold uppercase tracking-wide text-violet-600 dark:text-violet-400">
                    Phase 3 v4 + LINDA-P + GOES-19 Pre-Radar CI v2 · 0–2 Hr Storm Nowcaster
                  </div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                    Multi-Sensor NEXRAD + 18-Feature Boundary-Layer Pre-Radar CI v2 + LINDA-P + QVP Melting Layer
                  </p>
                  <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                    3-member semi-Lagrangian + GOES-19 IR/GLM residual fusion ensemble trained on 90 Arkansas storm days, upgraded with an 18-feature calibrated GOES-19 Boundary-Layer Pre-Radar Convective Initiation v2 model coupling RTMA/HRRR moisture flux convergence, |∇θe|, dewpoint depression, MULI/CAPE03 cap damping &amp; std(Tb13) (13.7M pre-radar cumulus tiles; unseen storm-birth ROC-AUC 0.8015, PR-AUC 0.1678 [5.5× climatology]), LINDA-P flow-aligned anisotropic storm probabilities (unseen ≥35 dBZ BSS +32.0% / AUC 0.955; ≥45 dBZ BSS +47.2% / AUC 0.949), WSR-88D 360° QVP melting-layer bright-band descent tracking, and Hybrid Dual-Pol MRMS Specific Attenuation R(A) / Hail-Core R(KDP) QPF.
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

      {/* Independent Multi-Model Verification Scorecard */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-4">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-700 dark:text-cyan-400">
              <Scale className="w-4 h-4" /> Independent Multi-Model Verification
            </div>
            <h2 className="font-bold text-lg text-slate-900 dark:text-white mt-0.5">
              Arkansas Forecast Verification Scorecard (Rolling {ver?.window_days ?? 30}-Day)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Automated daily verification across <strong>{ver?.stations_tracked ?? 32} official Arkansas airport weather stations</strong>{' '}
              — evaluated on <strong>matched same-day, same-station, same-lead intersections</strong> with two-sided Diebold–Mariano HAC{' '}
              <span className="font-mono">p</span>-values (<span className="font-mono">p ≥ 0.05</span> = statistically indistinguishable tie).
              Lower MAE / CRPS / Rain Brier is better; <span className="font-mono">★</span> marks the leading model in each metric column.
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

        {/* Spatially Held-Out Airports (Zero ML-MOS Training Overlap) & Transition Disclosures */}
        {ver?.unseen_matched_samples != null && ver.unseen_matched_samples > 0 && (
          <div className="mb-4 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/80 dark:bg-slate-950/60 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="text-slate-700 dark:text-slate-300">
              <strong>Spatially Held-Out Airports ({ver.unseen_stations_count ?? 7} Non-ML-MOS-Trained ASOS/AWOS Sites):</strong>{' '}
              <span className="text-slate-500 dark:text-slate-400">
                North Little Rock, Benton, Morrilton, Forrest City, Springdale, Rogers &amp; Siloam Springs ({ver.unseen_matched_samples} matched checks)
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <span className="px-2 py-0.5 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 text-slate-800 dark:text-slate-200">
                Heeler: <strong>{fmtDeg(ver.unseen_heeler_mae_f)}</strong> vs. NBM 2.5km: <strong>{fmtDeg(ver.unseen_nbm_mae_f)}</strong>
              </span>
              {ver.unseen_dm_p_value != null && (
                <span className="px-2 py-0.5 rounded bg-slate-200/70 dark:bg-slate-800 text-slate-700 dark:text-slate-300 font-bold">
                  {fmtDmTag(ver.unseen_dm_p_value)}
                </span>
              )}
            </div>
          </div>
        )}

        {ver?.nws_includes_legacy_12h_periods && (
          <div className="mb-4 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-[11px] text-amber-900 dark:text-amber-200 leading-relaxed">
            <strong>Methodological Transition Note (Official NWS Row):</strong> Pre-Jan 2, 2027 NWS benchmark rows logged 12-hour{' '}
            <span className="font-mono">api.weather.gov</span> overnight periods (<span className="font-mono">18:00–06:00 CT</span>) across 10 hubs,
            which under-sampled evening cold-front calendar-day lows compared to 24-hour <span className="font-mono">[00:00–23:59 CT]</span> ASOS observations.
            All 32 hubs now log hourly-aligned 24-hour NWS calendar-day extrema; legacy 12-hour NWS rows age out automatically as ≥10 new 24-hour NWS checks verify.
          </div>
        )}

        {ver && ver.providers.some((p) => p.samples > 0) ? (() => {
          const maxSamples = Math.max(...ver.providers.map((p) => p.samples), 0);
          const minLeaderSamples = maxSamples >= 300 ? Math.max(250, Math.floor(maxSamples * 0.25)) : 15;
          const eligible = ver.providers.filter((p) => p.samples >= minLeaderSamples);
          const pool = eligible.length > 0 ? eligible : ver.providers.filter((p) => p.samples > 0);
          const minOf = (fn: (p: (typeof pool)[number]) => number | null | undefined) => {
            const vals = pool.map(fn).filter((v): v is number => v != null && Number.isFinite(v));
            return vals.length ? Math.min(...vals) : null;
          };
          const maxOf = (fn: (p: (typeof pool)[number]) => number | null | undefined) => {
            const vals = pool.map(fn).filter((v): v is number => v != null && Number.isFinite(v));
            return vals.length ? Math.max(...vals) : null;
          };
          const bestCombMae = minOf((p) => p.combined_mae_f);
          const bestCrps = minOf((p) => p.temp_crps_f);
          const bestHighMae = minOf((p) => p.high_mae_f);
          const bestLowMae = minOf((p) => p.low_mae_f);
          const bestWithin3 = maxOf((p) => p.within_3f_pct);
          const bestBrier = minOf((p) => p.precip_brier);

          return isCompact ? (
            <div className={`grid ${viewMode === 'tablet' ? 'grid-cols-2' : 'grid-cols-1'} gap-2.5 text-xs`}>
              {ver.providers.map((p, idx) => {
                const isHeeler = p.provider_id === 'heeler_ai';
                const isNws = p.provider_id === 'nws_official';
                const delta = p.matched_delta_f;
                const pVal = p.matched_dm_p_value;
                const isSig = pVal != null && pVal < 0.05;
                const shortName = shortProviderName(p.label);
                const matchedLabel = isHeeler
                  ? 'Reference'
                  : delta === null || delta === undefined
                  ? '—'
                  : Math.abs(delta) < 0.005
                  ? '0.00°F'
                  : !isSig
                  ? `Δ ${delta > 0 ? '−' : '+'}${Math.abs(delta).toFixed(2)}°F`
                  : delta > 0
                  ? `Heeler −${delta.toFixed(2)}°F MAE`
                  : `${shortName} −${Math.abs(delta).toFixed(2)}°F MAE`;
                const matchedTone = isHeeler
                  ? 'text-cyan-700 dark:text-cyan-300'
                  : !isSig
                  ? 'text-slate-600 dark:text-slate-300'
                  : delta !== null && delta !== undefined && delta > 0.005
                  ? 'text-emerald-600 dark:text-emerald-400'
                  : delta !== null && delta !== undefined && delta < -0.005
                  ? 'text-sky-600 dark:text-sky-400'
                  : 'text-slate-500 dark:text-slate-400';
                const dmTag = !isHeeler ? fmtDmTag(pVal, p.matched_samples) : null;
                const dmPillCls = !isSig
                  ? 'bg-slate-500/15 text-slate-600 dark:text-slate-300'
                  : delta !== null && delta !== undefined && delta > 0.005
                  ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                  : delta !== null && delta !== undefined && delta < -0.005
                  ? 'bg-sky-500/15 text-sky-700 dark:text-sky-300'
                  : 'bg-slate-500/15 text-slate-600 dark:text-slate-300';
                return (
                  <div
                    key={p.provider_id}
                    className={`rounded-xl border p-3 space-y-1.5 ${
                      isHeeler
                        ? 'border-cyan-500/40 bg-cyan-500/5'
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
                          Multi-Model + MOS
                        </span>
                      )}
                      {isNws && (
                        <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-700 dark:text-amber-300">
                          Official Baseline
                        </span>
                      )}
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] text-slate-700 dark:text-slate-300">
                      <div>
                        Matched Δ:{' '}
                        <strong className={matchedTone}>{matchedLabel}</strong>
                        {dmTag && (
                          <span className={`ml-1 text-[9px] px-1 py-0.5 rounded font-bold ${dmPillCls}`}>
                            {dmTag}
                          </span>
                        )}
                      </div>
                      <div>
                        MAE: <strong>{fmtDeg(p.combined_mae_f)}</strong>
                        {!isHeeler && p.matched_heeler_mae_f != null && (
                          <span className="text-[10px] text-slate-500"> (Hlr {p.matched_heeler_mae_f.toFixed(2)}°)</span>
                        )}
                      </div>
                      <div>High / Low: {fmtDeg(p.high_mae_f)} / {fmtDeg(p.low_mae_f)}</div>
                      <div>Within ±3°F: <strong>{fmtPct(p.within_3f_pct)}</strong></div>
                      <div>Rain Brier: {fmtBrier(p.precip_brier)}{p.precip_bss != null ? ` (${fmtBss(p.precip_bss)})` : ''}</div>
                      <div>
                        {p.temp_crps_f != null ? `CRPS ${fmtDeg(p.temp_crps_f)} · ` : ''}
                        {p.samples} checks
                        {!isHeeler && p.matched_samples != null && p.matched_samples !== p.samples
                          ? ` (${p.matched_samples} matched)`
                          : ''}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
          <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-slate-800">
            <table className="w-full text-left border-collapse text-[11px]">
              <thead>
                <tr className="bg-slate-100/80 dark:bg-slate-950/70 text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                  <th className="py-2 px-2 font-bold">Rank · Provider</th>
                  <th className="py-2 px-2 font-bold text-right" title="Matched same-station, same-date, same-lead MAE difference with two-sided Hering–Genton / Diebold–Mariano HAC p-value (p ≥ 0.05 = statistically indistinguishable tie)">Matched ΔMAE</th>
                  <th className="py-2 px-1.5 font-bold text-right" title="Overall Mean Absolute Error in °F across all verified checks for that provider (lower is better)">Temp MAE</th>
                  <th className="py-2 px-1.5 font-bold text-right" title="Strictly proper Continuous Ranked Probability Score (CRPS °F; lower is better). Evaluated ONLY on models that issue probabilistic uncertainty intervals [p10, p90] — deterministic point models show '—'.">CRPS</th>
                  <th className="py-2 px-1.5 font-bold text-right" title="Daytime High Mean Absolute Error in °F (lower is better)">High</th>
                  <th className="py-2 px-1.5 font-bold text-right" title="24-hour calendar-day Low Mean Absolute Error in °F (lower is better)">Low</th>
                  <th className="py-2 px-1.5 font-bold text-right" title="Percent of highs & lows within ±3°F of observed ASOS (higher is better)">±3°F</th>
                  <th className="py-2 px-1.5 font-bold text-right" title="Rain probability Brier score (0.00 = perfect) & Brier Skill Score (BSS vs sample climatology; hover for CORP miscalibration/discrimination)">Rain Brier</th>
                  <th className="py-2 px-1.5 font-bold text-right" title="Mean signed bias: + ran warm, − ran cool (High / Low)">Bias (H/L)</th>
                  <th className="py-2 px-2 font-bold text-right" title="Total verified station-day checks for this provider (and matched intersection count when different)">Checks</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
                {ver.providers.map((p, idx) => {
                  const isHeeler = p.provider_id === 'heeler_ai';
                  const isNws = p.provider_id === 'nws_official';
                  const delta = p.matched_delta_f;
                  const pVal = p.matched_dm_p_value;
                  const isSig = pVal != null && pVal < 0.05;
                  const shortName = shortProviderName(p.label);
                  const matchedText = isHeeler
                    ? 'Reference'
                    : delta === null || delta === undefined
                    ? '—'
                    : Math.abs(delta) < 0.005
                    ? '0.00°F'
                    : !isSig
                    ? `Δ ${delta > 0 ? '−' : '+'}${Math.abs(delta).toFixed(2)}°F`
                    : delta > 0
                    ? `Heeler −${delta.toFixed(2)}°F`
                    : `${shortName} −${Math.abs(delta).toFixed(2)}°F`;
                  const matchedCls = isHeeler
                    ? 'text-slate-600 dark:text-slate-300 font-semibold'
                    : !isSig
                    ? 'text-slate-600 dark:text-slate-300'
                    : delta !== null && delta !== undefined && delta > 0.005
                    ? 'text-emerald-600 dark:text-emerald-400 font-semibold'
                    : delta !== null && delta !== undefined && delta < -0.005
                    ? 'text-sky-600 dark:text-sky-400 font-semibold'
                    : 'text-slate-500 dark:text-slate-400';
                  const dmTag = !isHeeler ? fmtDmTag(pVal, p.matched_samples) : null;
                  const dmPillCls = !isSig
                    ? 'bg-slate-500/15 text-slate-600 dark:text-slate-300'
                    : delta !== null && delta !== undefined && delta > 0.005
                    ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                    : delta !== null && delta !== undefined && delta < -0.005
                    ? 'bg-sky-500/15 text-sky-700 dark:text-sky-300'
                    : 'bg-slate-500/15 text-slate-600 dark:text-slate-300';
                  const crpsTitle =
                    p.temp_crps_f != null
                      ? p.twcrps_heat_f != null || p.twcrps_cold_f != null
                        ? `Probabilistic CRPS (Gaussian [p10, p90]) — All-days twCRPS Heat ≥92°F: ${fmtDeg(p.twcrps_heat_f)} · Hard Freeze ≤28°F: ${fmtDeg(p.twcrps_cold_f)}`
                        : 'Probabilistic CRPS evaluated across issued [p10, p90] uncertainty intervals'
                      : 'Deterministic point-only forecast in archive — CRPS applies strictly to probabilistic distributions; compare using Avg Temp MAE.';
                  const brierTitle =
                    p.precip_mcb != null && p.precip_dsc != null
                      ? `CORP PAV Decomposition (Dimitriadis et al. 2021) — Miscalibration (MCB): ${p.precip_mcb.toFixed(3)}, Discrimination (DSC): ${p.precip_dsc.toFixed(3)}`
                      : undefined;
                  const matchedTitle =
                    !isHeeler && p.matched_heeler_mae_f != null && p.matched_provider_mae_f != null
                      ? `Matched intersection (${p.matched_samples ?? p.samples} same-station/day/lead checks): Heeler MAE ${p.matched_heeler_mae_f.toFixed(2)}°F vs ${p.label} MAE ${p.matched_provider_mae_f.toFixed(2)}°F${pVal != null ? ` · Two-sided Diebold–Mariano HAC p=${pVal.toFixed(3)}${pVal >= 0.05 ? ' (statistically indistinguishable at α=0.05)' : ' (statistically significant at α=0.05)'}` : ''}`
                      : undefined;
                  const inPool = p.samples >= minLeaderSamples || eligible.length === 0;
                  const isBestComb = inPool && bestCombMae != null && p.combined_mae_f != null && Math.abs(p.combined_mae_f - bestCombMae) < 1e-6;
                  const isBestCrps = inPool && bestCrps != null && p.temp_crps_f != null && Math.abs(p.temp_crps_f - bestCrps) < 1e-6;
                  const isBestHi = inPool && bestHighMae != null && p.high_mae_f != null && Math.abs(p.high_mae_f - bestHighMae) < 1e-6;
                  const isBestLo = inPool && bestLowMae != null && p.low_mae_f != null && Math.abs(p.low_mae_f - bestLowMae) < 1e-6;
                  const isBestW3 = inPool && bestWithin3 != null && p.within_3f_pct != null && Math.abs(p.within_3f_pct - bestWithin3) < 1e-6;
                  const isBestBrier = inPool && bestBrier != null && p.precip_brier != null && Math.abs(p.precip_brier - bestBrier) < 1e-6;
                  const leaderCls = 'font-extrabold text-emerald-700 dark:text-emerald-300';
                  return (
                    <tr
                      key={p.provider_id}
                      className={
                        isHeeler
                          ? 'bg-slate-100/70 dark:bg-slate-800/40'
                          : isNws
                          ? 'bg-amber-500/5 dark:bg-amber-500/5'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-800/30'
                      }
                    >
                      <td className="py-2 px-2 text-slate-900 dark:text-slate-100 whitespace-nowrap">
                        <div className="flex items-center gap-1.5">
                          <span className="font-mono text-[10.5px] text-slate-400 w-4 text-right shrink-0">
                            {p.samples > 0 ? `#${idx + 1}` : '—'}
                          </span>
                          <span className={isHeeler ? 'font-semibold' : ''}>{p.label}</span>
                          {isHeeler && (
                            <span className="text-[9px] font-bold uppercase px-1 py-0.5 rounded bg-cyan-500/15 text-cyan-700 dark:text-cyan-300">
                              MOS
                            </span>
                          )}
                          {isNws && (
                            <span className="text-[9px] font-bold uppercase px-1 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300">
                              Official
                            </span>
                          )}
                        </div>
                      </td>
                      <td className={`py-2 px-2 text-right font-mono whitespace-nowrap ${matchedCls}`} title={matchedTitle}>
                        {matchedText}
                        {dmTag && (
                          <span className={`ml-1 text-[9px] px-1 py-0.5 rounded font-bold ${dmPillCls}`}>
                            {dmTag}
                          </span>
                        )}
                      </td>
                      <td className={`py-2 px-1.5 text-right font-mono whitespace-nowrap ${isBestComb ? leaderCls : 'font-semibold text-slate-900 dark:text-white'}`}>
                        {isBestComb ? '★' : ''}{fmtDeg(p.combined_mae_f)}
                      </td>
                      <td className={`py-2 px-1.5 text-right font-mono whitespace-nowrap ${isBestCrps ? leaderCls : 'text-slate-600 dark:text-slate-400'}`} title={crpsTitle}>
                        {isBestCrps ? '★' : ''}{fmtDeg(p.temp_crps_f)}
                      </td>
                      <td className={`py-2 px-1.5 text-right font-mono whitespace-nowrap ${isBestHi ? leaderCls : 'text-slate-700 dark:text-slate-300'}`}>
                        {isBestHi ? '★' : ''}{fmtDeg(p.high_mae_f)}
                      </td>
                      <td className={`py-2 px-1.5 text-right font-mono whitespace-nowrap ${isBestLo ? leaderCls : 'text-slate-700 dark:text-slate-300'}`}>
                        {isBestLo ? '★' : ''}{fmtDeg(p.low_mae_f)}
                      </td>
                      <td className={`py-2 px-1.5 text-right font-mono whitespace-nowrap ${isBestW3 ? leaderCls : 'text-slate-700 dark:text-slate-300'}`}>
                        {isBestW3 ? '★' : ''}{fmtPct(p.within_3f_pct)}
                      </td>
                      <td className={`py-2 px-1.5 text-right font-mono whitespace-nowrap ${isBestBrier ? leaderCls : 'text-slate-700 dark:text-slate-300'}`} title={brierTitle}>
                        {isBestBrier ? '★' : ''}{fmtBrier(p.precip_brier)}
                        {p.precip_bss != null && (
                          <span className="ml-0.5 text-[9.5px] font-normal text-slate-500 dark:text-slate-400">
                            ({fmtBss(p.precip_bss)})
                          </span>
                        )}
                      </td>
                      <td className="py-2 px-1.5 text-right font-mono text-[10.5px] text-slate-500 dark:text-slate-400 whitespace-nowrap">
                        {fmtDeg(p.high_bias_f, true)}/{fmtDeg(p.low_bias_f, true)}
                      </td>
                      <td className="py-2 px-2 text-right font-mono text-slate-500 dark:text-slate-400 whitespace-nowrap">
                        {p.samples}
                        {!isHeeler && p.matched_samples != null && p.matched_samples !== p.samples && (
                          <span className="ml-0.5 text-[9.5px] text-slate-400" title={`${p.matched_samples} exact same-station/day/lead checks matched with Heeler`}>
                            ({p.matched_samples})
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          );
        })() : (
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
                  Heeler MAE: {fmtDeg(ver.spatial_urma_mrms.statewide_combined_mae_f)}
                </span>
                {ver.spatial_urma_mrms.statewide_nbm_combined_mae_f != null && (() => {
                  const sDelta = ver.spatial_urma_mrms!.statewide_matched_delta_mae_f ?? 0;
                  const sP = ver.spatial_urma_mrms!.statewide_dm_p_value;
                  const sSig = sP != null && sP < 0.05;
                  const pillCls = !sSig
                    ? 'bg-slate-500/10 text-slate-700 dark:text-slate-300 border-slate-500/30'
                    : sDelta > 0.005
                    ? 'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/30'
                    : 'bg-sky-500/10 text-sky-700 dark:text-sky-300 border-sky-500/30';
                  return (
                    <span className={`px-2.5 py-1 rounded-lg border font-bold ${pillCls}`}>
                      NBM v5.1: {fmtDeg(ver.spatial_urma_mrms!.statewide_nbm_combined_mae_f)}
                      {sP != null
                        ? !sSig
                          ? ` · Tied (p=${sP.toFixed(2)})`
                          : sDelta > 0
                          ? ` · Heeler −${sDelta.toFixed(2)}°F (p=${sP < 0.001 ? '<0.001' : sP.toFixed(3)})`
                          : ` · NBM −${Math.abs(sDelta).toFixed(2)}°F (p=${sP < 0.001 ? '<0.001' : sP.toFixed(3)})`
                        : ''}
                    </span>
                  );
                })()}
                {ver.spatial_urma_mrms.statewide_fss_010_25km != null && (
                  <span className="px-2.5 py-1 rounded-lg bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30 font-bold">
                    25 km FSS ≥0.10&quot;: {(ver.spatial_urma_mrms.statewide_fss_010_25km * 100).toFixed(1)}%
                  </span>
                )}
              </div>
            </div>
            <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-2 sm:grid-cols-4'} gap-2 text-xs`}>
              {ver.spatial_urma_mrms.regions.map((rg) => {
                const rDelta = rg.matched_delta_mae_f;
                const rP = rg.spatial_dm_p_value;
                const rSig = rP != null && rP < 0.05;
                return (
                <div
                  key={rg.region}
                  className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2 space-y-0.5"
                >
                  <div className="font-bold text-slate-900 dark:text-white truncate" title={rg.region}>
                    {rg.region}
                  </div>
                  <div className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                    Heeler: <strong>{fmtDeg(rg.combined_mae_f)}</strong> ({fmtDeg(rg.tmax_mae_f)} / {fmtDeg(rg.tmin_mae_f)})
                  </div>
                  {rg.nbm_combined_mae_f != null && (
                    <div className={`font-mono text-[10.5px] ${!rSig ? 'text-slate-500 dark:text-slate-400' : rDelta != null && rDelta > 0.005 ? 'text-emerald-600 dark:text-emerald-400 font-semibold' : 'text-sky-600 dark:text-sky-400 font-semibold'}`}>
                      NBM: {fmtDeg(rg.nbm_combined_mae_f)}
                      {rDelta != null
                        ? !rSig
                          ? ` · Tied${rP != null ? ` (p=${rP.toFixed(2)})` : ''}`
                          : rDelta > 0
                          ? ` · Heeler −${rDelta.toFixed(2)}°F${rP != null ? ` (p=${rP < 0.001 ? '<0.001' : rP.toFixed(3)})` : ''}`
                          : ` · NBM −${Math.abs(rDelta).toFixed(2)}°F${rP != null ? ` (p=${rP < 0.001 ? '<0.001' : rP.toFixed(3)})` : ''}`
                        : ''}
                    </div>
                  )}
                  <div className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                    {rg.qpe_mae_in != null ? `QPE MAE ${rg.qpe_mae_in.toFixed(2)}"` : `${rg.pixel_count.toLocaleString()} px`}
                    {rg.fss_010_25km != null ? ` · FSS ${(rg.fss_010_25km * 100).toFixed(0)}%` : ''}
                  </div>
                </div>
                );
              })}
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

        {/* Diagnostic Hazard & Live OCV Safety-Gate Verification Strip */}
        {(ver?.hazard_diagnostics || ver?.ocv_audit) && (
          <div className="mt-4 pt-4 border-t border-slate-200 dark:border-slate-800 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-bold text-sm text-slate-900 dark:text-white">
                Diagnostic Hazard &amp; LLM Safety-Gate Verification (Rolling 30-Day)
              </h3>
              <span className="text-[11px] text-slate-500 dark:text-slate-400 font-mono">
                Automated SQLite Audit · USCRN IR Skin · ASOS FZFG / Onset / QVP · Live OCV
              </span>
            </div>
            <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-2 sm:grid-cols-4'} gap-2 text-xs`}>
              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2 space-y-0.5">
                <div className="font-bold text-slate-900 dark:text-white">1D METRo vs. USCRN IR Skin</div>
                <div className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                  {ver?.hazard_diagnostics && ver.hazard_diagnostics.uscrn_skin_verified_hours > 0
                    ? `MAE ${fmtDeg(ver.hazard_diagnostics.uscrn_skin_mae_f)} (${ver.hazard_diagnostics.uscrn_skin_verified_hours}h)`
                    : 'Logging +1..+12h Batesville skin'}
                </div>
                <div className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                  {ver?.hazard_diagnostics?.uscrn_latest_soil_50cm_f != null
                    ? `50 cm Soil Anchor: ${ver.hazard_diagnostics.uscrn_latest_soil_50cm_f.toFixed(1)}°F`
                    : 'NOAA USCRN Batesville 8 WNW'}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2 space-y-0.5">
                <div className="font-bold text-slate-900 dark:text-white">Freezing Fog (FZFG)</div>
                <div className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                  {ver?.hazard_diagnostics && ver.hazard_diagnostics.fzfg_verified_station_days > 0
                    ? `Brier ${fmtBrier(ver.hazard_diagnostics.fzfg_brier_score)} (${ver.hazard_diagnostics.fzfg_verified_station_days}d)`
                    : 'Logging 32-hub daily FZFG'}
                </div>
                <div className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                  {ver?.hazard_diagnostics && ver.hazard_diagnostics.fzfg_verified_station_days > 0
                    ? `Obs Events: ${ver.hazard_diagnostics.fzfg_observed_events}${ver.hazard_diagnostics.fzfg_pod_pct != null ? ` · POD ${ver.hazard_diagnostics.fzfg_pod_pct.toFixed(0)}%` : ''}`
                    : 'Graded vs ASOS FZFG / <1 mi ≤32°F'}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2 space-y-0.5">
                <div className="font-bold text-slate-900 dark:text-white">[t10–t90] Onset &amp; 360° QVP</div>
                <div className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                  {ver?.hazard_diagnostics && ver.hazard_diagnostics.arrival_windows_verified > 0
                    ? `80% Win: ${fmtPct(ver.hazard_diagnostics.arrival_capture_80pct)} (t50 ${ver.hazard_diagnostics.arrival_t50_mae_hours?.toFixed(1) ?? '—'}h)`
                    : 'Tracking pre-onset [t10–t90]'}
                </div>
                <div className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                  {ver?.hazard_diagnostics && ver.hazard_diagnostics.qvp_alerts_verified > 0
                    ? `QVP Changeovers: ${fmtPct(ver.hazard_diagnostics.qvp_changeover_hit_rate_pct)} (${ver.hazard_diagnostics.qvp_alerts_verified})`
                    : 'QVP rapid-collapse standby'}
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2 space-y-0.5">
                <div className="font-bold text-slate-900 dark:text-white">LLM Safety Gate (OCV)</div>
                <div className="font-mono text-[11px] text-slate-700 dark:text-slate-300">
                  {ver?.ocv_audit && ver.ocv_audit.briefings_audited > 0
                    ? `Clean Pass: ${ver.ocv_audit.clean_pass_rate_pct.toFixed(1)}% (${ver.ocv_audit.briefings_audited.toLocaleString()})`
                    : 'Active · 0 rewrites today'}
                </div>
                <div className="font-mono text-[10.5px] text-slate-500 dark:text-slate-400">
                  {ver?.ocv_audit
                    ? `Rewrites: ${ver.ocv_audit.claim_rewrites} · Warn Gates: ${ver.ocv_audit.active_warning_overrides}`
                    : 'Numeric, timing & NWS warning guard'}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Explicit Verification Methodology & First-Party Disclosure */}
        <div className="mt-4 pt-3 border-t border-slate-200/70 dark:border-slate-800/70 text-[11px] text-slate-500 dark:text-slate-400 leading-relaxed">
          <strong>Verification Methodology &amp; Disclosure:</strong> All Day 1–3 forecasts are locked immutable on first morning issuance at exact airport ASOS/AWOS coordinates and graded against public-domain IEM{' '}
          <span className="font-mono">AR_ASOS</span> 24-hour Central Time calendar-day observations (<span className="font-mono">00:00–23:59 CT</span>).{' '}
          <span className="font-mono">Prob. CRPS</span> is evaluated strictly on providers that log probabilistic <span className="font-mono">[p10, p90]</span> distributions (never substituting higher deterministic MAE).
          Differences with two-sided Hering–Genton / Diebold–Mariano HAC <span className="font-mono">p ≥ 0.05</span> are reported as statistical ties.
          Of the 32 tracked airports, 25 overlap historical ML-MOS training stations and 7 are permanently held out from ML-MOS training; causal trailing station bias/skill weights update strictly from prior verified days with zero look-ahead.
        </div>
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
