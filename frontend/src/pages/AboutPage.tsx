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
} from 'lucide-react';
import { MobileInstallAndPushCard } from '../components/MobileInstallAndPushCard';
import { safeExternalUrl } from '../utils/sanitize';
import { getApiBase, isTauriDesktop } from '../desktop';
import type { AboutResponse, ViewMode } from '../types';

interface Props {
  data: AboutResponse | null;
  viewMode: ViewMode;
  activeCounty: string;
  locationLabel: string;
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

export function AboutPage({ data, viewMode, activeCounty, locationLabel }: Props) {
  const isCompact = viewMode !== 'desktop';
  const donationUrl =
    safeExternalUrl(
      (import.meta.env.VITE_DONATION_URL as string | undefined) || data?.donation_url
    ) || 'https://www.paypal.com/donate/?hosted_button_id=W68MUXQBX9PRC';

  const paypalButtonId = (() => {
    try {
      const u = new URL(donationUrl);
      const host = u.hostname.toLowerCase();
      if (u.protocol === 'https:' && (host === 'paypal.com' || host.endsWith('.paypal.com'))) {
        return u.searchParams.get('hosted_button_id') || 'W68MUXQBX9PRC';
      }
    } catch {
      // fall through
    }
    return null;
  })();

  const ver = data?.verification ?? null;

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 sm:p-8 shadow-sm">
        <div className="flex items-center gap-4">
          <img
            src="/logo-heelerwn.png"
            alt="Heeler Weather Network official emblem"
            className="w-14 h-14 sm:w-16 sm:h-16 rounded-full object-cover ring-1 ring-slate-200 dark:ring-slate-700 shadow-sm shrink-0"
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
        <p className="text-sm text-slate-600 dark:text-slate-300 mt-3 leading-relaxed">
          {data?.domain_description ??
            'Independent AI-calibrated probabilistic weather forecasting for the entire State of Arkansas plus a 50-mile border buffer in all directions.'}
        </p>
        <p className="text-sm text-slate-600 dark:text-slate-300 mt-3 leading-relaxed">
          Rather than re-packaging single-source forecasts from existing weather websites, Heeler Weather Network
          blends an 8-model Physics + Dual-AI hybrid (NOAA GFS+HRRR, NOAA NBM 2.5km, NOAA AI-GFS, ECMWF IFS (Euro),
          ECMWF AIFS (Euro AI), UK Met Office 10km, DWD ICON, and CMC RDPS+GEM) with 182–203 member 4-center
          probabilistic ensembles (Euro IFS-ENS, Euro AIFS-ENS, NOAA GEFS, NOAA AI-GEFS, Canadian CMC GEPS, and UKMO ENS),
          applies custom 4-year Arkansas Hourly &amp; Multi-Hazard LightGBM ML-MOS v3 calibration (trained on 321,141 Arkansas hourly METARs + 1 km USGS DEM Cold-Drainage topography + a 30-day automatic holdout-gated retrainer for hourly temperature, dewpoint/RH, wind gusts, winter freezing-rain/sleet/snow precipitation type, and daily High/Low — beating official NOAA NBM across all 7 active heads on unseen holdout data) with Low-specific nocturnal inversion priors, real continuous hourly cloud cover, selection-bias-free forecasted sky-regime calibration, and diurnal-aware Hours 1–10 real-time ground-truth error nudging,
          ingests native 3 km NOAA REFS (14-member storm-scale ensemble GRIB2 for Arkansas supercell rotation swaths, Flash Flood Guidance exceedance, and LPMM QPF) alongside twice-daily live KLZK/KSGF/KSHV weather balloon soundings (RAOB),
          overlays live 5-minute ground-truth readings from 110+ Arkansas &amp; border FAA ASOS/AWOS airports, 37 official
          ARDOT RWIS highway weather stations, the NOAA NCEI USCRN Batesville research station, and audited Arkansas
          CWOP citizen weather stations fused through our custom PyTorch-trained Arkansas Neural-Kernel 3D Terrain Kriging
          microclimate model (trained on 487,433 3-year Arkansas station-hours + 1 km USGS 3DEP DEM topography and verified on
          8 completely unseen Arkansas stations) guarded by a strict 6-gate automated spatial/dewpoint/model quality-control engine (with graduated 4–15 mile 2.5km
          terrain blending, FAA-only wind protection, and rolling 30-day daily, hourly &amp; MRMS QPE/SPC storm verification), pairs them directly with official NOAA NEXRAD Level II dual-pol radar (with live beam
          height), live 5-minute NOAA GOES-19 (GOES-East) ABI Satellite (IR Cloud Tops, Fog/Low-Stratus BTD, Daytime Visible, Active Wildfire Hotspots) &amp; 20-second GLM Total Lightning (also powering Hours 1–6 daytime cloud/fog temperature nudging), and our custom PyTorch-trained Phase 3 v2 Heeler AI 0–2 Hour Multi-Sensor Storm Nowcaster (trained on 42 multi-season Arkansas tornado, supercell &amp; flash-flood outbreaks fusing 1 km NOAA MRMS + GOES-16/19 IR &amp; GLM Lightning + USGS DEM terrain — outperforming classical optical-flow advection by +21.5% Rain CSI, +29.7% Storm CSI, +84% Convective Initiation CSI, and +94% Severe-Core CSI on unseen 2025–2026 outbreaks), SPC Day 1–3 &amp; Days 4–8 outlooks &amp; Mesoscale Discussions compared side-by-side against our independent Heeler 3-Center Severe Ensemble (ECMWF IFS · NOAA GFS · Canadian GEM), Days 6–10 &amp; 8–14 203-member pattern, 3-model IFS/AIFS/GFS upper-air steering &amp; 103-member Arkansas Snow Potential outlooks plus 1-Month (ECMWF EC46 + SEAS5) and 3-Month Seasonal (ECMWF SEAS5 + NOAA CPC + live Pacific ENSO) outlooks, WPC Flash Flood outlooks, NOAA SWPC Space Weather, Aurora, Interactive Arkansas Star Dome, 7-Day Moon Phase Calendar &amp; 13-Shower Meteor Forecast, UCAR/NOAA GFS severe
          diagnostics, and EPA AirNow/Arkansas DEQ air-quality monitors, and synthesizes plain-English briefings using
          our pair of custom Arkansas-trained FOSS meteorologist LLMs (primary heeler-met:14b-v3 Q8_0 across 4× parallel GPU slots + dedicated heeler-met-surge:7b Q5_K_M across 4× storm-surge overflow slots, backed by our 42-playbook 6-WFO Meteorology RAG + live 0–2 hr AI radar nowcast &amp; GOES-19 satellite/GLM context) on self-hosted
          hardware running a Rust backend.
        </p>

        {/* Live System & Redundancy Health */}
        <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-3'} gap-3 mt-6`}>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4">
            <div className="flex items-center gap-2 text-xs font-bold text-slate-500 dark:text-slate-400">
              <Cpu className="w-4 h-4 text-cyan-500" /> Local FOSS AI Engine
            </div>
            <p className="text-lg font-extrabold mt-1 text-slate-900 dark:text-white">
              {data?.ollama_online ? 'Online (GPU Pool)' : 'Failover Standby'}
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 font-mono mt-0.5 truncate">
              {data?.active_models.join(', ') || 'NWS Redundant Failover'}
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4">
            <div className="flex items-center gap-2 text-xs font-bold text-slate-500 dark:text-slate-400">
              <ShieldCheck className="w-4 h-4 text-emerald-500" /> Multi-Tier Redundancy
            </div>
            <p className="text-lg font-extrabold mt-1 text-emerald-600 dark:text-emerald-400">
              4-Tier Auto-Failover
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Direct NWS, MET Norway, EPA/UCAR, IEM &amp; Cloudflare backup
            </p>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4">
            <div className="flex items-center gap-2 text-xs font-bold text-slate-500 dark:text-slate-400">
              <Database className="w-4 h-4 text-violet-500" /> Verification Archive
            </div>
            <p className="text-lg font-extrabold font-mono mt-1 text-slate-900 dark:text-white">
              {data?.archived_forecasts ?? 0}
            </p>
            <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
              Forecasts logged in SQLite for skill verification
            </p>
          </div>
        </div>

        {/* Custom In-House Arkansas AI Weather Model Suite (Phases 1–3) */}
        <div className="mt-6 pt-5 border-t border-slate-200 dark:border-slate-800">
          <div className="text-xs font-bold uppercase tracking-wider text-violet-600 dark:text-violet-400 mb-3">
            Custom Arkansas AI Weather Model Suite · Trained In-House &amp; Verified on Unseen Data
          </div>
          <div className={`grid ${viewMode === 'phone' ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-3`}>
            <div className="rounded-xl border border-cyan-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
              <div className="text-[11px] font-bold uppercase tracking-wide text-cyan-600 dark:text-cyan-400">
                Phase 1 · ML-MOS v3 (LightGBM)
              </div>
              <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                Hourly &amp; Multi-Hazard Calibration
              </p>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                Trained on 321,141 4-year Arkansas hourly METARs + 1 km USGS DEM Cold-Drainage topography. Beats official NOAA NBM across all 7 active heads on unseen holdout data (Daily Low 3.58→2.86°F, Hourly Temp 2.40→2.19°F, Wind Gusts -40%, Winter Frozen Brier -73%).
              </p>
            </div>
            <div className="rounded-xl border border-emerald-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
              <div className="text-[11px] font-bold uppercase tracking-wide text-emerald-600 dark:text-emerald-400">
                Phase 2 · 3D Neural Terrain Kriging
              </div>
              <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                Arkansas Microclimate Spatial Model
              </p>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                PyTorch atmospheric-regime hyper-network compiled to &lt;25 µs pure Rust across 487,433 3-year Arkansas station-hours. Adapts 3D wind/elevation/hollow covariance live — beating both raw IDW (2.09→1.92°F) and IDW+Topo on 8 completely unseen Arkansas stations.
              </p>
            </div>
            <div className="rounded-xl border border-violet-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
              <div className="text-[11px] font-bold uppercase tracking-wide text-violet-600 dark:text-violet-400">
                Phase 3 v2 · AI Future Radar (+2 hr)
              </div>
              <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                Multi-Sensor NEXRAD + GOES-19 Nowcaster
              </p>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                3.00M-param semi-Lagrangian flow + GOES-19 IR/GLM residual fusion network trained on 42 real 2023–2026 Arkansas tornado &amp; flash-flood outbreaks (1 km MRMS + GOES-16/19 Band 13 IR + GLM Lightning + DEM). Beats both v1 and optical flow (+21.5% Rain CSI, +29.7% Storm CSI, +84% Convective Initiation CSI, +94% Severe-Core CSI, 9.46 dBZ Wet MAE) on unseen outbreaks.
              </p>
            </div>
            <div className="rounded-xl border border-amber-500/25 bg-slate-50 dark:bg-slate-950/60 p-4">
              <div className="text-[11px] font-bold uppercase tracking-wide text-amber-600 dark:text-amber-400">
                Dual Arkansas Meteorologist LLMs (14B + 7B Surge)
              </div>
              <p className="text-sm font-bold text-slate-900 dark:text-white mt-1">
                heeler-met:14b-v3 &amp; heeler-met-surge:7b
              </p>
              <p className="text-xs text-slate-600 dark:text-slate-300 mt-1.5 leading-relaxed">
                Both custom QLoRA fine-tuned on all 6 bordering Arkansas WFO AFDs (LZK, TSA, MEG, SHV, JAN, SGF), WPC Flash-Flood MPDs, SPC MDs, CPC Extended Discussions &amp; live RAOB soundings. Primary 14.8B Q8_0 serves 4× parallel slots while dedicated 7.6B Q5_K_M surge analyst adds 4× overflow slots (8 concurrent AI slots total) to handle storm-day traffic spikes seamlessly with the same Arkansas meteorology training.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Support / Donate CTA */}
      <section className="rounded-2xl border border-cyan-500/30 bg-gradient-to-br from-slate-900 to-cyan-950/50 text-white p-6 sm:p-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 text-cyan-300 text-xs font-bold uppercase tracking-wider">
            <Heart className="w-4 h-4 text-rose-400" /> Community-Supported Independent Weather
          </div>
          <h3 className="text-xl font-extrabold mt-1">Support Heeler Weather Network</h3>
          <p className="text-xs sm:text-sm text-slate-300 mt-1 max-w-xl">
            Heeler Weather Network is independently built and hosted on self-owned FOSS AI hardware with no invasive
            ad trackers. Contributions help cover electricity, server infrastructure, and Cloudflare hosting.
          </p>
        </div>
        {paypalButtonId ? (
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
            <h3 className="font-bold text-lg text-slate-900 dark:text-white mt-0.5">
              Arkansas Forecast Accuracy Scorecard (Rolling {ver?.window_days ?? 30}-Day)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Automated Day 1–3 grading against official Arkansas ASOS daily observations (IEM AR_ASOS) — Heeler
              Weather Network vs. National Weather Service &amp; each individual model.
            </p>
          </div>
          {ver?.last_verification_run && (
            <span className="shrink-0 inline-flex items-center gap-1.5 text-[11px] font-mono text-slate-500 dark:text-slate-400 bg-slate-100 dark:bg-slate-950/70 px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-800">
              <Clock className="w-3.5 h-3.5 text-cyan-500" />
              Last cycle: {new Date(ver.last_verification_run).toLocaleString()}
            </span>
          )}
        </div>

        {/* Telemetry Summary Pills */}
        <div className={`grid ${viewMode === 'phone' ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-4'} gap-2.5 mb-4`}>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">AR ASOS Hubs</div>
            <div className="text-base font-extrabold font-mono text-slate-900 dark:text-white mt-0.5">
              {ver?.stations_tracked ?? 10}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">Observed Station-Days</div>
            <div className="text-base font-extrabold font-mono text-slate-900 dark:text-white mt-0.5">
              {ver?.observed_station_days ?? 0}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">Queued Day 1–3</div>
            <div className="text-base font-extrabold font-mono text-slate-900 dark:text-white mt-0.5">
              {ver?.pending_forecasts ?? 0}
            </div>
          </div>
          <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 px-3.5 py-2.5">
            <div className="text-[11px] font-semibold text-slate-500 dark:text-slate-400">Adaptive Calibration</div>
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
              {ver.providers.map((p) => {
                const isHeeler = p.provider_id === 'heeler_ai';
                const isNws = p.provider_id === 'nws_official';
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
                      <span className="font-bold text-slate-900 dark:text-white">{p.label}</span>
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
                      <div>Combined MAE: <strong>{fmtDeg(p.combined_mae_f)}</strong></div>
                      <div>Within ±3°F: <strong className="text-emerald-600 dark:text-emerald-400">{fmtPct(p.within_3f_pct)}</strong></div>
                      <div>High / Low MAE: {fmtDeg(p.high_mae_f)} / {fmtDeg(p.low_mae_f)}</div>
                      <div>Brier: {fmtBrier(p.precip_brier)} · n={p.samples}</div>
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
                  <th className="py-2.5 px-3 font-bold">Provider</th>
                  <th className="py-2.5 px-3 font-bold text-right">Combined MAE</th>
                  <th className="py-2.5 px-3 font-bold text-right">High MAE</th>
                  <th className="py-2.5 px-3 font-bold text-right">Low MAE</th>
                  <th className="py-2.5 px-3 font-bold text-right">Within ±3°F</th>
                  <th className="py-2.5 px-3 font-bold text-right">Precip Brier</th>
                  <th className="py-2.5 px-3 font-bold text-right">Hi / Lo Bias</th>
                  <th className="py-2.5 px-3 font-bold text-right">Samples</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200/70 dark:divide-slate-800/70">
                {ver.providers.map((p) => {
                  const isHeeler = p.provider_id === 'heeler_ai';
                  const isNws = p.provider_id === 'nws_official';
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
                      <td className="py-2.5 px-3 text-right font-mono font-bold text-slate-900 dark:text-white">
                        {fmtDeg(p.combined_mae_f)}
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
                      <td className="py-2.5 px-3 text-right font-mono text-slate-700 dark:text-slate-300">
                        {fmtBrier(p.precip_brier)}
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
              <span className="font-semibold">National Weather Service (NWS)</span>, and all 8 component models across
              10 Arkansas ASOS hubs (KLIT, KSRC, KFYV, KFSM, KJBR, KHOT, KPBF, KTXK, KELD, KHRO). As each target date
              finishes and official IEM <span className="font-mono">AR_ASOS</span> observations publish, head-to-head
              MAE, ±3°F hit rate, Brier scores, and rolling 30-day adaptive skill weights populate automatically here.
            </p>
          </div>
        )}
      </section>

      {/* Phone & Tablet Home Screen Install Guide + Free Web Push Severe Alerts */}
      <div id="severe-alerts-signup" className="scroll-mt-28">
        <MobileInstallAndPushCard
          activeCounty={activeCounty}
          locationLabel={locationLabel}
          viewMode={viewMode}
        />
      </div>

      {/* Native Desktop App (Linux & Windows) */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
              <Monitor className="w-4 h-4" /> Native Desktop App · Rust / Tauri v2 (100% FOSS)
            </div>
            <h3 className="font-bold text-lg text-slate-900 dark:text-white mt-0.5">
              Heeler Weather Network for Linux &amp; Windows
            </h3>
            <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 mt-1 max-w-2xl leading-relaxed">
              Run Heeler Weather Network natively outside your browser with{' '}
              <span className="font-semibold">24/7 system-tray monitoring</span> and{' '}
              <span className="font-semibold">native OS severe weather warning notifications</span> — connecting to{' '}
              <span className="font-mono">https://heelerwn.com</span> with automatic direct NWS failover if the server
              is ever unreachable.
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
              <div className="font-bold text-slate-900 dark:text-white">Linux Native Packages</div>
              <p className="text-slate-600 dark:text-slate-400 mt-1">
                Supports Fedora, Ubuntu, Debian, Arch, and KDE/GNOME desktops via{' '}
                <span className="font-mono">.rpm</span>, <span className="font-mono">.deb</span>, and{' '}
                <span className="font-mono">.AppImage</span> with system-tray &amp; libnotify severe alerts.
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
              <div className="font-bold text-slate-900 dark:text-white">Windows 10 / 11 Native Installers</div>
              <p className="text-slate-600 dark:text-slate-400 mt-1">
                Lightweight WebView2 desktop installers (<span className="font-mono">.exe</span> &amp;{' '}
                <span className="font-mono">.msi</span>) with taskbar tray mode, launch-at-login, and Windows Action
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
          <span>100% Free &amp; Open-Source Software (MIT License) · Built in Rust &amp; React · SHA256 Checksums &amp; Built-In Update Alerts</span>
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
          Authoritative Meteorological &amp; GIS Inputs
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
          {data?.disclaimer ??
            'For life-safety decisions during tornadoes, flash floods, or severe weather, always follow official National Weather Service warnings and local emergency management.'}
        </p>
      </section>
    </div>
  );
}
