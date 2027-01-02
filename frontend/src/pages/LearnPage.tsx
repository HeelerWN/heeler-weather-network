import { useEffect, useMemo, useState } from 'react';
import type { ViewMode } from '../types';
import {
  AlertTriangle,
  BookOpen,
  CloudRain,
  Compass,
  Droplets,
  ExternalLink,
  GraduationCap,
  Layers,
  Maximize2,
  Radio,
  Search,
  ShieldAlert,
  Thermometer,
  X,
} from 'lucide-react';

interface ResourceLink {
  title: string;
  org: string;
  url: string;
  summary: string;
  cost: string;
}

const EDUCATION_GROUPS: { heading: string; subtitle: string; items: ResourceLink[] }[] = [
  {
    heading: 'Free Online Meteorology Courses & Textbooks',
    subtitle: 'Official U.S. federal research labs and university consortia — zero paywalls',
    items: [
      {
        title: 'NOAA JetStream — Online School for Weather',
        org: 'NOAA / National Weather Service',
        url: 'https://www.noaa.gov/jetstream',
        summary:
          'Comprehensive, plain-English online textbook covering the atmosphere, clouds, fronts, thunderstorms, winter weather, and reading weather maps.',
        cost: '100% Free',
      },
      {
        title: 'NOAA JetStream — Doppler & Dual-Pol Radar Guide',
        org: 'NOAA / National Weather Service',
        url: 'https://www.noaa.gov/jetstream/doppler',
        summary:
          'Step-by-step official guide to how WSR-88D NEXRAD radar works, including reflectivity, velocity, tilts, beam height, and dual-polarization.',
        cost: '100% Free',
      },
      {
        title: 'NSSL Severe Weather 101',
        org: 'NOAA National Severe Storms Laboratory',
        url: 'https://www.nssl.noaa.gov/education/svrwx101/',
        summary:
          'Research-backed primers on thunderstorms, tornadoes, hail, damaging winds, lightning, flooding, and winter storms written for the public.',
        cost: '100% Free',
      },
      {
        title: 'UCAR COMET MetEd (Interactive Forecaster Training)',
        org: 'UCAR / COMET Program',
        url: 'https://www.meted.ucar.edu/',
        summary:
          'University-grade interactive lessons on radar interpretation, mesoscale meteorology, and forecasting used by operational NWS meteorologists.',
        cost: 'Free (Free Account)',
      },
    ],
  },
  {
    heading: 'Free Storm Spotter Training & Arkansas Offices',
    subtitle: 'Official local training and severe weather scientific references',
    items: [
      {
        title: 'NWS Little Rock — Free Arkansas SKYWARN Classes',
        org: 'NWS Little Rock (KLZK)',
        url: 'https://www.weather.gov/lzk/skywarn.htm',
        summary:
          'Official schedule and materials for free virtual and in-person storm spotter training hosted specifically for Arkansas residents.',
        cost: '100% Free',
      },
      {
        title: 'NWS National SKYWARN Storm Spotter Program',
        org: 'National Weather Service',
        url: 'https://www.weather.gov/SKYWARN',
        summary:
          'Official spotter field guides, cloud-feature identification, and reporting standards for volunteer storm spotters.',
        cost: '100% Free',
      },
      {
        title: 'SPC Convective Outlooks & Products Guide',
        org: 'NOAA Storm Prediction Center',
        url: 'https://www.spc.noaa.gov/misc/about.html',
        summary:
          'Official explanation of Day 1–8 severe weather outlooks, categorical risk levels (Marginal–High), and Mesoscale Discussions.',
        cost: '100% Free',
      },
      {
        title: 'SPC Online Tornado FAQ',
        org: 'NOAA Storm Prediction Center',
        url: 'https://www.spc.noaa.gov/faq/tornado/',
        summary:
          'Vetted scientific answers to common tornado, supercell, Enhanced Fujita (EF) scale, and tornado-safety questions.',
        cost: '100% Free',
      },
    ],
  },
  {
    heading: 'Forecasting Concepts & Preparedness References',
    subtitle: 'Quick authoritative primers on everyday forecast terms and safety',
    items: [
      {
        title: 'Why Dew Point Matters More Than Relative Humidity',
        org: 'National Weather Service (La Crosse)',
        url: 'https://www.weather.gov/arx/why_dewpoint_vs_humidity',
        summary:
          'Explains why dew point is the most reliable measure of mugginess and storm moisture compared to relative humidity.',
        cost: '100% Free',
      },
      {
        title: 'Understanding Probability of Precipitation (PoP)',
        org: 'National Weather Service (Paducah)',
        url: 'https://www.weather.gov/media/pah/WeatherEducation/pop.pdf',
        summary:
          'Official NWS one-page guide explaining the PoP = Confidence × Area formula with clear everyday examples.',
        cost: '100% Free PDF',
      },
      {
        title: 'What Is the U.S. Drought Monitor (D0–D4)?',
        org: 'National Drought Mitigation Center (UNL)',
        url: 'https://droughtmonitor.unl.edu/About/WhatistheUSDM.aspx',
        summary:
          'How D0 (Abnormally Dry) through D4 (Exceptional Drought) categories are determined each week from precipitation, soil moisture, and streamflow.',
        cost: '100% Free',
      },
      {
        title: 'NOAA WPC Excessive Rainfall Outlooks (Flash Flood Risk)',
        org: 'NOAA Weather Prediction Center',
        url: 'https://www.wpc.ncep.noaa.gov/qpf/excessive_rainfall_outlook_ero.php',
        summary:
          'Official Day 1–3 probabilistic flash flood risk categories (Marginal, Slight, Moderate, High) showing where rainfall could exceed flash flood guidance.',
        cost: '100% Free',
      },
      {
        title: 'NOAA WPC Winter Storm Severity Index (WSSI)',
        org: 'NOAA Weather Prediction Center',
        url: 'https://www.wpc.ncep.noaa.gov/wwd/wssi/wssi.php',
        summary:
          'Translates snow load, ice weight, and blowing snow into Minor, Moderate, Major, and Extreme real-world travel and infrastructure disruption levels.',
        cost: '100% Free',
      },
      {
        title: 'NOAA NWS / CDC HeatRisk & Wet Bulb Globe Temperature (WBGT)',
        org: 'NOAA / CDC',
        url: 'https://www.wpc.ncep.noaa.gov/heatrisk/',
        summary:
          'Official 0–4 heat-health impact scale (accounting for overnight cooling) alongside direct-sunlight WBGT heat stress guidance.',
        cost: '100% Free',
      },
      {
        title: 'NOAA SPC Fire Weather Outlooks (Day 1–2)',
        org: 'NOAA Storm Prediction Center',
        url: 'https://www.spc.noaa.gov/products/fire_wx/overview.html',
        summary:
          'Explains Elevated, Critical (Red Flag), Extremely Critical, and Dry Thunderstorm fire-spread outlooks.',
        cost: '100% Free',
      },
      {
        title: 'NOAA Space Weather Scales & Aurora Forecast (SWPC)',
        org: 'NOAA Space Weather Prediction Center',
        url: 'https://www.swpc.noaa.gov/noaa-scales-explanation',
        summary:
          'Official plain-English guide to NOAA Geomagnetic Storm (G1–G5), Radio Blackout (R1–R5), and Solar Radiation (S1–S5) scales and Kp aurora thresholds.',
        cost: '100% Free',
      },
      {
        title: 'NWS Weather Safety & Ready.gov Severe Weather',
        org: 'National Weather Service / FEMA',
        url: 'https://www.weather.gov/safety/',
        summary:
          'Official life-safety action checklists for tornadoes, flash floods, lightning, extreme heat, winter storms, and wildfire smoke.',
        cost: '100% Free',
      },
    ],
  },
];

const SPC_LEVELS = [
  {
    level: '1',
    code: 'MRGL',
    name: 'Marginal',
    color: '#22c55e',
    desc: 'Isolated severe storms possible; limited in duration, coverage, or intensity.',
  },
  {
    level: '2',
    code: 'SLGT',
    name: 'Slight',
    color: '#eab308',
    desc: 'Scattered severe storms possible; short-lived or isolated intense cells.',
  },
  {
    level: '3',
    code: 'ENH',
    name: 'Enhanced',
    color: '#f97316',
    desc: 'Numerous severe storms possible; more persistent and/or widespread with a few intense storms.',
  },
  {
    level: '4',
    code: 'MDT',
    name: 'Moderate',
    color: '#ef4444',
    desc: 'Widespread severe storms likely; long-lived, widespread, and intense hazards possible.',
  },
  {
    level: '5',
    code: 'HIGH',
    name: 'High',
    color: '#d946ef',
    desc: 'Widespread, dangerous, and potentially historic severe weather outbreak expected.',
  },
];

const RADAR_PRODUCTS_GUIDE = [
  {
    name: 'Base Reflectivity',
    badge: 'dBZ',
    dotColor: '#22c55e',
    swatches: [
      { hex: '#049ce8', label: '10' },
      { hex: '#00ecde', label: '20' },
      { hex: '#00e600', label: '30' },
      { hex: '#ffff00', label: '45' },
      { hex: '#ff8200', label: '50' },
      { hex: '#ff0000', label: '55' },
      { hex: '#ff00ff', label: '65+' },
    ],
    whatItShows:
      'Measures how much microwave energy bounces back to the radar from rain, snow, hail, or airborne debris.',
    howToRead: [
      '5–20 dBZ (Blue/Teal): Light drizzle, mist, or harmless clear-air ground clutter/insects near the radar dome.',
      '25–40 dBZ (Green): Steady light-to-moderate rain (or moderate-to-heavy snow in winter).',
      '45–55 dBZ (Yellow/Orange): Heavy downpours and gusty thunderstorms.',
      '60–70+ dBZ (Red/Magenta/White): Intense thunderstorm core — strong indicator of hail.',
    ],
    watchFor:
      'Hook echoes (curved appendage on the southwest side of a supercell), bow echoes (comma/bow shape signaling damaging straight-line winds), and "training" storms repeatedly crossing the same county (flash flooding).',
  },
  {
    name: 'Base Velocity & Storm-Relative Velocity (SRV)',
    badge: 'kt',
    dotColor: '#06b6d4',
    swatches: [
      { hex: '#00ffff', label: '-65' },
      { hex: '#00d700', label: '-30' },
      { hex: '#1c4a30', label: '-10' },
      { hex: '#3a4452', label: '0' },
      { hex: '#af0000', label: '+10' },
      { hex: '#f51414', label: '+30' },
      { hex: '#ff4ba5', label: '+65' },
    ],
    whatItShows:
      'Uses the Doppler effect to measure wind speed moving directly toward or away from the radar dome.',
    howToRead: [
      'Green / Cyan (Negative values): Wind blowing TOWARD the radar site.',
      'Red / Pink (Positive values): Wind blowing AWAY from the radar site.',
      'Gray / Charcoal (0 kt): Wind blowing perpendicular to the radar beam (not necessarily calm!).',
    ],
    watchFor:
      'A tight "couplet" — bright green immediately touching bright red — indicates strong rotation (mesocyclone or tornado). Switch to SRV (Storm-Relative Velocity) to subtract the storm\'s forward speed so hidden low-level rotation pops out clearly.',
  },
  {
    name: 'Correlation Coefficient (CC)',
    badge: 'Dual-Pol',
    dotColor: '#a855f7',
    swatches: [
      { hex: '#0284c7', label: '0.40' },
      { hex: '#22d3ee', label: '0.70' },
      { hex: '#facc15', label: '0.85' },
      { hex: '#f97316', label: '0.92' },
      { hex: '#dc2626', label: '0.96' },
      { hex: '#9333ea', label: '0.99' },
      { hex: '#f5d0fe', label: '1.00' },
    ],
    whatItShows:
      'Compares horizontal and vertical radar pulses to measure how uniform the shapes and sizes of targets are.',
    howToRead: [
      '0.97–1.00 (Red / Purple / Pink): Uniform meteorological targets — pure rain or uniform snow.',
      '0.85–0.96 (Yellow / Orange): Mixed precipitation (sleet/melting snow "bright band") or large irregular hail.',
      'Below 0.80 (Cyan / Blue): Non-meteorological targets — bugs, birds, smoke, or lofted tornado debris.',
    ],
    watchFor:
      'A tight blue/cyan drop in CC directly co-located with a tight Velocity/SRV rotation couplet and a hook echo is a Tornado Debris Signature (TDS) — strong confirmation of a tornado lofting debris on the ground.',
  },
  {
    name: 'Differential Reflectivity (ZDR)',
    badge: 'dB',
    dotColor: '#f59e0b',
    swatches: [
      { hex: '#312e81', label: '-2' },
      { hex: '#38bdf8', label: '0' },
      { hex: '#22c55e', label: '+1' },
      { hex: '#eab308', label: '+2.5' },
      { hex: '#ef4444', label: '+4' },
      { hex: '#e879f9', label: '+6' },
    ],
    whatItShows:
      'Compares the horizontal width of falling targets to their vertical height.',
    howToRead: [
      'High Positive (+2 to +5 dB, Yellow/Red): Large raindrops flattened like hamburger buns as they fall.',
      'Near 0 dB (Blue/Green): Small round drizzle drops or tumbling hailstones (no preferred flat orientation).',
      'Negative (< 0 dB, Indigo): Vertically oriented ice crystals or tumbling debris.',
    ],
    watchFor:
      'A "ZDR Arc" (ribbon of high ZDR along the southern edge of a supercell) signals strong size-sorting from intense storm inflow, while a sudden drop toward 0 dB inside a 65+ dBZ core points to large hail.',
  },
  {
    name: '3D ZDR Column Depth (Updraft)',
    badge: 'km',
    dotColor: '#0ea5e9',
    swatches: [
      { hex: '#0ea5e9', label: '0.5' },
      { hex: '#22d3ee', label: '1.2' },
      { hex: '#facc15', label: '2.0' },
      { hex: '#f97316', label: '3.0' },
      { hex: '#ec4899', label: '3.8' },
      { hex: '#ffffff', label: '4.5+' },
    ],
    whatItShows:
      'Volumetric height (km) of supercooled liquid raindrops lofted above the 0°C freezing level by a storm’s updraft across all NEXRAD elevation tilts.',
    howToRead: [
      '0.5–1.5 km (Blue/Cyan): Developing convective updraft.',
      '2.0–3.0 km (Yellow/Orange): Strong supercell updraft actively growing large hailstones.',
      '3.5+ km (Pink/White): Violent rotating updraft — validated 10–25 minute precursor before severe hail fallout or mesocyclone intensification.',
    ],
    watchFor:
      'A sudden surge in 3D ZDR Column Depth above 2.5–3.5 km often warns of incoming large hail or strengthening tornado potential 10–25 minutes before it reaches the ground.',
  },
  {
    name: 'Hybrid Dual-Pol Rain Rate R(A) / R(KDP)',
    badge: 'in/hr',
    dotColor: '#22c55e',
    swatches: [
      { hex: '#38bdf8', label: '0.1' },
      { hex: '#22c55e', label: '0.5' },
      { hex: '#facc15', label: '1.3' },
      { hex: '#f97316', label: '2.3' },
      { hex: '#ef4444', label: '3.5' },
      { hex: '#d946ef', label: '5.0+' },
    ],
    whatItShows:
      'Instantaneous rainfall rate (inches per hour) derived from a hybrid Dual-Pol Specific Attenuation R(A) and Specific Differential Phase R(KDP) retrieval rather than reflectivity alone.',
    howToRead: [
      '0.1–0.5 in/hr (Blue/Green): Steady light-to-moderate rainfall.',
      '1.3–2.3 in/hr (Yellow/Orange): Heavy rain capable of street flooding and creek rises.',
      '3.5–5.0+ in/hr (Red/Magenta): Extreme flash-flood rainfall rate.',
    ],
    watchFor:
      'Specific Attenuation R(A) reduces sensitivity to radar calibration offset and partial Ozark/Ouachita beam blockage in pure liquid rain below the melting layer, while automatic transition to R(KDP) in high-reflectivity cores (≥50 dBZ) reduces hail-contamination spikes.',
  },
  {
    name: 'Spectrum Width (SW)',
    badge: 'kt',
    dotColor: '#f43f5e',
    swatches: [
      { hex: '#1e293b', label: '0' },
      { hex: '#0ea5e9', label: '8' },
      { hex: '#22c55e', label: '15' },
      { hex: '#f59e0b', label: '22' },
      { hex: '#ec4899', label: '30' },
    ],
    whatItShows:
      'Measures velocity spread (turbulence and wind shear) inside each individual radar gate.',
    howToRead: [
      'Low (0–8 kt, Dark/Blue): Smooth, uniform airflow.',
      'Moderate (10–16 kt, Green/Yellow): Gust fronts, outflow boundaries, or moderate turbulence.',
      'High (18+ kt, Orange/Pink): Intense shear, mesocyclone boundaries, or strong downdraft turbulence.',
    ],
    watchFor:
      'Sharp ribbons of elevated Spectrum Width help pinpoint storm gust fronts and areas of rapid directional wind change.',
  },
];

interface RadarAnnotationCircle {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  stroke: string;
  labelX: number;
  labelY: number;
  lineEndX: number;
  lineEndY: number;
  title: string;
  sub?: string;
  align?: 'start' | 'middle' | 'end';
}

interface RadarExample {
  id: string;
  title: string;
  productTag: string;
  eventMeta: string;
  imageUrl: string;
  caption: string;
  annotations: RadarAnnotationCircle[];
}

const RADAR_EXAMPLES: RadarExample[] = [
  {
    id: 'hook-echo',
    title: '1. Hook Echo & Severe Hail Core',
    productTag: 'Base Reflectivity (dBZ)',
    eventMeta: 'Real Archive: KLZK (Little Rock, AR) · Mar 31, 2023 · 2:38 PM CDT (EF-3 Supercell)',
    imageUrl: '/radar-examples/ar-2023-03-31-hook-reflectivity.png',
    caption:
      'Notice the classic curved hook wrapping around the inflow notch on the southwest flank of the storm (yellow circle) — the prime tornado zone — while the 55–65+ dBZ red/orange core just northeast carries heavy rain and hail.',
    annotations: [
      {
        cx: 242,
        cy: 344,
        rx: 46,
        ry: 34,
        stroke: '#fde047',
        lineEndX: 356,
        lineEndY: 422,
        labelX: 364,
        labelY: 418,
        title: 'Hook Echo & Inflow Notch',
        sub: 'Supercell tornado zone',
        align: 'start',
      },
      {
        cx: 288,
        cy: 246,
        rx: 52,
        ry: 42,
        stroke: '#fb7185',
        lineEndX: 432,
        lineEndY: 148,
        labelX: 440,
        labelY: 144,
        title: 'Severe Core / Hail',
        sub: '55–65+ dBZ intense core',
        align: 'start',
      },
    ],
  },
  {
    id: 'velocity-couplet',
    title: '2. Gate-to-Gate Rotation Couplet',
    productTag: 'Storm-Relative Velocity (SRV)',
    eventMeta: 'Same Sweep: KLZK (Little Rock, AR) · Mar 31, 2023 · 2:38 PM CDT',
    imageUrl: '/radar-examples/ar-2023-03-31-couplet-srv.png',
    caption:
      'Viewed at the exact same moment in SRV, bright cyan/green wind blowing toward the KLZK dome sits directly against bright red/pink wind blowing away — a textbook tight rotation couplet inside the hook echo.',
    annotations: [
      {
        cx: 248,
        cy: 354,
        rx: 40,
        ry: 40,
        stroke: '#fde047',
        lineEndX: 375,
        lineEndY: 398,
        labelX: 383,
        labelY: 394,
        title: 'Tornado Rotation Couplet',
        sub: 'Bright green/cyan touching red/pink',
        align: 'start',
      },
      {
        cx: 186,
        cy: 362,
        rx: 20,
        ry: 20,
        stroke: '#38bdf8',
        lineEndX: 112,
        lineEndY: 448,
        labelX: 112,
        labelY: 468,
        title: 'KLZK Radar Dome',
        sub: 'Green = toward · Red = away',
        align: 'middle',
      },
    ],
  },
  {
    id: 'debris-ball',
    title: '3. Tornado Debris Signature (TDS)',
    productTag: 'Correlation Coefficient (CC)',
    eventMeta: 'Same Sweep: KLZK (Little Rock, AR) · Mar 31, 2023 · 2:38 PM CDT',
    imageUrl: '/radar-examples/ar-2023-03-31-debris-cc.png',
    caption:
      'Normal rain appears solid purple/magenta (CC near 0.99). Directly inside the rotation couplet, CC drops sharply into blue/cyan/yellow (< 0.80) — a "debris ball" confirming lofted tornado debris on the ground.',
    annotations: [
      {
        cx: 232,
        cy: 324,
        rx: 46,
        ry: 46,
        stroke: '#fde047',
        lineEndX: 372,
        lineEndY: 382,
        labelX: 380,
        labelY: 378,
        title: 'Tornado Debris Ball (TDS)',
        sub: 'CC drops < 0.80 (blue/cyan/yellow)',
        align: 'start',
      },
      {
        cx: 470,
        cy: 175,
        rx: 52,
        ry: 42,
        stroke: '#e2e8f0',
        lineEndX: 558,
        lineEndY: 96,
        labelX: 564,
        labelY: 92,
        title: 'Uniform Rain Shield',
        sub: 'Solid magenta (CC ~0.99)',
        align: 'start',
      },
    ],
  },
  {
    id: 'bow-echo',
    title: '4. Bow Echo & Straight-Line Winds',
    productTag: 'Base Reflectivity (dBZ)',
    eventMeta: 'Real Archive: KLZK (Central AR) · Jun 18, 2023 · 4:27 AM CDT (Derecho)',
    imageUrl: '/radar-examples/ar-2023-06-18-bow-echo.png',
    caption:
      'When a squall line surges forward into a curved archer\'s bow shape, the strongest damaging straight-line winds (60–80+ mph) concentrate along the leading bow apex, driven by a rear-inflow jet pushing into the back edge.',
    annotations: [
      {
        cx: 518,
        cy: 306,
        rx: 74,
        ry: 102,
        stroke: '#fde047',
        lineEndX: 602,
        lineEndY: 132,
        labelX: 604,
        labelY: 112,
        title: 'Bow Echo Apex',
        sub: 'Peak straight-line wind threat',
        align: 'middle',
      },
      {
        cx: 404,
        cy: 262,
        rx: 54,
        ry: 44,
        stroke: '#38bdf8',
        lineEndX: 254,
        lineEndY: 158,
        labelX: 246,
        labelY: 154,
        title: 'Rear-Inflow Notch',
        sub: 'Wind surge bowing line east',
        align: 'end',
      },
    ],
  },
];

function AnnotatedRadarFigure({ example, large = false }: { example: RadarExample; large?: boolean }) {
  return (
    <div className="relative w-full aspect-[800/520] bg-[#10141b] overflow-hidden select-none">
      <img
        src={example.imageUrl}
        alt={`${example.title} — ${example.eventMeta}`}
        loading="lazy"
        className="w-full h-full object-cover heeler-radar-crisp"
      />
      <svg
        viewBox="0 0 800 520"
        className="absolute inset-0 w-full h-full pointer-events-none"
        aria-hidden="true"
      >
        <defs>
          <filter id={`shadow-${example.id}-${large ? 'lg' : 'sm'}`} x="-20%" y="-20%" width="140%" height="140%">
            <feDropShadow dx="0" dy="1.5" stdDeviation="2.5" floodColor="#000000" floodOpacity="0.95" />
          </filter>
        </defs>
        {example.annotations.map((ann) => {
          // Compute edge point on ellipse closest to label anchor so pointer line meets the circle cleanly
          const angle = Math.atan2(ann.lineEndY - ann.cy, ann.lineEndX - ann.cx);
          const startX = ann.cx + Math.cos(angle) * ann.rx;
          const startY = ann.cy + Math.sin(angle) * ann.ry;
          const boxWidth = ann.sub ? 228 : 196;
          const boxHeight = ann.sub ? 44 : 28;
          const boxX =
            ann.align === 'end'
              ? ann.labelX - boxWidth + 8
              : ann.align === 'middle'
              ? ann.labelX - boxWidth / 2
              : ann.labelX - 8;
          const boxY = ann.labelY - 17;

          return (
            <g key={ann.title} filter={`url(#shadow-${example.id}-${large ? 'lg' : 'sm'})`}>
              {/* Outer dark halo + crisp dashed bright circle */}
              <ellipse
                cx={ann.cx}
                cy={ann.cy}
                rx={ann.rx}
                ry={ann.ry}
                fill="none"
                stroke="#020617"
                strokeWidth="7"
                strokeOpacity="0.7"
              />
              <ellipse
                cx={ann.cx}
                cy={ann.cy}
                rx={ann.rx}
                ry={ann.ry}
                fill="none"
                stroke={ann.stroke}
                strokeWidth="3.5"
                strokeDasharray="10 6"
              />
              {/* Pointer line */}
              <line
                x1={startX}
                y1={startY}
                x2={ann.lineEndX}
                y2={ann.lineEndY}
                stroke="#020617"
                strokeWidth="5"
                strokeOpacity="0.75"
              />
              <line
                x1={startX}
                y1={startY}
                x2={ann.lineEndX}
                y2={ann.lineEndY}
                stroke={ann.stroke}
                strokeWidth="2.5"
              />
              <circle cx={startX} cy={startY} r="4" fill={ann.stroke} stroke="#020617" strokeWidth="1.5" />
              {/* Callout badge */}
              <rect
                x={Math.max(8, Math.min(800 - boxWidth - 8, boxX))}
                y={Math.max(8, Math.min(520 - boxHeight - 8, boxY))}
                width={boxWidth}
                height={boxHeight}
                rx="8"
                fill="#0b1120"
                fillOpacity="0.9"
                stroke={ann.stroke}
                strokeWidth="1.75"
              />
              <text
                x={
                  Math.max(8, Math.min(800 - boxWidth - 8, boxX)) + 10
                }
                y={Math.max(8, Math.min(520 - boxHeight - 8, boxY)) + 18}
                fill={ann.stroke}
                fontSize="14"
                fontWeight="700"
                fontFamily="system-ui, -apple-system, sans-serif"
              >
                {ann.title}
              </text>
              {ann.sub && (
                <text
                  x={Math.max(8, Math.min(800 - boxWidth - 8, boxX)) + 10}
                  y={Math.max(8, Math.min(520 - boxHeight - 8, boxY)) + 35}
                  fill="#e2e8f0"
                  fontSize="11.5"
                  fontWeight="500"
                  fontFamily="system-ui, -apple-system, sans-serif"
                >
                  {ann.sub}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

interface GlossaryTerm {
  term: string;
  tag: 'Forecast' | 'Radar' | 'Severe' | 'Winter' | 'Hydro & Fire' | 'Space & Sky';
  definition: string;
}

const WEATHER_GLOSSARY: GlossaryTerm[] = [
  {
    term: '15-Minute HRRR Sub-Hourly Storm Tracker',
    tag: 'Severe',
    definition:
      'Direct AWS S3 extraction of NOAA HRRR 3 km 15-minute slices (+15m to +6h) tracking storm radar strength, surface wind gusts, 15-minute rainfall bursts, and sharp outflow temperature drops so squall lines and supercells get 15-minute arrival and clearing windows instead of coarse hourly estimates.',
  },
  {
    term: '25-Mile Probability Radius (Severe %)',
    tag: 'Severe',
    definition:
      'Severe weather percentages (like 5% Tornado or 15% Wind) mean the chance of that hazard occurring within 25 miles of any point during the outlook day — NOT a daily rain chance. Even a 10% Tornado probability is an elevated, dangerous setup.',
  },
  {
    term: '3D Neural Terrain Kriging',
    tag: 'Forecast',
    definition:
      'Heeler Weather Network’s custom Arkansas spatial microclimate model (same mathematical family as NOAA RTMA/PRISM). It adapts a 3D wind, elevation, and valley cold-drainage kernel to live weather conditions to interpolate temperatures and dewpoints between weather stations.',
  },
  {
    term: 'AFD (Area Forecast Discussion)',
    tag: 'Forecast',
    definition:
      'A technical forecast discussion published several times daily by local National Weather Service meteorologists (such as NWS Little Rock) explaining the reasoning behind the forecast and model differences.',
  },
  {
    term: 'AI Future Radar (0–2 Hr Storm Nowcast)',
    tag: 'Radar',
    definition:
      'Heeler Weather Network’s proprietary Phase 3 v4 3-model multi-sensor deep-learning storm tracker ensemble trained on 90 multi-season Arkansas severe, flood & winter storm days (5,025 training sequences). It fuses live 1 km NOAA MRMS radar with GOES-19 Band 13 IR cloud tops and GLM total lightning to project storms forward in 15-minute steps (+15m to +120m) along curved trajectories.',
  },
  {
    term: 'AQI (Air Quality Index)',
    tag: 'Hydro & Fire',
    definition:
      'The EPA 0–500 scale measuring outdoor air cleanliness from smoke, dust (PM2.5/PM10), and ground-level ozone. 0–50 is Good, 51–100 is Moderate, and 101+ can affect sensitive groups.',
  },
  {
    term: 'Arctic Blast & Hard Freeze (28°F)',
    tag: 'Winter',
    definition:
      'A deep southward plunge of frigid polar air dropping Arkansas temperatures well below freezing. A Hard Freeze (28°F or colder for several hours) kills tender vegetation and can burst exposed outdoor faucets and uninsulated pipes.',
  },
  {
    term: 'Arkansas Severe ML v6 & 26-Year GEFS v12 Days 4–8 ML',
    tag: 'Severe',
    definition:
      'Heeler’s population-debiased LightGBM severe storm suite trained across 78,518 5-window diurnal + nocturnal 06Z/09Z HRRR v4 Arkansas station-days (2021–2025) verified against NOAA SPC reports + AWS S3 MRMS 24h MESH & 0–2 km RotationTrack, upgraded in v6 with physical downdraft DCAPE, QLCS rear-inflow-jet shear-balance, and SHERBS3 predictors plus live 14-member 3 km NOAA REFS fusion (unseen 2025: EF2+ Sig Tornado 0.988 AUC, Wind 0.919 AUC [BSS +0.141], Hail 0.925 AUC [BSS +0.126], ≥2" Sig Hail 0.953 AUC, Combined 0.924 AUC [BSS +0.218]), paired with our 26-Year (2000–2025) Frozen-Physics GEFS v12 Days 4–8 severe ML model (unseen 2025 AUC 0.862 / LSR 0.880 / BSS +0.149).',
  },
  {
    term: 'Arrival-Time Quantiles [t10, t50, t90]',
    tag: 'Forecast',
    definition:
      'Probabilistic onset windows extracted across our weighted 10-model & CAM ensemble showing the Early (10th percentile), Most Likely (50th percentile), and Late (90th percentile) arrival times for rain/storms, the 32°F freeze line, elevated bridge icing, and 35+ mph wind gusts.',
  },
  {
    term: 'CSGD (Censored Shifted Gamma Sub-Grid Rainfall)',
    tag: 'Forecast',
    definition:
      'Peer-reviewed non-homogeneous statistical rainfall distribution (Scheuerer & Hamill 2015 MWR + ecPoint convective-spread conditioning, Hewson & Pillosu 2021) resolving sub-grid thunderstorm downpours missed by grid-box averages into calibrated point probabilities for ≥0.01", ≥0.10", ≥0.25", ≥0.50", ≥1.00", and ≥2.00" plus p50/p90 totals.',
  },
  {
    term: 'METRo 1D Modeled Bridge-Deck & Roadbed Temperatures',
    tag: 'Winter',
    definition:
      'Implicit Crank–Nicolson 1D multi-layer heat-conduction model (Crevier & Delage 2001 JAM) estimating hourly surface temperatures for elevated AASHTO concrete bridge decks (cooled by air & radiation on both top and bottom faces) versus highway asphalt/aggregate/subgrade roadbeds coupled to seasonal deep-soil warmth. Note: these are theoretical 1D heat-balance estimates driven by forecast meteorology, not direct in-pavement RWIS sensor readings.',
  },
  {
    term: 'GOES-19 Pre-Radar Convective Initiation & LINDA-P Nowcasting',
    tag: 'Radar',
    definition:
      'Pre-Radar CI uses a 12-feature calibrated GOES-19 satellite model (trained on 13.7M Arkansas pre-radar cumulus tiles; unseen AUC 0.781) to spot rapidly cooling cloud tops 15–60 minutes before radar echoes reach 35 dBZ. Once echoes form, LINDA-P (Pulkkinen et al. 2019, 2021) generates flow-aligned anisotropic storm exceedance probabilities P(Z ≥ 35 dBZ) & P(Z ≥ 45 dBZ) out to +2 hours (unseen BSS +32% to +47%, AUC 0.955).',
  },
  {
    term: 'QVP (Quasi-Vertical Profile Melting-Layer Tracker)',
    tag: 'Radar',
    definition:
      '360° azimuthal-median dual-pol NEXRAD profile (Ryzhkov et al. 2016 JTECH) tracking the exact altitude (ft AGL) and 12-scan descent rate (ft/hr) of the melting-layer bright band in real time — giving early warning when diabatic melting cools an Arkansas rain column rapidly toward heavy wet snow.',
  },
  {
    term: 'NOAA URMA 2.5 km & MRMS Pass2 Spatial Verification',
    tag: 'Forecast',
    definition:
      'Daily 16,384-pixel (128×128) statewide spatial verification scoring Heeler’s lead-locked temperature and precipitation rasters against NOAA’s 2.5 km Unrestricted Mesoscale Analysis (URMA + 2DVar uncertainty) and 1 km Gauge-Corrected MRMS Pass2 QPE (RQI ≥ 0.35) across all 6 Arkansas physiographic provinces plus statewide domain scoring.',
  },
  {
    term: 'ASOS / METAR',
    tag: 'Forecast',
    definition:
      'Automated Surface Observing Systems at airports (such as KLIT Little Rock, KSRC Searcy, and KFYV Fayetteville) that report live temperature, dew point, wind, and precipitation used to calibrate our forecasts.',
  },
  {
    term: 'AzShear (Azimuthal Shear)',
    tag: 'Radar',
    definition:
      'A 1 km NSSL MRMS radar diagnostic measuring tight low-level (0–2 km) storm rotation across multiple Doppler radars simultaneously, helping track spinning supercells and mesocyclones even far from one radar site.',
  },
  {
    term: 'Barometric Pressure (High vs. Low)',
    tag: 'Forecast',
    definition:
      'The weight of the atmosphere above you, measured in inches of mercury (inHg) or millibars (hPa). Rising High Pressure brings sinking air and calmer, clearer skies; falling Low Pressure draws in moisture, clouds, wind, and storm systems.',
  },
  {
    term: 'Base Velocity vs. SRV',
    tag: 'Radar',
    definition:
      'Base Velocity shows raw wind speed moving directly toward (green) or away from (red) a Doppler radar dome. Storm-Relative Velocity (SRV) subtracts the storm’s forward motion so tight low-level tornado rotation stands out unmistakably.',
  },
  {
    term: 'Black Ice & Flash Freeze',
    tag: 'Winter',
    definition:
      'Black ice is a clear, nearly invisible glaze coating bridges, overpasses, and shaded pavement. A Flash Freeze occurs when wet roads from rain or melting snow plunge rapidly below 32°F behind a sharp cold front, turning highways into instant skating rinks.',
  },
  {
    term: 'Bow Echo',
    tag: 'Radar',
    definition:
      'A curved, archer’s-bow-shaped line of thunderstorms on radar pushed forward by a rear-inflow wind jet, often producing widespread damaging straight-line winds (60–80+ mph) and brief spin-up tornadoes along its leading edge.',
  },
  {
    term: 'Bright Banding (Melting Layer)',
    tag: 'Radar',
    definition:
      'A ring of artificially bright yellow/red radar returns formed where falling snowflakes begin melting and coat themselves in liquid water at the freezing level — making moderate rain or wet snow look heavier on radar than it actually is at ground level.',
  },
  {
    term: 'Burn Ban',
    tag: 'Hydro & Fire',
    definition:
      'An official county restriction prohibiting open outdoor burning when dry vegetation, low humidity, and gusty winds create elevated wildfire spread risk.',
  },
  {
    term: 'CAPE (Convective Available Potential Energy)',
    tag: 'Severe',
    definition:
      'Storm fuel measured in Joules per kilogram (J/kg) showing how much buoyant atmospheric energy can power rising thunderstorm updrafts (< 500 weak, 1,000–2,000 moderate, 2,500+ strong/explosive).',
  },
  {
    term: 'CC (Correlation Coefficient)',
    tag: 'Radar',
    definition:
      'A Dual-Pol radar product measuring how uniform target shapes are. Pure rain or snow reads 0.97–1.00 (magenta/red); a localized drop below 0.80 (blue/cyan) inside a rotating storm signals lofted tornado debris.',
  },
  {
    term: 'CIN / The Cap (Convective Inhibition)',
    tag: 'Severe',
    definition:
      'A warm lid of air several thousand feet aloft that temporarily suppresses rising storm air. A strong cap can keep a humid day completely dry — or hold back storm fuel until late afternoon when intense supercells erupt rapidly ("breaking the cap").',
  },
  {
    term: 'CME (Coronal Mass Ejection) & Solar Flare (R1–R5)',
    tag: 'Space & Sky',
    definition:
      'Solar flares are bursts of X-ray light reaching Earth in 8 minutes (causing brief HF radio blackouts rated R1–R5), whereas Coronal Mass Ejections (CMEs) are giant magnetized plasma clouds taking 1–4 days to arrive and trigger geomagnetic storms and Northern Lights.',
  },
  {
    term: 'Cold Front, Warm Front & Stationary Front',
    tag: 'Forecast',
    definition:
      'Boundaries between contrasting air masses: Cold fronts wedge under warm air triggering sharp wind shifts, storms, and cooler weather; Warm fronts glide gradually over cool air bringing steady rain/fog then muggy air; Stationary fronts stall and can focus multi-day heavy rain and flooding.',
  },
  {
    term: 'dBZ (Decibels of Reflectivity)',
    tag: 'Radar',
    definition:
      'The standard radar measure of precipitation intensity: 10–25 dBZ is light rain, 30–40 dBZ is moderate rain, 45–55 dBZ is heavy downpours, and 60+ dBZ strongly suggests hail.',
  },
  {
    term: 'Derecho',
    tag: 'Severe',
    definition:
      'A widespread, long-lived wind storm associated with a fast-moving band of bow echoes that produces damaging straight-line wind gusts along a path of at least 250 miles.',
  },
  {
    term: 'Dew Point',
    tag: 'Forecast',
    definition:
      'The temperature at which air reaches 100% saturation and moisture condenses into dew or fog. It is the most reliable gauge of mugginess and thunderstorm moisture (65°F+ humid, 70°F+ oppressive).',
  },
  {
    term: 'Downburst / Microburst',
    tag: 'Severe',
    definition:
      'A sudden column of heavy sinking air inside a thunderstorm that slams into the ground and spreads violently outward, producing localized 60–100+ mph straight-line wind damage often mistaken for a tornado.',
  },
  {
    term: 'Dryline',
    tag: 'Severe',
    definition:
      'A sharp moisture boundary separating hot, desert-dry Plains air from warm, humid Gulf of Mexico air (most common across OK/TX into western Arkansas) that frequently acts as the trigger for afternoon supercell thunderstorms.',
  },
  {
    term: 'NOAA NMME & ECMWF EC46 / SEAS5 (1-Month & 3-Month Climate Ensembles)',
    tag: 'Forecast',
    definition:
      'Hindcast-debiased North American Multi-Model Ensemble (NOAA NMME — CFSv2, CanESM5, GEM5.2-NEMO, CCSM4, CESM1) anchored directly alongside European sub-seasonal (EC46, 51 members out to 45 days) and seasonal climate (SEAS5, 51 members out to 92 days) ensembles — eliminating raw coupled-model climate drift across Heeler’s 1-Month and 3-Month Arkansas outlooks alongside Official NOAA CPC.',
  },
  {
    term: 'Enhanced Fujita (EF) Scale (EF0–EF5)',
    tag: 'Severe',
    definition:
      'The official NWS 0–5 tornado intensity scale rated after post-storm damage surveys: EF0 (65–85 mph), EF1 (86–110 mph), EF2 (111–135 mph), EF3 (136–165 mph), EF4 (166–200 mph), and EF5 (>200 mph). EF2+ tornadoes are classified as "Significant / Strong" tornadoes.',
  },
  {
    term: 'Ensemble Forecast',
    tag: 'Forecast',
    definition:
      'Running multiple physics/AI models or hundreds of slightly varied simulations (such as our 243 sampled ensemble trajectories across 5 operational centers — NOAA, ECMWF, all 40/40 German DWD ICON-EPS members, Canadian ECCC GEPS, and UK Met Office — pooled in CDF mixture space on Days 0–5/7, and 203 members across 4 centers on Days 8–14) to show realistic temperature ranges, bimodal frontal-timing splits, forecast confidence, and high-end rainfall or snow scenarios.',
  },
  {
    term: 'ENSO / ONI (El Niño & La Niña)',
    tag: 'Forecast',
    definition:
      'El Niño–Southern Oscillation measured by NOAA CPC’s Oceanic Niño Index (ONI). El Niño (+0.5°C or higher) strengthens the southern jet stream across Arkansas (often wetter/cloudier late winter), while La Niña (−0.5°C or lower) shifts active storm tracks north into the Mid-South/Ohio Valley.',
  },
  {
    term: 'Extended Severe Outlook (Days 4–8)',
    tag: 'Severe',
    definition:
      'Long-lead severe weather guidance combining official NOAA SPC Day 4–8 outlooks (15% / 30% within 25 miles) with Heeler’s 3-Center Global Severe Consensus (Euro IFS, U.S. GFS, and Canadian GEM) checking overlapping storm fuel (CAPE), wind shear (mph), and Gulf moisture. Uncertainty is much higher past Days 1–3, so track daily model agreement.',
  },
  {
    term: 'FFRI & LPMM QPF (3 km Flash Flood Guidance)',
    tag: 'Hydro & Fire',
    definition:
      'NOAA REFS storm-scale flood diagnostics: FFRI (Flash Flood & Intense Rainfall Index) gives the probability that rain exceeds Arkansas local 1–6 hr Flash Flood Guidance; LPMM (Localized Probability-Matched Mean) preserves sharp 3 km downpour peaks without smearing.',
  },
  {
    term: 'Flash Flood vs. River Flood',
    tag: 'Hydro & Fire',
    definition:
      'Flash Flooding develops rapidly within minutes to hours from intense downpours or levee failures (the deadliest U.S. flood hazard — "Turn Around, Don’t Drown"). River Flooding rises and recedes more gradually over days along creeks and major Arkansas rivers like the White, Arkansas, Ouachita, and Red.',
  },
  {
    term: 'Flood Stage (Action / Minor / Moderate / Major)',
    tag: 'Hydro & Fire',
    definition:
      'Official NOAA river gauge thresholds showing when rising water nears bankfull (Action), floods lowlands and roads (Minor), threatens homes/structures (Moderate), or causes life-threatening flooding (Major).',
  },
  {
    term: 'Freezing Drizzle vs. Freezing Rain',
    tag: 'Winter',
    definition:
      'Freezing drizzle falls as fine mist-sized droplets from shallow low clouds that glaze bridges and overpasses with thin black ice even when radar looks nearly clear; freezing rain falls as heavier drops that rapidly coat power lines and tree limbs in heavy ice.',
  },
  {
    term: 'Freezing Fog (Rime Frost & Bridge Icing)',
    tag: 'Winter',
    definition:
      'Fog composed of supercooled liquid water droplets suspended in sub-freezing air (≤ 32°F). When those droplets touch cold elevated bridges, overpasses, road signs, or trees, they freeze instantly into feathery white rime frost or thin slick glaze — even with zero radar returns. Heeler forecasts Freezing Fog directly from 3 km HRRR & 2.5 km NBM surface visibility, live METAR FZFG reports, GOES-19 Band 13−7 satellite fog, and 1 km USGS valley cold-air drainage.',
  },
  {
    term: 'Freezing Rain vs. Sleet',
    tag: 'Winter',
    definition:
      'Freezing rain falls as liquid drops that freeze on contact with sub-freezing roads, trees, and power lines (creating heavy glaze ice). Sleet refreezes into small bouncing ice pellets before hitting the ground.',
  },
  {
    term: 'Front-Aware Kalman Bias Filter (0–12 hr)',
    tag: 'Forecast',
    definition:
      'A short-range assimilation filter that blends live station temperature error smoothly across the next 12 hours using exponential decay — and automatically resets to 15% whenever a modeled cold front, wind shift (≥ 60°), or pressure jump approaches so pre-frontal warmth never contaminates post-frontal temperatures.',
  },
  {
    term: 'Geomagnetic Storm (G1–G5) & Kp Index',
    tag: 'Space & Sky',
    definition:
      'NOAA’s 0–9 planetary magnetic disturbance scale (Kp) and G1 (Minor) to G5 (Extreme) storm ratings. Arkansas typically needs Kp 7+ (G3 Strong to G4 Severe) and clear dark northern horizons to glimpse the Northern Lights (Aurora Borealis).',
  },
  {
    term: 'GOES-19 Satellite & GLM Total Lightning',
    tag: 'Radar',
    definition:
      'NOAA’s operational GOES-East geostationary weather satellite scanning Arkansas every 5 minutes (2 km Infrared cloud tops, Band 13−7 low-stratus/valley fog, 0.5 km daytime Visible, and Active Fire Hotspots) plus the Geostationary Lightning Mapper (GLM, 20-second cadence) detecting rapid in-cloud lightning jumps before severe storms intensify.',
  },
  {
    term: 'Heat Index & Wind Chill (Feels Like)',
    tag: 'Forecast',
    definition:
      'Apparent temperature combining air temperature with high humidity in summer (Heat Index, measured in the shade) or wind speed in winter (Wind Chill) to reflect how conditions actually feel on exposed skin.',
  },
  {
    term: 'HeatRisk (0–4) & WBGT (Wet Bulb Globe Temperature)',
    tag: 'Forecast',
    definition:
      'NWS/CDC HeatRisk (0 Little/None to 4 Extreme) measures cumulative heat-health danger including lack of overnight cooling. WBGT measures real heat stress in direct sunlight by combining temperature, humidity, wind, and sun angle.',
  },
  {
    term: 'Heeler 0–5 Severe Risk Scale',
    tag: 'Severe',
    definition:
      'Heeler’s town-level 0–5 severe risk ladder (0 None, 1 Marginal, 2 Slight, 3 Enhanced, 4 Moderate, 5 High) aligned 1-to-1 with Official NOAA SPC probability thresholds so you can compare Heeler and Official NWS SPC apples-to-apples on the exact same scale.',
  },
  {
    term: 'Heeler Sig (Stronger-Storm Zone)',
    tag: 'Severe',
    definition:
      'Shown as cool ice-cyan diagonal hatching (///) inside the Heeler shaded fill on Severe maps and a "Sig" badge on town cards, Heeler Sig highlights where Arkansas Severe ML v6 detects elevated potential for high-end hazards — EF2+ tornadoes, 75+ mph wind gusts, or 2"+ hail (plus QLCS/DCAPE downdraft & nocturnal MRMS-trained mesocyclone/SHERBS3 forcing) — independently of the 0–5 probability level.',
  },
  {
    term: 'High-End Scenario (p90 / 1-in-10)',
    tag: 'Forecast',
    definition:
      'The 90th-percentile outcome across our ensemble runs — meaning roughly 1 in 10 simulations go higher. It gives a realistic upper bound for rain or snow planning without sensationalizing a lone 1-in-200 extreme outlier.',
  },
  {
    term: 'Hook Echo',
    tag: 'Radar',
    definition:
      'A curved, hook-like appendage on the southwest flank of a supercell thunderstorm on Base Reflectivity, marking the storm’s rotating mesocyclone and prime tornado area.',
  },
  {
    term: 'HSLC (High-Shear, Low-CAPE) & SRH (Storm-Relative Helicity)',
    tag: 'Severe',
    definition:
      'Common in Arkansas cool-season and overnight storms: even when storm fuel (CAPE) looks modest (200–800 J/kg), strong low-level wind twist (0–1 km SRH ≥ 200 m²/s²) can spin up fast-moving tornadoes with short warning lead times.',
  },
  {
    term: 'Impact-Based Warning (IBW) Emergency & PDS Tags',
    tag: 'Severe',
    definition:
      'Highest-tier NWS warning designations: Tornado Emergency & Flash Flood Emergency (Catastrophic life threat), Destructive Severe Thunderstorm (80+ mph wind or 2.75"+ baseball hail), Considerable Severe (70+ mph wind or 1.75"+ hail), and PDS (Particularly Dangerous Situation) Watches/Warnings.',
  },
  {
    term: 'Jet Stream (500 mb / 250 mb Steering Flow)',
    tag: 'Forecast',
    definition:
      'Fast rivers of upper-level air (80–180 mph) steering storm systems across North America and separating Arctic cold from warm Gulf air. Southward dips (Troughs) bring unsettled, cooler, or stormy weather; northward bulges (Ridges) favor drier, warmer weather.',
  },
  {
    term: 'Key System Day (Long Range)',
    tag: 'Forecast',
    definition:
      'The highest-signal day inside our Days 6–14 window based on precipitation odds, wintry-member percentage, and temperature departure from normal — automatically highlighted in amber and paired with our 500mb upper-air steering map.',
  },
  {
    term: 'LLJ (Low-Level Jet)',
    tag: 'Severe',
    definition:
      'A fast stream of warm, humid Gulf air surging 3,000–5,000 feet above the ground at 40–70+ mph. It often strengthens after sunset across Arkansas, fueling overnight thunderstorms and boosting low-level tornado wind shear.',
  },
  {
    term: 'Long-Range Confidence (High / Medium / Low)',
    tag: 'Forecast',
    definition:
      'Plain-English translation of how tightly our 203–243 global ensemble runs across 4–5 centers agree 6–14 days out: High Confidence (±2–4°F temperature spread), Medium Confidence (±5–7°F), and Low Confidence (±8°F+ — expect daily refinements).',
  },
  {
    term: 'MAE (Mean Absolute Error)',
    tag: 'Forecast',
    definition:
      'The average miss in degrees Fahrenheit shown on Heeler’s Accuracy Scorecard comparing forecasted highs and lows against official Arkansas ASOS observations (lower is more accurate).',
  },
  {
    term: 'MESH (Maximum Estimated Size of Hail)',
    tag: 'Radar',
    definition:
      'A 1 km NSSL MRMS multi-radar estimate of peak hailstone diameter (in inches) falling inside a thunderstorm core, updated every 2 minutes and used alongside official storm reports to verify Arkansas hail threats.',
  },
  {
    term: 'Mesocyclone',
    tag: 'Severe',
    definition:
      'A deep, persistently rotating updraft (typically 2–6 miles wide) inside a supercell thunderstorm — visible on Velocity/SRV radar as a bright green-touching-red rotation couplet.',
  },
  {
    term: 'Mesoscale Discussion (MD)',
    tag: 'Severe',
    definition:
      'Short-fuse technical updates issued by NOAA’s Storm Prediction Center 1–3 hours ahead of a Watch or severe storm surge, outlining the exact corridor of concern and the percentage likelihood that a new Tornado or Severe Thunderstorm Watch will be issued.',
  },
  {
    term: 'Meteor Shower Radiant & Dark-Sky Window',
    tag: 'Space & Sky',
    definition:
      'The compass direction and constellation where meteors appear to stream from. Heeler scans 15-minute dark-sky intervals (sun below −9°) to compute each shower’s best Arkansas Central Time viewing window accounting for radiant elevation and moonlight.',
  },
  {
    term: 'ML-MOS v9 + Log-Odds CSGD PoP (Sub-Daily Nocturnal Low + Sub-Grid Rain + Conformal PID)',
    tag: 'Forecast',
    definition:
      'Heeler Weather Network’s hybrid multi-horizon Arkansas LightGBM & Censored Shifted Gamma (CSGD) calibration engine: trained on modern 2022–2026 precision ASOS & 28-station hourly/daily Arkansas METARs (with 7 spatial-holdout airports permanently quarantined) + 1 km USGS terrain data + 20 full Arkansas winters (2006–2026, 8,542 verified ASOS ice/snow obs) with 4-season Mondrian Scaled CQR-r & online Conformal PID / AgACI. Resolves sub-daily pre-dawn radiative decoupling & evening cold-front passages (untouched Low MAE 2.49°F), pools wet/dry PoP in Ranjan & Gneiting log-odds space with causal CORP PAV recalibration, outputs calibrated CSGD point rainfall exceedance probabilities (≥0.01" to ≥2.00"), and refines winter freezing-rain vs. snow probabilities.',
  },
  {
    term: 'Moon Phase & Illumination (%)',
    tag: 'Space & Sky',
    definition:
      'The sunlit fraction of the Moon visible from Earth across its 29.5-day cycle (New → First Quarter → Full → Last Quarter). Darker moon phases (< 25% lit) dramatically improve Arkansas stargazing, aurora visibility, and meteor shower counts.',
  },
  {
    term: 'NEXRAD (WSR-88D)',
    tag: 'Radar',
    definition:
      'NOAA’s network of high-resolution Doppler weather radars. Arkansas and its surrounding border region are covered by KLZK (Little Rock), KSRX (Fort Smith), KNQA (Memphis), KSHV (Shreveport), KSGF (Springfield), KDGX (Jackson), and KPAH (Paducah).',
  },
  {
    term: 'NOAA CPC (Climate Prediction Center)',
    tag: 'Forecast',
    definition:
      'The official NOAA division issuing 6–10 Day, 8–14 Day, 1-Month, and 3-Month U.S. temperature and precipitation probability outlooks (odds of warmer/cooler or wetter/drier than typical), displayed alongside Heeler’s 203–243-member multi-center ensemble.',
  },
  {
    term: 'NOAA NBM v5.1 (National Blend of Models)',
    tag: 'Forecast',
    definition:
      'NOAA’s operational 2.5 km multi-model statistical forecast blend combining U.S., European (incl. 0.1° IFS & AIFS), NOAA AIGFS, RRFS/REFS, and Canadian models. Heeler ingests NBM v5.1 directly from AWS S3 for true 24-hour calendar-day High/Low anchors (combining 12-hour TMAX/TMIN with 6-hour 2 m temperatures), 6-hour combined rain probabilities, probabilistic winter snow/ice fields, and hourly temperature/rain curves.',
  },
  {
    term: 'NOAA 1 km NSSL FLASH Hydrology (FFG % & CREST)',
    tag: 'Hydro & Fire',
    definition:
      'NOAA/NSSL’s real-time 1 km flash-flood hydrologic modeling suite ingested every 10 minutes directly from AWS S3. Pairs radar-estimated rainfall against Flash Flood Guidance (% of FFG), CREST surface runoff/unit streamflow, and live topsoil saturation to flag localized Arkansas flash-flood hotspots before creeks even crest.',
  },
  {
    term: 'Excess Heat Factor (EHF) & HeatRisk (0–4)',
    tag: 'Forecast',
    definition:
      'Multi-day heatwave load metric (Nairn & Fawcett / BoM) comparing the next 3 days of daily mean temperature against both Arkansas’s local 95th-percentile threshold and your body’s past 30-day acclimatization. Paired on the Home page with NWS HeatRisk (0–4) and physical Liljegren outdoor Sun Heat (WBGT).',
  },
  {
    term: 'CrowdQC+ (Citizen Weather Station Quality Control)',
    tag: 'Forecast',
    definition:
      'Six-gate spatial, physical, and temporal quality-control system (including MET Norway titanlib SCT buddy checks and automatic quarantine tracking) that screens citizen/CWOP personal weather stations against nearby FAA airport and ARDOT highway gauges before blending any reading into Arkansas maps.',
  },
  {
    term: 'Flash Drought (3-Tier Rapid Soil Drying)',
    tag: 'Hydro & Fire',
    definition:
      'Rapid-onset agricultural drought (days to weeks) driven by scorching sunshine, low humidity (high Vapor Pressure Deficit / VPD), and fast soil moisture depletion. Heeler tracks a 3-Tier Flash Drought alert combining 3 km HRRR topsoil moisture, 1 km NSSL FLASH soil saturation, and live Arkansas ASOS VPD.',
  },
  {
    term: 'GLM Lightning Jump (Schultz 2σ Rapid Surge)',
    tag: 'Radar',
    definition:
      'Peer-reviewed GOES-19 satellite severe-storm precursor (Schultz et al. 2009–2017) flagging thunderstorms whose 2-minute total lightning flash rate suddenly spikes more than 2 standard deviations (2σ) above its recent baseline — often warning of rapid updraft intensification 10–25 minutes before hail or tornado reports.',
  },
  {
    term: 'Hot-Dry-Windy (HDW) Wildfire Index',
    tag: 'Hydro & Fire',
    definition:
      'Peer-reviewed Srock et al. wildfire spread potential index multiplying maximum lower-atmosphere Vapor Pressure Deficit (atmospheric thirst) by peak wind speed, fuel-gated specifically to Arkansas conditions so elevated fire-spread days stand out clearly alongside burn bans and GOES-19 thermal hotspots.',
  },
  {
    term: 'NOAA SOLAR-1 (SWFO-L1) Propagated Solar Wind & Arrival ETA',
    tag: 'Space & Sky',
    definition:
      'Operational deep-space sentinel stationed 1 million miles sunward at Lagrange Point L1 measuring real-time solar wind speed, density, and magnetic Bz — propagated forward to Earth’s bow shock with an exact Earth-arrival ETA (typically 30–60 minutes lead time) for Arkansas aurora alerts.',
  },
  {
    term: 'QBO (50 hPa), PDO, ENSO Diversity (EP/CP), NAWR & CPC Weeks 3–4',
    tag: 'Forecast',
    definition:
      'Global climate & sub-seasonal drivers tracked live on Long Range: 50 hPa Quasi-Biennial Oscillation (Easterly/Westerly tropical stratospheric winds modulating MJO/BSISO & Polar Vortex coupling), Pacific Decadal Oscillation (NCEI ERSSTv5), Eastern vs. Central Pacific El Niño/La Niña flavor (CPC Niño-3 vs. Niño-4), North American Weather Regimes (Arctic High, Pacific Trough, West Coast Ridge, Greenland Block), and Official NOAA CPC Weeks 3–4 Outlooks.',
  },
  {
    term: 'NOAA REFS v1.0 (3 km Storm-Scale Ensemble)',
    tag: 'Severe',
    definition:
      'NOAA’s operational 3 km storm-scale ensemble (14 time-lagged CONUS members: 1 RRFS deterministic + 5 fresh RRFS ensemble members + 6 6-hour-lagged RRFS + 2 HRRR, operational Nov 3, 2026 replacing HREF/SREF) running every 6 hours out to 60 hours. Resolves individual rotating supercells, flash-flood rain bands, and heavy winter snow bands across Arkansas.',
  },
  {
    term: 'NOAA RRFS v1 3 km, ECMWF AIFS-ENS v2 & NOAA AIGFS v1.1 / AIGEFS',
    tag: 'Forecast',
    definition:
      'Next-generation zero-quota operational guidance ingested directly via GRIB2 byte ranges: operational NOAA RRFS v1 3 km CONUS (84h via AWS s3://noaa-rrfs-ops-pds) anchors Days 0–3 alongside NBM v5.1 and HRRR, ECMWF AIFS v2 & AIFS-ENS v2 provide deterministic and CRPS-trained probabilistic AI guidance out to Day 14, and NOAA Operational AIGFS v1.1 + 31-member EAGLE AIGEFS / 62-member HGEFS add independent U.S. AI global & ensemble anchoring.',
  },
  {
    term: 'ProbSevere v3 (2-Minute Storm-Cell Probability)',
    tag: 'Radar',
    definition:
      'Official NOAA/CIMSS real-time machine-learning storm tracker updating every 2 minutes by fusing live MRMS radar, GOES-19 satellite cloud-top cooling, GLM lightning jumps, and near-storm environment into per-cell Tornado, Hail, Wind, and overall Severe probabilities shown on Live Radar.',
  },
  {
    term: 'SHERBS3 & MOSH Ascent Gate (Cool-Season HSLC Tornado Index)',
    tag: 'Severe',
    definition:
      'The peer-reviewed Severe Hazards in Environments with Reduced Buoyancy parameter (Sherburn & Parker 2014; Sherburn et al. 2016) computed directly from exact HRRR/ECMWF 0–3 km vector wind shear, 0–3 km & 700–500 hPa lapse rates, and 700 hPa synoptic omega ascent forcing. Critical for Arkansas November–March overnight squall-line tornadoes when CAPE is low (<300 J/kg) but low-level shear and lift are extreme.',
  },
  {
    term: 'MJO (NOAA PSL ROMI) & ERA5 10/100/150 hPa SSW Coupling',
    tag: 'Forecast',
    definition:
      'Large-scale Weeks 2–4 weather drivers tracked live on Long Range: MJO uses the U.S. Public-Domain NOAA PSL Convective ROMI index (Phases 1–8; Kiladis et al. 2014 MWR — +5–10d skill and summer-accurate), while three-layer 10/100/150 hPa Stratospheric Polar Vortex tracking standardized against 30-year 1991–2020 ERA5 Polar Cap Height climatology distinguishes sustained downward-coupled Sudden Stratospheric Warmings and faster 100-hPa planetary wave reflection events from reversals that fizzle harmlessly aloft.',
  },
  {
    term: 'NOAA RTMA (2.5 km Real-Time Mesoscale Analysis)',
    tag: 'Forecast',
    definition:
      'NOAA’s hourly 2.5 km high-resolution surface temperature and dewpoint terrain analysis. Heeler ingests live RTMA grids directly from AWS S3 to sharpen rural valley and ridge temperatures between Arkansas airports.',
  },
  {
    term: 'NSSL MRMS (1 km Multi-Radar Multi-Sensor)',
    tag: 'Radar',
    definition:
      'NOAA/NSSL’s 2-minute 1 km nationwide mosaic blending every Doppler radar, satellite, and rain gauge into seamless products — powering Heeler’s live hail size (MESH), low-level rotation (AzShear), AI Future Radar, and 24-hour rainfall verification.',
  },
  {
    term: 'NWS CIG1 / CIG2 / CIG3 (Stronger-Storm Zone / Hatched)',
    tag: 'Severe',
    definition:
      'Official NOAA SPC Conditional Intensity Groups (replacing the legacy "Hatched" label in 2026, drawn on Heeler’s Severe maps as White Tier 1, Yellow Tier 2, and Pink Tier 3 outlines; Hail uses Tiers 1–2). They flag where atmospheric ingredients support stronger hazards (EF2+ tornadoes, 75+ mph winds, or 2"+ hail) if storms develop.',
  },
  {
    term: 'Outflow Boundary (Gust Front)',
    tag: 'Severe',
    definition:
      'A cool pool of air surging outward from a thunderstorm’s downdraft. Often visible as a thin faint line on radar, it brings sudden gusty winds and can trigger new thunderstorms.',
  },
  {
    term: 'PoP (Probability of Precipitation)',
    tag: 'Forecast',
    definition:
      'The official NWS probability (Confidence × Area Covered) that at least 0.01" of measurable rain or melted snow will fall at any specific point during the forecast window.',
  },
  {
    term: 'PWAT (Precipitable Water)',
    tag: 'Hydro & Fire',
    definition:
      'The total liquid depth (in inches) if all water vapor in a column of air above you condensed at once. In Arkansas, PWAT values above 1.8"–2.2" signal tropical-grade moisture capable of extreme flash-flood downpours.',
  },
  {
    term: 'QLCS (Quasi-Linear Convective System / Squall Line)',
    tag: 'Severe',
    definition:
      'A continuous line of thunderstorms producing damaging straight-line winds and brief, fast-moving spin-up tornadoes along bowing line segments — especially common in Arkansas fall, winter, and overnight storm systems.',
  },
  {
    term: 'QPF (Quantitative Precipitation Forecast)',
    tag: 'Forecast',
    definition:
      'Forecasted total liquid precipitation (in inches) expected over a set timeframe such as 1-Day (24h), 3-Day (72h), or 7-Day.',
  },
  {
    term: 'Radar Beam Height & Overshooting',
    tag: 'Radar',
    definition:
      'Because the Earth curves downward while radar beams tilt upward (0.5°+), a Doppler beam climbs to 7,000–12,000+ feet above ground 80–100 miles away — meaning low-level tornado rotation can hide beneath the beam. Heeler’s Live Radar cursor HUD displays exact beam height in feet AGL.',
  },
  {
    term: 'Red Flag Warning',
    tag: 'Hydro & Fire',
    definition:
      'An official National Weather Service warning signaling imminent or ongoing critical fire weather (low humidity + gusty winds + dry fuels) where any spark or escaped burn can rapidly erupt into a dangerous wildfire.',
  },
  {
    term: 'Relative Humidity (RH)',
    tag: 'Forecast',
    definition:
      'The percentage of moisture currently held in the air compared to the maximum possible at that exact temperature. Because warm air holds far more water than cold air, RH swings widely between morning and afternoon.',
  },
  {
    term: 'Shelf Cloud vs. Wall Cloud',
    tag: 'Severe',
    definition:
      'A Shelf Cloud is a wide, smooth horizontal wedge along the leading edge of a thunderstorm’s cool gust front (signals strong straight-line winds, rarely tornadoes). A Wall Cloud is a localized, often rotating lowering beneath a storm’s rain-free updraft base where tornadoes develop.',
  },
  {
    term: 'Snow-to-Liquid Ratio (SLR)',
    tag: 'Winter',
    definition:
      'How many inches of snow accumulate from 1 inch of melted liquid water. Classic wet Arkansas snow averages roughly 8:1 to 10:1 (heavier on tree limbs), while dry Arctic powder can reach 15:1 or higher.',
  },
  {
    term: 'Snowpack Albedo & Dry-Soil Bust Physics',
    tag: 'Forecast',
    definition:
      'Two of Arkansas’s biggest forecast bust traps: fresh snowpack (≥ 1") reflects sunlight and radiates heat fiercely on calm clear nights (dropping valley lows 3–7°F below raw models), while dry topsoil during April–October flash droughts pushes sunny highs 1.5–3°F hotter. Heeler ingests live 3 km HRRR & RRFS snow depth and topsoil moisture to correct both automatically.',
  },
  {
    term: 'Solar Wind & Bz (Southward Magnetic Field)',
    tag: 'Space & Sky',
    definition:
      'The continuous stream of charged particles flowing off the Sun (typically 300–450 km/s; 600+ km/s during storms). When its vertical magnetic component (Bz) turns strongly Southward (negative, e.g., −10 nT or lower), Earth’s magnetic shield opens and channels energy into brighter Northern Lights.',
  },
  {
    term: 'SPC Fire Weather Outlook (Elevated / Critical / Extreme)',
    tag: 'Hydro & Fire',
    definition:
      'Official Storm Prediction Center Day 1–2 outlooks identifying where dry vegetation combines with sustained gusty winds and low humidity (or dry lightning) to drive rapid wildfire spread.',
  },
  {
    term: 'SRV (Storm-Relative Velocity)',
    tag: 'Radar',
    definition:
      'Doppler radar velocity with the storm’s overall forward motion subtracted, making tight low-level rotation couplets stand out much more clearly in fast-moving storms.',
  },
  {
    term: 'Supercell',
    tag: 'Severe',
    definition:
      'A long-lived, rotating thunderstorm driven by a persistent mesocyclone. Supercells are the primary producers of very large hail, damaging winds, and strong tornadoes.',
  },
  {
    term: 'TDS (Tornado Debris Signature)',
    tag: 'Radar',
    definition:
      'Also called a "debris ball" — a high-confidence radar confirmation of an active tornado on the ground where a tight Velocity/SRV rotation couplet overlaps a sharp drop in Correlation Coefficient (CC < 0.80).',
  },
  {
    term: 'Temperature Inversion (Thermal Belt & Valley Fog)',
    tag: 'Forecast',
    definition:
      'When calm, clear nights allow dense cold air to drain into Ozark and Ouachita river valleys and hollows while nearby hilltops stay 5–12°F warmer — trapping dense morning valley fog and localized frost pockets.',
  },
  {
    term: 'Updraft Helicity (UH >25 / >75 / >150 m²/s²)',
    tag: 'Severe',
    definition:
      'A 3 km NOAA REFS measure of rotating thunderstorm updrafts (2–5 km altitude). UH >25 flags rotating strong storms, UH >75 marks prime supercell tornado/large-hail corridors, and UH >150 signals intense long-track supercell potential.',
  },
  {
    term: 'USDM (U.S. Drought Monitor D0–D4)',
    tag: 'Hydro & Fire',
    definition:
      'The official weekly national drought map classifying dryness from D0 (Abnormally Dry) through D1 (Moderate), D2 (Severe), D3 (Extreme), and D4 (Exceptional Drought).',
  },
  {
    term: 'UV Index',
    tag: 'Forecast',
    definition:
      'A 0–11+ scale indicating peak solar ultraviolet radiation strength at midday: 0–2 Low, 3–5 Moderate, 6–7 High, 8–10 Very High, and 11+ Extreme.',
  },
  {
    term: 'Warm Nose (925/850/700 hPa Freezing Rain vs. Sleet)',
    tag: 'Winter',
    definition:
      'A layer of above-freezing air aloft overriding sub-freezing air at the surface — the classic Arkansas Fall Line ice-storm setup. Heeler pulls 925/850/700 hPa temperatures directly from ECMWF IFS 0.1° (~9 km) Open Data and KLZK/KSGF/KSHV weather balloons to distinguish Freezing Rain (shallow cold air) from Sleet (deep refreezing layer) and Snow (sub-freezing column).',
  },
  {
    term: 'Watch vs. Warning vs. Advisory',
    tag: 'Severe',
    definition:
      'Watch = weather ingredients are favorable (prepare and stay alert); Advisory = nuisance or travel hazard (use extra caution); Warning = life-threatening weather is occurring or imminent right now (take immediate protective shelter).',
  },
  {
    term: 'Wind Shear',
    tag: 'Severe',
    definition:
      'Changes in wind speed and/or direction with height in the atmosphere. Strong vertical wind shear tilts thunderstorm updrafts so storms last longer and can develop rotation.',
  },
  {
    term: 'WPC ERO (Excessive Rainfall Outlook)',
    tag: 'Hydro & Fire',
    definition:
      'Official NOAA Weather Prediction Center Day 1–3 flash-flood outlook (Level 1/4 Marginal to Level 4/4 High) identifying where intense rainfall rates are likely to exceed local flash-flood thresholds.',
  },
  {
    term: 'WSSI (Winter Storm Severity Index)',
    tag: 'Winter',
    definition:
      'NOAA Weather Prediction Center Day 1–3 impact scale (Minor, Moderate, Major, Extreme) translating snow load, ice weight, and blowing snow into expected road, tree, and power disruptions.',
  },
  {
    term: 'ZDR (Differential Reflectivity)',
    tag: 'Radar',
    definition:
      'A Dual-Pol radar ratio comparing horizontal vs. vertical target size. Flattened large raindrops yield high positive ZDR (+2 to +5 dB), while tumbling hailstones read near 0 dB.',
  },
];

export function LearnPage({ viewMode = 'desktop' }: { viewMode?: ViewMode }) {
  const isPhone = viewMode === 'phone';
  const [zoomedExample, setZoomedExample] = useState<RadarExample | null>(null);
  const [glossaryQuery, setGlossaryQuery] = useState('');
  const [glossaryTag, setGlossaryTag] = useState<string>('All');

  useEffect(() => {
    if (!zoomedExample) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setZoomedExample(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [zoomedExample]);

  const filteredGlossary = useMemo(() => {
    const q = glossaryQuery.trim().toLowerCase();
    return WEATHER_GLOSSARY.filter((item) => {
      if (glossaryTag !== 'All' && item.tag !== glossaryTag) return false;
      if (!q) return true;
      return (
        item.term.toLowerCase().includes(q) ||
        item.definition.toLowerCase().includes(q) ||
        item.tag.toLowerCase().includes(q)
      );
    }).sort((a, b) => a.term.localeCompare(b.term));
  }, [glossaryQuery, glossaryTag]);
  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Hero Header & Quick Jump Links */}
      <section className="rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 sm:p-8 shadow-sm">
        <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-[#2c6e91] dark:text-[#82b8d9]">
          <GraduationCap className="w-4 h-4" /> Free Weather &amp; Radar Guide
        </div>
        <h1 className="font-editorial text-2xl sm:text-3xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-1">
          Weather &amp; Radar Learning Center
        </h1>
        <p className="text-sm text-[#5e584e] dark:text-[#b4afa5] mt-2 leading-relaxed max-w-3xl">
          Learn how to read probabilistic forecasts, interpret every layer of our live NEXRAD Level II &amp; Dual-Pol
          weather radar, and explore 100% free, vetted meteorology courses from NOAA, the National Weather Service,
          NSSL, SPC, and UCAR.
        </p>

        <div className="flex flex-wrap items-center gap-2 mt-5">
          {[
            { href: '#forecasts', label: '1. Understanding Forecasts' },
            { href: '#warnings', label: '2. Watches vs. Warnings & SPC Scale' },
            { href: '#radar', label: '3. Reading Live Radar & Tilts' },
            { href: '#learn-long-range', label: '4. Reading Our Long Range Outlook' },
            { href: '#learn-refs-3km', label: '5. 3 km NOAA REFS Storm-Scale Guide' },
            { href: '#learn-ai-models', label: '6. AI Future Radar & Custom AI Models' },
            { href: '#glossary', label: '7. A–Z Weather Glossary' },
            { href: '#sources', label: '8. Free Courses & Vetted Sources' },
          ].map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-[#f3ece0] dark:bg-[#25282e] text-[#2c2925] dark:text-[#e6e2da] border border-[#e2d7c5] dark:border-[#363a43] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] transition"
            >
              {item.label}
            </a>
          ))}
        </div>
      </section>

      {/* Section 1: Understanding Forecasts */}
      <section
        id="forecasts"
        className="scroll-mt-28 rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-5"
      >
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-[#2c6e91] dark:text-[#82b8d9]">
            <BookOpen className="w-4 h-4" /> Part 1 · Forecast Fundamentals
          </div>
          <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
            How to Read Modern Probabilistic Forecasts
          </h3>
        </div>

        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-4`}>
          {/* PoP */}
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="flex items-center gap-2 font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              <CloudRain className="w-4 h-4 text-[#2c6e91] dark:text-[#82b8d9]" />
              What “40% Chance of Rain” Actually Means (PoP)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Per the National Weather Service, Probability of Precipitation (<strong className="font-semibold">PoP</strong>) is the
              probability that at least <span className="font-mono">0.01&quot;</span> of measurable precipitation falls at{' '}
              <em>any specific point</em> in the forecast area during the period:
            </p>
            <div className="rounded-lg bg-[#efeae0] dark:bg-[#23262c] px-3 py-2 font-mono text-xs text-[#1f1d1a] dark:text-[#f5f2eb]">
              PoP = Confidence (C) × Area Covered (A)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              <strong>Example:</strong> If forecasters are 80% sure scattered storms will form, and expect those storms
              to cover 50% of the county, your point rain chance is <span className="font-mono">0.80 × 0.50 = 40%</span>. It
              does <strong>not</strong> mean it will rain for 40% of the day or that rain will be light.
            </p>
          </div>

          {/* Probabilistic Ranges */}
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="flex items-center gap-2 font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              <Thermometer className="w-4 h-4 text-[#b36b24] dark:text-[#e5a852]" />
              Why Heeler Shows Ranges &amp; Multi-Model Ensembles
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              The atmosphere is chaotic — small differences in cloud cover, fronts, or storm timing can shift highs by
              several degrees or double local rainfall. Instead of a single overconfident number, Heeler blends{' '}
              <strong>10 physics &amp; dual-AI models</strong> plus <strong>up to 243 sampled ensemble members across 5 global centers (243 on Days 0–5/7; 203 across 4 centers beyond the ICON-EPS horizon)</strong> to show:
            </p>
            <ul className="text-xs space-y-1 text-[#5e584e] dark:text-[#b4afa5] list-disc pl-4">
              <li>
                <strong>Narrow range (e.g., 44–46°F):</strong> Models tightly agree — high confidence.
              </li>
              <li>
                <strong>Wider range (e.g., 52–60°F):</strong> A front or cloud boundary is nearby — stay alert for updates.
              </li>
              <li>
                <strong>Most-Likely vs. Worst-Case (90th %ile):</strong> Shows normal expected rain alongside the
                upper-end flood/snow ceiling if heavy bands stall overhead.
              </li>
            </ul>
          </div>

          {/* Dew Point vs RH */}
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="flex items-center gap-2 font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              <Droplets className="w-4 h-4 text-[#2c6e91] dark:text-[#82b8d9]" />
              Dew Point vs. Relative Humidity
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Relative Humidity (RH) depends heavily on air temperature — a cool 45°F morning at 95% RH still feels
              crisp, while a 92°F afternoon at 55% RH feels miserable. Meteorologists rely on{' '}
              <strong>Dew Point</strong> to measure true moisture and thunderstorm fuel:
            </p>
            <div className="grid grid-cols-2 gap-1.5 text-[11px] pt-1">
              <div className="rounded bg-[#efeae0] dark:bg-[#23262c] px-2 py-1">
                <strong className="font-mono">&lt; 55°F</strong> · Crisp &amp; dry
              </div>
              <div className="rounded bg-[#efeae0] dark:bg-[#23262c] px-2 py-1">
                <strong className="font-mono">55–64°F</strong> · Comfortable
              </div>
              <div className="rounded bg-[#efeae0] dark:bg-[#23262c] px-2 py-1">
                <strong className="font-mono">65–69°F</strong> · Humid / storm fuel
              </div>
              <div className="rounded bg-[#efeae0] dark:bg-[#23262c] px-2 py-1">
                <strong className="font-mono">70°F+</strong> · Oppressive / high energy
              </div>
            </div>
          </div>

          {/* CAPE & Wind Shear */}
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="flex items-center gap-2 font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              <Compass className="w-4 h-4 text-[#c97e35]" />
              Severe Storm Ingredients (SLIM / CAPE &amp; Shear)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Organized severe storms in Arkansas require four classic ingredients remembered by meteorologists as{' '}
              <strong>SLIM</strong>:
            </p>
            <ul className="text-xs space-y-1 text-[#5e584e] dark:text-[#b4afa5] list-disc pl-4">
              <li>
                <strong>Shear:</strong> Changing wind speed and direction with height — tilts and spins updrafts into supercells.
              </li>
              <li>
                <strong>Lift:</strong> A cold front, dryline, or outflow boundary pushing warm air upward.
              </li>
              <li>
                <strong>Instability (CAPE):</strong> Buoyant energy (J/kg) powering rapid thunderstorm growth.
              </li>
              <li>
                <strong>Moisture:</strong> Gulf moisture streaming north (high low-level dew points).
              </li>
            </ul>
          </div>
        </div>
      </section>

      {/* Section 2: Watches vs. Warnings & SPC Scale */}
      <section
        id="warnings"
        className="scroll-mt-28 rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-5"
      >
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-[#b36b24] dark:text-[#e5a852]">
            <ShieldAlert className="w-4 h-4" /> Part 2 · Alerts &amp; Risk Scales
          </div>
          <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
            Advisories, Watches, Warnings &amp; SPC Risk Categories
          </h3>
        </div>

        {/* Advisory / Watch / Warning */}
        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-3'} gap-3`}>
          <div className="rounded-xl border border-sky-500/35 bg-sky-500/10 p-4">
            <span className="text-[11px] font-extrabold uppercase tracking-wider text-sky-700 dark:text-sky-300">
              Advisory · Be Aware
            </span>
            <p className="text-xs text-[#3d3933] dark:text-[#d5d0c7] mt-1.5 leading-relaxed">
              Inconvenient or hazardous weather (such as gusty winds, patchy freezing drizzle, or heat) is occurring or
              imminent. Use caution, especially while driving.
            </p>
          </div>
          <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-4">
            <span className="text-[11px] font-extrabold uppercase tracking-wider text-amber-700 dark:text-amber-300">
              Watch · Be Prepared
            </span>
            <p className="text-xs text-[#3d3933] dark:text-[#d5d0c7] mt-1.5 leading-relaxed">
              Atmospheric conditions are <strong>favorable</strong> for hazardous weather across a broad multi-county area
              over the next several hours. Have multiple ways to receive warnings and review your shelter plan.
            </p>
          </div>
          <div className="rounded-xl border border-rose-500/45 bg-rose-500/10 p-4">
            <span className="text-[11px] font-extrabold uppercase tracking-wider text-rose-700 dark:text-rose-300">
              Warning · Take Action Now
            </span>
            <p className="text-xs text-[#3d3933] dark:text-[#d5d0c7] mt-1.5 leading-relaxed">
              Life-threatening weather (tornado, severe thunderstorm, or flash flood) is <strong>occurring or imminent</strong>{' '}
              in the specific warning polygon. Move to your safe shelter immediately.
            </p>
          </div>
        </div>

        {/* Official SPC 1-5 Categories */}
        <div>
          <h4 className="text-sm font-bold text-[#1f1d1a] dark:text-[#f5f2eb] mb-2.5">
            Official NOAA Storm Prediction Center (SPC) Severe Weather Categories (1–5)
          </h4>
          <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-5'} gap-2.5`}>
            {SPC_LEVELS.map((s) => (
              <div
                key={s.code}
                className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-3 flex flex-col gap-1.5"
              >
                <div className="flex items-center justify-between gap-1">
                  <span
                    className="inline-flex items-center gap-1.5 text-xs font-extrabold px-2 py-0.5 rounded-md border border-slate-600/60"
                    style={{ backgroundColor: '#161b26', color: '#f8fafc' }}
                  >
                    <span
                      className="w-2.5 h-2.5 rounded-full border border-white/60 shrink-0"
                      style={{ backgroundColor: s.color }}
                    />
                    {s.level} · {s.name}
                  </span>
                  <span className="font-mono text-[10px] text-[#787166] dark:text-[#8f8a82]">{s.code}</span>
                </div>
                <p className="text-[11px] leading-snug text-[#5e584e] dark:text-[#b4afa5]">{s.desc}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Official Multi-Hazard Indexes Reference */}
        <div className="pt-2 border-t border-[#ece6da] dark:border-[#2b2e35]">
          <h4 className="text-sm font-bold text-[#1f1d1a] dark:text-[#f5f2eb] mb-2.5">
            All Official Federal &amp; State Indexes Used Across Heeler Weather Network
          </h4>
          <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3'} gap-2.5 text-[11px]`}>
            {[
              {
                name: 'NWS Impact-Based Warnings',
                scale: 'Base · Considerable · Destructive · Emergency',
                desc: 'Highlights Catastrophic Tornado/Flash Flood Emergencies, 80+ mph / 2.75"+ Destructive storms, and PDS Watches.',
              },
              {
                name: 'NOAA WPC Flash Flood (ERO)',
                scale: 'Level 1/4 MRGL → 4/4 HIGH',
                desc: 'Day 1–3 probability of rainfall exceeding flash flood guidance (5%, 15%, 40%, 70%+).',
              },
              {
                name: 'NOAA WPC Winter Impact (WSSI)',
                scale: 'Level 0/4 Limited → 4/4 Extreme',
                desc: 'Combines snow load, ice weight, and blowing snow into expected road and power disruptions.',
              },
              {
                name: 'NWS/CDC HeatRisk & WBGT',
                scale: 'HeatRisk 0–4 · Direct-Sun WBGT (°F)',
                desc: 'Tracks heat-health stress including lack of overnight cooling and direct sunlight exposure.',
              },
              {
                name: 'U.S. EPA Air Quality & UV',
                scale: 'AQI 0–500 (6 bands) · UV 0–11+ (5 bands)',
                desc: 'Official Arkansas DEQ / EPA AirNow ground monitors plus EPA UV categories (Low through Extreme).',
              },
              {
                name: 'USDM Drought & Fire Scales',
                scale: 'D0–D4 Drought · AR Forestry + SPC Fire Wx',
                desc: 'Weekly U.S. Drought Monitor, Arkansas 75-county burn bans, and SPC Elevated/Critical/Extreme fire spread.',
              },
              {
                name: 'SPC Day 4–8 Extended Severe',
                scale: '15% / 30% SPC + 3-Center Model Consensus',
                desc: 'Pairs official NOAA SPC Day 4–8 areas with independent ECMWF IFS, NOAA GFS & Canadian GEM overlays — greater uncertainty past Days 1–3.',
              },
              {
                name: 'Days 6–14 Snow Potential (103 Members)',
                scale: '≥0.1" / ≥1" / ≥3" Odds · Extreme Outlier Spread',
                desc: 'Active Oct 1–Mar 31 (or strong off-season snow signals) blending 103 ECMWF/GEFS/GEPS members with honest outlier caution.',
              },
              {
                name: '1-Month & 3-Month Seasonal Outlooks',
                scale: 'NOAA NMME + ECMWF EC46/SEAS5 + NOAA CPC + ENSO',
                desc: 'Anchors ECMWF EC46/SEAS5 with hindcast-debiased NOAA NMME multi-model climate anomalies (removing raw model drift) alongside Official NOAA CPC contours and North/Central/South Arkansas splits.',
              },
              {
                name: 'Space Weather, Moon Phases & Meteor Showers',
                scale: 'NOAA SWPC G/R/S · 7-Day Moon · 13 Arkansas Showers',
                desc: 'Tracks geomagnetic aurora odds for Arkansas (~35°N), 7-day moonrise/moonset & illumination, interactive Arkansas Star Dome, and optimal Central Time meteor-viewing windows.',
              },
            ].map((idx) => (
              <div
                key={idx.name}
                className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-3 space-y-1"
              >
                <div className="font-bold text-xs text-[#1f1d1a] dark:text-[#f5f2eb]">{idx.name}</div>
                <div className="font-mono text-[10.5px] font-semibold text-[#2c6e91] dark:text-[#82b8d9]">
                  {idx.scale}
                </div>
                <p className="text-[#5e584e] dark:text-[#b4afa5] leading-snug">{idx.desc}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Section 3: Reading Live Weather Radar */}
      <section
        id="radar"
        className="scroll-mt-28 rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-5"
      >
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
            <Radio className="w-4 h-4" /> Part 3 · NEXRAD Level II &amp; Dual-Pol Radar
          </div>
          <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
            How to Read Live Weather Radar
          </h3>
          <p className="text-xs text-[#6d665b] dark:text-[#98938a] mt-1">
            Every view below is built directly into Heeler Weather Network&apos;s live 2048×2048 Super-Resolution NEXRAD
            radar on the Home tab.
          </p>
        </div>

        <div className="space-y-3.5">
          {RADAR_PRODUCTS_GUIDE.map((prod) => (
            <div
              key={prod.name}
              className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2.5"
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <span
                    className="w-2.5 h-2.5 rounded-full shrink-0 border border-black/25 dark:border-white/30"
                    style={{ backgroundColor: prod.dotColor }}
                    aria-hidden="true"
                  />
                  <h4 className="font-bold text-sm sm:text-base text-[#1f1d1a] dark:text-[#f5f2eb]">{prod.name}</h4>
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-[#efeae0] dark:bg-[#23262c] text-[#5e584e] dark:text-[#c7c2b8]">
                    {prod.badge}
                  </span>
                </div>
                <div
                  className="inline-flex flex-wrap items-center gap-1 px-2.5 py-1.5 rounded-lg border shadow-sm max-w-full"
                  style={{ backgroundColor: '#eef2f6', borderColor: '#94a3b8' }}
                  title={`${prod.name} color scale`}
                >
                  {prod.swatches.map((sw) => (
                    <div key={sw.hex} className="flex flex-col items-center gap-0.5">
                      <span
                        className="w-7 h-3 rounded-[3px] border"
                        style={{ backgroundColor: sw.hex, borderColor: 'rgba(15, 23, 42, 0.55)' }}
                      />
                      <span
                        className="font-mono text-[9.5px] font-bold leading-none"
                        style={{ color: '#0f172a' }}
                      >
                        {sw.label}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <p className="text-xs text-[#3d3933] dark:text-[#d5d0c7] leading-relaxed">{prod.whatItShows}</p>

              <ul className="text-xs space-y-1 text-[#5e584e] dark:text-[#b4afa5] list-disc pl-4">
                {prod.howToRead.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>

              <div className="rounded-lg border border-cyan-500/25 bg-cyan-500/5 px-3 py-2 text-xs text-[#3d3933] dark:text-[#d5d0c7]">
                <strong className="text-[#2c6e91] dark:text-[#82b8d9]">What to look for:</strong> {prod.watchFor}
              </div>
            </div>
          ))}
        </div>

        {/* Visual Annotated Real Arkansas NEXRAD Examples */}
        <div className="space-y-3 pt-2">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h4 className="font-bold text-sm sm:text-base text-[#1f1d1a] dark:text-[#f5f2eb]">
                Real Arkansas Radar Examples (What to Look For — Circled)
              </h4>
              <p className="text-xs text-[#6d665b] dark:text-[#98938a]">
                Rendered directly from NOAA public-domain KLZK (Little Rock) NEXRAD Level II archives. Examples 1–3 show
                the exact same tornado sweep across three radar views — tap or click any image to enlarge.
              </p>
            </div>
          </div>

          <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-4`}>
            {RADAR_EXAMPLES.map((ex) => (
              <figure
                key={ex.id}
                className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] overflow-hidden flex flex-col"
              >
                <div className="px-3.5 py-2.5 border-b border-[#ece6da] dark:border-[#2b2e35] flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <h5 className="font-bold text-xs sm:text-sm text-[#1f1d1a] dark:text-[#f5f2eb] truncate">
                      {ex.title}
                    </h5>
                    <p className="text-[10.5px] text-[#787166] dark:text-[#8f8a82] truncate">{ex.eventMeta}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setZoomedExample(ex)}
                    title="Enlarge annotated radar example"
                    className="shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[10.5px] font-semibold bg-[#efeae0] dark:bg-[#23262c] text-[#2c6e91] dark:text-[#82b8d9] border border-[#ddd4c2] dark:border-[#343841] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] transition cursor-pointer"
                  >
                    <Maximize2 className="w-3 h-3" />
                    Zoom
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => setZoomedExample(ex)}
                  className="block w-full text-left cursor-zoom-in focus:outline-none"
                  aria-label={`Enlarge ${ex.title}`}
                >
                  <AnnotatedRadarFigure example={ex} />
                </button>

                <figcaption className="p-3.5 text-xs text-[#5e584e] dark:text-[#b4afa5] leading-relaxed flex-1">
                  <span className="inline-block mr-1.5 px-1.5 py-0.5 rounded text-[10px] font-mono font-bold bg-[#efeae0] dark:bg-[#23262c] text-[#2c6e91] dark:text-[#82b8d9]">
                    {ex.productTag}
                  </span>
                  {ex.caption}
                </figcaption>
              </figure>
            ))}
          </div>
        </div>

        {/* Radar Tilts & Beam Height + Dual-Radar Pro Tip */}
        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-4`}>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="flex items-center gap-2 font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              <Layers className="w-4 h-4 text-violet-500" />
              Understanding Radar Tilts (0.5° – 5.1°) &amp; Beam Height
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              A NEXRAD radar dome does not scan flat across the ground — it tilts upward in slices (e.g.,{' '}
              <span className="font-mono">0.5°, 0.9°, 1.3°, 1.8°, 2.4°+</span>), and the Earth curves downward beneath
              the beam.
            </p>
            <ul className="text-xs space-y-1 text-[#5e584e] dark:text-[#b4afa5] list-disc pl-4">
              <li>
                <strong>Tilt 1 (0.5°):</strong> Lowest slice — always start here for surface rain, low-level rotation,
                and debris signatures.
              </li>
              <li>
                <strong>Higher Tilts (Tilt 3–8):</strong> Slice higher into the storm to see elevated hail cores and
                mid-level storm rotation before it reaches the ground.
              </li>
              <li>
                <strong>Pick the Closest Radar Dome:</strong> 100 miles away, even a 0.5° beam is over 10,000 ft high!
                Switch between <span className="font-mono">KLZK, KSRX, KNQA, KSHV, KSGF, KDGX, KPAH</span> to stay close
                to the storm.
              </li>
            </ul>
          </div>

          <div className="rounded-xl border border-cyan-500/35 bg-cyan-500/10 p-4 space-y-2">
            <div className="flex items-center gap-2 font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              <Radio className="w-4 h-4 text-cyan-500" />
              Pro Setup: Using Heeler&apos;s Dual Radar in Full Screen
            </div>
            <p className="text-xs leading-relaxed text-[#3d3933] dark:text-[#d5d0c7]">
              Operational meteorologists and storm chasers rarely look at just one radar product at a time. On the Home
              tab, select <strong>Dual Radar (2)</strong> + <strong>Full Screen</strong> with{' '}
              <strong>Synced Pan/Zoom</strong> enabled:
            </p>
            <ul className="text-xs space-y-1 text-[#3d3933] dark:text-[#d5d0c7] list-disc pl-4">
              <li>
                <strong>Severe Storm Tracking:</strong> Put <strong>Reflectivity</strong> on Radar A and{' '}
                <strong>Velocity</strong> (or <strong>SRV</strong>) on Radar B.
              </li>
              <li>
                <strong>Tornado Confirmation:</strong> Put <strong>SRV / Velocity</strong> on Radar A and{' '}
                <strong>CC (Debris)</strong> on Radar B to check if rotation aligns with a CC debris drop.
              </li>
              <li>
                <strong>Hail Core Sizing:</strong> Put <strong>Reflectivity</strong> on Radar A and{' '}
                <strong>ZDR (Hail)</strong> on Radar B.
              </li>
            </ul>
          </div>
        </div>
      </section>

      {/* Section 4: How to Read Our Long Range & Seasonal Outlooks (6–14 Days, 1-Month & 3-Month) */}
      <section
        id="learn-long-range"
        className="scroll-mt-28 rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-5"
      >
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-indigo-600 dark:text-indigo-400">
            <BookOpen className="w-4 h-4" /> Part 4 · Long Range &amp; Seasonal Guide (6–10d, 8–14d, 1-Month &amp; 3-Month)
          </div>
          <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
            How to Read Our Long Range &amp; Seasonal Outlooks
          </h3>
          <p className="text-xs text-[#6d665b] dark:text-[#98938a] mt-1 leading-relaxed">
            Days 6–14, 1-Month, and 3-Month outlooks are about spotting <strong>large-scale weather patterns, storm tracks, and honest seasonal odds</strong> —
            never fake pinpoint snowfall or rainfall totals weeks out. Here is how to get the most out of our Long Range tab:
          </p>
        </div>

        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-4`}>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              1. Reading the 500mb Upper-Air Map &amp; NOAA CPC Overlays
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Our Long Range map blends <strong>ECMWF IFS (40%) + ECMWF AIFS (30%) + NOAA GFS (30%)</strong> across the Rockies, Plains, Arkansas, and Southeast because major storms
              steer in from thousands of miles away at ~18,000 ft altitude (<strong>500mb</strong>):
            </p>
            <ul className="text-xs space-y-1.5 text-[#5e584e] dark:text-[#b4afa5] list-disc pl-4">
              <li>
                <strong className="text-rose-600 dark:text-rose-400">Upper-Level Low / Trough (L, blue/teal):</strong> A dip in
                the jet stream bringing cooler air aloft, lift, and active rain, severe, or winter storm potential ahead of it.
              </li>
              <li>
                <strong className="text-amber-600 dark:text-amber-400">Upper-Level Ridge (H, gold/orange):</strong> High pressure
                aloft that usually favors milder temperatures, sinking air, and quieter weather.
              </li>
              <li>
                <strong>Golden Steering Arrows &amp; 850mb 0°C Line:</strong> Jet stream highway + the 5,000 ft freezing line separating cold rain from wintry mix.
              </li>
              <li>
                <strong>Official NOAA CPC 6–10d &amp; 8–14d Layers:</strong> Automatically matches your active horizon tab (6–10 Days = CPC 6–10d; 8–14 Days = CPC 8–14d) with live Heeler vs. NOAA CPC verdicts compared directly.
              </li>
            </ul>
          </div>

          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              2. Multi-Center Ensemble Spread Bars (203–243 Sampled Runs), NOAA-Matched Horizons &amp; Key System Day
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Switch between <strong>6–10 Days</strong> and <strong>8–14 Days</strong> — matching Official NOAA CPC&apos;s standard windows — to compare{' '}
              <strong>203 to 243 sampled ensemble members across 4–5 independent centers</strong>{' '}
              (51 ECMWF IFS + 51 ECMWF AIFS + 31 NOAA GEFS + 31 NOAA AI-GEFS + 21 Canadian ECCC GEPS + 18 UKMO ENS through Day 14, plus all 40 German DWD ICON-EPS members on 00Z/12Z Days 6–7):
            </p>
            <ul className="text-xs space-y-1.5 text-[#5e584e] dark:text-[#b4afa5] list-disc pl-4">
              <li>
                <strong>10th–90th Percentile Bar &amp; Normal Tick:</strong> Narrow bars = high center agreement; wide bars = higher uncertainty; vertical tick = 30-year Arkansas normal high.
              </li>
              <li>
                <strong>Key System Day (Amber Card):</strong> Automatically flags the single day with the strongest combined rain, wintry-member, and temperature-swing signal in the 6–14 day window.
              </li>
              <li>
                <strong>E: / G: / C: Readout:</strong> Compares Euro (E), NOAA GEFS (G), and Canadian GEPS (C) mean highs together.
              </li>
            </ul>
          </div>

          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              3. 1-Month &amp; 3-Month Seasonal Outlooks (NOAA NMME + ECMWF EC46/SEAS5)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Use the top horizon tabs to look beyond 2 weeks. Both horizons anchor to official hindcast-debiased{' '}
              <strong>NOAA NMME</strong> multi-model anomalies to eliminate raw coupled-model climate drift: our{' '}
              <strong>1-Month Outlook</strong> blends <strong>NOAA NMME</strong> (55%) + 51-member <strong>ECMWF EC46</strong> (45%),
              and our <strong>3-Month Seasonal Outlook</strong> blends <strong>NOAA NMME</strong> (75%) + 51-member{' '}
              <strong>ECMWF SEAS5</strong> (25%) — paired directly against <strong>Official NOAA CPC</strong> contours,
              North/Central/South Arkansas regional pins, and live <strong>Pacific ENSO (El Niño / La Niña)</strong> ONI readings.
            </p>
          </div>

          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-2">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              4. Teleconnections (AO / NAO / PNA) &amp; Multi-Holiday Spotlights
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Live NOAA CPC <strong>AO</strong>, <strong>NAO</strong>, and <strong>PNA</strong> indices track hemispheric cold-air and blocking drivers across 6-hour global model cycles. Whenever one or more major holidays (such as <strong>Christmas</strong> in Days 6–10 or <strong>New Year&apos;s</strong> in Days 8–14) overlap your active horizon, Heeler activates tailored spotlight cards for every matching holiday in that window.
            </p>
          </div>
        </div>
      </section>

      {/* Native 3 km NOAA REFS Storm-Scale Guide (Severe Storms & Flash Floods) */}
      <section
        id="learn-refs-3km"
        className="scroll-mt-28 rounded-2xl border border-fuchsia-500/30 bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-4"
      >
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-fuchsia-600 dark:text-fuchsia-400">
            <BookOpen className="w-4 h-4" /> Part 5 · Native 3 km NOAA REFS (14-Member Storm-Scale Ensemble)
          </div>
          <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
            How to Read Our 3 km Storm-Scale Severe &amp; Flash Flood Cards
          </h3>
          <p className="text-xs text-[#6d665b] dark:text-[#98938a] mt-1 leading-relaxed">
            Global models use 9–25 km grid boxes that blur individual storms. On the <strong>Severe Weather</strong> and{' '}
            <strong>Precipitation</strong> tabs, Heeler ingests NOAA&apos;s operational <strong>3 km, 14-member REFS</strong>{' '}
            (the 2026 successor to HREF) every 6 hours to pinpoint individual supercell tracks and flash-flood bands across Arkansas:
          </p>
        </div>

        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-3'} gap-4`}>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              1. Supercell Rotation (UH &gt;25 / &gt;75 / &gt;150)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              <strong>Updraft Helicity (UH)</strong> measures how strongly storm updrafts spin 2–5 km aloft. <strong>UH &gt;25</strong> flags
              rotating strong storms; <strong>UH &gt;75</strong> highlights prime supercell tornado and large-hail corridors;{' '}
              <strong>UH &gt;150</strong> marks rare intense supercells. Toggle <em>3km REFS Rotation Swath</em> on the Severe maps to see shaded corridors.
            </p>
          </div>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              2. Shear vs. Instability (CAPE &amp; 0–3 km Helicity)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              You need <strong>both</strong> fuel (CAPE) and spin (Helicity) for tornadoes. If 0–3 km Helicity &gt;200 is high
              (80–100%) on a cool night while CAPE &gt;1000 and UH are 0%, the atmosphere is sheared but too stable for severe storms.
              When both climb together, severe risk ramps up fast.
            </p>
          </div>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              3. Flash Flood FFRI, LPMM QPF &amp; Snow Bands
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              <strong>FFRI</strong> shows the 3 km probability that rainfall exceeds Arkansas&apos;s local 1–6 hr Flash Flood Guidance.{' '}
              <strong>LPMM QPF</strong> preserves realistic 2–6&quot; convective rain cores instead of averaging them flat, and 3 km{' '}
              <strong>&gt;1&quot; / &gt;3&quot; / &gt;6&quot; Snow</strong> probabilities spotlight narrow winter heavy snow bands.
            </p>
          </div>
        </div>
      </section>

      {/* Custom Arkansas AI Models & AI Future Radar (+2 hr) Guide */}
      <section
        id="learn-ai-models"
        className="scroll-mt-28 rounded-2xl border border-violet-500/35 bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-4"
      >
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-violet-600 dark:text-violet-400">
            <BookOpen className="w-4 h-4" /> Part 6 · Custom Arkansas AI Models &amp; AI Future Radar (+2 hr)
          </div>
          <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
            How to Use AI Future Radar (+2 hr) &amp; Our Custom Arkansas AI Suite
          </h3>
          <p className="text-xs text-[#6d665b] dark:text-[#98938a] mt-1 leading-relaxed">
            In addition to blending 10 global/storm-scale models and up to 243 sampled ensemble trajectories (243 across 5 centers on Days 0–5/7; 203 across 4 centers beyond the ICON-EPS horizon &amp; Days 8–14), Heeler Weather Network
            trains and runs <strong>custom Arkansas-specific AI weather models, 1D pavement physics solvers, and dual self-hosted meteorologist LLMs</strong>{' '}
            verified strictly on unseen Arkansas storms, weather stations, 16,384 statewide URMA/MRMS pixels, and 7 bordering WFO forecast archives:
          </p>
        </div>

        <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-4`}>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              1. AI Future Radar (+15m to +120m), LINDA-P Storm Odds &amp; GOES-19 Pre-Radar CI
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Tap <strong>AI Future (+2 hr)</strong> at the top of the Radar panel to watch our Phase 3 v4{' '}
              <strong>3-model multi-sensor ensemble</strong> fuse live 1 km NOAA MRMS radar with{' '}
              <strong>GOES-19 Band 13 IR cloud-top cooling</strong> and <strong>GLM total lightning</strong> every 15
              minutes for 2 hours — plus toggle <strong>Storm Prob (≥35 dBZ)</strong> for flow-aligned{' '}
              <strong>LINDA-P exceedance probabilities</strong> (unseen BSS +32% / AUC 0.955). On Live Radar, our calibrated{' '}
              <strong>GOES-19 Pre-Radar CI</strong> spots initiating cumulus towers 15–60 min before 35 dBZ radar echoes (unseen AUC 0.781) alongside WSR-88D <strong>QVP melting-layer descent</strong> — always rely on official NWS
              warnings for life-safety actions.
            </p>
          </div>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              2. Hybrid Multi-Horizon ML-MOS v8 + CSGD Rainfall + METRo 1D Bridge Physics
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Scientifically matched horizons across modern 4-year (2022–2026) precision ASOS &amp; 28-station Arkansas METARs + 1 km
              terrain Cold-Drainage data + 20 full Arkansas winters (2006–2026, 8,542 verified ASOS
              ice/snow obs), upgraded in v8 with <strong>Censored Shifted Gamma (CSGD)</strong> sub-grid point rainfall exceedance odds (≥0.01&quot; to ≥2.00&quot;; ≥0.50&quot; Brier −15%), valley radiative-inversion Low refinement (2.91°F MAE), 4-season Mondrian Scaled CQR-r + Conformal PID, and implicit Crank–Nicolson <strong>METRo 1D pavement physics</strong> separating elevated concrete bridge-deck freezing from warm-subgrade highway asphalt.
            </p>
          </div>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              3. 3D Neural Terrain Kriging (3,605 Towns)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Between airports, Ozark valleys trap cold air while ridges and Fall Line foothills stay warmer on calm mornings.
              Our 3D Neural Kriging engine dynamically adapts wind, elevation, and hollow/ridge similarity every 5 minutes so
              even small rural Arkansas towns without an airport get realistic local temperatures and dewpoints.
            </p>
          </div>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              4. Dual Arkansas Meteorologist LLMs (14B Primary + 7B Surge)
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Our plain-English briefings are written by two custom Arkansas-trained FOSS meteorologist LLMs (
              <strong>heeler-met:14b-v6</strong> Q8_0 primary across 6× parallel GPU slots + dedicated{' '}
              <strong>heeler-met-surge:7b-v4</strong> Q6_K across 4× overflow slots for severe weather traffic spikes — 10 concurrent GPU slots total with strict JSON Schema enforcement), QLoRA-trained
              across all live Arkansas forecast tasks, all 7 bordering NWS offices, SPC discussions, and live weather balloon
              soundings — backed by direct zero-quota operational open-data feeds and our 50-playbook Arkansas Meteorology,
              Seasonal NMME/ENSO &amp; Space Weather RAG.
            </p>
          </div>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              5. Direct Zero-Quota 5-Center Open-Data Feeds &amp; 128×128 Statewide Rasters
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Decoded across parallel multi-core workers directly from NOAA AWS Open Data, NOMADS, CPC NMME, ECMWF Open Data, German DWD Open Data v1 &amp; Canadian ECCC MSC Datamart
              into <strong>native 128×128 (2.5–3 km) Arkansas statewide rasters</strong> (while keeping 100% of Open-Meteo, NWS, MET Norway, IEM, Node 2 &amp; Cloudflare Edge backups intact) so every one of Arkansas&apos;s{' '}
              <strong>3,605 towns and any custom map click</strong> samples its exact native pixel: <strong>NOAA NBM v5.1 2.5 km</strong>,{' '}
              <strong>NOAA HRRR 3 km</strong> + <strong>15-Minute Sub-Hourly</strong>, <strong>Operational NOAA RRFS v1 3 km</strong>,{' '}
              <strong>ECMWF IFS 0.1° (~9 km)</strong>, <strong>ECMWF AIFS v2 &amp; AIFS-ENS v2</strong>,{' '}
              <strong>DWD ICON 13 km &amp; 40-mem ICON-EPS 20 km</strong>, <strong>ECCC RDPS 10 km, GDPS 15 km &amp; 21-mem GEPS</strong>,{' '}
              <strong>NOAA AIGFS v1.1 &amp; 31-mem EAGLE AIGEFS / 62-mem HGEFS</strong>, <strong>Operational GEFS v12 Days 4–8</strong>, <strong>NOAA NMME Seasonal</strong>,{' '}
              <strong>NOAA RTMA &amp; URMA 2.5 km</strong>, 2-minute <strong>NSSL MRMS 1 km Severe + PrecipRate + Pass2 QPE + 1 km FLASH</strong>, and 2-minute <strong>NOAA/CIMSS ProbSevere v3</strong>.
            </p>
          </div>
          <div className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-4 space-y-1.5">
            <div className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">
              6. 5-Yr HRRR-v4 Severe ML v6, 26-Yr GEFS v12 Days 4–8 ML &amp; Dual-Pol QVP / 3D Updrafts
            </div>
            <p className="text-xs leading-relaxed text-[#5e584e] dark:text-[#b4afa5]">
              Our Day 1–3 &amp; Day 4–8 severe probabilities, <strong>0–5 Risk Levels</strong> (aligned apples-to-apples with
              March 2026 NOAA SPC CIG1–3 &amp; 75%/90% wind tiers), and cool ice-cyan hatched <strong>Heeler Sig</strong> zones
              are powered by our <strong>population-debiased 5-year HRRR v4 (2021–2025) diurnal + nocturnal 06Z/09Z + MRMS + QLCS/DCAPE Severe ML v6</strong>{' '}
              (unseen 2025 AR weather: <strong>0.973 Tornado · 0.988 EF2+ Sig Tornado [BSS +0.065] · 0.919 Wind [BSS +0.141] · 0.945 ≥75 mph Sig Wind · 0.925 Hail [BSS +0.126] · 0.953 ≥2&quot; Sig Hail · 0.922 Mesocyclone · 0.924 Combined [BSS +0.218]</strong>)
              plus our dedicated <strong>26-Year Frozen-Physics GEFS v12 Days 4–8 ML</strong> (2000–2025; unseen 2025 AUC <strong>0.862 / LSR 0.880 / Rural 0.866 / BSS +0.149</strong>),
              fused with exact 0–3 km <strong>SHERBS3 + MOSH</strong> forcing, live 2-min <strong>ProbSevere v3</strong>, 14-member 3 km REFS,
              Dual-Pol <strong>QVP Melting-Layer Descent</strong>, <strong>-10°C Wet-Bulb 3D ZDR Column Depth</strong> &amp; <strong>R(A) Rain Rate</strong>, and nightly verification across <strong>32 Arkansas ASOS/AWOS hubs + 16,384 URMA/MRMS pixels</strong>.
            </p>
          </div>
        </div>
      </section>

      {/* Section 5: A–Z Weather Glossary */}
      <section
        id="glossary"
        className="scroll-mt-28 rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-5"
      >
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-violet-600 dark:text-violet-400">
              <BookOpen className="w-4 h-4" /> Part 7 · A–Z Weather Glossary
            </div>
            <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
              Common Weather &amp; Radar Terms Explained
            </h3>
            <p className="text-xs text-[#6d665b] dark:text-[#98938a] mt-1">
              Plain-English NOAA/NWS definitions for the meteorological terms, acronyms, and radar products you may see
              across Heeler Weather Network.
            </p>
          </div>

          <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-[#f6f3ec] dark:bg-[#141517] border border-[#ddd6c8] dark:border-[#343841] focus-within:border-[#2c6e91] dark:focus-within:border-[#82b8d9] w-full sm:w-64">
            <Search className="w-3.5 h-3.5 text-[#787166] dark:text-[#8f8a82] shrink-0" />
            <input
              type="text"
              value={glossaryQuery}
              onChange={(e) => setGlossaryQuery(e.target.value)}
              placeholder="Search terms (e.g. Heeler Sig, CAPE, Black Ice)..."
              aria-label="Filter weather glossary terms"
              className="w-full bg-transparent text-xs text-[#1f1d1a] dark:text-[#f5f2eb] placeholder-[#8c8477] dark:placeholder-[#7d7971] focus:outline-none"
            />
            {glossaryQuery && (
              <button
                type="button"
                onClick={() => setGlossaryQuery('')}
                className="text-[#787166] hover:text-[#1f1d1a] dark:hover:text-white cursor-pointer"
                aria-label="Clear term filter"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Category Filter Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {['All', 'Forecast', 'Radar', 'Severe', 'Winter', 'Hydro & Fire', 'Space & Sky'].map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setGlossaryTag(cat)}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold transition cursor-pointer ${
                glossaryTag === cat
                  ? 'bg-[#2c6e91] text-white shadow-sm'
                  : 'bg-[#f3ece0] dark:bg-[#25282e] text-[#5e584e] dark:text-[#b4afa5] border border-[#e2d7c5] dark:border-[#363a43] hover:border-[#2c6e91] dark:hover:border-[#82b8d9]'
              }`}
            >
              {cat}
            </button>
          ))}
          <span className="ml-auto text-[11px] font-mono text-[#787166] dark:text-[#8f8a82]">
            {filteredGlossary.length} of {WEATHER_GLOSSARY.length} terms
          </span>
        </div>

        {filteredGlossary.length === 0 ? (
          <p className="text-xs text-[#787166] dark:text-[#8f8a82] py-4 text-center">
            No glossary terms matched &ldquo;{glossaryQuery}&rdquo;.
          </p>
        ) : (
          <dl className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-3`}>
            {filteredGlossary.map((item) => (
              <div
                key={item.term}
                className="rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] p-3.5 space-y-1.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <dt className="font-bold text-xs sm:text-sm text-[#1f1d1a] dark:text-[#f5f2eb]">{item.term}</dt>
                  <span className="shrink-0 px-1.5 py-0.5 rounded text-[10px] font-semibold bg-[#efeae0] dark:bg-[#23262c] text-[#5e584e] dark:text-[#c7c2b8]">
                    {item.tag}
                  </span>
                </div>
                <dd className="text-xs text-[#5e584e] dark:text-[#b4afa5] leading-relaxed">{item.definition}</dd>
              </div>
            ))}
          </dl>
        )}
      </section>

      {/* Section 5: Free, Vetted Further Education & Official Sources */}
      <section
        id="sources"
        className="scroll-mt-28 rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] p-6 shadow-sm space-y-6"
      >
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
            <GraduationCap className="w-4 h-4" /> Part 8 · Vetted Free Resources
          </div>
          <h3 className="font-editorial text-xl sm:text-2xl font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] mt-0.5">
            Free Further Education &amp; Authoritative Sources
          </h3>
          <p className="text-xs text-[#6d665b] dark:text-[#98938a] mt-1">
            Every link below comes directly from U.S. government meteorological agencies (NOAA / NWS / NSSL / SPC /
            FEMA) or accredited public research universities (UCAR / UNL) and is free to access.
          </p>
        </div>

        <div className="space-y-6">
          {EDUCATION_GROUPS.map((group) => (
            <div key={group.heading} className="space-y-3">
              <div>
                <h4 className="font-bold text-sm sm:text-base text-[#1f1d1a] dark:text-[#f5f2eb]">{group.heading}</h4>
                <p className="text-xs text-[#6d665b] dark:text-[#98938a]">{group.subtitle}</p>
              </div>
              <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 md:grid-cols-2'} gap-3`}>
                {group.items.map((item) => (
                  <a
                    key={item.url}
                    href={item.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="group rounded-xl border border-[#ece6da] dark:border-[#2b2e35] bg-[#faf8f4] dark:bg-[#16181b] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] p-4 transition flex flex-col justify-between gap-2"
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <span className="font-bold text-sm text-[#1f1d1a] dark:text-[#f5f2eb] group-hover:text-[#2c6e91] dark:group-hover:text-[#82b8d9] transition">
                          {item.title}
                        </span>
                        <ExternalLink className="w-4 h-4 text-[#787166] dark:text-[#8f8a82] group-hover:text-[#2c6e91] dark:group-hover:text-[#82b8d9] shrink-0 mt-0.5" />
                      </div>
                      <p className="text-[11px] font-semibold text-[#6d665b] dark:text-[#98938a] mt-0.5">
                        {item.org}
                      </p>
                      <p className="text-xs text-[#5e584e] dark:text-[#b4afa5] mt-2 leading-relaxed">
                        {item.summary}
                      </p>
                    </div>
                    <div className="pt-1 flex items-center justify-between text-[11px]">
                      <span className="px-2 py-0.5 rounded-full font-semibold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                        {item.cost}
                      </span>
                      <span className="font-mono text-[10px] text-[#787166] dark:text-[#8f8a82] truncate max-w-[60%]">
                        {item.url.replace(/^https?:\/\//, '')}
                      </span>
                    </div>
                  </a>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Life-Safety Reminder */}
      <section className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 flex items-start gap-3 text-xs text-amber-900 dark:text-amber-200">
        <AlertTriangle className="w-5 h-5 text-amber-500 shrink-0 mt-0.5" />
        <p className="leading-relaxed">
          <strong>Life-Safety Note:</strong> Radar interpretation is a powerful situational-awareness tool, but radar
          scans are delayed by 1–5 minutes and beams can overshoot low-level rotation at long distances. Never wait for
          a radar signature before taking shelter — always have a NOAA Weather Radio or Wireless Emergency Alerts
          enabled and act immediately on official National Weather Service warnings.
        </p>
      </section>

      {/* Enlarged Radar Example Lightbox Modal */}
      {zoomedExample && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={zoomedExample.title}
          onClick={() => setZoomedExample(null)}
          className="fixed inset-0 z-[1300] bg-slate-950/85 backdrop-blur-sm p-4 sm:p-6 flex items-center justify-center"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-4xl max-h-[90vh] overflow-y-auto rounded-2xl border border-slate-700 bg-[#181a1e] shadow-2xl"
          >
            <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between gap-3">
              <div>
                <h4 className="font-bold text-sm sm:text-base text-white">{zoomedExample.title}</h4>
                <p className="text-xs text-slate-400">{zoomedExample.eventMeta}</p>
              </div>
              <button
                type="button"
                onClick={() => setZoomedExample(null)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 transition cursor-pointer"
              >
                <X className="w-4 h-4" />
                Close
              </button>
            </div>
            <AnnotatedRadarFigure example={zoomedExample} large />
            <div className="p-4 text-xs sm:text-sm text-slate-300 leading-relaxed bg-[#141517]">
              <span className="inline-block mr-2 px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-cyan-500/20 text-cyan-300">
                {zoomedExample.productTag}
              </span>
              {zoomedExample.caption}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
