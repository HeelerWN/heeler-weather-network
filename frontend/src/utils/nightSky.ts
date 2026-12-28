// Pure spherical-astronomy engine for Arkansas night-sky viewing (100% local math, zero external APIs)

export type SkyTimePreset = 'now' | 'tonight_9pm' | 'midnight' | 'predawn_5am';

export interface SkyStar {
  id: string;
  name?: string;
  ra: number; // Right Ascension in decimal hours (0..24)
  dec: number; // Declination in degrees (-90..+90)
  mag: number; // Apparent visual magnitude (lower = brighter)
  color?: 'blue' | 'white' | 'yellow' | 'orange' | 'red';
}

export interface ConstellationDef {
  id: string;
  name: string;
  nickname: string;
  bestSeason: 'Year-Round' | 'Winter' | 'Spring' | 'Summer' | 'Autumn';
  difficulty: 'Easy' | 'Medium';
  shapeHint: string;
  starHopTip: string;
  funFact: string;
  stars: SkyStar[];
  lines: [number, number][]; // Index pairs into `stars`
}

export interface ProjectedStar {
  id: string;
  name?: string;
  mag: number;
  color: 'blue' | 'white' | 'yellow' | 'orange' | 'red';
  alt: number;
  az: number;
  visible: boolean;
}

export interface VisibleConstellation {
  def: ConstellationDef;
  centerAlt: number;
  centerAz: number;
  compass: string;
  compassFull: string;
  fistsUp: number;
  heightLabel: string;
  visibilityRank: number;
  isHigh: boolean;
  howToFind: string;
  brightestStarName: string;
  brightestStarMag: number;
  stars: ProjectedStar[];
  lines: [number, number][];
}

export interface GuideStar {
  name: string;
  constellation: string;
  mag: number;
  color: 'blue' | 'white' | 'yellow' | 'orange' | 'red';
  colorLabel: string;
  alt: number;
  az: number;
  compass: string;
  compassFull: string;
  fistsUp: number;
  heightLabel: string;
  tip: string;
}

export interface MoonInfo {
  phaseName: string;
  emoji: string;
  illuminationPct: number;
  ageDays: number;
  alt: number;
  az: number;
  isUp: boolean;
  compass: string;
  skyImpact: 'Dark Skies' | 'Mild Glow' | 'Bright Moon';
  skyImpactDetail: string;
}

export interface NightSkySnapshot {
  targetDate: Date;
  timeLabelCt: string;
  isSunUp: boolean;
  sunAlt: number;
  lat: number;
  lon: number;
  moon: MoonInfo;
  constellations: VisibleConstellation[];
  guideStars: GuideStar[];
}

const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;

function normDeg(d: number): number {
  const m = d % 360;
  return m < 0 ? m + 360 : m;
}

function julianDate(date: Date): number {
  return date.getTime() / 86_400_000 + 2440587.5;
}

/** Local Sidereal Time in degrees (0..360) */
export function localSiderealTimeDeg(date: Date, lonDeg: number): number {
  const jd = julianDate(date);
  const d = jd - 2451545.0;
  const gmst = 280.46061837 + 360.98564736629 * d;
  return normDeg(gmst + lonDeg);
}

/** Convert J2000 Equatorial (RA hours, Dec deg) -> Horizontal (alt deg, az deg) */
export function equatorialToHorizontal(
  raHours: number,
  decDeg: number,
  latDeg: number,
  lstDeg: number
): { alt: number; az: number } {
  const haRad = normDeg(lstDeg - raHours * 15) * DEG2RAD;
  const decRad = decDeg * DEG2RAD;
  const latRad = latDeg * DEG2RAD;

  const sinAlt =
    Math.sin(decRad) * Math.sin(latRad) +
    Math.cos(decRad) * Math.cos(latRad) * Math.cos(haRad);
  const altRad = Math.asin(Math.max(-1, Math.min(1, sinAlt)));

  const y = -Math.sin(haRad) * Math.cos(decRad);
  const x =
    Math.sin(decRad) * Math.cos(latRad) -
    Math.cos(decRad) * Math.sin(latRad) * Math.cos(haRad);
  const azDeg = normDeg(Math.atan2(y, x) * RAD2DEG);

  return { alt: altRad * RAD2DEG, az: azDeg };
}

/** Approximate Sun Alt/Az (accurate to <0.5°, plenty for daylight/twilight checks) */
export function computeSunPosition(date: Date, latDeg: number, lonDeg: number): { alt: number; az: number } {
  const d = julianDate(date) - 2451545.0;
  const g = normDeg(357.529 + 0.98560028 * d) * DEG2RAD;
  const q = normDeg(280.459 + 0.98564736 * d);
  const L = normDeg(q + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g)) * DEG2RAD;
  const e = (23.439 - 0.00000036 * d) * DEG2RAD;

  const raRad = Math.atan2(Math.cos(e) * Math.sin(L), Math.cos(L));
  const decRad = Math.asin(Math.sin(e) * Math.sin(L));
  const raHours = normDeg(raRad * RAD2DEG) / 15;
  const decDeg = decRad * RAD2DEG;
  const lst = localSiderealTimeDeg(date, lonDeg);
  return equatorialToHorizontal(raHours, decDeg, latDeg, lst);
}

function computeSunMoonEcliptic(jd: number): { sunLonDeg: number; moonLonDeg: number; moonLatDeg: number; elongDeg: number } {
  const d = jd - 2451545.0;
  // Sun ecliptic longitude
  const g = normDeg(357.529 + 0.98560028 * d) * DEG2RAD;
  const q = normDeg(280.459 + 0.98564736 * d);
  const sunLonDeg = normDeg(q + 1.915 * Math.sin(g) + 0.02 * Math.sin(2 * g));

  // Moon ecliptic longitude & latitude with top 4 Meeus perturbation terms (center, evection, variation, annual)
  const L = normDeg(218.316 + 13.176396 * d);
  const M = normDeg(134.963 + 13.064993 * d) * DEG2RAD;
  const F = normDeg(93.272 + 13.22935 * d) * DEG2RAD;
  const D = normDeg(L - q) * DEG2RAD;

  const moonLonDeg = normDeg(
    L +
      6.289 * Math.sin(M) +
      1.274 * Math.sin(2 * D - M) +
      0.658 * Math.sin(2 * D) -
      0.186 * Math.sin(g)
  );
  const moonLatDeg = 5.128 * Math.sin(F);
  const elongDeg = normDeg(moonLonDeg - sunLonDeg);
  return { sunLonDeg, moonLonDeg, moonLatDeg, elongDeg };
}

/** Compute Moon phase, illumination, and approximate sky Alt/Az (Meeus perturbation-corrected) */
export function computeMoonInfo(date: Date, latDeg: number, lonDeg: number): MoonInfo {
  const jd = julianDate(date);
  const synodic = 29.530588853;
  const { moonLonDeg, moonLatDeg, elongDeg } = computeSunMoonEcliptic(jd);

  const age = (elongDeg / 360) * synodic;
  const illum = Math.round(((1 - Math.cos(elongDeg * DEG2RAD)) / 2) * 100);

  let phaseName = 'New Moon';
  let emoji = '🌑';
  if (elongDeg < 9 || elongDeg >= 351) {
    phaseName = 'New Moon';
    emoji = '🌑';
  } else if (elongDeg < 81) {
    phaseName = 'Waxing Crescent';
    emoji = '🌒';
  } else if (elongDeg < 99) {
    phaseName = 'First Quarter';
    emoji = '🌓';
  } else if (elongDeg < 171) {
    phaseName = 'Waxing Gibbous';
    emoji = '🌔';
  } else if (elongDeg < 189) {
    phaseName = 'Full Moon';
    emoji = '🌕';
  } else if (elongDeg < 261) {
    phaseName = 'Waning Gibbous';
    emoji = '🌖';
  } else if (elongDeg < 279) {
    phaseName = 'Last Quarter';
    emoji = '🌗';
  } else {
    phaseName = 'Waning Crescent';
    emoji = '🌘';
  }

  // Moon ecliptic -> equatorial -> horizontal
  const lonEcl = moonLonDeg * DEG2RAD;
  const latEcl = moonLatDeg * DEG2RAD;
  const obliq = 23.439 * DEG2RAD;

  const sinDec =
    Math.sin(latEcl) * Math.cos(obliq) +
    Math.cos(latEcl) * Math.sin(obliq) * Math.sin(lonEcl);
  const decDeg = Math.asin(Math.max(-1, Math.min(1, sinDec))) * RAD2DEG;
  const y =
    Math.sin(lonEcl) * Math.cos(obliq) - Math.tan(latEcl) * Math.sin(obliq);
  const x = Math.cos(lonEcl);
  const raHours = normDeg(Math.atan2(y, x) * RAD2DEG) / 15;

  const lst = localSiderealTimeDeg(date, lonDeg);
  const { alt, az } = equatorialToHorizontal(raHours, decDeg, latDeg, lst);
  const isUp = alt > 0;

  let skyImpact: MoonInfo['skyImpact'] = 'Dark Skies';
  let skyImpactDetail =
    'Dark moonless or crescent sky — ideal conditions for faint constellations, the Milky Way, and any potential aurora.';
  if (isUp && illum >= 70) {
    skyImpact = 'Bright Moon';
    skyImpactDetail =
      'Bright moonlight washes out faint stars — focus on the brightest guide stars and major constellations like Orion, the Big Dipper, and Cassiopeia.';
  } else if (isUp && illum >= 30) {
    skyImpact = 'Mild Glow';
    skyImpactDetail =
      'Moderate moonlight brightens part of the sky — all major constellations and bright stars remain easy to spot.';
  } else if (!isUp && illum >= 60) {
    skyImpactDetail =
      'The Moon is currently below the horizon, giving you darker skies for stargazing right now.';
  }

  return {
    phaseName,
    emoji,
    illuminationPct: illum,
    ageDays: Math.round(age * 10) / 10,
    alt,
    az,
    isUp,
    compass: azToCompass(az),
    skyImpact,
    skyImpactDetail,
  };
}

export function azToCompass(az: number): string {
  const dirs = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'];
  return dirs[Math.round(normDeg(az) / 22.5) % 16];
}

export function azToCompassFull(az: number): string {
  const dirs = [
    'North',
    'North-Northeast',
    'Northeast',
    'East-Northeast',
    'East',
    'East-Southeast',
    'Southeast',
    'South-Southeast',
    'South',
    'South-Southwest',
    'Southwest',
    'West-Southwest',
    'West',
    'West-Northwest',
    'Northwest',
    'North-Northwest',
  ];
  return dirs[Math.round(normDeg(az) / 22.5) % 16];
}

export function altToFists(alt: number): number {
  return Math.max(1, Math.min(9, Math.round(alt / 10)));
}

export function altToHeightLabel(alt: number): string {
  if (alt >= 75) return 'Nearly straight overhead';
  if (alt >= 55) return 'High in the sky';
  if (alt >= 35) return 'Midway up the sky';
  if (alt >= 18) return 'Lower-mid sky (above trees)';
  return 'Low near the horizon';
}

function colorToLabel(c: SkyStar['color']): string {
  switch (c) {
    case 'blue':
      return 'Blue-white';
    case 'orange':
      return 'Golden-orange';
    case 'red':
      return 'Red-orange';
    case 'yellow':
      return 'Warm yellow';
    default:
      return 'Crisp white';
  }
}

/** 18 iconic constellations visible from Arkansas (~35°N) across all four seasons */
export const ARKANSAS_CONSTELLATIONS: ConstellationDef[] = [
  {
    id: 'orion',
    name: 'Orion',
    nickname: 'The Hunter',
    bestSeason: 'Winter',
    difficulty: 'Easy',
    shapeHint: 'Tall hourglass shape with 3 bright stars lined up straight in a row across the middle (Orion’s Belt).',
    starHopTip: 'Follow Orion’s Belt down-left to Sirius (brightest star in the sky), or up-right to orange Aldebaran and the Pleiades.',
    funFact: 'Betelgeuse (top-left shoulder) is a red supergiant so huge that if it replaced our Sun, it would swallow Mars.',
    stars: [
      { id: 'betelgeuse', name: 'Betelgeuse', ra: 5.919, dec: 7.407, mag: 0.45, color: 'red' },
      { id: 'bellatrix', name: 'Bellatrix', ra: 5.419, dec: 6.35, mag: 1.64, color: 'blue' },
      { id: 'mintaka', name: 'Mintaka', ra: 5.533, dec: -0.299, mag: 2.25, color: 'blue' },
      { id: 'alnilam', name: 'Alnilam', ra: 5.604, dec: -1.202, mag: 1.69, color: 'blue' },
      { id: 'alnitak', name: 'Alnitak', ra: 5.679, dec: -1.943, mag: 1.74, color: 'blue' },
      { id: 'saiph', name: 'Saiph', ra: 5.796, dec: -9.67, mag: 2.07, color: 'blue' },
      { id: 'rigel', name: 'Rigel', ra: 5.242, dec: -8.202, mag: 0.18, color: 'blue' },
    ],
    lines: [
      [0, 1],
      [0, 4],
      [1, 2],
      [2, 3],
      [3, 4],
      [4, 5],
      [2, 6],
      [5, 6],
    ],
  },
  {
    id: 'ursa-major',
    name: 'Ursa Major',
    nickname: 'The Big Dipper',
    bestSeason: 'Year-Round',
    difficulty: 'Easy',
    shapeHint: 'Seven bright stars forming a giant ladle or saucepan (4-star bowl + 3-star bent handle).',
    starHopTip: 'Draw an imaginary line through the 2 front stars of the Dipper’s bowl (Merak → Dubhe) and extend it 5× to hit Polaris, the North Star!',
    funFact: 'The Big Dipper is always circling the North Star — in Arkansas it swings low near the northern horizon on autumn evenings and climbs high overhead in spring.',
    stars: [
      { id: 'dubhe', name: 'Dubhe', ra: 11.062, dec: 61.751, mag: 1.81, color: 'orange' },
      { id: 'merak', name: 'Merak', ra: 11.031, dec: 56.382, mag: 2.34, color: 'white' },
      { id: 'phecda', name: 'Phecda', ra: 11.897, dec: 53.695, mag: 2.41, color: 'white' },
      { id: 'megrez', name: 'Megrez', ra: 12.257, dec: 57.033, mag: 3.32, color: 'white' },
      { id: 'alioth', name: 'Alioth', ra: 12.901, dec: 55.96, mag: 1.76, color: 'white' },
      { id: 'mizar', name: 'Mizar', ra: 13.399, dec: 54.925, mag: 2.23, color: 'white' },
      { id: 'alkaid', name: 'Alkaid', ra: 13.792, dec: 49.313, mag: 1.85, color: 'blue' },
    ],
    lines: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 0],
      [3, 4],
      [4, 5],
      [5, 6],
    ],
  },
  {
    id: 'ursa-minor',
    name: 'Ursa Minor',
    nickname: 'Little Dipper & North Star',
    bestSeason: 'Year-Round',
    difficulty: 'Medium',
    shapeHint: 'A smaller, fainter dipper hanging from Polaris (the North Star) at the very tip of its handle.',
    starHopTip: 'Polaris never moves! From anywhere in Arkansas, face due North and look about 3.5 fists (35°) up — that steady medium-bright star is Polaris.',
    funFact: 'Polaris sits almost directly above Earth’s North Pole, so its height in degrees above your horizon always matches your latitude (~35° in Arkansas).',
    stars: [
      { id: 'polaris', name: 'Polaris', ra: 2.53, dec: 89.264, mag: 1.97, color: 'yellow' },
      { id: 'yildun', ra: 17.537, dec: 86.586, mag: 4.35, color: 'white' },
      { id: 'eps-umi', ra: 16.766, dec: 82.037, mag: 4.21, color: 'yellow' },
      { id: 'zeta-umi', ra: 15.734, dec: 77.794, mag: 4.29, color: 'white' },
      { id: 'eta-umi', ra: 16.292, dec: 75.755, mag: 4.95, color: 'white' },
      { id: 'pherkad', ra: 15.346, dec: 71.834, mag: 3.0, color: 'white' },
      { id: 'kochab', name: 'Kochab', ra: 14.845, dec: 74.156, mag: 2.07, color: 'orange' },
    ],
    lines: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
      [4, 5],
      [5, 6],
      [6, 3],
    ],
  },
  {
    id: 'cassiopeia',
    name: 'Cassiopeia',
    nickname: 'The Giant W / M',
    bestSeason: 'Year-Round',
    difficulty: 'Easy',
    shapeHint: 'Five bright stars making a crisp zigzag "W" (or upside-down "M") across the northern sky.',
    starHopTip: 'Always sits on the opposite side of the North Star from the Big Dipper. When the Big Dipper is low, Cassiopeia rides high in the North!',
    funFact: 'The Milky Way runs straight through Cassiopeia, making it a binocular goldmine under dark Arkansas country skies.',
    stars: [
      { id: 'caph', name: 'Caph', ra: 0.153, dec: 59.15, mag: 2.28, color: 'white' },
      { id: 'schedar', name: 'Schedar', ra: 0.675, dec: 56.537, mag: 2.24, color: 'orange' },
      { id: 'gamma-cas', name: 'Navi', ra: 0.945, dec: 60.717, mag: 2.15, color: 'blue' },
      { id: 'ruchbah', name: 'Ruchbah', ra: 1.43, dec: 60.235, mag: 2.66, color: 'white' },
      { id: 'segin', ra: 1.907, dec: 63.67, mag: 3.35, color: 'blue' },
    ],
    lines: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
    ],
  },
  {
    id: 'canis-major',
    name: 'Canis Major',
    nickname: 'The Great Dog (Sirius)',
    bestSeason: 'Winter',
    difficulty: 'Easy',
    shapeHint: 'Anchored by Sirius — a dazzling, twinkling blue-white beacon that outshines every other star in the sky.',
    starHopTip: 'Trace a straight line down and left from Orion’s 3-star Belt; the blazing diamond you hit is Sirius!',
    funFact: 'Sirius is only 8.6 light-years away and twinkles in flashes of red, blue, and white when low because of Earth’s turbulent air.',
    stars: [
      { id: 'sirius', name: 'Sirius', ra: 6.752, dec: -16.716, mag: -1.46, color: 'blue' },
      { id: 'mirzam', ra: 6.378, dec: -17.956, mag: 1.98, color: 'blue' },
      { id: 'muliphein', ra: 7.063, dec: -15.633, mag: 4.11, color: 'blue' },
      { id: 'wezen', ra: 7.14, dec: -26.393, mag: 1.83, color: 'yellow' },
      { id: 'adhara', name: 'Adhara', ra: 6.977, dec: -28.972, mag: 1.5, color: 'blue' },
      { id: 'aludra', ra: 7.402, dec: -29.303, mag: 2.45, color: 'blue' },
    ],
    lines: [
      [1, 0],
      [0, 2],
      [0, 3],
      [3, 4],
      [3, 5],
    ],
  },
  {
    id: 'taurus',
    name: 'Taurus',
    nickname: 'The Bull & Pleiades',
    bestSeason: 'Winter',
    difficulty: 'Easy',
    shapeHint: 'A sharp V-shaped face anchored by fiery orange Aldebaran, with the tiny glittering Pleiades ("Seven Sisters") cluster nearby.',
    starHopTip: 'Follow Orion’s Belt up and right — first you hit the V-shaped Hyades and orange Aldebaran, then keep going a fist further to the tiny dipper-like Pleiades cluster.',
    funFact: 'The Pleiades looks like a tiny, sparkling mini-dipper to the naked eye and is often mistaken for the Little Dipper!',
    stars: [
      { id: 'aldebaran', name: 'Aldebaran', ra: 4.599, dec: 16.509, mag: 0.87, color: 'orange' },
      { id: 'elnath', name: 'Elnath', ra: 5.438, dec: 28.608, mag: 1.65, color: 'blue' },
      { id: 'zeta-tau', ra: 5.627, dec: 21.143, mag: 2.97, color: 'blue' },
      { id: 'ain', ra: 4.477, dec: 19.18, mag: 3.53, color: 'orange' },
      { id: 'hyadum1', ra: 4.33, dec: 15.628, mag: 3.65, color: 'orange' },
      { id: 'alcyone', name: 'Pleiades', ra: 3.791, dec: 24.105, mag: 2.85, color: 'blue' },
    ],
    lines: [
      [1, 3],
      [3, 4],
      [4, 0],
      [0, 2],
      [3, 5],
    ],
  },
  {
    id: 'gemini',
    name: 'Gemini',
    nickname: 'The Twins',
    bestSeason: 'Winter',
    difficulty: 'Easy',
    shapeHint: 'Two side-by-side bright stars (Castor & Pollux) forming the "heads" of twin stick-figures standing above Orion.',
    starHopTip: 'Draw a diagonal line from blue Rigel (Orion’s bottom-right foot) through red Betelgeuse (top-left shoulder) and keep going — you land right on Castor and golden Pollux.',
    funFact: 'Castor looks like one star to your eye, but through a telescope it’s actually a wild 6-star system orbiting together!',
    stars: [
      { id: 'castor', name: 'Castor', ra: 7.577, dec: 31.888, mag: 1.58, color: 'white' },
      { id: 'pollux', name: 'Pollux', ra: 7.755, dec: 28.026, mag: 1.16, color: 'orange' },
      { id: 'alhena', name: 'Alhena', ra: 6.629, dec: 16.399, mag: 1.93, color: 'white' },
      { id: 'wasat', ra: 7.335, dec: 21.982, mag: 3.5, color: 'white' },
      { id: 'mebsuta', ra: 6.732, dec: 25.131, mag: 3.06, color: 'yellow' },
      { id: 'tejat', ra: 6.383, dec: 22.514, mag: 2.87, color: 'red' },
    ],
    lines: [
      [0, 1],
      [0, 4],
      [4, 5],
      [1, 3],
      [3, 2],
    ],
  },
  {
    id: 'auriga',
    name: 'Auriga',
    nickname: 'The Charioteer (Capella)',
    bestSeason: 'Winter',
    difficulty: 'Easy',
    shapeHint: 'A bright pentagon (home-plate shape) high above Orion, crowned by brilliant golden-yellow Capella.',
    starHopTip: 'Look straight up from Orion toward the top of the sky — the brightest warm-gold star overhead in winter is Capella.',
    funFact: 'Capella is the 6th-brightest star in the entire night sky and is actually a pair of giant yellow suns orbiting each other.',
    stars: [
      { id: 'capella', name: 'Capella', ra: 5.278, dec: 45.998, mag: 0.08, color: 'yellow' },
      { id: 'menkalinan', name: 'Menkalinan', ra: 5.992, dec: 44.947, mag: 1.9, color: 'white' },
      { id: 'theta-aur', ra: 5.995, dec: 37.213, mag: 2.65, color: 'white' },
      { id: 'elnath-aur', ra: 5.438, dec: 28.608, mag: 1.65, color: 'blue' },
      { id: 'hassaleh', ra: 4.95, dec: 33.166, mag: 2.69, color: 'orange' },
    ],
    lines: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
      [4, 0],
    ],
  },
  {
    id: 'perseus',
    name: 'Perseus',
    nickname: 'The Hero',
    bestSeason: 'Autumn',
    difficulty: 'Medium',
    shapeHint: 'A curved Y-shaped arc of stars sweeping down from Cassiopeia toward the Pleiades.',
    starHopTip: 'Start at Cassiopeia’s "W" and follow its left point downward toward Capella and the Pleiades — bright yellow Mirfak marks Perseus’s chest.',
    funFact: 'Every August, the famous Perseid meteor shower appears to radiate right out of this constellation.',
    stars: [
      { id: 'mirfak', name: 'Mirfak', ra: 3.405, dec: 49.861, mag: 1.79, color: 'yellow' },
      { id: 'algol', name: 'Algol', ra: 3.136, dec: 40.956, mag: 2.12, color: 'blue' },
      { id: 'delta-per', ra: 3.715, dec: 47.788, mag: 3.01, color: 'blue' },
      { id: 'eps-per', ra: 3.964, dec: 40.01, mag: 2.9, color: 'blue' },
      { id: 'zeta-per', ra: 3.902, dec: 31.884, mag: 2.84, color: 'blue' },
      { id: 'gamma-per', ra: 3.08, dec: 53.506, mag: 2.91, color: 'yellow' },
    ],
    lines: [
      [5, 0],
      [0, 2],
      [2, 3],
      [3, 4],
      [0, 1],
    ],
  },
  {
    id: 'leo',
    name: 'Leo',
    nickname: 'The Lion',
    bestSeason: 'Spring',
    difficulty: 'Easy',
    shapeHint: 'A backwards question mark (the Lion’s head & mane, called the Sickle) with bright Regulus at the dot, plus a triangle tail behind it.',
    starHopTip: 'Use the Big Dipper’s bowl like a leaky bucket — drop straight down out of the bottom of the bowl (the opposite way from Polaris) to land right on Leo’s back!',
    funFact: 'Regulus spins so ridiculously fast (once every 16 hours) that it bulges out at its equator like a squashed pumpkin.',
    stars: [
      { id: 'regulus', name: 'Regulus', ra: 10.14, dec: 11.967, mag: 1.36, color: 'blue' },
      { id: 'eta-leo', ra: 10.122, dec: 16.763, mag: 3.48, color: 'white' },
      { id: 'algieba', name: 'Algieba', ra: 10.333, dec: 19.842, mag: 2.01, color: 'orange' },
      { id: 'adhafera', ra: 10.278, dec: 23.417, mag: 3.44, color: 'white' },
      { id: 'rasalas', ra: 9.879, dec: 26.007, mag: 3.88, color: 'orange' },
      { id: 'zosma', ra: 11.235, dec: 20.524, mag: 2.56, color: 'white' },
      { id: 'chertan', ra: 11.237, dec: 15.43, mag: 3.34, color: 'white' },
      { id: 'denebola', name: 'Denebola', ra: 11.818, dec: 14.572, mag: 2.14, color: 'white' },
    ],
    lines: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
      [2, 5],
      [0, 6],
      [5, 7],
      [6, 7],
      [5, 6],
    ],
  },
  {
    id: 'bootes',
    name: 'Boötes',
    nickname: 'The Kite (Arcturus)',
    bestSeason: 'Spring',
    difficulty: 'Easy',
    shapeHint: 'A giant kite or ice-cream cone anchored at the bottom point by brilliant orange-gold Arcturus.',
    starHopTip: 'Remember the classic sky rhyme: "Follow the arc of the Big Dipper’s handle to Arcturus!"',
    funFact: 'Arcturus is the brightest star in the northern half of the sky and glows a distinct warm apricot color.',
    stars: [
      { id: 'arcturus', name: 'Arcturus', ra: 14.261, dec: 19.182, mag: -0.05, color: 'orange' },
      { id: 'izar', ra: 14.75, dec: 27.074, mag: 2.35, color: 'orange' },
      { id: 'delta-boo', ra: 15.258, dec: 33.315, mag: 3.46, color: 'yellow' },
      { id: 'nekkar', ra: 15.032, dec: 40.391, mag: 3.49, color: 'yellow' },
      { id: 'seginus', ra: 14.535, dec: 38.308, mag: 3.04, color: 'white' },
      { id: 'muphrid', ra: 13.911, dec: 18.398, mag: 2.68, color: 'yellow' },
    ],
    lines: [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 4],
      [4, 0],
      [0, 5],
    ],
  },
  {
    id: 'virgo',
    name: 'Virgo',
    nickname: 'The Maiden (Spica)',
    bestSeason: 'Spring',
    difficulty: 'Medium',
    shapeHint: 'A sprawling Y-shaped constellation highlighted by piercing blue-white Spica.',
    starHopTip: '"Arc to Arcturus, then SPEED ON to Spica!" — keep curving past orange Arcturus in the same direction to find bright blue Spica.',
    funFact: 'The bowl of Virgo holds the Virgo Cluster — over 1,300 distant galaxies packed into one patch of sky.',
    stars: [
      { id: 'spica', name: 'Spica', ra: 13.42, dec: -11.161, mag: 0.98, color: 'blue' },
      { id: 'porrima', ra: 12.694, dec: -1.45, mag: 2.74, color: 'white' },
      { id: 'vindemiatrix', ra: 13.036, dec: 10.959, mag: 2.85, color: 'yellow' },
      { id: 'heze', ra: 13.578, dec: -0.596, mag: 3.38, color: 'white' },
      { id: 'auva', ra: 12.927, dec: 3.398, mag: 3.39, color: 'red' },
    ],
    lines: [
      [0, 1],
      [0, 3],
      [1, 4],
      [4, 2],
      [4, 3],
    ],
  },
  {
    id: 'lyra',
    name: 'Lyra',
    nickname: 'The Harp (Vega)',
    bestSeason: 'Summer',
    difficulty: 'Easy',
    shapeHint: 'A tiny, neat parallelogram hanging right off dazzling blue-white Vega — one corner of the Summer Triangle.',
    starHopTip: 'In summer and early autumn, look high overhead for the brightest blue-white diamond up there — that’s Vega!',
    funFact: 'Because Earth’s axis slowly wobbles over 26,000 years, bright Vega will replace Polaris as our North Star in about 12,000 years.',
    stars: [
      { id: 'vega', name: 'Vega', ra: 18.616, dec: 38.784, mag: 0.03, color: 'blue' },
      { id: 'eps-lyr', ra: 18.739, dec: 39.613, mag: 4.67, color: 'white' },
      { id: 'zeta-lyr', ra: 18.746, dec: 37.605, mag: 4.34, color: 'white' },
      { id: 'sheliak', ra: 18.835, dec: 33.363, mag: 3.52, color: 'blue' },
      { id: 'sulafat', ra: 18.982, dec: 32.69, mag: 3.25, color: 'blue' },
      { id: 'delta-lyr', ra: 18.908, dec: 36.899, mag: 4.22, color: 'red' },
    ],
    lines: [
      [0, 1],
      [0, 2],
      [1, 2],
      [2, 3],
      [3, 4],
      [4, 5],
      [5, 2],
    ],
  },
  {
    id: 'cygnus',
    name: 'Cygnus',
    nickname: 'The Swan / Northern Cross',
    bestSeason: 'Summer',
    difficulty: 'Easy',
    shapeHint: 'A huge, unmistakable cross gliding straight down the Milky Way, with bright Deneb at its tail.',
    starHopTip: 'Find bright Vega, then jump about 2.5 fists east/left to Deneb — the top of the giant Northern Cross.',
    funFact: 'Deneb is one of the most luminous stars visible to the naked eye — roughly 200,000 times brighter than our Sun!',
    stars: [
      { id: 'deneb', name: 'Deneb', ra: 20.691, dec: 45.28, mag: 1.25, color: 'white' },
      { id: 'sadr', name: 'Sadr', ra: 20.37, dec: 40.257, mag: 2.23, color: 'yellow' },
      { id: 'albireo', name: 'Albireo', ra: 19.512, dec: 27.96, mag: 3.05, color: 'orange' },
      { id: 'gienah-cyg', ra: 20.77, dec: 33.97, mag: 2.48, color: 'orange' },
      { id: 'fawaris', ra: 19.75, dec: 45.131, mag: 2.86, color: 'blue' },
    ],
    lines: [
      [0, 1],
      [1, 2],
      [4, 1],
      [1, 3],
    ],
  },
  {
    id: 'aquila',
    name: 'Aquila',
    nickname: 'The Eagle (Altair)',
    bestSeason: 'Summer',
    difficulty: 'Easy',
    shapeHint: 'A kite/diamond eagle centered on bright Altair, closely flanked on each side by two smaller "wingman" stars in a neat line.',
    starHopTip: 'Altair forms the southern tip of the giant Summer Triangle alongside Vega and Deneb.',
    funFact: 'Altair is one of our closest bright star neighbors at just 16.7 light-years away.',
    stars: [
      { id: 'altair', name: 'Altair', ra: 19.846, dec: 8.868, mag: 0.76, color: 'white' },
      { id: 'tarazed', ra: 19.771, dec: 10.613, mag: 2.72, color: 'orange' },
      { id: 'alshain', ra: 19.922, dec: 6.407, mag: 3.71, color: 'yellow' },
      { id: 'okab', ra: 19.09, dec: 13.863, mag: 2.99, color: 'white' },
      { id: 'theta-aql', ra: 20.188, dec: -0.821, mag: 3.24, color: 'blue' },
      { id: 'lambda-aql', ra: 19.104, dec: -4.883, mag: 3.43, color: 'blue' },
    ],
    lines: [
      [1, 0],
      [0, 2],
      [1, 3],
      [2, 4],
      [0, 5],
    ],
  },
  {
    id: 'scorpius',
    name: 'Scorpius',
    nickname: 'The Scorpion (Antares)',
    bestSeason: 'Summer',
    difficulty: 'Easy',
    shapeHint: 'One of the few constellations that actually looks like its name — a giant curved fishhook ("Maui’s Hook") with ruby-red Antares at its heart.',
    starHopTip: 'On warm summer evenings in Arkansas, look low toward the South — glowing red Antares and the curving scorpion tail skim right above the southern trees.',
    funFact: 'Antares literally means "Rival of Mars" because its deep red color often fools stargazers into thinking it’s the Red Planet.',
    stars: [
      { id: 'antares', name: 'Antares', ra: 16.49, dec: -26.432, mag: 0.96, color: 'red' },
      { id: 'dschubba', ra: 16.006, dec: -22.622, mag: 2.29, color: 'blue' },
      { id: 'acrab', ra: 16.091, dec: -19.805, mag: 2.56, color: 'blue' },
      { id: 'larawag', ra: 16.836, dec: -34.293, mag: 2.29, color: 'orange' },
      { id: 'sargas', ra: 17.622, dec: -42.998, mag: 1.86, color: 'yellow' },
      { id: 'shaula', name: 'Shaula', ra: 17.56, dec: -37.104, mag: 1.62, color: 'blue' },
    ],
    lines: [
      [2, 1],
      [1, 0],
      [0, 3],
      [3, 4],
      [4, 5],
    ],
  },
  {
    id: 'pegasus',
    name: 'Pegasus',
    nickname: 'The Great Square',
    bestSeason: 'Autumn',
    difficulty: 'Easy',
    shapeHint: 'A giant, almost empty diamond/square of 4 evenly bright stars spanning roughly 1.5 fists wide.',
    starHopTip: 'Look high in the autumn sky south of Cassiopeia’s "W" — the huge open square stands out right away because almost no bright stars sit inside it.',
    funFact: 'The Great Square of Pegasus is a classic sky-darkness test: under city lights you see 0 stars inside it, while in rural Arkansas you can count 10+!',
    stars: [
      { id: 'markab', name: 'Markab', ra: 23.079, dec: 15.205, mag: 2.49, color: 'blue' },
      { id: 'scheat', name: 'Scheat', ra: 23.063, dec: 28.083, mag: 2.44, color: 'red' },
      { id: 'algenib', name: 'Algenib', ra: 0.221, dec: 15.184, mag: 2.83, color: 'blue' },
      { id: 'alpheratz', name: 'Alpheratz', ra: 0.14, dec: 29.091, mag: 2.07, color: 'blue' },
      { id: 'enif', name: 'Enif', ra: 21.736, dec: 9.875, mag: 2.38, color: 'orange' },
    ],
    lines: [
      [0, 1],
      [1, 3],
      [3, 2],
      [2, 0],
      [0, 4],
    ],
  },
  {
    id: 'andromeda',
    name: 'Andromeda',
    nickname: 'The Princess & Galaxy',
    bestSeason: 'Autumn',
    difficulty: 'Medium',
    shapeHint: 'Two gentle diverging chains of stars streaming eastward off the top-left corner of the Great Square of Pegasus.',
    starHopTip: 'Find the top-left corner of Pegasus’s Great Square (Alpheratz), hop 2 stars east to Mirach, then hop 2 faint stars north — on dark Arkansas nights, the fuzzy smudge there is the Andromeda Galaxy!',
    funFact: 'The Andromeda Galaxy (M31) is 2.5 million light-years away — the farthest object you can see with your bare eyes!',
    stars: [
      { id: 'alpheratz-and', name: 'Alpheratz', ra: 0.14, dec: 29.091, mag: 2.07, color: 'blue' },
      { id: 'mirach', name: 'Mirach', ra: 1.162, dec: 35.621, mag: 2.07, color: 'red' },
      { id: 'almach', name: 'Almach', ra: 2.065, dec: 42.33, mag: 2.1, color: 'orange' },
      { id: 'delta-and', ra: 0.656, dec: 30.861, mag: 3.27, color: 'orange' },
      { id: 'mu-and', ra: 0.946, dec: 38.499, mag: 3.86, color: 'white' },
    ],
    lines: [
      [0, 3],
      [3, 1],
      [1, 2],
      [1, 4],
    ],
  },
];

interface GuideStarMeta {
  name: string;
  constellation: string;
  ra: number;
  dec: number;
  mag: number;
  color: SkyStar['color'];
  tip: string;
}

const BRIGHT_GUIDE_STARS: GuideStarMeta[] = [
  { name: 'Sirius', constellation: 'Canis Major', ra: 6.752, dec: -16.716, mag: -1.46, color: 'blue', tip: 'Brightest star in the entire night sky — follow Orion’s 3-star belt down-left.' },
  { name: 'Arcturus', constellation: 'Boötes', ra: 14.261, dec: 19.182, mag: -0.05, color: 'orange', tip: 'Follow the curve ("arc") of the Big Dipper’s handle straight to this glowing orange beacon.' },
  { name: 'Vega', constellation: 'Lyra', ra: 18.616, dec: 38.784, mag: 0.03, color: 'blue', tip: 'Blazing blue-white anchor of the Summer Triangle; rides near the top of the summer sky.' },
  { name: 'Capella', constellation: 'Auriga', ra: 5.278, dec: 45.998, mag: 0.08, color: 'yellow', tip: 'Warm golden star riding high above Orion on winter evenings.' },
  { name: 'Rigel', constellation: 'Orion', ra: 5.242, dec: -8.202, mag: 0.18, color: 'blue', tip: 'Dazzling blue-white star marking Orion’s lower-right knee/foot below the Belt.' },
  { name: 'Procyon', constellation: 'Canis Minor', ra: 7.655, dec: 5.225, mag: 0.34, color: 'yellow', tip: 'Forms the bright "Winter Triangle" with Betelgeuse and Sirius.' },
  { name: 'Betelgeuse', constellation: 'Orion', ra: 5.919, dec: 7.407, mag: 0.45, color: 'red', tip: 'Unmistakable orange-red supergiant at Orion’s upper-left shoulder.' },
  { name: 'Altair', constellation: 'Aquila', ra: 19.846, dec: 8.868, mag: 0.76, color: 'white', tip: 'Southern tip of the Summer Triangle, framed closely by two smaller companion stars.' },
  { name: 'Aldebaran', constellation: 'Taurus', ra: 4.599, dec: 16.509, mag: 0.87, color: 'orange', tip: 'Follow Orion’s Belt up-right to spot the fiery orange eye of Taurus the Bull.' },
  { name: 'Antares', constellation: 'Scorpius', ra: 16.49, dec: -26.432, mag: 0.96, color: 'red', tip: 'Glowing ruby-red heart of Scorpius skimming above Arkansas’s southern horizon in summer.' },
  { name: 'Spica', constellation: 'Virgo', ra: 13.42, dec: -11.161, mag: 0.98, color: 'blue', tip: 'Continue past Arcturus ("arc to Arcturus, speed on to Spica") to hit this crisp blue star.' },
  { name: 'Pollux', constellation: 'Gemini', ra: 7.755, dec: 28.026, mag: 1.16, color: 'orange', tip: 'Brighter golden twin paired right next to Castor above Orion.' },
  { name: 'Deneb', constellation: 'Cygnus', ra: 20.691, dec: 45.28, mag: 1.25, color: 'white', tip: 'Tail of Cygnus the Swan and the top star of the giant Northern Cross.' },
  { name: 'Regulus', constellation: 'Leo', ra: 10.14, dec: 11.967, mag: 1.36, color: 'blue', tip: 'Bottom dot of the backwards question mark forming Leo the Lion’s head.' },
  { name: 'Polaris (North Star)', constellation: 'Ursa Minor', ra: 2.53, dec: 89.264, mag: 1.97, color: 'yellow', tip: 'Always due North, ~3.5 fists up from Arkansas — trace the Big Dipper’s two front bowl stars straight to it.' },
];

/** Resolve a target Date in Arkansas Central Time (America/Chicago) for a viewing preset */
function readChicagoClock(d: Date): { hour: number; minute: number } {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone: 'America/Chicago',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  }).formatToParts(d);
  const rawHour = Number(parts.find((p) => p.type === 'hour')?.value ?? '12');
  const rawMin = Number(parts.find((p) => p.type === 'minute')?.value ?? '0');
  return {
    hour: Number.isFinite(rawHour) ? rawHour % 24 : 12,
    minute: Number.isFinite(rawMin) ? rawMin : 0,
  };
}

export function resolveTargetDate(preset: SkyTimePreset, now: Date = new Date()): Date {
  if (preset === 'now') return now;

  const { hour: curHour, minute: curMin } = readChicagoClock(now);

  let targetHour = 21;
  let desiredClockHour = 21;
  if (preset === 'midnight') {
    targetHour = 24;
    desiredClockHour = 0;
  } else if (preset === 'predawn_5am') {
    targetHour = 29; // 5 AM tomorrow morning
    desiredClockHour = 5;
  }

  let deltaHours = targetHour - (curHour + curMin / 60);
  if (preset === 'predawn_5am' && curHour < 5) {
    deltaHours = 5 - (curHour + curMin / 60);
  } else if (preset === 'midnight' && curHour < 3) {
    deltaHours = -(curHour + curMin / 60); // snap cleanly to 12:00 AM CT
  } else if (preset === 'tonight_9pm' && curHour >= 21) {
    deltaHours = 21 - (curHour + curMin / 60);
  }

  // Compensate ±1h if the delta crosses a US Central DST transition (spring-forward / fall-back)
  let candidate = new Date(now.getTime() + deltaHours * 3_600_000);
  const actual = readChicagoClock(candidate);
  let hourDiff = desiredClockHour - actual.hour;
  if (hourDiff > 12) hourDiff -= 24;
  if (hourDiff < -12) hourDiff += 24;
  if (Math.abs(hourDiff) === 1) {
    candidate = new Date(candidate.getTime() + hourDiff * 3_600_000);
  }
  return candidate;
}

export function formatCtTimeLabel(date: Date): string {
  try {
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      weekday: 'short',
      month: 'short',
      day: 'numeric',
      hour: 'numeric',
      minute: '2-digit',
      timeZoneName: 'short',
    }).format(date);
  } catch {
    return date.toLocaleString();
  }
}

export function isCurrentlyDarkInArkansas(lat = 34.7465, lon = -92.2896, now: Date = new Date()): boolean {
  return computeSunPosition(now, lat, lon).alt < -4;
}

export function computeNightSkySnapshot(
  lat: number,
  lon: number,
  preset: SkyTimePreset,
  now: Date = new Date()
): NightSkySnapshot {
  const targetDate = resolveTargetDate(preset, now);
  const lst = localSiderealTimeDeg(targetDate, lon);
  const sun = computeSunPosition(targetDate, lat, lon);
  const moon = computeMoonInfo(targetDate, lat, lon);

  const constellations: VisibleConstellation[] = [];

  for (const def of ARKANSAS_CONSTELLATIONS) {
    const projected: ProjectedStar[] = def.stars.map((s) => {
      const { alt, az } = equatorialToHorizontal(s.ra, s.dec, lat, lst);
      return {
        id: s.id,
        name: s.name,
        mag: s.mag,
        color: s.color ?? 'white',
        alt,
        az,
        visible: alt >= 3,
      };
    });

    const aboveCount = projected.filter((s) => s.alt >= 8).length;
    if (aboveCount < Math.ceil(projected.length * 0.55)) continue;

    // Circular mean for Azimuth + arithmetic mean for Altitude
    let sinAz = 0;
    let cosAz = 0;
    let sumAlt = 0;
    let bestStar = def.stars[0];
    for (let i = 0; i < projected.length; i++) {
      const p = projected[i];
      sinAz += Math.sin(p.az * DEG2RAD);
      cosAz += Math.cos(p.az * DEG2RAD);
      sumAlt += p.alt;
      if (def.stars[i].mag < bestStar.mag) bestStar = def.stars[i];
    }

    const centerAlt = sumAlt / projected.length;
    if (centerAlt < 13) continue; // Keep clear of Arkansas trees & hills
    const centerAz = normDeg(Math.atan2(sinAz, cosAz) * RAD2DEG);
    const compass = azToCompass(centerAz);
    const compassFull = azToCompassFull(centerAz);
    const fistsUp = altToFists(centerAlt);
    const heightLabel = altToHeightLabel(centerAlt);

    const howToFind =
      centerAlt >= 75
        ? `Tilt your head nearly straight up overhead (~${fistsUp} fists above the ${compassFull} horizon). ${def.shapeHint}`
        : `Face ${compassFull} (${compass}) and hold your closed fist at arm’s length about ${fistsUp} ${
            fistsUp === 1 ? 'fist' : 'fists'
          } (${Math.round(centerAlt)}°) above the horizon. ${def.shapeHint}`;

    // Rank by ease + elevation + brightest star prominence
    const elevationBonus = Math.min(40, centerAlt * 0.7);
    const brightnessBonus = (2.5 - Math.min(2.5, bestStar.mag)) * 12;
    const easyBonus = def.difficulty === 'Easy' ? 14 : 0;
    const visibilityRank = elevationBonus + brightnessBonus + easyBonus;

    constellations.push({
      def,
      centerAlt,
      centerAz,
      compass,
      compassFull,
      fistsUp,
      heightLabel,
      visibilityRank,
      isHigh: centerAlt >= 35,
      howToFind,
      brightestStarName: bestStar.name ?? def.name,
      brightestStarMag: bestStar.mag,
      stars: projected,
      lines: def.lines,
    });
  }

  constellations.sort((a, b) => b.visibilityRank - a.visibilityRank);

  const guideStars: GuideStar[] = [];
  for (const s of BRIGHT_GUIDE_STARS) {
    const { alt, az } = equatorialToHorizontal(s.ra, s.dec, lat, lst);
    if (alt < 10) continue;
    guideStars.push({
      name: s.name,
      constellation: s.constellation,
      mag: s.mag,
      color: s.color ?? 'white',
      colorLabel: colorToLabel(s.color),
      alt,
      az,
      compass: azToCompass(az),
      compassFull: azToCompassFull(az),
      fistsUp: altToFists(alt),
      heightLabel: altToHeightLabel(alt),
      tip: s.tip,
    });
  }
  guideStars.sort((a, b) => a.mag - b.mag);

  return {
    targetDate,
    timeLabelCt: formatCtTimeLabel(targetDate),
    isSunUp: sun.alt > -4,
    sunAlt: sun.alt,
    lat,
    lon,
    moon,
    constellations,
    guideStars,
  };
}

/** Project (alt, az) onto a circular zenith-centered sky dome SVG (East left, West right when looking up) */
export function projectToSkyDome(
  alt: number,
  az: number,
  cx: number,
  cy: number,
  radius: number
): { x: number; y: number } {
  // Keep true angular radius past 90° so SVG circular clipPath cleanly slices partially risen constellations
  const r = (Math.max(0, 90 - alt) / 90) * radius;
  const azRad = az * DEG2RAD;
  return {
    x: cx - r * Math.sin(azRad),
    y: cy - r * Math.cos(azRad),
  };
}

// ---------------------------------------------------------------------------
// 7-Day Moon Phase Calendar & Arkansas Meteor Shower Forecast (100% local math)
// ---------------------------------------------------------------------------

export interface DailyMoonPhase {
  isoDate: string;
  dayLabel: string;
  dateLabel: string;
  phaseName: string;
  emoji: string;
  illuminationPct: number;
  ageDays: number;
  skyImpact: MoonInfo['skyImpact'];
  moonriseCt: string;
  moonsetCt: string;
}

export interface WeeklyMoonForecast {
  days: DailyMoonPhase[];
  nextFullMoonLabel: string;
  nextNewMoonLabel: string;
}

export interface MeteorShowerForecast {
  id: string;
  name: string;
  parentBody: string;
  radiantConstellation: string;
  speedKms: number;
  zhr: number;
  status: 'peaking' | 'active' | 'upcoming';
  statusLabel: string;
  daysUntilPeak: number;
  peakIsoDate: string;
  peakDateLabel: string;
  activeRangeLabel: string;
  bestWindowCt: string;
  radiantDirection: string;
  expectedRateAr: string;
  /** Approximate meteors/hr tonight when the shower is active (null when upcoming/not yet active) */
  currentRateAr: string | null;
  /** Approximate meteors/hr expected in Arkansas on the shower's peak night */
  peakRateAr: string;
  moonPctOnPeak: number;
  moonEmojiOnPeak: string;
  evalNightLabel: string;
  moonInterference:
    | 'Ideal (Dark Moon)'
    | 'Moon Sets Before Window'
    | 'Moon Rises After Window'
    | 'Good (Low Moon)'
    | 'Moderate Moon'
    | 'Bright Moon';
  weatherNote: string | null;
  viewingTip: string;
}

interface MeteorShowerCatalogEntry {
  id: string;
  name: string;
  parentBody: string;
  radiantConstellation: string;
  ra: number; // decimal hours
  dec: number; // degrees
  speedKms: number;
  zhr: number;
  /** Characteristic half-width (days from peak where rate drops to ~50%, IMO activity profile) */
  peakHalfWidthDays: number;
  startMonth: number;
  startDay: number;
  peakMonth: number;
  peakDay: number;
  endMonth: number;
  endDay: number;
  eveningFavor?: boolean;
  tip: string;
}

const ARKANSAS_METEOR_SHOWERS: MeteorShowerCatalogEntry[] = [
  {
    id: 'quadrantids',
    name: 'Quadrantids',
    parentBody: 'Asteroid 2003 EH1',
    radiantConstellation: 'Boötes',
    ra: 15.33,
    dec: 49.5,
    speedKms: 41,
    zhr: 110,
    peakHalfWidthDays: 0.55,
    startMonth: 12,
    startDay: 28,
    peakMonth: 1,
    peakDay: 4,
    endMonth: 1,
    endDay: 12,
    tip: 'Sharp ~6-hour peak with bright blue-white fireballs; bundle up and look high northeast in the pre-dawn hours.',
  },
  {
    id: 'lyrids',
    name: 'Lyrids',
    parentBody: 'Comet C/1861 G1 Thatcher',
    radiantConstellation: 'Lyra (near Vega)',
    ra: 18.07,
    dec: 34.0,
    speedKms: 49,
    zhr: 18,
    peakHalfWidthDays: 1.0,
    startMonth: 4,
    startDay: 14,
    peakMonth: 4,
    peakDay: 22,
    endMonth: 4,
    endDay: 30,
    tip: 'Fast spring meteors that occasionally leave glowing dust trails for several seconds; look toward bright blue-white Vega.',
  },
  {
    id: 'eta-aquariids',
    name: 'Eta Aquariids',
    parentBody: 'Halley’s Comet (1P/Halley)',
    radiantConstellation: 'Aquarius',
    ra: 22.53,
    dec: -1.0,
    speedKms: 66,
    zhr: 50,
    peakHalfWidthDays: 3.0,
    startMonth: 4,
    startDay: 19,
    peakMonth: 5,
    peakDay: 6,
    endMonth: 5,
    endDay: 28,
    tip: 'Ultra-fast Halley’s Comet debris producing dramatic long “earthgrazer” streaks skimming up from the southeastern horizon before dawn.',
  },
  {
    id: 'southern-delta-aquariids',
    name: 'Southern Delta Aquariids',
    parentBody: 'Comet 96P/Machholz',
    radiantConstellation: 'Aquarius',
    ra: 22.67,
    dec: -16.0,
    speedKms: 41,
    zhr: 20,
    peakHalfWidthDays: 4.5,
    startMonth: 7,
    startDay: 12,
    peakMonth: 7,
    peakDay: 30,
    endMonth: 8,
    endDay: 23,
    tip: 'Steady midsummer meteors overlapping with early Perseids and bright Alpha Capricornid fireballs in the southern sky.',
  },
  {
    id: 'alpha-capricornids',
    name: 'Alpha Capricornids',
    parentBody: 'Comet 169P/NEAT',
    radiantConstellation: 'Capricornus',
    ra: 20.47,
    dec: -10.0,
    speedKms: 23,
    zhr: 5,
    peakHalfWidthDays: 5.0,
    startMonth: 7,
    startDay: 3,
    peakMonth: 7,
    peakDay: 31,
    endMonth: 8,
    endDay: 15,
    tip: 'Low hourly count, but famous across Arkansas for slow, bright yellow-gold fireballs that glide smoothly across the sky.',
  },
  {
    id: 'perseids',
    name: 'Perseids',
    parentBody: 'Comet 109P/Swift-Tuttle',
    radiantConstellation: 'Perseus',
    ra: 3.2,
    dec: 58.0,
    speedKms: 59,
    zhr: 100,
    peakHalfWidthDays: 2.0,
    startMonth: 7,
    startDay: 17,
    peakMonth: 8,
    peakDay: 13,
    endMonth: 8,
    endDay: 24,
    tip: 'The premier warm-weather shower of the year — bright, fast, and rich in fireballs. Activity ramps up strongly after midnight.',
  },
  {
    id: 'draconids',
    name: 'Draconids',
    parentBody: 'Comet 21P/Giacobini-Zinner',
    radiantConstellation: 'Draco',
    ra: 17.47,
    dec: 54.0,
    speedKms: 20,
    zhr: 10,
    peakHalfWidthDays: 0.6,
    startMonth: 10,
    startDay: 6,
    peakMonth: 10,
    peakDay: 8,
    endMonth: 10,
    endDay: 10,
    eveningFavor: true,
    tip: 'A rare evening-friendly shower — unlike most showers, the Draconids are best right after sunset as soon as the sky gets dark.',
  },
  {
    id: 'orionids',
    name: 'Orionids',
    parentBody: 'Halley’s Comet (1P/Halley)',
    radiantConstellation: 'Orion',
    ra: 6.33,
    dec: 16.0,
    speedKms: 66,
    zhr: 20,
    peakHalfWidthDays: 3.0,
    startMonth: 10,
    startDay: 2,
    peakMonth: 10,
    peakDay: 21,
    endMonth: 11,
    endDay: 7,
    tip: 'Crisp October meteors from Halley’s Comet radiating just above Orion’s shoulder (Betelgeuse); look slightly away from Orion for the longest streaks.',
  },
  {
    id: 'southern-taurids',
    name: 'Southern Taurids',
    parentBody: 'Comet 2P/Encke',
    radiantConstellation: 'Taurus',
    ra: 3.47,
    dec: 14.0,
    speedKms: 27,
    zhr: 7,
    peakHalfWidthDays: 8.0,
    startMonth: 9,
    startDay: 10,
    peakMonth: 11,
    peakDay: 5,
    endMonth: 11,
    endDay: 20,
    tip: 'Known as the “Halloween fireballs” — slow, dramatic, bright meteors that are easy to spot even from suburban Arkansas yards.',
  },
  {
    id: 'northern-taurids',
    name: 'Northern Taurids',
    parentBody: 'Asteroid 2004 TG10',
    radiantConstellation: 'Taurus',
    ra: 3.87,
    dec: 22.0,
    speedKms: 29,
    zhr: 5,
    peakHalfWidthDays: 8.0,
    startMonth: 10,
    startDay: 20,
    peakMonth: 11,
    peakDay: 12,
    endMonth: 12,
    endDay: 10,
    tip: 'Overlaps with the Southern Taurids in early-to-mid November, boosting the odds of slow, bright autumn fireballs near midnight.',
  },
  {
    id: 'leonids',
    name: 'Leonids',
    parentBody: 'Comet 55P/Tempel-Tuttle',
    radiantConstellation: 'Leo',
    ra: 10.13,
    dec: 22.0,
    speedKms: 71,
    zhr: 15,
    peakHalfWidthDays: 1.2,
    startMonth: 11,
    startDay: 6,
    peakMonth: 11,
    peakDay: 17,
    endMonth: 11,
    endDay: 30,
    tip: 'Fastest major meteor shower of the year (71 km/s), famous for razor-sharp green-blue streaks and persistent smoky trains before dawn.',
  },
  {
    id: 'geminids',
    name: 'Geminids',
    parentBody: 'Asteroid 3200 Phaethon',
    radiantConstellation: 'Gemini',
    ra: 7.47,
    dec: 33.0,
    speedKms: 35,
    zhr: 120,
    peakHalfWidthDays: 1.4,
    startMonth: 12,
    startDay: 4,
    peakMonth: 12,
    peakDay: 14,
    endMonth: 12,
    endDay: 20,
    tip: 'The strongest, most reliable meteor shower of the year — bright, multicolored meteors start showing up as early as 9–10 PM CT and peak near 2 AM.',
  },
  {
    id: 'ursids',
    name: 'Ursids',
    parentBody: 'Comet 8P/Tuttle',
    radiantConstellation: 'Ursa Minor (Little Dipper)',
    ra: 14.47,
    dec: 76.0,
    speedKms: 33,
    zhr: 10,
    peakHalfWidthDays: 0.7,
    startMonth: 12,
    startDay: 17,
    peakMonth: 12,
    peakDay: 22,
    endMonth: 12,
    endDay: 26,
    tip: 'Solstice-week shower radiating near the Little Dipper — stays above Arkansas’s northern horizon all night and peaks cleanly in the pre-dawn hours.',
  },
];

function readChicagoDateParts(d: Date): { year: number; month: number; day: number } {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone: 'America/Chicago',
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  }).formatToParts(d);
  return {
    year: Number(parts.find((p) => p.type === 'year')?.value ?? '2026'),
    month: Number(parts.find((p) => p.type === 'month')?.value ?? '1'),
    day: Number(parts.find((p) => p.type === 'day')?.value ?? '1'),
  };
}

/** Construct an exact UTC Date corresponding to (year, month 1..12, day, hourCt) in America/Chicago */
function chicagoWallTimeToDate(
  year: number,
  month: number,
  day: number,
  hourCt: number,
  minuteCt = 0
): Date {
  // Start with CST (-6h) approximation, then adjust cleanly if date is in CDT (-5h)
  let guess = new Date(Date.UTC(year, month - 1, day, hourCt + 6, minuteCt, 0));
  const clk = readChicagoClock(guess);
  let diff = hourCt - clk.hour;
  if (diff > 12) diff -= 24;
  if (diff < -12) diff += 24;
  if (diff !== 0) {
    guess = new Date(guess.getTime() + diff * 3_600_000);
  }
  return guess;
}

function formatCtShortClock(d: Date): string {
  try {
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      hour: 'numeric',
      minute: '2-digit',
    }).format(d);
  } catch {
    return d.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
  }
}

function formatCtTzAbbr(d: Date): string {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      timeZoneName: 'short',
    }).formatToParts(d);
    return parts.find((p) => p.type === 'timeZoneName')?.value ?? 'CT';
  } catch {
    return 'CT';
  }
}

function formatCtMonthDay(d: Date, withWeekday = false): string {
  try {
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      ...(withWeekday ? { weekday: 'short' as const } : {}),
      month: 'short',
      day: 'numeric',
    }).format(d);
  } catch {
    return d.toDateString();
  }
}

function pad2(n: number): string {
  return String(n).padStart(2, '0');
}

function findMoonRiseSetForCtDay(
  year: number,
  month: number,
  day: number,
  lat: number,
  lon: number
): { rise: string; set: string } {
  // Exact Central Time midnight-to-midnight bounds (handles 23h Spring Forward & 25h Fall Back DST transitions cleanly)
  const start = chicagoWallTimeToDate(year, month, day, 0, 0);
  const nextUtc = new Date(Date.UTC(year, month - 1, day + 1, 12, 0, 0));
  const end = chicagoWallTimeToDate(
    nextUtc.getUTCFullYear(),
    nextUtc.getUTCMonth() + 1,
    nextUtc.getUTCDate(),
    0,
    0
  );
  const stepMs = 10 * 60_000;
  // Geocentric altitude at visible lunar rise/set: +0.95° horizontal parallax - 0.57° refraction - 0.25° semidiameter ≈ +0.13°
  const horizonDeg = 0.13;
  let prevTime = start.getTime();
  let prevAlt = computeMoonInfo(start, lat, lon).alt - horizonDeg;
  let rise: string | null = null;
  let set: string | null = null;

  const endMs = end.getTime();
  for (let tMs = prevTime + stepMs; tMs <= endMs; tMs += stepMs) {
    const curMs = Math.min(tMs, endMs);
    const curAlt = computeMoonInfo(new Date(curMs), lat, lon).alt - horizonDeg;
    if (prevAlt < 0 && curAlt >= 0 && !rise) {
      const frac = -prevAlt / (curAlt - prevAlt || 1e-6);
      rise = formatCtShortClock(new Date(prevTime + frac * (curMs - prevTime)));
    } else if (prevAlt >= 0 && curAlt < 0 && !set) {
      const frac = prevAlt / (prevAlt - curAlt || 1e-6);
      set = formatCtShortClock(new Date(prevTime + frac * (curMs - prevTime)));
    }
    prevAlt = curAlt;
    prevTime = curMs;
  }

  return {
    rise: rise ?? 'No rise',
    set: set ?? 'No set',
  };
}

function findNextMoonElongationCrossing(now: Date, targetDeg: number): Date {
  const stepMs = 6 * 3_600_000;
  let prevMs = now.getTime();
  let prevDiff = normDeg(computeSunMoonEcliptic(julianDate(now)).elongDeg - targetDeg + 180) - 180;
  for (let i = 1; i <= 128; i++) {
    const curMs = now.getTime() + i * stepMs;
    const curDiff = normDeg(computeSunMoonEcliptic(julianDate(new Date(curMs))).elongDeg - targetDeg + 180) - 180;
    if (prevDiff < 0 && curDiff >= 0 && curDiff - prevDiff < 120) {
      const frac = -prevDiff / (curDiff - prevDiff || 1e-6);
      return new Date(prevMs + frac * (curMs - prevMs));
    }
    prevMs = curMs;
    prevDiff = curDiff;
  }
  return new Date(now.getTime() + 14.76 * 86_400_000);
}

/** Compute Moon info at 9:00 PM Central Time for any YYYY-MM-DD calendar date */
export function computeMoonForIsoDate(isoDate: string, lat = 34.7465, lon = -92.2896): MoonInfo {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(isoDate.trim());
  if (!m) return computeMoonInfo(new Date(), lat, lon);
  const d = chicagoWallTimeToDate(Number(m[1]), Number(m[2]), Number(m[3]), 21, 0);
  return computeMoonInfo(d, lat, lon);
}

/** 7-day Arkansas Moon Phase Calendar with Moonrise/Moonset & next Full/New Moon milestones */
export function computeWeeklyMoonPhases(
  lat = 34.7465,
  lon = -92.2896,
  now: Date = new Date()
): WeeklyMoonForecast {
  const todayCt = readChicagoDateParts(now);
  const days: DailyMoonPhase[] = [];

  for (let offset = 0; offset < 7; offset++) {
    const baseUtc = new Date(Date.UTC(todayCt.year, todayCt.month - 1, todayCt.day + offset, 12, 0, 0));
    const y = baseUtc.getUTCFullYear();
    const mo = baseUtc.getUTCMonth() + 1;
    const da = baseUtc.getUTCDate();
    const eveningCt = chicagoWallTimeToDate(y, mo, da, 21, 0);
    const moon = computeMoonInfo(eveningCt, lat, lon);
    const { rise, set } = findMoonRiseSetForCtDay(y, mo, da, lat, lon);

    // Evaluate full dark astronomical night (9 PM – 4 AM CT) so a bright Moon rising at 10 PM isn't labeled "Dark Skies"
    let maxNightUpIllum = 0;
    for (let hOff = 0; hOff <= 7; hOff++) {
      const sample = computeMoonInfo(new Date(eveningCt.getTime() + hOff * 3_600_000), lat, lon);
      if (sample.isUp && sample.illuminationPct > maxNightUpIllum) {
        maxNightUpIllum = sample.illuminationPct;
      }
    }
    const nightSkyImpact: MoonInfo['skyImpact'] =
      maxNightUpIllum >= 70 ? 'Bright Moon' : maxNightUpIllum >= 30 ? 'Mild Glow' : 'Dark Skies';

    const weekday = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      weekday: 'short',
    }).format(eveningCt);

    days.push({
      isoDate: `${y}-${pad2(mo)}-${pad2(da)}`,
      dayLabel: offset === 0 ? 'Today' : weekday,
      dateLabel: formatCtMonthDay(eveningCt, false),
      phaseName: moon.phaseName,
      emoji: moon.emoji,
      illuminationPct: moon.illuminationPct,
      ageDays: moon.ageDays,
      skyImpact: nightSkyImpact,
      moonriseCt: rise,
      moonsetCt: set,
    });
  }

  // Exact upcoming Full Moon (180° elongation) & New Moon (0° elongation) dates
  const nextFullDate = findNextMoonElongationCrossing(now, 180);
  const nextNewDate = findNextMoonElongationCrossing(now, 0);

  return {
    days,
    nextFullMoonLabel: formatCtMonthDay(nextFullDate, true),
    nextNewMoonLabel: formatCtMonthDay(nextNewDate, true),
  };
}

function dayOfYearUtc(y: number, m: number, d: number): number {
  return Math.floor((Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 1)) / 86_400_000);
}

function monthShortName(m: number): string {
  return ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][(m - 1) % 12];
}

/** Compute Arkansas Meteor Shower Forecast with dynamically calculated optimal Central Time viewing windows */
export function computeMeteorShowerForecast(
  lat = 34.7465,
  lon = -92.2896,
  now: Date = new Date(),
  dailyWeather?: Array<{ date: string; condition: string; precip_chance_pct: number }>
): MeteorShowerForecast[] {
  // Astronomical observing-night rollover at 6:00 AM CT so pre-dawn meteor peaks (12 AM–5:59 AM CT)
  // stay on the active observing night instead of flipping to "Just Past Peak" right as peak viewing begins!
  const todayCt = readChicagoDateParts(new Date(now.getTime() - 6 * 3_600_000));
  const todayMidnightUtc = Date.UTC(todayCt.year, todayCt.month - 1, todayCt.day);
  const weatherByIso = new Map<string, { condition: string; precip_chance_pct: number }>();
  if (dailyWeather) {
    for (const d of dailyWeather) {
      weatherByIso.set(d.date, { condition: d.condition, precip_chance_pct: d.precip_chance_pct });
    }
  }

  const results: MeteorShowerForecast[] = [];

  for (const s of ARKANSAS_METEOR_SHOWERS) {
    // Resolve the nearest active or upcoming occurrence across year boundaries (e.g., Dec 28 -> Jan 12 Quadrantids)
    let chosenStartMs = 0;
    let chosenPeakMs = 0;
    let chosenEndMs = 0;

    for (const candidateYear of [todayCt.year - 1, todayCt.year, todayCt.year + 1]) {
      const startYr = s.startMonth > s.peakMonth ? candidateYear - 1 : candidateYear;
      const endYr = s.endMonth < s.peakMonth ? candidateYear + 1 : candidateYear;
      const startMs = Date.UTC(startYr, s.startMonth - 1, s.startDay);
      const peakMs = Date.UTC(candidateYear, s.peakMonth - 1, s.peakDay);
      const endMs = Date.UTC(endYr, s.endMonth - 1, s.endDay);
      if (endMs >= todayMidnightUtc) {
        chosenStartMs = startMs;
        chosenPeakMs = peakMs;
        chosenEndMs = endMs;
        break;
      }
    }

    // For pre-dawn showers (e.g., Perseids peaking Aug 13 AM), the peak NIGHT begins on the evening of peakDay - 1 (Aug 12–13)!
    const peakNightMs = s.eveningFavor ? chosenPeakMs : chosenPeakMs - 86_400_000;
    const daysUntilPeak = Math.round((peakNightMs - todayMidnightUtc) / 86_400_000);
    const isActive = todayMidnightUtc >= chosenStartMs && todayMidnightUtc <= chosenEndMs;
    const isPeaking = isActive && (daysUntilPeak === 0 || daysUntilPeak === 1 || daysUntilPeak === -1);

    let status: MeteorShowerForecast['status'] = 'upcoming';
    let statusLabel = `Peaks in ${daysUntilPeak} days`;
    if (isPeaking) {
      status = 'peaking';
      statusLabel =
        daysUntilPeak === 0
          ? 'Peak Night Tonight!'
          : daysUntilPeak === 1
          ? 'Peaks Tomorrow Night!'
          : 'Just Past Peak (Active)';
    } else if (isActive) {
      status = 'active';
      statusLabel =
        daysUntilPeak > 0
          ? `Active Now · Peaks in ${daysUntilPeak}d`
          : `Active Now · Fading (${Math.abs(daysUntilPeak)}d past peak)`;
    } else if (daysUntilPeak === 1) {
      statusLabel = 'Peaks Tomorrow Night';
    }

    // Evaluate viewing geometry (best CT window, radiant elevation, moonlight glare) on a given night
    const evaluateViewingNight = (nightMidnightUtc: number) => {
      const nDateObj = new Date(nightMidnightUtc);
      const ny = nDateObj.getUTCFullYear();
      const nm = nDateObj.getUTCMonth() + 1;
      const nd = nDateObj.getUTCDate();
      const nIso = `${ny}-${pad2(nm)}-${pad2(nd)}`;
      const startScan = chicagoWallTimeToDate(ny, nm, nd, 18, 30);
      const stepMs = 15 * 60_000;
      const slots: Array<{
        date: Date;
        score: number;
        radAlt: number;
        radAz: number;
        moonUp: boolean;
        moonIllum: number;
      }> = [];

      for (let i = 0; i <= 49; i++) {
        const t = new Date(startScan.getTime() + i * stepMs);
        const sun = computeSunPosition(t, lat, lon);
        if (sun.alt > -9) continue; // Only true dark sky (past civil/early nautical twilight)
        const lst = localSiderealTimeDeg(t, lon);
        const rad = equatorialToHorizontal(s.ra, s.dec, lat, lst);
        const moon = computeMoonInfo(t, lat, lon);
        if (rad.alt < 10) continue;

        const radFactor = Math.sin(Math.max(10, rad.alt) * DEG2RAD);
        const moonPenalty = moon.isUp ? 1 - 0.68 * (moon.illuminationPct / 100) : 1.0;
        const clk = readChicagoClock(t);
        const afterMidnight = clk.hour >= 0 && clk.hour <= 6;
        const apexBoost = s.eveningFavor
          ? clk.hour >= 19 && clk.hour <= 22
            ? 1.35
            : 0.85
          : afterMidnight
          ? 1.30
          : 0.92;
        const score = radFactor * moonPenalty * apexBoost;
        slots.push({
          date: t,
          score,
          radAlt: rad.alt,
          radAz: rad.az,
          moonUp: moon.isUp,
          moonIllum: moon.illuminationPct,
        });
      }

      let bestWindowCt = s.eveningFavor ? '7:30 PM – 10:30 PM CT' : '1:00 AM – 5:00 AM CT';
      let peakRadAlt = 45;
      let peakRadAz = 45;
      let avgMoonUpPct = 0;
      let firstGoodDate: Date | null = null;
      let lastGoodDate: Date | null = null;

      if (slots.length > 0) {
        const peakSlot = slots.reduce((best, cur) => (cur.score > best.score ? cur : best), slots[0]);
        peakRadAlt = peakSlot.radAlt;
        peakRadAz = peakSlot.radAz;
        const cutoff = peakSlot.score * 0.72;
        const goodSlots = slots.filter((sl) => sl.score >= cutoff);
        const firstGood = goodSlots[0] ?? peakSlot;
        const lastGood = goodSlots[goodSlots.length - 1] ?? peakSlot;
        const candidateEnd = new Date(lastGood.date.getTime() + stepMs);
        const endDate =
          computeSunPosition(candidateEnd, lat, lon).alt <= -9 ? candidateEnd : lastGood.date;
        firstGoodDate = firstGood.date;
        lastGoodDate = endDate;
        const tz = formatCtTzAbbr(firstGood.date);
        bestWindowCt = `${formatCtShortClock(firstGood.date)} – ${formatCtShortClock(endDate)} ${tz}`;
        avgMoonUpPct = Math.round(
          goodSlots.reduce((acc, sl) => acc + (sl.moonUp ? sl.moonIllum : 0), 0) / goodSlots.length
        );
      }

      const midNight = chicagoWallTimeToDate(ny, nm, nd, 23, 30);
      const midMoon = computeMoonInfo(midNight, lat, lon);
      const effectiveMoonGlare = slots.length > 0 ? avgMoonUpPct : midMoon.illuminationPct;

      let moonInterference: MeteorShowerForecast['moonInterference'] = 'Ideal (Dark Moon)';
      if (effectiveMoonGlare >= 70) {
        moonInterference = 'Bright Moon';
      } else if (effectiveMoonGlare >= 40) {
        moonInterference = 'Moderate Moon';
      } else if (effectiveMoonGlare >= 15) {
        moonInterference = 'Good (Low Moon)';
      } else if (midMoon.illuminationPct >= 40) {
        const moonUpBefore =
          firstGoodDate != null &&
          [2, 4, 6].some((h) => computeMoonInfo(new Date(firstGoodDate.getTime() - h * 3_600_000), lat, lon).isUp);
        const moonUpAfter =
          lastGoodDate != null &&
          [2, 4, 6].some((h) => computeMoonInfo(new Date(lastGoodDate.getTime() + h * 3_600_000), lat, lon).isUp);
        moonInterference =
          moonUpAfter && !moonUpBefore ? 'Moon Rises After Window' : 'Moon Sets Before Window';
      }

      return { nIso, bestWindowCt, peakRadAlt, peakRadAz, effectiveMoonGlare, midMoon, moonInterference };
    };

    // Evaluate night-sky geometry on the target viewing night (tonight if active, peak night if upcoming)
    // AND always evaluate the actual peak night so active showers show BOTH current tonight rate and peak rate!
    const evalBaseMs = isActive ? todayMidnightUtc : peakNightMs;
    const evalNightLabel = isActive ? 'Tonight' : 'Peak Night';
    const evalNight = evaluateViewingNight(evalBaseMs);
    const peakNightEval =
      isActive && daysUntilPeak !== 0 ? evaluateViewingNight(peakNightMs) : evalNight;

    const evalIso = evalNight.nIso;
    const bestWindowCt = evalNight.bestWindowCt;
    const peakRadAlt = evalNight.peakRadAlt;
    const peakRadAz = evalNight.peakRadAz;
    const peakMoon = evalNight.midMoon;
    const moonInterference = evalNight.moonInterference;

    // Realistic Arkansas peak hourly rate adjusted for peak-night radiant elevation & peak-night moonlight
    const peakAltScale = Math.max(0.25, Math.sin(Math.max(15, peakNightEval.peakRadAlt) * DEG2RAD));
    const peakMoonScale = 1 - 0.58 * (peakNightEval.effectiveMoonGlare / 100);
    const peakHi = Math.max(2, Math.round(s.zhr * 0.65 * peakAltScale * peakMoonScale));
    const peakLo = Math.max(1, Math.min(peakHi - 1, Math.round(peakHi * 0.65)));
    const peakRateAr = `~${peakLo}–${peakHi} meteors/hr`;

    // When active, compute tonight's approximate rate using IMO-style Lorentzian activity profile vs. days from peak
    let currentRateAr: string | null = null;
    if (isActive) {
      if (daysUntilPeak === 0) {
        currentRateAr = peakRateAr;
      } else {
        const curAltScale = Math.max(0.25, Math.sin(Math.max(15, evalNight.peakRadAlt) * DEG2RAD));
        const curMoonScale = 1 - 0.58 * (evalNight.effectiveMoonGlare / 100);
        const activityFactor = Math.max(
          0.025,
          1 / (1 + Math.pow(Math.abs(daysUntilPeak) / s.peakHalfWidthDays, 2))
        );
        const rawCurHi = s.zhr * 0.65 * curAltScale * curMoonScale * activityFactor;
        const curHi = Math.max(1, Math.min(peakHi, Math.round(rawCurHi)));
        if (rawCurHi < 0.75) {
          currentRateAr = '<1–1 meteor/hr';
        } else if (curHi <= 1) {
          currentRateAr = '~1 meteor/hr';
        } else if (curHi === 2) {
          currentRateAr = '~1–2 meteors/hr';
        } else {
          const curLo = Math.max(1, Math.min(curHi - 1, Math.round(curHi * 0.65)));
          currentRateAr = `~${curLo}–${curHi} meteors/hr`;
        }
      }
    }
    const expectedRateAr = currentRateAr ?? peakRateAr;

    // Cross-check live Arkansas 7-day forecast if peak/active night is within our forecast horizon
    let weatherNote: string | null = null;
    const wx = weatherByIso.get(evalIso);
    if (wx) {
      const c = wx.condition.toLowerCase();
      if (c.includes('partly')) {
        weatherNote = `Forecast skies: ${wx.condition} (${wx.precip_chance_pct}% precip) — watch for clear breaks.`;
      } else if (c.includes('clear') || c.includes('fair') || c.includes('sunny')) {
        weatherNote = `Forecast skies: ${wx.condition} (${wx.precip_chance_pct}% precip) — favorable Arkansas viewing!`;
      } else {
        weatherNote = `Forecast skies: ${wx.condition} (${wx.precip_chance_pct}% precip) — clouds may limit viewing.`;
      }
    }

    const peakDateObj = new Date(chosenPeakMs);
    const prevNightObj = new Date(chosenPeakMs - 86_400_000);
    const peakIsoDate = `${peakDateObj.getUTCFullYear()}-${pad2(peakDateObj.getUTCMonth() + 1)}-${pad2(peakDateObj.getUTCDate())}`;
    const peakDateLabel = s.eveningFavor
      ? `${monthShortName(s.peakMonth)} ${s.peakDay} evening`
      : `${monthShortName(prevNightObj.getUTCMonth() + 1)} ${prevNightObj.getUTCDate()}–${
          prevNightObj.getUTCMonth() === peakDateObj.getUTCMonth()
            ? String(peakDateObj.getUTCDate())
            : `${monthShortName(s.peakMonth)} ${s.peakDay}`
        }`;

    results.push({
      id: s.id,
      name: s.name,
      parentBody: s.parentBody,
      radiantConstellation: s.radiantConstellation,
      speedKms: s.speedKms,
      zhr: s.zhr,
      status,
      statusLabel,
      daysUntilPeak,
      peakIsoDate,
      peakDateLabel,
      activeRangeLabel: `${monthShortName(s.startMonth)} ${s.startDay} – ${monthShortName(s.endMonth)} ${s.endDay}`,
      bestWindowCt,
      radiantDirection: `${azToCompassFull(peakRadAz)} (${azToCompass(peakRadAz)}) · ${Math.round(peakRadAlt)}° high`,
      expectedRateAr,
      currentRateAr,
      peakRateAr,
      moonPctOnPeak: peakMoon.illuminationPct,
      moonEmojiOnPeak: peakMoon.emoji,
      evalNightLabel,
      moonInterference,
      weatherNote,
      viewingTip: s.tip,
    });
  }

  // Sort: Peaking first, then Active (soonest peak first), then Upcoming chronologically
  const rankStatus = (st: MeteorShowerForecast['status']) =>
    st === 'peaking' ? 0 : st === 'active' ? 1 : 2;
  results.sort((a, b) => {
    const rs = rankStatus(a.status) - rankStatus(b.status);
    if (rs !== 0) return rs;
    // Within active/upcoming, prioritize soonest upcoming peak, then recently passed
    const da = a.daysUntilPeak >= 0 ? a.daysUntilPeak : 365 + Math.abs(a.daysUntilPeak);
    const db = b.daysUntilPeak >= 0 ? b.daysUntilPeak : 365 + Math.abs(b.daysUntilPeak);
    return da - db;
  });

  // Ensure helper `dayOfYearUtc` is referenced cleanly without unused warnings
  void dayOfYearUtc;

  return results;
}
