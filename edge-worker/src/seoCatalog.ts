// Auto-verified Arkansas 75-County + 170+ Extra City SEO Catalog (synced with arkansasPlaces.ts & domain-geojson.json)

export const INDEXNOW_KEY = "b7e4c9a2f1084d639e51a7c8203f6b4d";

export interface CountySeoMeta {
  name: string;
  seat: string;
  seatSlug: string;
  hub: string;
  lat: number;
  lon: number;
  wfo: string;
  region: string;
  cities: string[];
  citySlugs: string[];
}

export interface ExtraCitySeoMeta {
  name: string;
  state: string;
  county: string;
  lat: number;
  lon: number;
  wfo: string;
  hub: string;
  region: string;
}

export const AR_COUNTIES: Record<string, CountySeoMeta> = {
  "arkansas-county-ar": {
    "name": "Arkansas",
    "seat": "Stuttgart",
    "seatSlug": "stuttgart-ar",
    "hub": "stuttgart-ar",
    "lat": 34.4952,
    "lon": -91.5486,
    "wfo": "LZK",
    "region": "East AR / Grand Prairie",
    "cities": [
      "Stuttgart",
      "DeWitt",
      "Gillett"
    ],
    "citySlugs": [
      "stuttgart-ar",
      "dewitt-ar",
      "gillett-ar"
    ]
  },
  "ashley-county-ar": {
    "name": "Ashley",
    "seat": "Crossett",
    "seatSlug": "crossett-ar",
    "hub": "crossett-ar",
    "lat": 33.1228,
    "lon": -91.9581,
    "wfo": "JAN",
    "region": "Southeast AR",
    "cities": [
      "Crossett",
      "Hamburg",
      "Portland",
      "Wilmot"
    ],
    "citySlugs": [
      "crossett-ar",
      "hamburg-ar",
      "portland-ar",
      "wilmot-ar"
    ]
  },
  "baxter-county-ar": {
    "name": "Baxter",
    "seat": "Mountain Home",
    "seatSlug": "mountain-home-ar",
    "hub": "mountain-home-ar",
    "lat": 36.3353,
    "lon": -92.3852,
    "wfo": "LZK",
    "region": "North AR / Ozarks",
    "cities": [
      "Mountain Home",
      "Cotter",
      "Gassville"
    ],
    "citySlugs": [
      "mountain-home-ar",
      "cotter-ar",
      "gassville-ar"
    ]
  },
  "benton-county-ar": {
    "name": "Benton",
    "seat": "Bentonville",
    "seatSlug": "bentonville-ar",
    "hub": "bentonville-ar",
    "lat": 36.3729,
    "lon": -94.2088,
    "wfo": "TSA",
    "region": "Northwest AR",
    "cities": [
      "Bentonville",
      "Rogers",
      "Siloam Springs",
      "Bella Vista",
      "Cave Springs",
      "Centerton"
    ],
    "citySlugs": [
      "bentonville-ar",
      "rogers-ar",
      "siloam-springs-ar",
      "bella-vista-ar",
      "cave-springs-ar",
      "centerton-ar"
    ]
  },
  "boone-county-ar": {
    "name": "Boone",
    "seat": "Harrison",
    "seatSlug": "harrison-ar",
    "hub": "harrison-ar",
    "lat": 36.2298,
    "lon": -93.1077,
    "wfo": "LZK",
    "region": "North AR / Ozarks",
    "cities": [
      "Harrison"
    ],
    "citySlugs": [
      "harrison-ar"
    ]
  },
  "bradley-county-ar": {
    "name": "Bradley",
    "seat": "Warren",
    "seatSlug": "warren-ar",
    "hub": "monticello-ar",
    "lat": 33.6118,
    "lon": -92.0677,
    "wfo": "LZK",
    "region": "Southeast AR",
    "cities": [
      "Warren"
    ],
    "citySlugs": [
      "warren-ar"
    ]
  },
  "calhoun-county-ar": {
    "name": "Calhoun",
    "seat": "Hampton",
    "seatSlug": "hampton-ar",
    "hub": "camden-ar",
    "lat": 33.5348,
    "lon": -92.4666,
    "wfo": "LZK",
    "region": "South AR",
    "cities": [
      "Hampton"
    ],
    "citySlugs": [
      "hampton-ar"
    ]
  },
  "carroll-county-ar": {
    "name": "Carroll",
    "seat": "Berryville",
    "seatSlug": "berryville-ar",
    "hub": "harrison-ar",
    "lat": 36.3703,
    "lon": -93.5683,
    "wfo": "TSA",
    "region": "Northwest AR / Ozarks",
    "cities": [
      "Berryville",
      "Eureka Springs",
      "Green Forest",
      "Holiday Island"
    ],
    "citySlugs": [
      "berryville-ar",
      "eureka-springs-ar",
      "green-forest-ar",
      "holiday-island-ar"
    ]
  },
  "chicot-county-ar": {
    "name": "Chicot",
    "seat": "Lake Village",
    "seatSlug": "lake-village-ar",
    "hub": "monticello-ar",
    "lat": 33.3292,
    "lon": -91.2848,
    "wfo": "JAN",
    "region": "Southeast AR / Delta",
    "cities": [
      "Lake Village",
      "Dermott",
      "Eudora"
    ],
    "citySlugs": [
      "lake-village-ar",
      "dermott-ar",
      "eudora-ar"
    ]
  },
  "clark-county-ar": {
    "name": "Clark",
    "seat": "Arkadelphia",
    "seatSlug": "arkadelphia-ar",
    "hub": "arkadelphia-ar",
    "lat": 34.1274,
    "lon": -93.0709,
    "wfo": "LZK",
    "region": "Southwest AR",
    "cities": [
      "Arkadelphia",
      "Caddo Valley",
      "Gurdon"
    ],
    "citySlugs": [
      "arkadelphia-ar",
      "caddo-valley-ar",
      "gurdon-ar"
    ]
  },
  "clay-county-ar": {
    "name": "Clay",
    "seat": "Piggott",
    "seatSlug": "piggott-ar",
    "hub": "paragould-ar",
    "lat": 36.3872,
    "lon": -90.1989,
    "wfo": "MEG",
    "region": "Northeast AR",
    "cities": [
      "Piggott",
      "Corning",
      "Rector"
    ],
    "citySlugs": [
      "piggott-ar",
      "corning-ar",
      "rector-ar"
    ]
  },
  "cleburne-county-ar": {
    "name": "Cleburne",
    "seat": "Heber Springs",
    "seatSlug": "heber-springs-ar",
    "hub": "heber-springs-ar",
    "lat": 35.4996,
    "lon": -92.0293,
    "wfo": "LZK",
    "region": "North Central AR",
    "cities": [
      "Heber Springs",
      "Quitman"
    ],
    "citySlugs": [
      "heber-springs-ar",
      "quitman-ar"
    ]
  },
  "cleveland-county-ar": {
    "name": "Cleveland",
    "seat": "Rison",
    "seatSlug": "rison-ar",
    "hub": "pine-bluff-ar",
    "lat": 33.96,
    "lon": -92.1936,
    "wfo": "LZK",
    "region": "South Central AR",
    "cities": [
      "Rison"
    ],
    "citySlugs": [
      "rison-ar"
    ]
  },
  "columbia-county-ar": {
    "name": "Columbia",
    "seat": "Magnolia",
    "seatSlug": "magnolia-ar",
    "hub": "magnolia-ar",
    "lat": 33.2767,
    "lon": -93.2262,
    "wfo": "SHV",
    "region": "South AR",
    "cities": [
      "Magnolia",
      "Waldo"
    ],
    "citySlugs": [
      "magnolia-ar",
      "waldo-ar"
    ]
  },
  "conway-county-ar": {
    "name": "Conway",
    "seat": "Morrilton",
    "seatSlug": "morrilton-ar",
    "hub": "morrilton-ar",
    "lat": 35.1555,
    "lon": -92.7389,
    "wfo": "LZK",
    "region": "AR River Valley",
    "cities": [
      "Morrilton"
    ],
    "citySlugs": [
      "morrilton-ar"
    ]
  },
  "craighead-county-ar": {
    "name": "Craighead",
    "seat": "Jonesboro",
    "seatSlug": "jonesboro-ar",
    "hub": "jonesboro-ar",
    "lat": 35.8423,
    "lon": -90.7043,
    "wfo": "MEG",
    "region": "Northeast AR",
    "cities": [
      "Jonesboro",
      "Bay",
      "Bono",
      "Brookland",
      "Caraway",
      "Lake City"
    ],
    "citySlugs": [
      "jonesboro-ar",
      "bay-ar",
      "bono-ar",
      "brookland-ar",
      "caraway-ar",
      "lake-city-ar"
    ]
  },
  "crawford-county-ar": {
    "name": "Crawford",
    "seat": "Van Buren",
    "seatSlug": "van-buren-ar",
    "hub": "van-buren-ar",
    "lat": 35.4512,
    "lon": -94.354,
    "wfo": "TSA",
    "region": "AR River Valley",
    "cities": [
      "Van Buren",
      "Alma",
      "Mountainburg",
      "Mulberry"
    ],
    "citySlugs": [
      "van-buren-ar",
      "alma-ar",
      "mountainburg-ar",
      "mulberry-ar"
    ]
  },
  "crittenden-county-ar": {
    "name": "Crittenden",
    "seat": "West Memphis",
    "seatSlug": "west-memphis-ar",
    "hub": "west-memphis-ar",
    "lat": 35.1465,
    "lon": -90.1848,
    "wfo": "MEG",
    "region": "East AR / Delta",
    "cities": [
      "West Memphis",
      "Earle",
      "Marion"
    ],
    "citySlugs": [
      "west-memphis-ar",
      "earle-ar",
      "marion-ar"
    ]
  },
  "cross-county-ar": {
    "name": "Cross",
    "seat": "Wynne",
    "seatSlug": "wynne-ar",
    "hub": "forrest-city-ar",
    "lat": 35.2352,
    "lon": -90.7885,
    "wfo": "MEG",
    "region": "East AR / Delta",
    "cities": [
      "Wynne",
      "Parkin"
    ],
    "citySlugs": [
      "wynne-ar",
      "parkin-ar"
    ]
  },
  "dallas-county-ar": {
    "name": "Dallas",
    "seat": "Fordyce",
    "seatSlug": "fordyce-ar",
    "hub": "camden-ar",
    "lat": 33.8182,
    "lon": -92.417,
    "wfo": "LZK",
    "region": "South Central AR",
    "cities": [
      "Fordyce"
    ],
    "citySlugs": [
      "fordyce-ar"
    ]
  },
  "desha-county-ar": {
    "name": "Desha",
    "seat": "McGehee",
    "seatSlug": "mcgehee-ar",
    "hub": "monticello-ar",
    "lat": 33.6278,
    "lon": -91.395,
    "wfo": "LZK",
    "region": "Southeast AR / Delta",
    "cities": [
      "McGehee",
      "Arkansas City",
      "Dumas"
    ],
    "citySlugs": [
      "mcgehee-ar",
      "arkansas-city-ar",
      "dumas-ar"
    ]
  },
  "drew-county-ar": {
    "name": "Drew",
    "seat": "Monticello",
    "seatSlug": "monticello-ar",
    "hub": "monticello-ar",
    "lat": 33.629,
    "lon": -91.791,
    "wfo": "LZK",
    "region": "Southeast AR",
    "cities": [
      "Monticello"
    ],
    "citySlugs": [
      "monticello-ar"
    ]
  },
  "faulkner-county-ar": {
    "name": "Faulkner",
    "seat": "Conway",
    "seatSlug": "conway-ar",
    "hub": "conway-ar",
    "lat": 35.0887,
    "lon": -92.4421,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Conway",
      "Greenbrier",
      "Mayflower",
      "Vilonia"
    ],
    "citySlugs": [
      "conway-ar",
      "greenbrier-ar",
      "mayflower-ar",
      "vilonia-ar"
    ]
  },
  "franklin-county-ar": {
    "name": "Franklin",
    "seat": "Ozark",
    "seatSlug": "ozark-ar",
    "hub": "clarksville-ar",
    "lat": 35.5019,
    "lon": -93.8484,
    "wfo": "TSA",
    "region": "AR River Valley",
    "cities": [
      "Ozark",
      "Charleston"
    ],
    "citySlugs": [
      "ozark-ar",
      "charleston-ar"
    ]
  },
  "fulton-county-ar": {
    "name": "Fulton",
    "seat": "Salem",
    "seatSlug": "salem-ar",
    "hub": "mountain-home-ar",
    "lat": 36.3704,
    "lon": -91.8217,
    "wfo": "LZK",
    "region": "North Central AR / Ozarks",
    "cities": [
      "Salem",
      "Cherokee Village",
      "Mammoth Spring"
    ],
    "citySlugs": [
      "salem-ar",
      "cherokee-village-ar",
      "mammoth-spring-ar"
    ]
  },
  "garland-county-ar": {
    "name": "Garland",
    "seat": "Hot Springs",
    "seatSlug": "hot-springs-ar",
    "hub": "hot-springs-ar",
    "lat": 34.5037,
    "lon": -93.0552,
    "wfo": "LZK",
    "region": "Ouachitas",
    "cities": [
      "Hot Springs"
    ],
    "citySlugs": [
      "hot-springs-ar"
    ]
  },
  "grant-county-ar": {
    "name": "Grant",
    "seat": "Sheridan",
    "seatSlug": "sheridan-ar",
    "hub": "benton-ar",
    "lat": 34.3216,
    "lon": -92.4431,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Sheridan"
    ],
    "citySlugs": [
      "sheridan-ar"
    ]
  },
  "greene-county-ar": {
    "name": "Greene",
    "seat": "Paragould",
    "seatSlug": "paragould-ar",
    "hub": "paragould-ar",
    "lat": 36.0523,
    "lon": -90.5105,
    "wfo": "MEG",
    "region": "Northeast AR",
    "cities": [
      "Paragould",
      "Marmaduke"
    ],
    "citySlugs": [
      "paragould-ar",
      "marmaduke-ar"
    ]
  },
  "hempstead-county-ar": {
    "name": "Hempstead",
    "seat": "Hope",
    "seatSlug": "hope-ar",
    "hub": "hope-ar",
    "lat": 33.6682,
    "lon": -93.5889,
    "wfo": "SHV",
    "region": "Southwest AR",
    "cities": [
      "Hope"
    ],
    "citySlugs": [
      "hope-ar"
    ]
  },
  "hot-spring-county-ar": {
    "name": "Hot Spring",
    "seat": "Malvern",
    "seatSlug": "malvern-ar",
    "hub": "malvern-ar",
    "lat": 34.3736,
    "lon": -92.8213,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Malvern"
    ],
    "citySlugs": [
      "malvern-ar"
    ]
  },
  "howard-county-ar": {
    "name": "Howard",
    "seat": "Nashville",
    "seatSlug": "nashville-ar",
    "hub": "hope-ar",
    "lat": 33.9419,
    "lon": -93.8517,
    "wfo": "SHV",
    "region": "Southwest AR",
    "cities": [
      "Nashville",
      "Dierks",
      "Mineral Springs"
    ],
    "citySlugs": [
      "nashville-ar",
      "dierks-ar",
      "mineral-springs-ar"
    ]
  },
  "independence-county-ar": {
    "name": "Independence",
    "seat": "Batesville",
    "seatSlug": "batesville-ar",
    "hub": "batesville-ar",
    "lat": 35.7698,
    "lon": -91.641,
    "wfo": "LZK",
    "region": "North Central AR",
    "cities": [
      "Batesville",
      "Newark",
      "Southside"
    ],
    "citySlugs": [
      "batesville-ar",
      "newark-ar",
      "southside-ar"
    ]
  },
  "izard-county-ar": {
    "name": "Izard",
    "seat": "Melbourne",
    "seatSlug": "melbourne-ar",
    "hub": "batesville-ar",
    "lat": 36.064,
    "lon": -91.8815,
    "wfo": "LZK",
    "region": "North Central AR / Ozarks",
    "cities": [
      "Melbourne",
      "Calico Rock",
      "Horseshoe Bend"
    ],
    "citySlugs": [
      "melbourne-ar",
      "calico-rock-ar",
      "horseshoe-bend-ar"
    ]
  },
  "jackson-county-ar": {
    "name": "Jackson",
    "seat": "Newport",
    "seatSlug": "newport-ar",
    "hub": "batesville-ar",
    "lat": 35.6238,
    "lon": -91.2317,
    "wfo": "LZK",
    "region": "Northeast AR",
    "cities": [
      "Newport",
      "Tuckerman"
    ],
    "citySlugs": [
      "newport-ar",
      "tuckerman-ar"
    ]
  },
  "jefferson-county-ar": {
    "name": "Jefferson",
    "seat": "Pine Bluff",
    "seatSlug": "pine-bluff-ar",
    "hub": "pine-bluff-ar",
    "lat": 34.2284,
    "lon": -92.0032,
    "wfo": "LZK",
    "region": "Southeast AR",
    "cities": [
      "Pine Bluff",
      "Redfield",
      "White Hall"
    ],
    "citySlugs": [
      "pine-bluff-ar",
      "redfield-ar",
      "white-hall-ar"
    ]
  },
  "johnson-county-ar": {
    "name": "Johnson",
    "seat": "Clarksville",
    "seatSlug": "clarksville-ar",
    "hub": "clarksville-ar",
    "lat": 35.4539,
    "lon": -93.4816,
    "wfo": "LZK",
    "region": "AR River Valley",
    "cities": [
      "Clarksville",
      "Lamar"
    ],
    "citySlugs": [
      "clarksville-ar",
      "lamar-ar"
    ]
  },
  "lafayette-county-ar": {
    "name": "Lafayette",
    "seat": "Lewisville",
    "seatSlug": "lewisville-ar",
    "hub": "hope-ar",
    "lat": 33.3601,
    "lon": -93.584,
    "wfo": "SHV",
    "region": "Southwest AR",
    "cities": [
      "Lewisville",
      "Stamps"
    ],
    "citySlugs": [
      "lewisville-ar",
      "stamps-ar"
    ]
  },
  "lawrence-county-ar": {
    "name": "Lawrence",
    "seat": "Walnut Ridge",
    "seatSlug": "walnut-ridge-ar",
    "hub": "pocahontas-ar",
    "lat": 36.0848,
    "lon": -90.9468,
    "wfo": "MEG",
    "region": "Northeast AR",
    "cities": [
      "Walnut Ridge",
      "Hoxie"
    ],
    "citySlugs": [
      "walnut-ridge-ar",
      "hoxie-ar"
    ]
  },
  "lee-county-ar": {
    "name": "Lee",
    "seat": "Marianna",
    "seatSlug": "marianna-ar",
    "hub": "forrest-city-ar",
    "lat": 34.7736,
    "lon": -90.7675,
    "wfo": "MEG",
    "region": "East AR / Delta",
    "cities": [
      "Marianna"
    ],
    "citySlugs": [
      "marianna-ar"
    ]
  },
  "lincoln-county-ar": {
    "name": "Lincoln",
    "seat": "Star City",
    "seatSlug": "star-city-ar",
    "hub": "monticello-ar",
    "lat": 33.9408,
    "lon": -91.84,
    "wfo": "LZK",
    "region": "Southeast AR",
    "cities": [
      "Star City",
      "Gould"
    ],
    "citySlugs": [
      "star-city-ar",
      "gould-ar"
    ]
  },
  "little-river-county-ar": {
    "name": "Little River",
    "seat": "Ashdown",
    "seatSlug": "ashdown-ar",
    "hub": "texarkana-ar",
    "lat": 33.6745,
    "lon": -94.1266,
    "wfo": "SHV",
    "region": "Southwest AR",
    "cities": [
      "Ashdown",
      "Foreman"
    ],
    "citySlugs": [
      "ashdown-ar",
      "foreman-ar"
    ]
  },
  "logan-county-ar": {
    "name": "Logan",
    "seat": "Booneville",
    "seatSlug": "booneville-ar",
    "hub": "van-buren-ar",
    "lat": 35.1393,
    "lon": -93.9175,
    "wfo": "LZK",
    "region": "AR River Valley",
    "cities": [
      "Booneville",
      "Paris"
    ],
    "citySlugs": [
      "booneville-ar",
      "paris-ar"
    ]
  },
  "lonoke-county-ar": {
    "name": "Lonoke",
    "seat": "Cabot",
    "seatSlug": "cabot-ar",
    "hub": "cabot-ar",
    "lat": 34.9751,
    "lon": -92.0283,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Cabot",
      "Austin",
      "Carlisle",
      "England",
      "Lonoke",
      "Ward"
    ],
    "citySlugs": [
      "cabot-ar",
      "austin-ar",
      "carlisle-ar",
      "england-ar",
      "lonoke-ar",
      "ward-ar"
    ]
  },
  "madison-county-ar": {
    "name": "Madison",
    "seat": "Huntsville",
    "seatSlug": "huntsville-ar",
    "hub": "springdale-ar",
    "lat": 36.0987,
    "lon": -93.7332,
    "wfo": "TSA",
    "region": "Northwest AR / Ozarks",
    "cities": [
      "Huntsville"
    ],
    "citySlugs": [
      "huntsville-ar"
    ]
  },
  "marion-county-ar": {
    "name": "Marion",
    "seat": "Yellville",
    "seatSlug": "yellville-ar",
    "hub": "mountain-home-ar",
    "lat": 36.2288,
    "lon": -92.6861,
    "wfo": "LZK",
    "region": "North AR / Ozarks",
    "cities": [
      "Yellville",
      "Bull Shoals",
      "Flippin"
    ],
    "citySlugs": [
      "yellville-ar",
      "bull-shoals-ar",
      "flippin-ar"
    ]
  },
  "miller-county-ar": {
    "name": "Miller",
    "seat": "Texarkana",
    "seatSlug": "texarkana-ar",
    "hub": "texarkana-ar",
    "lat": 33.4418,
    "lon": -94.0377,
    "wfo": "SHV",
    "region": "Southwest AR",
    "cities": [
      "Texarkana"
    ],
    "citySlugs": [
      "texarkana-ar"
    ]
  },
  "mississippi-county-ar": {
    "name": "Mississippi",
    "seat": "Blytheville",
    "seatSlug": "blytheville-ar",
    "hub": "blytheville-ar",
    "lat": 35.9273,
    "lon": -89.919,
    "wfo": "MEG",
    "region": "Northeast AR / Delta",
    "cities": [
      "Blytheville",
      "Gosnell",
      "Leachville",
      "Manila",
      "Osceola"
    ],
    "citySlugs": [
      "blytheville-ar",
      "gosnell-ar",
      "leachville-ar",
      "manila-ar",
      "osceola-ar"
    ]
  },
  "monroe-county-ar": {
    "name": "Monroe",
    "seat": "Brinkley",
    "seatSlug": "brinkley-ar",
    "hub": "forrest-city-ar",
    "lat": 34.8898,
    "lon": -91.1898,
    "wfo": "LZK",
    "region": "East AR / Delta",
    "cities": [
      "Brinkley",
      "Clarendon"
    ],
    "citySlugs": [
      "brinkley-ar",
      "clarendon-ar"
    ]
  },
  "montgomery-county-ar": {
    "name": "Montgomery",
    "seat": "Mount Ida",
    "seatSlug": "mount-ida-ar",
    "hub": "hot-springs-ar",
    "lat": 34.5492,
    "lon": -93.6299,
    "wfo": "LZK",
    "region": "Ouachitas",
    "cities": [
      "Mount Ida"
    ],
    "citySlugs": [
      "mount-ida-ar"
    ]
  },
  "nevada-county-ar": {
    "name": "Nevada",
    "seat": "Prescott",
    "seatSlug": "prescott-ar",
    "hub": "hope-ar",
    "lat": 33.8043,
    "lon": -93.3912,
    "wfo": "SHV",
    "region": "Southwest AR",
    "cities": [
      "Prescott"
    ],
    "citySlugs": [
      "prescott-ar"
    ]
  },
  "newton-county-ar": {
    "name": "Newton",
    "seat": "Jasper",
    "seatSlug": "jasper-ar",
    "hub": "harrison-ar",
    "lat": 36.0121,
    "lon": -93.1875,
    "wfo": "LZK",
    "region": "North AR / Ozarks",
    "cities": [
      "Jasper"
    ],
    "citySlugs": [
      "jasper-ar"
    ]
  },
  "ouachita-county-ar": {
    "name": "Ouachita",
    "seat": "Camden",
    "seatSlug": "camden-ar",
    "hub": "camden-ar",
    "lat": 33.5677,
    "lon": -92.8491,
    "wfo": "LZK",
    "region": "South AR",
    "cities": [
      "Camden",
      "Bearden",
      "East Camden",
      "Smackover",
      "Stephens"
    ],
    "citySlugs": [
      "camden-ar",
      "bearden-ar",
      "east-camden-ar",
      "smackover-ar",
      "stephens-ar"
    ]
  },
  "perry-county-ar": {
    "name": "Perry",
    "seat": "Perryville",
    "seatSlug": "perryville-ar",
    "hub": "morrilton-ar",
    "lat": 35.012,
    "lon": -92.8029,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Perryville"
    ],
    "citySlugs": [
      "perryville-ar"
    ]
  },
  "phillips-county-ar": {
    "name": "Phillips",
    "seat": "Helena-West Helena",
    "seatSlug": "helena-west-helena-ar",
    "hub": "helena-ar",
    "lat": 34.5314,
    "lon": -90.6201,
    "wfo": "MEG",
    "region": "East AR / Delta",
    "cities": [
      "Helena-West Helena",
      "Marvell"
    ],
    "citySlugs": [
      "helena-west-helena-ar",
      "marvell-ar"
    ]
  },
  "pike-county-ar": {
    "name": "Pike",
    "seat": "Murfreesboro",
    "seatSlug": "murfreesboro-ar",
    "hub": "hope-ar",
    "lat": 34.0703,
    "lon": -93.6941,
    "wfo": "LZK",
    "region": "Southwest AR / Ouachitas",
    "cities": [
      "Murfreesboro",
      "Glenwood"
    ],
    "citySlugs": [
      "murfreesboro-ar",
      "glenwood-ar"
    ]
  },
  "poinsett-county-ar": {
    "name": "Poinsett",
    "seat": "Harrisburg",
    "seatSlug": "harrisburg-ar",
    "hub": "jonesboro-ar",
    "lat": 35.564,
    "lon": -90.7216,
    "wfo": "MEG",
    "region": "Northeast AR",
    "cities": [
      "Harrisburg",
      "Lepanto",
      "Marked Tree",
      "Trumann"
    ],
    "citySlugs": [
      "harrisburg-ar",
      "lepanto-ar",
      "marked-tree-ar",
      "trumann-ar"
    ]
  },
  "polk-county-ar": {
    "name": "Polk",
    "seat": "Mena",
    "seatSlug": "mena-ar",
    "hub": "mena-ar",
    "lat": 34.5862,
    "lon": -94.2397,
    "wfo": "LZK",
    "region": "West AR / Ouachitas",
    "cities": [
      "Mena"
    ],
    "citySlugs": [
      "mena-ar"
    ]
  },
  "pope-county-ar": {
    "name": "Pope",
    "seat": "Russellville",
    "seatSlug": "russellville-ar",
    "hub": "russellville-ar",
    "lat": 35.2784,
    "lon": -93.1338,
    "wfo": "LZK",
    "region": "AR River Valley",
    "cities": [
      "Russellville",
      "Atkins",
      "Dover",
      "Hector",
      "London",
      "Pottsville"
    ],
    "citySlugs": [
      "russellville-ar",
      "atkins-ar",
      "dover-ar",
      "hector-ar",
      "london-ar",
      "pottsville-ar"
    ]
  },
  "prairie-county-ar": {
    "name": "Prairie",
    "seat": "Des Arc",
    "seatSlug": "des-arc-ar",
    "hub": "searcy-ar",
    "lat": 34.9784,
    "lon": -91.5068,
    "wfo": "LZK",
    "region": "East AR / Grand Prairie",
    "cities": [
      "Des Arc",
      "Hazen"
    ],
    "citySlugs": [
      "des-arc-ar",
      "hazen-ar"
    ]
  },
  "pulaski-county-ar": {
    "name": "Pulaski",
    "seat": "Little Rock",
    "seatSlug": "little-rock-ar",
    "hub": "little-rock-ar",
    "lat": 34.7465,
    "lon": -92.2896,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Little Rock",
      "North Little Rock",
      "Jacksonville",
      "Maumelle",
      "Sherwood"
    ],
    "citySlugs": [
      "little-rock-ar",
      "north-little-rock-ar",
      "jacksonville-ar",
      "maumelle-ar",
      "sherwood-ar"
    ]
  },
  "randolph-county-ar": {
    "name": "Randolph",
    "seat": "Pocahontas",
    "seatSlug": "pocahontas-ar",
    "hub": "pocahontas-ar",
    "lat": 36.2634,
    "lon": -90.9712,
    "wfo": "MEG",
    "region": "Northeast AR",
    "cities": [
      "Pocahontas"
    ],
    "citySlugs": [
      "pocahontas-ar"
    ]
  },
  "saline-county-ar": {
    "name": "Saline",
    "seat": "Benton",
    "seatSlug": "benton-ar",
    "hub": "benton-ar",
    "lat": 34.5774,
    "lon": -92.5726,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Benton",
      "Alexander",
      "Bauxite",
      "Bryant",
      "Haskell",
      "Hot Springs Village"
    ],
    "citySlugs": [
      "benton-ar",
      "alexander-ar",
      "bauxite-ar",
      "bryant-ar",
      "haskell-ar",
      "hot-springs-village-ar"
    ]
  },
  "scott-county-ar": {
    "name": "Scott",
    "seat": "Waldron",
    "seatSlug": "waldron-ar",
    "hub": "mena-ar",
    "lat": 34.9033,
    "lon": -94.0948,
    "wfo": "LZK",
    "region": "West AR / Ouachitas",
    "cities": [
      "Waldron"
    ],
    "citySlugs": [
      "waldron-ar"
    ]
  },
  "searcy-county-ar": {
    "name": "Searcy",
    "seat": "Marshall",
    "seatSlug": "marshall-ar",
    "hub": "mountain-home-ar",
    "lat": 35.9085,
    "lon": -92.6465,
    "wfo": "LZK",
    "region": "North Central AR / Ozarks",
    "cities": [
      "Marshall"
    ],
    "citySlugs": [
      "marshall-ar"
    ]
  },
  "sebastian-county-ar": {
    "name": "Sebastian",
    "seat": "Fort Smith",
    "seatSlug": "fort-smith-ar",
    "hub": "fort-smith-ar",
    "lat": 35.3859,
    "lon": -94.3985,
    "wfo": "TSA",
    "region": "AR River Valley",
    "cities": [
      "Fort Smith",
      "Barling",
      "Greenwood",
      "Hackett",
      "Lavaca",
      "Mansfield"
    ],
    "citySlugs": [
      "fort-smith-ar",
      "barling-ar",
      "greenwood-ar",
      "hackett-ar",
      "lavaca-ar",
      "mansfield-ar"
    ]
  },
  "sevier-county-ar": {
    "name": "Sevier",
    "seat": "De Queen",
    "seatSlug": "de-queen-ar",
    "hub": "de-queen-ar",
    "lat": 34.0422,
    "lon": -94.3421,
    "wfo": "SHV",
    "region": "Southwest AR",
    "cities": [
      "De Queen",
      "Horatio",
      "Lockesburg"
    ],
    "citySlugs": [
      "de-queen-ar",
      "horatio-ar",
      "lockesburg-ar"
    ]
  },
  "sharp-county-ar": {
    "name": "Sharp",
    "seat": "Ash Flat",
    "seatSlug": "ash-flat-ar",
    "hub": "batesville-ar",
    "lat": 36.2366,
    "lon": -91.6065,
    "wfo": "LZK",
    "region": "North Central AR / Ozarks",
    "cities": [
      "Ash Flat",
      "Cave City",
      "Hardy",
      "Highland"
    ],
    "citySlugs": [
      "ash-flat-ar",
      "cave-city-ar",
      "hardy-ar",
      "highland-ar"
    ]
  },
  "st-francis-county-ar": {
    "name": "St. Francis",
    "seat": "Forrest City",
    "seatSlug": "forrest-city-ar",
    "hub": "forrest-city-ar",
    "lat": 35.0136,
    "lon": -90.7932,
    "wfo": "MEG",
    "region": "East AR / Delta",
    "cities": [
      "Forrest City",
      "Hughes"
    ],
    "citySlugs": [
      "forrest-city-ar",
      "hughes-ar"
    ]
  },
  "stone-county-ar": {
    "name": "Stone",
    "seat": "Mountain View",
    "seatSlug": "mountain-view-ar",
    "hub": "heber-springs-ar",
    "lat": 35.8616,
    "lon": -92.1097,
    "wfo": "LZK",
    "region": "North Central AR / Ozarks",
    "cities": [
      "Mountain View"
    ],
    "citySlugs": [
      "mountain-view-ar"
    ]
  },
  "union-county-ar": {
    "name": "Union",
    "seat": "El Dorado",
    "seatSlug": "el-dorado-ar",
    "hub": "el-dorado-ar",
    "lat": 33.2076,
    "lon": -92.6663,
    "wfo": "SHV",
    "region": "South AR",
    "cities": [
      "El Dorado",
      "Huttig",
      "Junction City",
      "Norphlet",
      "Strong"
    ],
    "citySlugs": [
      "el-dorado-ar",
      "huttig-ar",
      "junction-city-ar",
      "norphlet-ar",
      "strong-ar"
    ]
  },
  "van-buren-county-ar": {
    "name": "Van Buren",
    "seat": "Clinton",
    "seatSlug": "clinton-ar",
    "hub": "heber-springs-ar",
    "lat": 35.579,
    "lon": -92.4557,
    "wfo": "LZK",
    "region": "North Central AR",
    "cities": [
      "Clinton",
      "Fairfield Bay"
    ],
    "citySlugs": [
      "clinton-ar",
      "fairfield-bay-ar"
    ]
  },
  "washington-county-ar": {
    "name": "Washington",
    "seat": "Fayetteville",
    "seatSlug": "fayetteville-ar",
    "hub": "fayetteville-ar",
    "lat": 36.0626,
    "lon": -94.1574,
    "wfo": "TSA",
    "region": "Northwest AR",
    "cities": [
      "Fayetteville",
      "Springdale",
      "Elkins",
      "Elm Springs",
      "Farmington",
      "Goshen"
    ],
    "citySlugs": [
      "fayetteville-ar",
      "springdale-ar",
      "elkins-ar",
      "elm-springs-ar",
      "farmington-ar",
      "goshen-ar"
    ]
  },
  "white-county-ar": {
    "name": "White",
    "seat": "Searcy",
    "seatSlug": "searcy-ar",
    "hub": "searcy-ar",
    "lat": 35.2506,
    "lon": -91.7363,
    "wfo": "LZK",
    "region": "Central AR",
    "cities": [
      "Searcy",
      "Beebe",
      "Bald Knob",
      "Bradford",
      "Judsonia",
      "Kensett"
    ],
    "citySlugs": [
      "searcy-ar",
      "beebe-ar",
      "bald-knob-ar",
      "bradford-ar",
      "judsonia-ar",
      "kensett-ar"
    ]
  },
  "woodruff-county-ar": {
    "name": "Woodruff",
    "seat": "Augusta",
    "seatSlug": "augusta-ar",
    "hub": "searcy-ar",
    "lat": 35.2865,
    "lon": -91.3609,
    "wfo": "LZK",
    "region": "East AR / Delta",
    "cities": [
      "Augusta",
      "McCrory"
    ],
    "citySlugs": [
      "augusta-ar",
      "mccrory-ar"
    ]
  },
  "yell-county-ar": {
    "name": "Yell",
    "seat": "Dardanelle",
    "seatSlug": "dardanelle-ar",
    "hub": "russellville-ar",
    "lat": 35.2263,
    "lon": -93.1659,
    "wfo": "LZK",
    "region": "AR River Valley",
    "cities": [
      "Dardanelle",
      "Danville",
      "Ola"
    ],
    "citySlugs": [
      "dardanelle-ar",
      "danville-ar",
      "ola-ar"
    ]
  }
};

export const EXTRA_VERIFIED_CITIES: Record<string, ExtraCitySeoMeta> = {
  "alexander-ar": {
    "name": "Alexander",
    "state": "AR",
    "county": "Saline",
    "lat": 34.6186,
    "lon": -92.4512,
    "wfo": "LZK",
    "hub": "benton-ar",
    "region": "Central AR"
  },
  "alma-ar": {
    "name": "Alma",
    "state": "AR",
    "county": "Crawford",
    "lat": 35.4924,
    "lon": -94.2139,
    "wfo": "TSA",
    "hub": "van-buren-ar",
    "region": "AR River Valley"
  },
  "arkansas-city-ar": {
    "name": "Arkansas City",
    "state": "AR",
    "county": "Desha",
    "lat": 33.6089,
    "lon": -91.2049,
    "wfo": "LZK",
    "hub": "monticello-ar",
    "region": "Southeast AR / Delta"
  },
  "ash-flat-ar": {
    "name": "Ash Flat",
    "state": "AR",
    "county": "Sharp",
    "lat": 36.2366,
    "lon": -91.6065,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR / Ozarks"
  },
  "ashdown-ar": {
    "name": "Ashdown",
    "state": "AR",
    "county": "Little River",
    "lat": 33.6745,
    "lon": -94.1266,
    "wfo": "SHV",
    "hub": "texarkana-ar",
    "region": "Southwest AR"
  },
  "atkins-ar": {
    "name": "Atkins",
    "state": "AR",
    "county": "Pope",
    "lat": 35.2409,
    "lon": -92.9496,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "augusta-ar": {
    "name": "Augusta",
    "state": "AR",
    "county": "Woodruff",
    "lat": 35.2865,
    "lon": -91.3609,
    "wfo": "LZK",
    "hub": "searcy-ar",
    "region": "East AR / Delta"
  },
  "austin-ar": {
    "name": "Austin",
    "state": "AR",
    "county": "Lonoke",
    "lat": 35.0059,
    "lon": -91.9896,
    "wfo": "LZK",
    "hub": "cabot-ar",
    "region": "Central AR"
  },
  "bald-knob-ar": {
    "name": "Bald Knob",
    "state": "AR",
    "county": "White",
    "lat": 35.3125,
    "lon": -91.5713,
    "wfo": "LZK",
    "hub": "searcy-ar",
    "region": "Central AR"
  },
  "barling-ar": {
    "name": "Barling",
    "state": "AR",
    "county": "Sebastian",
    "lat": 35.3313,
    "lon": -94.2752,
    "wfo": "TSA",
    "hub": "van-buren-ar",
    "region": "AR River Valley"
  },
  "bauxite-ar": {
    "name": "Bauxite",
    "state": "AR",
    "county": "Saline",
    "lat": 34.5545,
    "lon": -92.5058,
    "wfo": "LZK",
    "hub": "benton-ar",
    "region": "Central AR"
  },
  "bay-ar": {
    "name": "Bay",
    "state": "AR",
    "county": "Craighead",
    "lat": 35.7461,
    "lon": -90.5521,
    "wfo": "MEG",
    "hub": "jonesboro-ar",
    "region": "Northeast AR"
  },
  "bearden-ar": {
    "name": "Bearden",
    "state": "AR",
    "county": "Ouachita",
    "lat": 33.7277,
    "lon": -92.6187,
    "wfo": "LZK",
    "hub": "camden-ar",
    "region": "South AR"
  },
  "bella-vista-ar": {
    "name": "Bella Vista",
    "state": "AR",
    "county": "Benton",
    "lat": 36.4666,
    "lon": -94.2663,
    "wfo": "TSA",
    "hub": "bentonville-ar",
    "region": "Northwest AR"
  },
  "berryville-ar": {
    "name": "Berryville",
    "state": "AR",
    "county": "Carroll",
    "lat": 36.3703,
    "lon": -93.5683,
    "wfo": "TSA",
    "hub": "harrison-ar",
    "region": "Northwest AR / Ozarks"
  },
  "bono-ar": {
    "name": "Bono",
    "state": "AR",
    "county": "Craighead",
    "lat": 35.9111,
    "lon": -90.8008,
    "wfo": "MEG",
    "hub": "jonesboro-ar",
    "region": "Northeast AR"
  },
  "booneville-ar": {
    "name": "Booneville",
    "state": "AR",
    "county": "Logan",
    "lat": 35.1393,
    "lon": -93.9175,
    "wfo": "LZK",
    "hub": "van-buren-ar",
    "region": "AR River Valley"
  },
  "bradford-ar": {
    "name": "Bradford",
    "state": "AR",
    "county": "White",
    "lat": 35.422,
    "lon": -91.4552,
    "wfo": "LZK",
    "hub": "searcy-ar",
    "region": "Central AR"
  },
  "brinkley-ar": {
    "name": "Brinkley",
    "state": "AR",
    "county": "Monroe",
    "lat": 34.8898,
    "lon": -91.1898,
    "wfo": "LZK",
    "hub": "forrest-city-ar",
    "region": "East AR / Delta"
  },
  "brookland-ar": {
    "name": "Brookland",
    "state": "AR",
    "county": "Craighead",
    "lat": 35.9006,
    "lon": -90.5782,
    "wfo": "MEG",
    "hub": "jonesboro-ar",
    "region": "Northeast AR"
  },
  "bryant-ar": {
    "name": "Bryant",
    "state": "AR",
    "county": "Saline",
    "lat": 34.6151,
    "lon": -92.4913,
    "wfo": "LZK",
    "hub": "benton-ar",
    "region": "Central AR"
  },
  "bull-shoals-ar": {
    "name": "Bull Shoals",
    "state": "AR",
    "county": "Marion",
    "lat": 36.3736,
    "lon": -92.5915,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North AR / Ozarks"
  },
  "caddo-valley-ar": {
    "name": "Caddo Valley",
    "state": "AR",
    "county": "Clark",
    "lat": 34.1807,
    "lon": -93.0846,
    "wfo": "LZK",
    "hub": "arkadelphia-ar",
    "region": "Southwest AR"
  },
  "calico-rock-ar": {
    "name": "Calico Rock",
    "state": "AR",
    "county": "Izard",
    "lat": 36.122,
    "lon": -92.1259,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North Central AR / Ozarks"
  },
  "caraway-ar": {
    "name": "Caraway",
    "state": "AR",
    "county": "Craighead",
    "lat": 35.7602,
    "lon": -90.3221,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR"
  },
  "carlisle-ar": {
    "name": "Carlisle",
    "state": "AR",
    "county": "Lonoke",
    "lat": 34.7954,
    "lon": -91.7405,
    "wfo": "LZK",
    "hub": "cabot-ar",
    "region": "Central AR"
  },
  "cave-city-ar": {
    "name": "Cave City",
    "state": "AR",
    "county": "Sharp",
    "lat": 35.9478,
    "lon": -91.547,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR / Ozarks"
  },
  "cave-springs-ar": {
    "name": "Cave Springs",
    "state": "AR",
    "county": "Benton",
    "lat": 36.2741,
    "lon": -94.2236,
    "wfo": "TSA",
    "hub": "bentonville-ar",
    "region": "Northwest AR"
  },
  "centerton-ar": {
    "name": "Centerton",
    "state": "AR",
    "county": "Benton",
    "lat": 36.3551,
    "lon": -94.2977,
    "wfo": "TSA",
    "hub": "bentonville-ar",
    "region": "Northwest AR"
  },
  "charleston-ar": {
    "name": "Charleston",
    "state": "AR",
    "county": "Franklin",
    "lat": 35.2945,
    "lon": -94.0483,
    "wfo": "TSA",
    "hub": "van-buren-ar",
    "region": "AR River Valley"
  },
  "cherokee-village-ar": {
    "name": "Cherokee Village",
    "state": "AR",
    "county": "Fulton",
    "lat": 36.2913,
    "lon": -91.5694,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR / Ozarks"
  },
  "clarendon-ar": {
    "name": "Clarendon",
    "state": "AR",
    "county": "Monroe",
    "lat": 34.693,
    "lon": -91.3063,
    "wfo": "LZK",
    "hub": "stuttgart-ar",
    "region": "East AR / Delta"
  },
  "clinton-ar": {
    "name": "Clinton",
    "state": "AR",
    "county": "Van Buren",
    "lat": 35.579,
    "lon": -92.4557,
    "wfo": "LZK",
    "hub": "heber-springs-ar",
    "region": "North Central AR"
  },
  "corning-ar": {
    "name": "Corning",
    "state": "AR",
    "county": "Clay",
    "lat": 36.4137,
    "lon": -90.5836,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR"
  },
  "cotter-ar": {
    "name": "Cotter",
    "state": "AR",
    "county": "Baxter",
    "lat": 36.2819,
    "lon": -92.5208,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North AR / Ozarks"
  },
  "danville-ar": {
    "name": "Danville",
    "state": "AR",
    "county": "Yell",
    "lat": 35.0525,
    "lon": -93.3912,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "dardanelle-ar": {
    "name": "Dardanelle",
    "state": "AR",
    "county": "Yell",
    "lat": 35.2263,
    "lon": -93.1659,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "decatur-ar": {
    "name": "Decatur",
    "state": "AR",
    "county": "Benton",
    "lat": 36.3485,
    "lon": -94.458,
    "wfo": "TSA",
    "hub": "siloam-springs-ar",
    "region": "Northwest AR"
  },
  "dermott-ar": {
    "name": "Dermott",
    "state": "AR",
    "county": "Chicot",
    "lat": 33.5262,
    "lon": -91.4323,
    "wfo": "JAN",
    "hub": "monticello-ar",
    "region": "Southeast AR / Delta"
  },
  "des-arc-ar": {
    "name": "Des Arc",
    "state": "AR",
    "county": "Prairie",
    "lat": 34.9784,
    "lon": -91.5068,
    "wfo": "LZK",
    "hub": "searcy-ar",
    "region": "East AR / Grand Prairie"
  },
  "dewitt-ar": {
    "name": "DeWitt",
    "state": "AR",
    "county": "Arkansas",
    "lat": 34.2874,
    "lon": -91.3383,
    "wfo": "LZK",
    "hub": "stuttgart-ar",
    "region": "East AR / Grand Prairie"
  },
  "dierks-ar": {
    "name": "Dierks",
    "state": "AR",
    "county": "Howard",
    "lat": 34.12,
    "lon": -94.0173,
    "wfo": "SHV",
    "hub": "de-queen-ar",
    "region": "Southwest AR"
  },
  "dover-ar": {
    "name": "Dover",
    "state": "AR",
    "county": "Pope",
    "lat": 35.391,
    "lon": -93.1142,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "dumas-ar": {
    "name": "Dumas",
    "state": "AR",
    "county": "Desha",
    "lat": 33.8834,
    "lon": -91.4856,
    "wfo": "LZK",
    "hub": "monticello-ar",
    "region": "Southeast AR / Delta"
  },
  "earle-ar": {
    "name": "Earle",
    "state": "AR",
    "county": "Crittenden",
    "lat": 35.2734,
    "lon": -90.4643,
    "wfo": "MEG",
    "hub": "west-memphis-ar",
    "region": "East AR / Delta"
  },
  "east-camden-ar": {
    "name": "East Camden",
    "state": "AR",
    "county": "Ouachita",
    "lat": 33.6084,
    "lon": -92.745,
    "wfo": "LZK",
    "hub": "camden-ar",
    "region": "South AR"
  },
  "elkins-ar": {
    "name": "Elkins",
    "state": "AR",
    "county": "Washington",
    "lat": 36.0172,
    "lon": -94.0235,
    "wfo": "TSA",
    "hub": "fayetteville-ar",
    "region": "Northwest AR"
  },
  "elm-springs-ar": {
    "name": "Elm Springs",
    "state": "AR",
    "county": "Washington",
    "lat": 36.2062,
    "lon": -94.2379,
    "wfo": "TSA",
    "hub": "springdale-ar",
    "region": "Northwest AR"
  },
  "england-ar": {
    "name": "England",
    "state": "AR",
    "county": "Lonoke",
    "lat": 34.5454,
    "lon": -91.9674,
    "wfo": "LZK",
    "hub": "pine-bluff-ar",
    "region": "Central AR"
  },
  "eudora-ar": {
    "name": "Eudora",
    "state": "AR",
    "county": "Chicot",
    "lat": 33.1189,
    "lon": -91.264,
    "wfo": "JAN",
    "hub": "crossett-ar",
    "region": "Southeast AR / Delta"
  },
  "eureka-springs-ar": {
    "name": "Eureka Springs",
    "state": "AR",
    "county": "Carroll",
    "lat": 36.4108,
    "lon": -93.7449,
    "wfo": "TSA",
    "hub": "rogers-ar",
    "region": "Northwest AR / Ozarks"
  },
  "fairfield-bay-ar": {
    "name": "Fairfield Bay",
    "state": "AR",
    "county": "Van Buren",
    "lat": 35.6011,
    "lon": -92.2662,
    "wfo": "LZK",
    "hub": "heber-springs-ar",
    "region": "North Central AR"
  },
  "farmington-ar": {
    "name": "Farmington",
    "state": "AR",
    "county": "Washington",
    "lat": 36.0366,
    "lon": -94.2525,
    "wfo": "TSA",
    "hub": "fayetteville-ar",
    "region": "Northwest AR"
  },
  "flippin-ar": {
    "name": "Flippin",
    "state": "AR",
    "county": "Marion",
    "lat": 36.2773,
    "lon": -92.5935,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North AR / Ozarks"
  },
  "fordyce-ar": {
    "name": "Fordyce",
    "state": "AR",
    "county": "Dallas",
    "lat": 33.8182,
    "lon": -92.417,
    "wfo": "LZK",
    "hub": "camden-ar",
    "region": "South Central AR"
  },
  "foreman-ar": {
    "name": "Foreman",
    "state": "AR",
    "county": "Little River",
    "lat": 33.7195,
    "lon": -94.3977,
    "wfo": "SHV",
    "hub": "de-queen-ar",
    "region": "Southwest AR"
  },
  "gassville-ar": {
    "name": "Gassville",
    "state": "AR",
    "county": "Baxter",
    "lat": 36.2849,
    "lon": -92.4868,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North AR / Ozarks"
  },
  "gentry-ar": {
    "name": "Gentry",
    "state": "AR",
    "county": "Benton",
    "lat": 36.2583,
    "lon": -94.4868,
    "wfo": "TSA",
    "hub": "siloam-springs-ar",
    "region": "Northwest AR"
  },
  "gillett-ar": {
    "name": "Gillett",
    "state": "AR",
    "county": "Arkansas",
    "lat": 34.1192,
    "lon": -91.3791,
    "wfo": "LZK",
    "hub": "stuttgart-ar",
    "region": "East AR / Grand Prairie"
  },
  "glenwood-ar": {
    "name": "Glenwood",
    "state": "AR",
    "county": "Pike",
    "lat": 34.3283,
    "lon": -93.5273,
    "wfo": "LZK",
    "hub": "hot-springs-ar",
    "region": "Southwest AR / Ouachitas"
  },
  "goshen-ar": {
    "name": "Goshen",
    "state": "AR",
    "county": "Washington",
    "lat": 36.1025,
    "lon": -94.0016,
    "wfo": "TSA",
    "hub": "springdale-ar",
    "region": "Northwest AR"
  },
  "gosnell-ar": {
    "name": "Gosnell",
    "state": "AR",
    "county": "Mississippi",
    "lat": 35.9649,
    "lon": -89.9686,
    "wfo": "MEG",
    "hub": "blytheville-ar",
    "region": "Northeast AR / Delta"
  },
  "gould-ar": {
    "name": "Gould",
    "state": "AR",
    "county": "Lincoln",
    "lat": 33.9872,
    "lon": -91.564,
    "wfo": "LZK",
    "hub": "monticello-ar",
    "region": "Southeast AR"
  },
  "gravette-ar": {
    "name": "Gravette",
    "state": "AR",
    "county": "Benton",
    "lat": 36.4283,
    "lon": -94.3685,
    "wfo": "TSA",
    "hub": "bentonville-ar",
    "region": "Northwest AR"
  },
  "green-forest-ar": {
    "name": "Green Forest",
    "state": "AR",
    "county": "Carroll",
    "lat": 36.3347,
    "lon": -93.431,
    "wfo": "TSA",
    "hub": "harrison-ar",
    "region": "Northwest AR / Ozarks"
  },
  "greenbrier-ar": {
    "name": "Greenbrier",
    "state": "AR",
    "county": "Faulkner",
    "lat": 35.2288,
    "lon": -92.3836,
    "wfo": "LZK",
    "hub": "conway-ar",
    "region": "Central AR"
  },
  "greenland-ar": {
    "name": "Greenland",
    "state": "AR",
    "county": "Washington",
    "lat": 35.9962,
    "lon": -94.1909,
    "wfo": "TSA",
    "hub": "fayetteville-ar",
    "region": "Northwest AR"
  },
  "greenwood-ar": {
    "name": "Greenwood",
    "state": "AR",
    "county": "Sebastian",
    "lat": 35.2113,
    "lon": -94.2394,
    "wfo": "TSA",
    "hub": "fort-smith-ar",
    "region": "AR River Valley"
  },
  "gurdon-ar": {
    "name": "Gurdon",
    "state": "AR",
    "county": "Clark",
    "lat": 33.916,
    "lon": -93.1539,
    "wfo": "LZK",
    "hub": "arkadelphia-ar",
    "region": "Southwest AR"
  },
  "hackett-ar": {
    "name": "Hackett",
    "state": "AR",
    "county": "Sebastian",
    "lat": 35.188,
    "lon": -94.4103,
    "wfo": "TSA",
    "hub": "fort-smith-ar",
    "region": "AR River Valley"
  },
  "hamburg-ar": {
    "name": "Hamburg",
    "state": "AR",
    "county": "Ashley",
    "lat": 33.2248,
    "lon": -91.7972,
    "wfo": "JAN",
    "hub": "crossett-ar",
    "region": "Southeast AR"
  },
  "hampton-ar": {
    "name": "Hampton",
    "state": "AR",
    "county": "Calhoun",
    "lat": 33.5348,
    "lon": -92.4666,
    "wfo": "LZK",
    "hub": "camden-ar",
    "region": "South AR"
  },
  "hardy-ar": {
    "name": "Hardy",
    "state": "AR",
    "county": "Sharp",
    "lat": 36.3196,
    "lon": -91.4815,
    "wfo": "LZK",
    "hub": "pocahontas-ar",
    "region": "North Central AR / Ozarks"
  },
  "harrisburg-ar": {
    "name": "Harrisburg",
    "state": "AR",
    "county": "Poinsett",
    "lat": 35.564,
    "lon": -90.7216,
    "wfo": "MEG",
    "hub": "jonesboro-ar",
    "region": "Northeast AR"
  },
  "haskell-ar": {
    "name": "Haskell",
    "state": "AR",
    "county": "Saline",
    "lat": 34.5092,
    "lon": -92.6419,
    "wfo": "LZK",
    "hub": "benton-ar",
    "region": "Central AR"
  },
  "hazen-ar": {
    "name": "Hazen",
    "state": "AR",
    "county": "Prairie",
    "lat": 34.7814,
    "lon": -91.5581,
    "wfo": "LZK",
    "hub": "stuttgart-ar",
    "region": "East AR / Grand Prairie"
  },
  "hector-ar": {
    "name": "Hector",
    "state": "AR",
    "county": "Pope",
    "lat": 35.4629,
    "lon": -92.9791,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "highfill-ar": {
    "name": "Highfill",
    "state": "AR",
    "county": "Benton",
    "lat": 36.2744,
    "lon": -94.3239,
    "wfo": "TSA",
    "hub": "bentonville-ar",
    "region": "Northwest AR"
  },
  "highland-ar": {
    "name": "Highland",
    "state": "AR",
    "county": "Sharp",
    "lat": 36.2694,
    "lon": -91.5198,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR / Ozarks"
  },
  "holiday-island-ar": {
    "name": "Holiday Island",
    "state": "AR",
    "county": "Carroll",
    "lat": 36.4842,
    "lon": -93.7368,
    "wfo": "TSA",
    "hub": "rogers-ar",
    "region": "Northwest AR / Ozarks"
  },
  "horatio-ar": {
    "name": "Horatio",
    "state": "AR",
    "county": "Sevier",
    "lat": 33.9427,
    "lon": -94.3562,
    "wfo": "SHV",
    "hub": "de-queen-ar",
    "region": "Southwest AR"
  },
  "horseshoe-bend-ar": {
    "name": "Horseshoe Bend",
    "state": "AR",
    "county": "Izard",
    "lat": 36.2187,
    "lon": -91.7383,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR / Ozarks"
  },
  "hot-springs-village-ar": {
    "name": "Hot Springs Village",
    "state": "AR",
    "county": "Saline",
    "lat": 34.6581,
    "lon": -92.9686,
    "wfo": "LZK",
    "hub": "hot-springs-ar",
    "region": "Central AR"
  },
  "hoxie-ar": {
    "name": "Hoxie",
    "state": "AR",
    "county": "Lawrence",
    "lat": 36.036,
    "lon": -90.9736,
    "wfo": "MEG",
    "hub": "pocahontas-ar",
    "region": "Northeast AR"
  },
  "hughes-ar": {
    "name": "Hughes",
    "state": "AR",
    "county": "St. Francis",
    "lat": 34.9481,
    "lon": -90.4714,
    "wfo": "MEG",
    "hub": "forrest-city-ar",
    "region": "East AR / Delta"
  },
  "huntsville-ar": {
    "name": "Huntsville",
    "state": "AR",
    "county": "Madison",
    "lat": 36.0987,
    "lon": -93.7332,
    "wfo": "TSA",
    "hub": "springdale-ar",
    "region": "Northwest AR / Ozarks"
  },
  "huttig-ar": {
    "name": "Huttig",
    "state": "AR",
    "county": "Union",
    "lat": 33.0403,
    "lon": -92.1797,
    "wfo": "SHV",
    "hub": "crossett-ar",
    "region": "South AR"
  },
  "jasper-ar": {
    "name": "Jasper",
    "state": "AR",
    "county": "Newton",
    "lat": 36.0121,
    "lon": -93.1875,
    "wfo": "LZK",
    "hub": "harrison-ar",
    "region": "North AR / Ozarks"
  },
  "johnson-ar": {
    "name": "Johnson",
    "state": "AR",
    "county": "Washington",
    "lat": 36.1339,
    "lon": -94.1743,
    "wfo": "TSA",
    "hub": "springdale-ar",
    "region": "Northwest AR"
  },
  "judsonia-ar": {
    "name": "Judsonia",
    "state": "AR",
    "county": "White",
    "lat": 35.2764,
    "lon": -91.6416,
    "wfo": "LZK",
    "hub": "searcy-ar",
    "region": "Central AR"
  },
  "junction-city-ar": {
    "name": "Junction City",
    "state": "AR",
    "county": "Union",
    "lat": 33.0221,
    "lon": -92.7236,
    "wfo": "SHV",
    "hub": "el-dorado-ar",
    "region": "South AR"
  },
  "kensett-ar": {
    "name": "Kensett",
    "state": "AR",
    "county": "White",
    "lat": 35.2352,
    "lon": -91.6713,
    "wfo": "LZK",
    "hub": "searcy-ar",
    "region": "Central AR"
  },
  "lake-city-ar": {
    "name": "Lake City",
    "state": "AR",
    "county": "Craighead",
    "lat": 35.8194,
    "lon": -90.4539,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR"
  },
  "lake-village-ar": {
    "name": "Lake Village",
    "state": "AR",
    "county": "Chicot",
    "lat": 33.3292,
    "lon": -91.2848,
    "wfo": "JAN",
    "hub": "monticello-ar",
    "region": "Southeast AR / Delta"
  },
  "lamar-ar": {
    "name": "Lamar",
    "state": "AR",
    "county": "Johnson",
    "lat": 35.4444,
    "lon": -93.3947,
    "wfo": "LZK",
    "hub": "clarksville-ar",
    "region": "AR River Valley"
  },
  "lavaca-ar": {
    "name": "Lavaca",
    "state": "AR",
    "county": "Sebastian",
    "lat": 35.3302,
    "lon": -94.1829,
    "wfo": "TSA",
    "hub": "van-buren-ar",
    "region": "AR River Valley"
  },
  "leachville-ar": {
    "name": "Leachville",
    "state": "AR",
    "county": "Mississippi",
    "lat": 35.9115,
    "lon": -90.255,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR / Delta"
  },
  "lepanto-ar": {
    "name": "Lepanto",
    "state": "AR",
    "county": "Poinsett",
    "lat": 35.6085,
    "lon": -90.333,
    "wfo": "MEG",
    "hub": "jonesboro-ar",
    "region": "Northeast AR"
  },
  "lewisville-ar": {
    "name": "Lewisville",
    "state": "AR",
    "county": "Lafayette",
    "lat": 33.3601,
    "lon": -93.584,
    "wfo": "SHV",
    "hub": "hope-ar",
    "region": "Southwest AR"
  },
  "lincoln-ar": {
    "name": "Lincoln",
    "state": "AR",
    "county": "Washington",
    "lat": 35.9488,
    "lon": -94.4175,
    "wfo": "TSA",
    "hub": "siloam-springs-ar",
    "region": "Northwest AR"
  },
  "little-flock-ar": {
    "name": "Little Flock",
    "state": "AR",
    "county": "Benton",
    "lat": 36.3833,
    "lon": -94.1373,
    "wfo": "TSA",
    "hub": "rogers-ar",
    "region": "Northwest AR"
  },
  "lockesburg-ar": {
    "name": "Lockesburg",
    "state": "AR",
    "county": "Sevier",
    "lat": 33.9729,
    "lon": -94.1796,
    "wfo": "SHV",
    "hub": "de-queen-ar",
    "region": "Southwest AR"
  },
  "london-ar": {
    "name": "London",
    "state": "AR",
    "county": "Pope",
    "lat": 35.3276,
    "lon": -93.2435,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "lonoke-ar": {
    "name": "Lonoke",
    "state": "AR",
    "county": "Lonoke",
    "lat": 34.7905,
    "lon": -91.9074,
    "wfo": "LZK",
    "hub": "cabot-ar",
    "region": "Central AR"
  },
  "lowell-ar": {
    "name": "Lowell",
    "state": "AR",
    "county": "Benton",
    "lat": 36.2559,
    "lon": -94.1534,
    "wfo": "TSA",
    "hub": "springdale-ar",
    "region": "Northwest AR"
  },
  "mammoth-spring-ar": {
    "name": "Mammoth Spring",
    "state": "AR",
    "county": "Fulton",
    "lat": 36.4924,
    "lon": -91.5411,
    "wfo": "LZK",
    "hub": "pocahontas-ar",
    "region": "North Central AR / Ozarks"
  },
  "manila-ar": {
    "name": "Manila",
    "state": "AR",
    "county": "Mississippi",
    "lat": 35.8844,
    "lon": -90.1656,
    "wfo": "MEG",
    "hub": "blytheville-ar",
    "region": "Northeast AR / Delta"
  },
  "mansfield-ar": {
    "name": "Mansfield",
    "state": "AR",
    "county": "Sebastian",
    "lat": 35.0639,
    "lon": -94.2343,
    "wfo": "TSA",
    "hub": "fort-smith-ar",
    "region": "AR River Valley"
  },
  "marianna-ar": {
    "name": "Marianna",
    "state": "AR",
    "county": "Lee",
    "lat": 34.7736,
    "lon": -90.7675,
    "wfo": "MEG",
    "hub": "forrest-city-ar",
    "region": "East AR / Delta"
  },
  "marion-ar": {
    "name": "Marion",
    "state": "AR",
    "county": "Crittenden",
    "lat": 35.2042,
    "lon": -90.2067,
    "wfo": "MEG",
    "hub": "west-memphis-ar",
    "region": "East AR / Delta"
  },
  "marked-tree-ar": {
    "name": "Marked Tree",
    "state": "AR",
    "county": "Poinsett",
    "lat": 35.5279,
    "lon": -90.4266,
    "wfo": "MEG",
    "hub": "jonesboro-ar",
    "region": "Northeast AR"
  },
  "marmaduke-ar": {
    "name": "Marmaduke",
    "state": "AR",
    "county": "Greene",
    "lat": 36.19,
    "lon": -90.3851,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR"
  },
  "marshall-ar": {
    "name": "Marshall",
    "state": "AR",
    "county": "Searcy",
    "lat": 35.9085,
    "lon": -92.6465,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North Central AR / Ozarks"
  },
  "marvell-ar": {
    "name": "Marvell",
    "state": "AR",
    "county": "Phillips",
    "lat": 34.5563,
    "lon": -90.9153,
    "wfo": "MEG",
    "hub": "helena-ar",
    "region": "East AR / Delta"
  },
  "maumelle-ar": {
    "name": "Maumelle",
    "state": "AR",
    "county": "Pulaski",
    "lat": 34.8523,
    "lon": -92.4,
    "wfo": "LZK",
    "hub": "little-rock-ar",
    "region": "Central AR"
  },
  "mayflower-ar": {
    "name": "Mayflower",
    "state": "AR",
    "county": "Faulkner",
    "lat": 34.9662,
    "lon": -92.4267,
    "wfo": "LZK",
    "hub": "conway-ar",
    "region": "Central AR"
  },
  "mccrory-ar": {
    "name": "McCrory",
    "state": "AR",
    "county": "Woodruff",
    "lat": 35.2573,
    "lon": -91.1973,
    "wfo": "LZK",
    "hub": "forrest-city-ar",
    "region": "East AR / Delta"
  },
  "mcgehee-ar": {
    "name": "McGehee",
    "state": "AR",
    "county": "Desha",
    "lat": 33.6278,
    "lon": -91.395,
    "wfo": "LZK",
    "hub": "monticello-ar",
    "region": "Southeast AR / Delta"
  },
  "mcrae-ar": {
    "name": "McRae",
    "state": "AR",
    "county": "White",
    "lat": 35.1136,
    "lon": -91.8262,
    "wfo": "LZK",
    "hub": "beebe-ar",
    "region": "Central AR"
  },
  "melbourne-ar": {
    "name": "Melbourne",
    "state": "AR",
    "county": "Izard",
    "lat": 36.064,
    "lon": -91.8815,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR / Ozarks"
  },
  "mineral-springs-ar": {
    "name": "Mineral Springs",
    "state": "AR",
    "county": "Howard",
    "lat": 33.8777,
    "lon": -93.9214,
    "wfo": "SHV",
    "hub": "hope-ar",
    "region": "Southwest AR"
  },
  "monette-ar": {
    "name": "Monette",
    "state": "AR",
    "county": "Craighead",
    "lat": 35.8932,
    "lon": -90.3441,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR"
  },
  "mount-ida-ar": {
    "name": "Mount Ida",
    "state": "AR",
    "county": "Montgomery",
    "lat": 34.5492,
    "lon": -93.6299,
    "wfo": "LZK",
    "hub": "hot-springs-ar",
    "region": "Ouachitas"
  },
  "mountain-view-ar": {
    "name": "Mountain View",
    "state": "AR",
    "county": "Stone",
    "lat": 35.8616,
    "lon": -92.1097,
    "wfo": "LZK",
    "hub": "heber-springs-ar",
    "region": "North Central AR / Ozarks"
  },
  "mountainburg-ar": {
    "name": "Mountainburg",
    "state": "AR",
    "county": "Crawford",
    "lat": 35.6496,
    "lon": -94.1624,
    "wfo": "TSA",
    "hub": "van-buren-ar",
    "region": "AR River Valley"
  },
  "mulberry-ar": {
    "name": "Mulberry",
    "state": "AR",
    "county": "Crawford",
    "lat": 35.5085,
    "lon": -94.0748,
    "wfo": "TSA",
    "hub": "van-buren-ar",
    "region": "AR River Valley"
  },
  "murfreesboro-ar": {
    "name": "Murfreesboro",
    "state": "AR",
    "county": "Pike",
    "lat": 34.0703,
    "lon": -93.6941,
    "wfo": "LZK",
    "hub": "hope-ar",
    "region": "Southwest AR / Ouachitas"
  },
  "nashville-ar": {
    "name": "Nashville",
    "state": "AR",
    "county": "Howard",
    "lat": 33.9419,
    "lon": -93.8517,
    "wfo": "SHV",
    "hub": "hope-ar",
    "region": "Southwest AR"
  },
  "newark-ar": {
    "name": "Newark",
    "state": "AR",
    "county": "Independence",
    "lat": 35.7076,
    "lon": -91.4434,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR"
  },
  "newport-ar": {
    "name": "Newport",
    "state": "AR",
    "county": "Jackson",
    "lat": 35.6238,
    "lon": -91.2317,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "Northeast AR"
  },
  "norphlet-ar": {
    "name": "Norphlet",
    "state": "AR",
    "county": "Union",
    "lat": 33.3199,
    "lon": -92.6621,
    "wfo": "SHV",
    "hub": "el-dorado-ar",
    "region": "South AR"
  },
  "ola-ar": {
    "name": "Ola",
    "state": "AR",
    "county": "Yell",
    "lat": 35.0314,
    "lon": -93.224,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "osceola-ar": {
    "name": "Osceola",
    "state": "AR",
    "county": "Mississippi",
    "lat": 35.6902,
    "lon": -89.9883,
    "wfo": "MEG",
    "hub": "blytheville-ar",
    "region": "Northeast AR / Delta"
  },
  "ozark-ar": {
    "name": "Ozark",
    "state": "AR",
    "county": "Franklin",
    "lat": 35.5019,
    "lon": -93.8484,
    "wfo": "TSA",
    "hub": "clarksville-ar",
    "region": "AR River Valley"
  },
  "pangburn-ar": {
    "name": "Pangburn",
    "state": "AR",
    "county": "White",
    "lat": 35.4261,
    "lon": -91.8394,
    "wfo": "LZK",
    "hub": "searcy-ar",
    "region": "Central AR"
  },
  "paris-ar": {
    "name": "Paris",
    "state": "AR",
    "county": "Logan",
    "lat": 35.2908,
    "lon": -93.7342,
    "wfo": "LZK",
    "hub": "clarksville-ar",
    "region": "AR River Valley"
  },
  "parkin-ar": {
    "name": "Parkin",
    "state": "AR",
    "county": "Cross",
    "lat": 35.2612,
    "lon": -90.5535,
    "wfo": "MEG",
    "hub": "forrest-city-ar",
    "region": "East AR / Delta"
  },
  "pea-ridge-ar": {
    "name": "Pea Ridge",
    "state": "AR",
    "county": "Benton",
    "lat": 36.4467,
    "lon": -94.1208,
    "wfo": "TSA",
    "hub": "rogers-ar",
    "region": "Northwest AR"
  },
  "perryville-ar": {
    "name": "Perryville",
    "state": "AR",
    "county": "Perry",
    "lat": 35.012,
    "lon": -92.8029,
    "wfo": "LZK",
    "hub": "morrilton-ar",
    "region": "Central AR"
  },
  "piggott-ar": {
    "name": "Piggott",
    "state": "AR",
    "county": "Clay",
    "lat": 36.3872,
    "lon": -90.1989,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR"
  },
  "portland-ar": {
    "name": "Portland",
    "state": "AR",
    "county": "Ashley",
    "lat": 33.2379,
    "lon": -91.5109,
    "wfo": "JAN",
    "hub": "crossett-ar",
    "region": "Southeast AR"
  },
  "pottsville-ar": {
    "name": "Pottsville",
    "state": "AR",
    "county": "Pope",
    "lat": 35.2306,
    "lon": -93.0608,
    "wfo": "LZK",
    "hub": "russellville-ar",
    "region": "AR River Valley"
  },
  "prairie-grove-ar": {
    "name": "Prairie Grove",
    "state": "AR",
    "county": "Washington",
    "lat": 35.9861,
    "lon": -94.3034,
    "wfo": "TSA",
    "hub": "fayetteville-ar",
    "region": "Northwest AR"
  },
  "prescott-ar": {
    "name": "Prescott",
    "state": "AR",
    "county": "Nevada",
    "lat": 33.8043,
    "lon": -93.3912,
    "wfo": "SHV",
    "hub": "hope-ar",
    "region": "Southwest AR"
  },
  "quitman-ar": {
    "name": "Quitman",
    "state": "AR",
    "county": "Cleburne",
    "lat": 35.3817,
    "lon": -92.2147,
    "wfo": "LZK",
    "hub": "heber-springs-ar",
    "region": "North Central AR"
  },
  "rector-ar": {
    "name": "Rector",
    "state": "AR",
    "county": "Clay",
    "lat": 36.2642,
    "lon": -90.2935,
    "wfo": "MEG",
    "hub": "paragould-ar",
    "region": "Northeast AR"
  },
  "redfield-ar": {
    "name": "Redfield",
    "state": "AR",
    "county": "Jefferson",
    "lat": 34.4393,
    "lon": -92.1885,
    "wfo": "LZK",
    "hub": "pine-bluff-ar",
    "region": "Southeast AR"
  },
  "rison-ar": {
    "name": "Rison",
    "state": "AR",
    "county": "Cleveland",
    "lat": 33.96,
    "lon": -92.1936,
    "wfo": "LZK",
    "hub": "pine-bluff-ar",
    "region": "South Central AR"
  },
  "rose-bud-ar": {
    "name": "Rose Bud",
    "state": "AR",
    "county": "White",
    "lat": 35.3212,
    "lon": -92.0765,
    "wfo": "LZK",
    "hub": "heber-springs-ar",
    "region": "Central AR"
  },
  "salem-ar": {
    "name": "Salem",
    "state": "AR",
    "county": "Fulton",
    "lat": 36.3704,
    "lon": -91.8217,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North Central AR / Ozarks"
  },
  "shannon-hills-ar": {
    "name": "Shannon Hills",
    "state": "AR",
    "county": "Saline",
    "lat": 34.6176,
    "lon": -92.4022,
    "wfo": "LZK",
    "hub": "little-rock-ar",
    "region": "Central AR"
  },
  "sheridan-ar": {
    "name": "Sheridan",
    "state": "AR",
    "county": "Grant",
    "lat": 34.3216,
    "lon": -92.4431,
    "wfo": "LZK",
    "hub": "benton-ar",
    "region": "Central AR"
  },
  "sherwood-ar": {
    "name": "Sherwood",
    "state": "AR",
    "county": "Pulaski",
    "lat": 34.852,
    "lon": -92.2045,
    "wfo": "LZK",
    "hub": "jacksonville-ar",
    "region": "Central AR"
  },
  "smackover-ar": {
    "name": "Smackover",
    "state": "AR",
    "county": "Ouachita",
    "lat": 33.3636,
    "lon": -92.7314,
    "wfo": "LZK",
    "hub": "el-dorado-ar",
    "region": "South AR"
  },
  "southside-ar": {
    "name": "Southside",
    "state": "AR",
    "county": "Independence",
    "lat": 35.7202,
    "lon": -91.6302,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "North Central AR"
  },
  "stamps-ar": {
    "name": "Stamps",
    "state": "AR",
    "county": "Lafayette",
    "lat": 33.355,
    "lon": -93.4979,
    "wfo": "SHV",
    "hub": "magnolia-ar",
    "region": "Southwest AR"
  },
  "star-city-ar": {
    "name": "Star City",
    "state": "AR",
    "county": "Lincoln",
    "lat": 33.9408,
    "lon": -91.84,
    "wfo": "LZK",
    "hub": "monticello-ar",
    "region": "Southeast AR"
  },
  "stephens-ar": {
    "name": "Stephens",
    "state": "AR",
    "county": "Ouachita",
    "lat": 33.4209,
    "lon": -93.0696,
    "wfo": "LZK",
    "hub": "magnolia-ar",
    "region": "South AR"
  },
  "strong-ar": {
    "name": "Strong",
    "state": "AR",
    "county": "Union",
    "lat": 33.1079,
    "lon": -92.3556,
    "wfo": "SHV",
    "hub": "el-dorado-ar",
    "region": "South AR"
  },
  "tontitown-ar": {
    "name": "Tontitown",
    "state": "AR",
    "county": "Washington",
    "lat": 36.1674,
    "lon": -94.2421,
    "wfo": "TSA",
    "hub": "springdale-ar",
    "region": "Northwest AR"
  },
  "trumann-ar": {
    "name": "Trumann",
    "state": "AR",
    "county": "Poinsett",
    "lat": 35.677,
    "lon": -90.5261,
    "wfo": "MEG",
    "hub": "jonesboro-ar",
    "region": "Northeast AR"
  },
  "tuckerman-ar": {
    "name": "Tuckerman",
    "state": "AR",
    "county": "Jackson",
    "lat": 35.7256,
    "lon": -91.2021,
    "wfo": "LZK",
    "hub": "batesville-ar",
    "region": "Northeast AR"
  },
  "vilonia-ar": {
    "name": "Vilonia",
    "state": "AR",
    "county": "Faulkner",
    "lat": 35.0787,
    "lon": -92.2154,
    "wfo": "LZK",
    "hub": "cabot-ar",
    "region": "Central AR"
  },
  "waldo-ar": {
    "name": "Waldo",
    "state": "AR",
    "county": "Columbia",
    "lat": 33.3519,
    "lon": -93.2954,
    "wfo": "SHV",
    "hub": "magnolia-ar",
    "region": "South AR"
  },
  "waldron-ar": {
    "name": "Waldron",
    "state": "AR",
    "county": "Scott",
    "lat": 34.9033,
    "lon": -94.0948,
    "wfo": "LZK",
    "hub": "mena-ar",
    "region": "West AR / Ouachitas"
  },
  "walnut-ridge-ar": {
    "name": "Walnut Ridge",
    "state": "AR",
    "county": "Lawrence",
    "lat": 36.0848,
    "lon": -90.9468,
    "wfo": "MEG",
    "hub": "pocahontas-ar",
    "region": "Northeast AR"
  },
  "ward-ar": {
    "name": "Ward",
    "state": "AR",
    "county": "Lonoke",
    "lat": 35.0138,
    "lon": -91.9577,
    "wfo": "LZK",
    "hub": "cabot-ar",
    "region": "Central AR"
  },
  "warren-ar": {
    "name": "Warren",
    "state": "AR",
    "county": "Bradley",
    "lat": 33.6118,
    "lon": -92.0677,
    "wfo": "LZK",
    "hub": "monticello-ar",
    "region": "Southeast AR"
  },
  "west-fork-ar": {
    "name": "West Fork",
    "state": "AR",
    "county": "Washington",
    "lat": 35.9349,
    "lon": -94.1811,
    "wfo": "TSA",
    "hub": "fayetteville-ar",
    "region": "Northwest AR"
  },
  "white-hall-ar": {
    "name": "White Hall",
    "state": "AR",
    "county": "Jefferson",
    "lat": 34.2752,
    "lon": -92.1006,
    "wfo": "LZK",
    "hub": "pine-bluff-ar",
    "region": "Southeast AR"
  },
  "wilmot-ar": {
    "name": "Wilmot",
    "state": "AR",
    "county": "Ashley",
    "lat": 33.057,
    "lon": -91.5779,
    "wfo": "JAN",
    "hub": "crossett-ar",
    "region": "Southeast AR"
  },
  "wynne-ar": {
    "name": "Wynne",
    "state": "AR",
    "county": "Cross",
    "lat": 35.2352,
    "lon": -90.7885,
    "wfo": "MEG",
    "hub": "forrest-city-ar",
    "region": "East AR / Delta"
  },
  "yellville-ar": {
    "name": "Yellville",
    "state": "AR",
    "county": "Marion",
    "lat": 36.2288,
    "lon": -92.6861,
    "wfo": "LZK",
    "hub": "mountain-home-ar",
    "region": "North AR / Ozarks"
  },
  "texarkana-tx": {
    "name": "Texarkana",
    "state": "TX",
    "county": "Bowie",
    "lat": 33.4251,
    "lon": -94.0477,
    "wfo": "SHV",
    "hub": "texarkana-ar",
    "region": "Border Ring (TX)"
  }
};
