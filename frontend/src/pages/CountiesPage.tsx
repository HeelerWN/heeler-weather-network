import { useMemo, useState } from 'react';
import { MapPin, Search, ShieldAlert } from 'lucide-react';
import type { ViewMode } from '../types';

export interface CountyDirectoryItem {
  name: string;
  slug: string;
  seat: string;
  region: string;
  wfo: string;
}

const REGION_ORDER = [
  'Central AR',
  'Northwest AR',
  'Northwest AR / Ozarks',
  'North AR / Ozarks',
  'North Central AR',
  'North Central AR / Ozarks',
  'Northeast AR',
  'Northeast AR / Delta',
  'AR River Valley',
  'Ouachitas',
  'West AR / Ouachitas',
  'East AR / Delta',
  'East AR / Grand Prairie',
  'Southwest AR',
  'Southwest AR / Ouachitas',
  'South Central AR',
  'South AR',
  'Southeast AR',
  'Southeast AR / Delta',
];

const AR_COUNTIES_LIST: CountyDirectoryItem[] = [
  { name: 'Arkansas', slug: 'arkansas-county-ar', seat: 'Stuttgart', region: 'East AR / Grand Prairie', wfo: 'NWS Little Rock' },
  { name: 'Ashley', slug: 'ashley-county-ar', seat: 'Crossett', region: 'Southeast AR', wfo: 'NWS Jackson' },
  { name: 'Baxter', slug: 'baxter-county-ar', seat: 'Mountain Home', region: 'North AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Benton', slug: 'benton-county-ar', seat: 'Bentonville', region: 'Northwest AR', wfo: 'NWS Tulsa' },
  { name: 'Boone', slug: 'boone-county-ar', seat: 'Harrison', region: 'North AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Bradley', slug: 'bradley-county-ar', seat: 'Warren', region: 'Southeast AR', wfo: 'NWS Little Rock' },
  { name: 'Calhoun', slug: 'calhoun-county-ar', seat: 'Hampton', region: 'South AR', wfo: 'NWS Little Rock' },
  { name: 'Carroll', slug: 'carroll-county-ar', seat: 'Berryville', region: 'Northwest AR / Ozarks', wfo: 'NWS Tulsa' },
  { name: 'Chicot', slug: 'chicot-county-ar', seat: 'Lake Village', region: 'Southeast AR / Delta', wfo: 'NWS Jackson' },
  { name: 'Clark', slug: 'clark-county-ar', seat: 'Arkadelphia', region: 'Southwest AR', wfo: 'NWS Little Rock' },
  { name: 'Clay', slug: 'clay-county-ar', seat: 'Piggott', region: 'Northeast AR', wfo: 'NWS Memphis' },
  { name: 'Cleburne', slug: 'cleburne-county-ar', seat: 'Heber Springs', region: 'North Central AR', wfo: 'NWS Little Rock' },
  { name: 'Cleveland', slug: 'cleveland-county-ar', seat: 'Rison', region: 'South Central AR', wfo: 'NWS Little Rock' },
  { name: 'Columbia', slug: 'columbia-county-ar', seat: 'Magnolia', region: 'South AR', wfo: 'NWS Shreveport' },
  { name: 'Conway', slug: 'conway-county-ar', seat: 'Morrilton', region: 'AR River Valley', wfo: 'NWS Little Rock' },
  { name: 'Craighead', slug: 'craighead-county-ar', seat: 'Jonesboro', region: 'Northeast AR', wfo: 'NWS Memphis' },
  { name: 'Crawford', slug: 'crawford-county-ar', seat: 'Van Buren', region: 'AR River Valley', wfo: 'NWS Tulsa' },
  { name: 'Crittenden', slug: 'crittenden-county-ar', seat: 'West Memphis', region: 'East AR / Delta', wfo: 'NWS Memphis' },
  { name: 'Cross', slug: 'cross-county-ar', seat: 'Wynne', region: 'East AR / Delta', wfo: 'NWS Memphis' },
  { name: 'Dallas', slug: 'dallas-county-ar', seat: 'Fordyce', region: 'South Central AR', wfo: 'NWS Little Rock' },
  { name: 'Desha', slug: 'desha-county-ar', seat: 'McGehee', region: 'Southeast AR / Delta', wfo: 'NWS Little Rock' },
  { name: 'Drew', slug: 'drew-county-ar', seat: 'Monticello', region: 'Southeast AR', wfo: 'NWS Little Rock' },
  { name: 'Faulkner', slug: 'faulkner-county-ar', seat: 'Conway', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Franklin', slug: 'franklin-county-ar', seat: 'Ozark', region: 'AR River Valley', wfo: 'NWS Tulsa' },
  { name: 'Fulton', slug: 'fulton-county-ar', seat: 'Salem', region: 'North Central AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Garland', slug: 'garland-county-ar', seat: 'Hot Springs', region: 'Ouachitas', wfo: 'NWS Little Rock' },
  { name: 'Grant', slug: 'grant-county-ar', seat: 'Sheridan', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Greene', slug: 'greene-county-ar', seat: 'Paragould', region: 'Northeast AR', wfo: 'NWS Memphis' },
  { name: 'Hempstead', slug: 'hempstead-county-ar', seat: 'Hope', region: 'Southwest AR', wfo: 'NWS Shreveport' },
  { name: 'Hot Spring', slug: 'hot-spring-county-ar', seat: 'Malvern', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Howard', slug: 'howard-county-ar', seat: 'Nashville', region: 'Southwest AR', wfo: 'NWS Shreveport' },
  { name: 'Independence', slug: 'independence-county-ar', seat: 'Batesville', region: 'North Central AR', wfo: 'NWS Little Rock' },
  { name: 'Izard', slug: 'izard-county-ar', seat: 'Melbourne', region: 'North Central AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Jackson', slug: 'jackson-county-ar', seat: 'Newport', region: 'Northeast AR', wfo: 'NWS Little Rock' },
  { name: 'Jefferson', slug: 'jefferson-county-ar', seat: 'Pine Bluff', region: 'Southeast AR', wfo: 'NWS Little Rock' },
  { name: 'Johnson', slug: 'johnson-county-ar', seat: 'Clarksville', region: 'AR River Valley', wfo: 'NWS Little Rock' },
  { name: 'Lafayette', slug: 'lafayette-county-ar', seat: 'Lewisville', region: 'Southwest AR', wfo: 'NWS Shreveport' },
  { name: 'Lawrence', slug: 'lawrence-county-ar', seat: 'Walnut Ridge', region: 'Northeast AR', wfo: 'NWS Memphis' },
  { name: 'Lee', slug: 'lee-county-ar', seat: 'Marianna', region: 'East AR / Delta', wfo: 'NWS Memphis' },
  { name: 'Lincoln', slug: 'lincoln-county-ar', seat: 'Star City', region: 'Southeast AR', wfo: 'NWS Little Rock' },
  { name: 'Little River', slug: 'little-river-county-ar', seat: 'Ashdown', region: 'Southwest AR', wfo: 'NWS Shreveport' },
  { name: 'Logan', slug: 'logan-county-ar', seat: 'Booneville', region: 'AR River Valley', wfo: 'NWS Little Rock' },
  { name: 'Lonoke', slug: 'lonoke-county-ar', seat: 'Cabot', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Madison', slug: 'madison-county-ar', seat: 'Huntsville', region: 'Northwest AR / Ozarks', wfo: 'NWS Tulsa' },
  { name: 'Marion', slug: 'marion-county-ar', seat: 'Yellville', region: 'North AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Miller', slug: 'miller-county-ar', seat: 'Texarkana', region: 'Southwest AR', wfo: 'NWS Shreveport' },
  { name: 'Mississippi', slug: 'mississippi-county-ar', seat: 'Blytheville', region: 'Northeast AR / Delta', wfo: 'NWS Memphis' },
  { name: 'Monroe', slug: 'monroe-county-ar', seat: 'Brinkley', region: 'East AR / Delta', wfo: 'NWS Little Rock' },
  { name: 'Montgomery', slug: 'montgomery-county-ar', seat: 'Mount Ida', region: 'Ouachitas', wfo: 'NWS Little Rock' },
  { name: 'Nevada', slug: 'nevada-county-ar', seat: 'Prescott', region: 'Southwest AR', wfo: 'NWS Shreveport' },
  { name: 'Newton', slug: 'newton-county-ar', seat: 'Jasper', region: 'North AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Ouachita', slug: 'ouachita-county-ar', seat: 'Camden', region: 'South AR', wfo: 'NWS Little Rock' },
  { name: 'Perry', slug: 'perry-county-ar', seat: 'Perryville', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Phillips', slug: 'phillips-county-ar', seat: 'Helena-West Helena', region: 'East AR / Delta', wfo: 'NWS Memphis' },
  { name: 'Pike', slug: 'pike-county-ar', seat: 'Murfreesboro', region: 'Southwest AR / Ouachitas', wfo: 'NWS Little Rock' },
  { name: 'Poinsett', slug: 'poinsett-county-ar', seat: 'Harrisburg', region: 'Northeast AR', wfo: 'NWS Memphis' },
  { name: 'Polk', slug: 'polk-county-ar', seat: 'Mena', region: 'West AR / Ouachitas', wfo: 'NWS Little Rock' },
  { name: 'Pope', slug: 'pope-county-ar', seat: 'Russellville', region: 'AR River Valley', wfo: 'NWS Little Rock' },
  { name: 'Prairie', slug: 'prairie-county-ar', seat: 'Des Arc', region: 'East AR / Grand Prairie', wfo: 'NWS Little Rock' },
  { name: 'Pulaski', slug: 'pulaski-county-ar', seat: 'Little Rock', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Randolph', slug: 'randolph-county-ar', seat: 'Pocahontas', region: 'Northeast AR', wfo: 'NWS Memphis' },
  { name: 'Saline', slug: 'saline-county-ar', seat: 'Benton', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Scott', slug: 'scott-county-ar', seat: 'Waldron', region: 'West AR / Ouachitas', wfo: 'NWS Little Rock' },
  { name: 'Searcy', slug: 'searcy-county-ar', seat: 'Marshall', region: 'North Central AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Sebastian', slug: 'sebastian-county-ar', seat: 'Fort Smith', region: 'AR River Valley', wfo: 'NWS Tulsa' },
  { name: 'Sevier', slug: 'sevier-county-ar', seat: 'De Queen', region: 'Southwest AR', wfo: 'NWS Shreveport' },
  { name: 'Sharp', slug: 'sharp-county-ar', seat: 'Ash Flat', region: 'North Central AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'St. Francis', slug: 'st-francis-county-ar', seat: 'Forrest City', region: 'East AR / Delta', wfo: 'NWS Memphis' },
  { name: 'Stone', slug: 'stone-county-ar', seat: 'Mountain View', region: 'North Central AR / Ozarks', wfo: 'NWS Little Rock' },
  { name: 'Union', slug: 'union-county-ar', seat: 'El Dorado', region: 'South AR', wfo: 'NWS Shreveport' },
  { name: 'Van Buren', slug: 'van-buren-county-ar', seat: 'Clinton', region: 'North Central AR', wfo: 'NWS Little Rock' },
  { name: 'Washington', slug: 'washington-county-ar', seat: 'Fayetteville', region: 'Northwest AR', wfo: 'NWS Tulsa' },
  { name: 'White', slug: 'white-county-ar', seat: 'Searcy', region: 'Central AR', wfo: 'NWS Little Rock' },
  { name: 'Woodruff', slug: 'woodruff-county-ar', seat: 'Augusta', region: 'East AR / Delta', wfo: 'NWS Little Rock' },
  { name: 'Yell', slug: 'yell-county-ar', seat: 'Dardanelle', region: 'AR River Valley', wfo: 'NWS Little Rock' },
];

interface Props {
  viewMode: ViewMode;
  onSelectCounty: (countySlug: string) => void;
}

export function CountiesPage({ viewMode, onSelectCounty }: Props) {
  const [query, setQuery] = useState('');

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const filtered = q
      ? AR_COUNTIES_LIST.filter(
          (c) =>
            c.name.toLowerCase().includes(q) ||
            c.seat.toLowerCase().includes(q) ||
            c.region.toLowerCase().includes(q)
        )
      : AR_COUNTIES_LIST;

    const map = new Map<string, CountyDirectoryItem[]>();
    for (const item of filtered) {
      const arr = map.get(item.region) ?? [];
      arr.push(item);
      map.set(item.region, arr);
    }
    return Array.from(map.entries()).sort((a, b) => {
      const ia = REGION_ORDER.indexOf(a[0]);
      const ib = REGION_ORDER.indexOf(b[0]);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }, [query]);

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-5 shadow-sm">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1.5 max-w-2xl">
            <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wider bg-sky-500/15 text-sky-700 dark:text-sky-300 border border-sky-500/30">
              <MapPin className="w-3.5 h-3.5" />
              Statewide Coverage · All 75 Counties
            </div>
            <h1 className="font-editorial text-xl sm:text-2xl font-bold text-slate-900 dark:text-white">
              All 75 Arkansas Counties — Live Weather, Radar &amp; Free Alerts
            </h1>
            <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300">
              Choose any Arkansas county below for live 10-model + 7-AI forecasts, barometric pressure, 2048px
              NEXRAD dual radar, GOES-19 satellite, and free county lock-screen tornado &amp; storm alerts.
            </p>
          </div>
          <div className="relative w-full sm:w-64">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter county or city..."
              aria-label="Filter Arkansas counties"
              className="w-full pl-9 pr-3 py-2 rounded-xl text-sm border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950/70 text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-sky-500/50"
            />
          </div>
        </div>
      </div>

      {grouped.length === 0 ? (
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 text-center text-sm text-slate-500 dark:text-slate-400">
          No Arkansas counties matched &ldquo;{query}&rdquo;.
        </div>
      ) : (
        <div className="space-y-4">
          {grouped.map(([region, items]) => (
            <section
              key={region}
              className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-4 shadow-sm"
            >
              <h2 className="text-sm font-bold text-slate-900 dark:text-white mb-3 flex items-center justify-between">
                <span>{region}</span>
                <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
                  {items.length} {items.length === 1 ? 'county' : 'counties'}
                </span>
              </h2>
              <div
                className={`grid ${
                  viewMode === 'phone'
                    ? 'grid-cols-1'
                    : viewMode === 'tablet'
                    ? 'grid-cols-2'
                    : 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-4'
                } gap-2.5`}
              >
                {items.map((c) => (
                  <a
                    key={c.slug}
                    href={`/county/${c.slug}`}
                    onClick={(e) => {
                      if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey && e.button === 0) {
                        e.preventDefault();
                        onSelectCounty(c.slug);
                      }
                    }}
                    className="group rounded-xl border border-slate-200/80 dark:border-slate-800 hover:border-sky-500/60 bg-slate-50/70 dark:bg-slate-950/50 hover:bg-sky-500/10 p-3 transition block"
                  >
                    <div className="font-semibold text-sm text-slate-900 dark:text-white group-hover:text-sky-600 dark:group-hover:text-sky-300">
                      {c.name} County, AR
                    </div>
                    <div className="text-[11px] text-slate-500 dark:text-slate-400 mt-0.5">
                      {c.seat} · {c.wfo}
                    </div>
                  </a>
                ))}
              </div>
            </section>
          ))}
        </div>
      )}

      <div className="rounded-2xl border border-sky-500/25 bg-sky-500/5 p-4 flex items-start gap-3 text-xs text-slate-600 dark:text-slate-300">
        <ShieldAlert className="w-4 h-4 text-sky-500 shrink-0 mt-0.5" />
        <span>
          Every Arkansas county page includes live 5-minute surface observations (160+ FAA, ARDOT &amp; QC&apos;d stations),
          official NOAA National Weather Service storm polygons, and 100% free zero-tracker county alerts.
        </span>
      </div>
    </div>
  );
}
