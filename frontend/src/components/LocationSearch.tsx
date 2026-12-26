import { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, LocateFixed, MapPin, Search, Star, X } from 'lucide-react';
import type { ArPlaceEntry } from '../data/arkansasPlaces';

const PLACE_COUNT_DISPLAY = 3605;
const QUICK_AR_HUBS: ArPlaceEntry[] = [
  { name: 'Beebe', state: 'AR', county: 'White', zip: '72012', lat: 35.0726, lon: -91.8899, tier: 1, hubId: 'beebe-ar' },
  { name: 'Little Rock', state: 'AR', county: 'Pulaski', zip: '72201', lat: 34.7465, lon: -92.2896, tier: 1, hubId: 'little-rock-ar' },
  { name: 'Fayetteville', state: 'AR', county: 'Washington', zip: '72701', lat: 36.0626, lon: -94.1574, tier: 1, hubId: 'fayetteville-ar' },
  { name: 'Fort Smith', state: 'AR', county: 'Sebastian', zip: '72901', lat: 35.3859, lon: -94.3985, tier: 1, hubId: 'fort-smith-ar' },
  { name: 'Jonesboro', state: 'AR', county: 'Craighead', zip: '72401', lat: 35.8423, lon: -90.7043, tier: 1, hubId: 'jonesboro-ar' },
  { name: 'Conway', state: 'AR', county: 'Faulkner', zip: '72032', lat: 35.0887, lon: -92.4421, tier: 1, hubId: 'conway-ar' },
  { name: 'Bentonville', state: 'AR', county: 'Benton', zip: '72712', lat: 36.3729, lon: -94.2088, tier: 1, hubId: 'bentonville-ar' },
  { name: 'Hot Springs', state: 'AR', county: 'Garland', zip: '71901', lat: 34.5037, lon: -93.0552, tier: 1, hubId: 'hot-springs-ar' },
  { name: 'Pine Bluff', state: 'AR', county: 'Jefferson', zip: '71601', lat: 34.2284, lon: -92.0032, tier: 1, hubId: 'pine-bluff-ar' },
  { name: 'Texarkana', state: 'AR', county: 'Miller', zip: '71854', lat: 33.4418, lon: -94.0377, tier: 1, hubId: 'texarkana-ar' },
  { name: 'El Dorado', state: 'AR', county: 'Union', zip: '71730', lat: 33.2076, lon: -92.6663, tier: 1, hubId: 'el-dorado-ar' },
  { name: 'Harrison', state: 'AR', county: 'Boone', zip: '72601', lat: 36.2298, lon: -93.1077, tier: 1, hubId: 'harrison-ar' },
  { name: 'Russellville', state: 'AR', county: 'Pope', zip: '72801', lat: 35.2784, lon: -93.1338, tier: 1, hubId: 'russellville-ar' },
  { name: 'Searcy', state: 'AR', county: 'White', zip: '72143', lat: 35.2506, lon: -91.7363, tier: 1, hubId: 'searcy-ar' },
];

const FAV_STORAGE_KEY = 'heeler_favorite_places_v1';
const DOMAIN_BOUNDS = { minLat: 31.80, maxLat: 37.80, minLon: -96.40, maxLon: -88.20 };

interface FavoritePlace {
  key: string;
  name: string;
  state: string;
  county: string;
  lat: number;
  lon: number;
  hubId?: string;
}

interface Props {
  activeLabel: string;
  activeLat?: number;
  activeLon?: number;
  activeName?: string;
  activeState?: string;
  activeCounty?: string;
  activeHubId?: string;
  hasSavedLocation?: boolean;
  isPhone: boolean;
  onSelectHub: (hubId: string) => void;
  onSelectCoords: (lat: number, lon: number, label?: string, county?: string, state?: string) => void;
  onClearSavedLocation?: () => void;
}

export function LocationSearch({
  activeLabel,
  activeLat,
  activeLon,
  activeName,
  activeState,
  activeCounty,
  activeHubId,
  hasSavedLocation,
  isPhone,
  onSelectHub,
  onSelectCoords,
  onClearSavedLocation,
}: Props) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [places, setPlaces] = useState<ArPlaceEntry[]>(QUICK_AR_HUBS);
  const [placeCount, setPlaceCount] = useState<number>(PLACE_COUNT_DISPLAY);
  const [geoBusy, setGeoBusy] = useState(false);
  const [geoMsg, setGeoMsg] = useState<string | null>(null);
  const [favorites, setFavorites] = useState<FavoritePlace[]>(() => {
    try {
      const raw = localStorage.getItem(FAV_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch {
      // ignore storage errors
    }
    return [];
  });

  const wrapperRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(FAV_STORAGE_KEY, JSON.stringify(favorites));
    } catch {
      // ignore
    }
  }, [favorites]);

  useEffect(() => {
    const onOutside = (e: MouseEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', onOutside);
    return () => document.removeEventListener('mousedown', onOutside);
  }, []);

  useEffect(() => {
    if (open) {
      window.setTimeout(() => inputRef.current?.focus(), 20);
      if (places.length <= QUICK_AR_HUBS.length) {
        import('../data/arkansasPlaces')
          .then((mod) => {
            setPlaces(mod.ARKANSAS_PLACES);
            setPlaceCount(mod.ARKANSAS_PLACE_COUNT);
          })
          .catch(() => {});
      }
    } else {
      setQuery('');
    }
  }, [open, places.length]);

  const activeFavKey =
    activeName && activeState
      ? `${activeName.toLowerCase()}|${activeState.toLowerCase()}|${(activeCounty || '').toLowerCase()}`
      : '';
  const isCurrentFavorite = Boolean(
    activeFavKey &&
      favorites.some(
        (f) => f.key === activeFavKey || f.key === `${activeName?.toLowerCase()}|${activeState?.toLowerCase()}`
      )
  );

  const toggleCurrentFavorite = (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!activeFavKey || activeLat == null || activeLon == null || !activeName || !activeState) return;
    const legacyKey = `${activeName.toLowerCase()}|${activeState.toLowerCase()}`;
    setFavorites((prev) => {
      if (prev.some((f) => f.key === activeFavKey || f.key === legacyKey)) {
        return prev.filter((f) => f.key !== activeFavKey && f.key !== legacyKey);
      }
      return [
        {
          key: activeFavKey,
          name: activeName,
          state: activeState,
          county: activeCounty || '',
          lat: activeLat,
          lon: activeLon,
          hubId: activeHubId,
        },
        ...prev,
      ].slice(0, 8);
    });
  };

  const togglePlaceFavorite = (p: ArPlaceEntry, e: React.MouseEvent) => {
    e.stopPropagation();
    const key = `${p.name.toLowerCase()}|${p.state.toLowerCase()}|${p.county.toLowerCase()}`;
    setFavorites((prev) => {
      if (prev.some((f) => f.key === key || f.key === `${p.name.toLowerCase()}|${p.state.toLowerCase()}`)) {
        return prev.filter((f) => f.key !== key && f.key !== `${p.name.toLowerCase()}|${p.state.toLowerCase()}`);
      }
      return [
        {
          key,
          name: p.name,
          state: p.state,
          county: p.county,
          lat: p.lat,
          lon: p.lon,
          hubId: p.hubId,
        },
        ...prev,
      ].slice(0, 8);
    });
  };

  const results = useMemo(() => {
    const rawQ = query.trim().toLowerCase();
    const q = rawQ.replace(/\s+(?:county|co\.?|parish)$/i, '').trim() || rawQ;
    if (!q) {
      // Show Arkansas primary hubs + key towns by default
      return places.slice(0, 24);
    }
    const isZipPrefix = /^\d{2,5}$/.test(q);
    const scored: Array<{ place: ArPlaceEntry; rank: number }> = [];
    for (let i = 0; i < places.length; i++) {
      const p = places[i];
      if (isZipPrefix) {
        if (p.zip.startsWith(q)) {
          scored.push({ place: p, rank: (p.zip === q ? 0 : 10) + p.tier });
        }
        continue;
      }
      const nLower = p.name.toLowerCase();
      const cLower = p.county.toLowerCase();
      const fullLower = `${nLower}, ${p.state.toLowerCase()}`;
      if (nLower === q || fullLower === q) {
        scored.push({ place: p, rank: p.tier });
      } else if (nLower.startsWith(q)) {
        scored.push({ place: p, rank: 10 + p.tier });
      } else if (nLower.includes(` ${q}`) || nLower.includes(`-${q}`)) {
        scored.push({ place: p, rank: 20 + p.tier });
      } else if (nLower.includes(q) || fullLower.includes(q)) {
        scored.push({ place: p, rank: 30 + p.tier });
      } else if (cLower.startsWith(q)) {
        scored.push({ place: p, rank: 40 + p.tier });
      } else if (cLower.includes(q) || p.zip.startsWith(q)) {
        scored.push({ place: p, rank: 50 + p.tier });
      }
    }
    scored.sort((a, b) => a.rank - b.rank || a.place.name.localeCompare(b.place.name));
    return scored.slice(0, 30).map((s) => s.place);
  }, [query, places]);

  const choosePlace = (p: { lat: number; lon: number; name?: string; county?: string; state?: string; hubId?: string }) => {
    setOpen(false);
    setGeoMsg(null);
    if (p.hubId) {
      onSelectHub(p.hubId);
    } else {
      onSelectCoords(p.lat, p.lon, p.name, p.county, p.state);
    }
  };

  const handleUseMyLocation = () => {
    if (!navigator.geolocation) {
      setGeoMsg('Geolocation is not supported in this browser.');
      return;
    }
    setGeoBusy(true);
    setGeoMsg(null);
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        setGeoBusy(false);
        const { latitude, longitude } = pos.coords;
        if (
          latitude >= DOMAIN_BOUNDS.minLat &&
          latitude <= DOMAIN_BOUNDS.maxLat &&
          longitude >= DOMAIN_BOUNDS.minLon &&
          longitude <= DOMAIN_BOUNDS.maxLon
        ) {
          setOpen(false);
          onSelectCoords(latitude, longitude);
        } else {
          setGeoMsg('Your GPS location is outside the Arkansas forecast coverage area.');
          setOpen(true);
        }
      },
      (err) => {
        setGeoBusy(false);
        setGeoMsg(
          err.code === err.PERMISSION_DENIED
            ? 'Location permission denied — search any AR town or ZIP instead.'
            : 'Unable to determine location — search any AR town or ZIP.'
        );
        setOpen(true);
      },
      { enableHighAccuracy: false, timeout: 8000, maximumAge: 300_000 }
    );
  };

  return (
    <div ref={wrapperRef} className="relative flex items-center gap-1.5">
      {/* Main Location Search Trigger */}
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-label="Search Arkansas town, county, or ZIP code"
        className={`flex items-center gap-1.5 rounded-xl border border-[#ddd6c8] dark:border-[#343841] bg-[#f3efe6] dark:bg-[#22252b] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] transition cursor-pointer ${
          isPhone ? 'px-2 py-1 text-[11px] max-w-[195px]' : 'px-2.5 py-1.5 text-xs max-w-[260px]'
        }`}
      >
        <MapPin className="w-3.5 h-3.5 text-[#2c6e91] dark:text-[#82b8d9] shrink-0" />
        <span className="font-semibold text-[#1f1d1a] dark:text-[#f2efe8] truncate">
          {activeLabel}
        </span>
        <span
          role="button"
          tabIndex={0}
          onClick={toggleCurrentFavorite}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') toggleCurrentFavorite(e as unknown as React.MouseEvent);
          }}
          title={isCurrentFavorite ? 'Remove from Favorite Towns' : 'Pin to Favorite Towns'}
          aria-label={isCurrentFavorite ? 'Remove from favorite towns' : 'Pin to favorite towns'}
          className="p-0.5 rounded hover:bg-black/10 dark:hover:bg-white/10 shrink-0"
        >
          <Star
            className={`w-3.5 h-3.5 ${
              isCurrentFavorite
                ? 'fill-amber-400 text-amber-400'
                : 'text-[#8c8477] dark:text-[#7c7870]'
            }`}
          />
        </span>
        <ChevronDown className="w-3.5 h-3.5 text-[#787166] dark:text-[#98938a] shrink-0" />
      </button>

      {/* One-Click "Use My Location" GPS Button */}
      <button
        type="button"
        onClick={handleUseMyLocation}
        disabled={geoBusy}
        title="Use my current GPS location (Arkansas & border coverage)"
        aria-label="Use my location"
        className={`inline-flex items-center gap-1 rounded-xl border border-[#ddd6c8] dark:border-[#343841] bg-[#f3efe6] dark:bg-[#22252b] hover:border-[#2c6e91] dark:hover:border-[#82b8d9] text-[#2c2925] dark:text-[#e6e2da] font-semibold transition cursor-pointer disabled:opacity-50 ${
          isPhone ? 'p-1.5' : 'px-2.5 py-1.5 text-xs'
        }`}
      >
        <LocateFixed className={`w-3.5 h-3.5 text-[#2c6e91] dark:text-[#82b8d9] ${geoBusy ? 'animate-spin' : ''}`} />
        {!isPhone && <span>Locate</span>}
      </button>

      {/* Search & Favorites Popover */}
      {open && (
        <div
          className={`absolute top-full mt-2 rounded-2xl border border-[#ddd6c8] dark:border-[#343841] bg-white dark:bg-[#1c1e22] shadow-2xl z-[1100] overflow-hidden ${
            isPhone ? 'left-0 w-[min(360px,calc(100vw-2rem))]' : 'right-0 w-[310px] sm:w-[340px]'
          }`}
        >
          <div className="p-2.5 border-b border-[#ece6da] dark:border-[#2b2e35]">
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-xl bg-[#f6f3ec] dark:bg-[#141517] border border-[#ddd6c8] dark:border-[#343841] focus-within:border-[#2c6e91] dark:focus-within:border-[#82b8d9]">
              <Search className="w-3.5 h-3.5 text-[#787166] dark:text-[#8f8a82] shrink-0" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && results.length > 0) {
                    choosePlace(results[0]);
                  } else if (e.key === 'Escape') {
                    setOpen(false);
                  }
                }}
                placeholder={`Search all ${placeCount.toLocaleString()} AR cities, towns & ZIPs...`}
                className="w-full bg-transparent text-xs text-[#1f1d1a] dark:text-[#f5f2eb] placeholder-[#8c8477] dark:placeholder-[#7d7971] focus:outline-none"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery('')}
                  className="text-[#787166] hover:text-[#1f1d1a] dark:hover:text-white cursor-pointer"
                  aria-label="Clear search"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
            {geoMsg && (
              <p className="mt-1.5 text-[11px] text-amber-700 dark:text-amber-300 px-1">{geoMsg}</p>
            )}
            {hasSavedLocation && onClearSavedLocation && (
              <div className="mt-2 flex items-center justify-between gap-2 px-1.5 py-1 rounded-lg bg-[#f3efe6] dark:bg-[#141517] border border-[#e2dcd0] dark:border-[#2b2e35] text-[10.5px]">
                <span className="text-[#5e584e] dark:text-[#b4afa5] truncate">
                  Saved on this device: <strong className="text-[#1f1d1a] dark:text-[#f2efe8]">{activeName || activeLabel}</strong>
                </span>
                <button
                  type="button"
                  onClick={() => {
                    onClearSavedLocation();
                    setOpen(false);
                  }}
                  className="text-[#2c6e91] dark:text-[#82b8d9] font-semibold hover:underline shrink-0 cursor-pointer"
                >
                  Auto-detect
                </button>
              </div>
            )}
          </div>

          <div className="max-h-[340px] overflow-y-auto divide-y divide-[#ece6da] dark:divide-[#262930]">
            {/* Saved Favorites */}
            {favorites.length > 0 && !query.trim() && (
              <div className="p-2">
                <p className="px-2 pb-1 text-[10px] font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400">
                  Saved Favorites
                </p>
                <div className="space-y-0.5">
                  {favorites.map((fav) => (
                    <div
                      key={fav.key}
                      className="flex items-center justify-between gap-1 rounded-lg hover:bg-[#f3efe6] dark:hover:bg-[#25282e] px-2 py-1.5"
                    >
                      <button
                        type="button"
                        onClick={() => choosePlace(fav)}
                        className="flex-1 text-left text-xs font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] cursor-pointer truncate"
                      >
                        {fav.name}, {fav.state}
                        {fav.county && (
                          <span className="font-normal text-[#787166] dark:text-[#8f8a82]">
                            {' '}
                            · {fav.county} {fav.state.toUpperCase() === 'LA' ? 'Parish' : 'Co.'}
                          </span>
                        )}
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          setFavorites((prev) => prev.filter((f) => f.key !== fav.key));
                        }}
                        title="Remove favorite"
                        className="p-1 text-amber-400 hover:text-rose-400 cursor-pointer"
                      >
                        <Star className="w-3.5 h-3.5 fill-amber-400" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Offline Arkansas Town & ZIP Matches */}
            <div className="p-2">
              <p className="px-2 pb-1 text-[10px] font-bold uppercase tracking-wider text-[#787166] dark:text-[#8f8a82]">
                {query.trim()
                  ? `Matches (${results.length})`
                  : `All ${placeCount.toLocaleString()} Arkansas Cities, Towns & Communities + ZIPs`}
              </p>
              {results.length === 0 ? (
                <p className="px-2 py-3 text-xs text-[#787166] dark:text-[#8f8a82]">
                  No town or ZIP matched &ldquo;{query}&rdquo;. You can also tap or click anywhere on the radar map for an exact point forecast.
                </p>
              ) : (
                <div className="space-y-0.5">
                  {results.map((p) => {
                    const key = `${p.name.toLowerCase()}|${p.state.toLowerCase()}|${p.county.toLowerCase()}`;
                    const starred = favorites.some(
                      (f) => f.key === key || f.key === `${p.name.toLowerCase()}|${p.state.toLowerCase()}`
                    );
                    return (
                      <div
                        key={`${p.name}-${p.state}-${p.county}-${p.lat}-${p.lon}`}
                        className="flex items-center justify-between gap-1 rounded-lg hover:bg-[#f3efe6] dark:hover:bg-[#25282e] px-2 py-1.5"
                      >
                        <button
                          type="button"
                          onClick={() => choosePlace(p)}
                          className="flex-1 text-left cursor-pointer min-w-0"
                        >
                          <div className="flex items-center justify-between gap-2 text-xs">
                            <span className="font-semibold text-[#1f1d1a] dark:text-[#f5f2eb] truncate">
                              {p.name}, {p.state}
                            </span>
                            <span className="font-mono text-[10.5px] text-[#787166] dark:text-[#8f8a82] shrink-0">
                              {p.zip}
                            </span>
                          </div>
                          <p className="text-[10.5px] text-[#787166] dark:text-[#8f8a82] truncate">
                            {p.county} {p.state.toUpperCase() === 'LA' ? 'Parish' : 'County'}
                            {p.hubId ? ' · Primary Hub' : ''}
                            {results.some((o) => o !== p && o.name === p.name && o.state === p.state && o.county === p.county)
                              ? ` · ${p.lat.toFixed(2)}°N, ${Math.abs(p.lon).toFixed(2)}°W`
                              : ''}
                          </p>
                        </button>
                        <button
                          type="button"
                          onClick={(e) => togglePlaceFavorite(p, e)}
                          title={starred ? 'Remove from favorites' : 'Pin to favorites'}
                          className="p-1 text-[#8c8477] hover:text-amber-400 cursor-pointer shrink-0"
                        >
                          <Star
                            className={`w-3.5 h-3.5 ${
                              starred ? 'fill-amber-400 text-amber-400' : ''
                            }`}
                          />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
