// Global Christmas Eve Santa Flight Route (100% open-data, year-agnostic UTC offsets from Dec 24 08:20 UTC).
// Automatically runs every single year from Dec 23–26 with zero API keys or external tracking.
export interface SantaStop {
  city: string;
  region: string;
  lat: number;
  lon: number;
  /** Seconds after Dec 24 08:20:00 UTC (2:20 AM CST) */
  arr: number;
  dep: number;
  presents: number;
}

// Tuple: [city, region, lat, lon, arrSec, depSec, presents]
type RawSantaTuple = [string, string, number, number, number, number, number];

const RAW_SANTA_STOPS: RawSantaTuple[] = [
  ["Santa's Village", "North Pole", 84.6, 168.0, 0, 0, 0],
  ["Provideniya", "Russia", 64.4362, -173.2333, 540, 600, 40581],
  ["Bikini Atoll", "Marshall Islands", 11.6261, 165.5453, 1620, 1680, 2723027],
  ["Atafu", "Tokelau", -8.5554, -172.4725, 2280, 2340, 4362633],
  ["Auckland", "New Zealand", -36.8474, 174.7657, 2880, 2940, 17684001],
  ["McMurdo Station", "Antarctica", -77.8419, 166.6863, 4380, 4440, 34851778],
  ["Honiara", "Solomon Islands", -9.4268, 159.9487, 5940, 6000, 36877423],
  ["Urup", "Kuril Islands", 45.8997, 149.9821, 7020, 7080, 37086121],
  ["Birobidzhan", "Russia", 48.7833, 132.9333, 8460, 8520, 39940363],
  ["Saipan", "Northern Mariana Islands", 15.2081, 145.751, 9600, 9660, 49344751],
  ["Lae", "Papua New Guinea", -6.7237, 146.9909, 10260, 10320, 52298607],
  ["Mackay", "Australia", -21.1434, 149.1868, 10920, 10980, 68355555],
  ["Sydney", "Australia", -33.8671, 151.2071, 11280, 11340, 175875432],
  ["Canberra", "Australia", -35.282, 149.1286, 11520, 11580, 187578810],
  ["Alice Springs", "Australia", -23.7004, 133.8809, 12180, 12240, 267812651],
  ["Koror", "Palau", 7.3438, 134.4846, 12840, 12900, 277691952],
  ["Kyoto", "Japan", 35.0116, 135.768, 13740, 13800, 417795878],
  ["Tokyo", "Japan", 35.6785, 139.6823, 14220, 14280, 582165592],
  ["Niigata", "Japan", 37.9126, 139.0608, 14400, 14460, 589000513],
  ["Seoul", "South Korea", 37.5665, 126.978, 15060, 15120, 872725034],
  ["Yakutsk", "Russia", 62.0393, 129.7464, 15840, 15900, 877283705],
  ["Beijing", "China", 39.9042, 116.4074, 17340, 17400, 1054261524],
  ["Changsha", "China", 28.2283, 112.9375, 18180, 18240, 1498928748],
  ["Manila", "Philippines", 14.5833, 120.9667, 18900, 18960, 1720813676],
  ["Denpasar", "Indonesia", -8.6694, 115.2158, 19440, 19500, 1790752511],
  ["Flying Fish Cove", "Christmas Island", -10.4286, 105.6807, 20220, 20280, 1817672000],
  ["Singapore", "Singapore", 1.3704, 103.8229, 20760, 20820, 1981255620],
  ["Kuala Lumpur", "Malaysia", 3.1402, 101.6932, 20940, 21000, 2020592075],
  ["Bangkok", "Thailand", 13.7234, 100.4762, 21420, 21480, 2160206451],
  ["Ho Chi Minh City", "Vietnam", 10.7772, 106.7002, 22140, 22200, 2396052286],
  ["Lhasa", "China", 29.6472, 91.1458, 23280, 23340, 2471832644],
  ["Dudinka", "Russia", 69.4083, 86.1817, 24600, 24660, 2506556996],
  ["Dushanbe", "Tajikistan", 38.5547, 68.7774, 25080, 25140, 2575711672],
  ["Kolkata", "India", 22.5726, 88.3639, 25560, 25620, 2703297111],
  ["Diego Garcia", "British Indian Ocean Territory", -7.3364, 72.4225, 26040, 26100, 2767099421],
  ["Mumbai", "India", 19.0177, 72.8562, 26700, 26760, 2946058205],
  ["New Delhi", "India", 28.6353, 77.225, 27060, 27120, 2952291558],
  ["Karachi", "Pakistan", 24.8934, 67.0281, 27360, 27420, 3327015510],
  ["Zarafshan", "Uzbekistan", 41.5789, 64.1931, 28260, 28320, 3413501155],
  ["Tbilisi", "Georgia", 41.7256, 44.8292, 29340, 29400, 3452784150],
  ["Kuwait City", "Kuwait", 29.3697, 47.9783, 30420, 30480, 3594596792],
  ["Sur", "Oman", 22.568, 59.5269, 31140, 31200, 3608456543],
  ["White Island", "Antarctica", -67.5, 53.0, 32220, 32280, 3612866360],
  ["Antananarivo", "Madagascar", -18.9031, 47.5213, 32760, 32820, 3632324347],
  ["Mombasa", "Kenya", -4.0531, 39.6729, 33240, 33300, 3663597042],
  ["Nairobi", "Kenya", -1.2922, 36.8117, 33600, 33660, 3761630163],
  ["Jimma", "Ethiopia", 7.9167, 40.0333, 33720, 33780, 3763253429],
  ["Jazan", "Saudi Arabia", 16.8844, 42.5678, 34200, 34260, 3772440137],
  ["Moscow", "Russia", 55.7558, 37.6176, 35400, 35460, 3975537689],
  ["Saint Petersburg", "Russia", 59.939, 30.3158, 35820, 35880, 3978865383],
  ["Riga", "Latvia", 56.9485, 24.0974, 36960, 37020, 4007075692],
  ["Chisinau", "Moldova", 47.0167, 28.8497, 37500, 37560, 4035541856],
  ["Thessaloniki", "Greece", 40.6355, 22.9371, 37980, 38040, 4065354517],
  ["Nicosia", "Cyprus", 35.1669, 33.3665, 39000, 39060, 4268680247],
  ["Jerusalem", "Israel", 31.7776, 35.2358, 39480, 39540, 4349416853],
  ["Kigali", "Rwanda", -1.9706, 30.1044, 40740, 40800, 4370319926],
  ["Mzuzu", "Malawi", -11.439, 34.0084, 41340, 41400, 4381575174],
  ["Mbabane", "Eswatini", -26.3054, 31.1367, 41940, 42000, 4419588140],
  ["Cape Town", "South Africa", -33.9183, 18.4241, 42300, 42360, 4488029932],
  ["Swakopmund", "Namibia", -22.6471, 14.5784, 42420, 42480, 4488368748],
  ["Bambari", "Central African Republic", 5.7566, 20.6665, 42900, 42960, 4526761246],
  ["Lagos", "Nigeria", 6.453, 3.3958, 43380, 43440, 4671561184],
  ["Sabh\u0101", "Libya", 27.0521, 14.4161, 43860, 43920, 4692688051],
  ["Palermo", "Sicily, Italy", 38.1157, 13.3612, 44340, 44400, 4730001524],
  ["Rome", "Italy", 41.8955, 12.4823, 44580, 44640, 4761568882],
  ["Dogana", "San Marino", 43.981, 12.4896, 44820, 44880, 4761704154],
  ["Tirana", "Albania", 41.3275, 19.8187, 45300, 45360, 4774210183],
  ["Szekesfehervar", "Hungary", 47.185, 18.4233, 45780, 45840, 4781017346],
  ["Salzburg", "Austria", 47.8101, 13.0526, 46320, 46380, 4834273977],
  ["Berlin", "Germany", 52.5235, 13.4115, 47280, 47340, 4929256347],
  ["\u00d6stersund", "Sweden", 63.1786, 14.6353, 47940, 48000, 5018694942],
  ["Paris", "France", 48.8567, 2.351, 48720, 48780, 5181421140],
  ["Barcelona", "Spain", 41.3879, 2.1699, 50100, 50160, 5226701965],
  ["Madrid", "Spain", 40.4167, -3.7003, 50340, 50400, 5314486411],
  ["Kiffa", "Mauritania", 16.617, -11.3987, 51060, 51120, 5332515506],
  ["Lome", "Togo", 6.1284, 1.2274, 51660, 51720, 5336296361],
  ["Bo", "Sierra Leone", 7.9552, -11.741, 52260, 52320, 5395802402],
  ["Serekunda", "Gambia", 13.4503, -16.6881, 53100, 53160, 5407033572],
  ["Bilbao", "Spain", 43.257, -2.9234, 54780, 54840, 5503196733],
  ["London", "United Kingdom", 51.5002, -0.1262, 55500, 55560, 5736653203],
  ["Swansea", "Wales, United Kingdom", 51.6201, -3.9434, 55800, 55860, 5740716128],
  ["Dublin", "Ireland", 53.3439, -6.255, 56400, 56460, 5779848646],
  ["Lajes Do Pico", "Azores", 38.4721, -28.2884, 57540, 57600, 5784023806],
  ["Stanley", "Falkland Islands", -51.6977, -57.8517, 58800, 58860, 5785100000],
  ["Punta Arenas", "Chile", -53.1602, -70.9056, 59280, 59340, 5785693497],
  ["Buenos Aires", "Argentina", -34.6084, -58.3732, 59640, 59700, 5962579372],
  ["S\u00e3o Paulo", "Brazil", -23.5489, -46.6388, 60180, 60240, 6272420149],
  ["Rio de Janeiro", "Brazil", -22.9035, -43.2096, 60360, 60420, 6439437057],
  ["Georgetown", "Guyana", 6.8046, -58.1548, 60780, 60840, 6444142998],
  ["Castries", "Saint Lucia", 14.011, -60.99, 61560, 61620, 6445996903],
  ["Baie-Mahault", "Guadeloupe", 16.2445, -61.5717, 62040, 62100, 6447292864],
  ["Grand Falls-Windsor", "Newfoundland and Labrador, Canada", 48.929, -55.6505, 62520, 62580, 6459075227],
  ["Saint John", "New Brunswick, Canada", 45.2729, -66.0632, 63240, 63300, 6460143877],
  ["San Pedro", "Paraguay", -24.0914, -56.4467, 63960, 64020, 6521124803],
  ["Lima", "Peru", -12.0433, -77.0283, 64500, 64560, 6667008054],
  ["Bogota", "Colombia", 4.6052, -74.0753, 64740, 64800, 6768529776],
  ["Montego Bay", "Jamaica", 18.4713, -77.924, 64980, 65040, 6769664262],
  ["Santo Domingo", "Dominican Republic", 18.4861, -69.9312, 65520, 65580, 6816226750],
  ["Atlanta", "Georgia, USA", 33.7545, -84.3897, 65940, 66000, 6826166707],
  ["Raleigh", "North Carolina, United States", 35.7762, -78.6411, 66300, 66360, 6834062202],
  ["Washington", "District of Columbia, United States", 38.9084, -77.0317, 66660, 66720, 6837269788],
  ["Baltimore", "Maryland, USA", 39.2943, -76.6143, 66780, 66840, 6845681671],
  ["New York", "NY, USA", 40.756, -73.9869, 67260, 67320, 6956740388],
  ["Manchester", "New Hampshire, USA", 42.991, -71.4631, 67740, 67800, 6969261229],
  ["Montreal", "Quebec, Canada", 45.5454, -73.6391, 68400, 68460, 7015028290],
  ["Toronto", "Ontario, Canada", 43.6702, -79.3868, 68880, 68940, 7089049191],
  ["Columbus", "Ohio, USA", 39.9622, -83.0007, 69480, 69540, 7110236334],
  ["Nashville", "Tennessee, United States", 36.1654, -86.7834, 70380, 70440, 7131970275],
  ["San Pedro Sula", "Honduras", 15.5115, -88.0257, 71460, 71520, 7177955462],
  ["Santa Tecla", "El Salvador", 13.6758, -89.2895, 72540, 72600, 7185663037],
  ["Little Rock", "Arkansas, USA", 34.7465, -92.2896, 73825, 73875, 7190651374],
  ["Fayetteville", "Arkansas, USA", 36.0638, -94.1573, 73920, 73980, 7196151374],
  ["Chicago", "Illinois, USA", 41.8795, -87.6243, 74640, 74700, 7234716791],
  ["Minneapolis", "Minnesota, USA", 44.9775, -93.2644, 75360, 75420, 7248394073],
  ["Lincoln", "Nebraska, USA", 40.8136, -96.7026, 76440, 76500, 7264618814],
  ["Dallas", "Texas, United States", 32.7751, -96.7921, 77820, 77880, 7288934166],
  ["Monterrey", "Mexico", 25.6746, -100.3096, 78240, 78300, 7304294476],
  ["Cabo San Lucas", "Mexico", 22.8905, -109.9167, 78960, 79020, 7491857217],
  ["Colorado Springs", "Colorado, USA", 38.8381, -104.8214, 79740, 79800, 7507971318],
  ["Edmonton", "Alberta, Canada", 53.5447, -113.4926, 80640, 80700, 7533098208],
  ["Missoula", "Montana, USA", 46.8745, -114.0019, 82320, 82380, 7534153628],
  ["Phoenix", "Arizona, USA", 33.4532, -112.0743, 83760, 83820, 7560152428],
  ["Los Angeles", "California, USA", 34.0522, -118.2437, 84960, 85020, 7639942035],
  ["Las Vegas", "Nevada, USA", 36.1171, -115.1732, 85260, 85320, 7648379593],
  ["San Francisco", "California, USA", 37.7752, -122.4192, 85500, 85560, 7660145778],
  ["Eugene", "Oregon, USA", 44.0521, -123.0868, 85740, 85800, 7663595785],
  ["Seattle", "Washington, USA", 47.621, -122.3473, 86160, 86220, 7684220832],
  ["Vancouver", "British Columbia, Canada", 49.3032, -123.1451, 86460, 86520, 7692337159],
  ["Anchorage", "Alaska, USA", 61.2156, -149.8976, 87660, 87720, 7696565197],
  ["McGrath", "Alaska, USA", 62.9476, -155.5553, 88020, 88080, 7696569850],
  ["Moloka\u2018i", "Hawaii, USA", 21.1393, -157.0105, 89220, 89280, 7697320299],
  ["Hilo", "Hawaii, USA", 19.6932, -155.0904, 89460, 89520, 7700000000],
  ["Santa's Village", "North Pole", 84.6, 168.0, 90000, 90000, 7700000000],
];

export const SANTA_ROUTE: SantaStop[] = RAW_SANTA_STOPS.map(
  ([city, region, lat, lon, arr, dep, presents]) => ({
    city,
    region,
    lat,
    lon,
    arr,
    dep,
    presents,
  })
);

/** Returns true every year from December 23 through December 26 (Arkansas Central Time). */
export function isSantaTrackerSeason(now: Date = new Date()): boolean {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      month: 'numeric',
      day: 'numeric',
    }).formatToParts(now);
    const m = Number(parts.find((p) => p.type === 'month')?.value ?? 0);
    const d = Number(parts.find((p) => p.type === 'day')?.value ?? 0);
    return m === 12 && d >= 23 && d <= 26;
  } catch {
    return now.getMonth() === 11 && now.getDate() >= 23 && now.getDate() <= 26;
  }
}

/** Returns Dec 24 08:20:00 UTC (2:20 AM CST) takeoff timestamp (ms) for the active Christmas year. */
export function getSantaTakeoffUtcMs(now: Date = new Date()): number {
  const year = now.getUTCFullYear();
  return Date.UTC(year, 11, 24, 8, 20, 0);
}
