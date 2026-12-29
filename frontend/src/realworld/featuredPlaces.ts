import type { FeaturedPlace } from '@/types/realworld'

export const FEATURED_REGIONS = [
  'All',
  'Asia',
  'Europe',
  'Americas',
  'Middle East',
  'Oceania',
  'Africa',
  'Marine',
] as const

export type FeaturedRegionFilter = (typeof FEATURED_REGIONS)[number]

/**
 * 76 curated real-world flight & marine inspection destinations worldwide.
 */
export const FEATURED_PLACES: FeaturedPlace[] = [
  // Asia (18)
  { id: 'shibuya', name: 'Shibuya Crossing', region: 'Asia', country: 'Japan', lat: 35.6595, lon: 139.7004, defaultSpanM: 1000, tag: 'Urban' },
  { id: 'tokyo-tower', name: 'Tokyo Tower & Roppongi', region: 'Asia', country: 'Japan', lat: 35.6586, lon: 139.7454, defaultSpanM: 1000, tag: 'Skyline' },
  { id: 'kyoto-kiyomizu', name: 'Kyoto Higashiyama', region: 'Asia', country: 'Japan', lat: 34.9949, lon: 135.7850, defaultSpanM: 1000, tag: 'Historic' },
  { id: 'mt-fuji', name: 'Mount Fuji Summit', region: 'Asia', country: 'Japan', lat: 35.3606, lon: 138.7274, defaultSpanM: 4000, tag: 'Mountain' },
  { id: 'hk-victoria', name: 'Hong Kong Victoria Harbour', region: 'Asia', country: 'China', lat: 22.2855, lon: 114.1577, defaultSpanM: 2000, tag: 'Harbour' },
  { id: 'shenzhen-futian', name: 'Shenzhen Futian CBD', region: 'Asia', country: 'China', lat: 22.5333, lon: 114.0545, defaultSpanM: 1000, tag: 'Skyline' },
  { id: 'shanghai-lujiazui', name: 'Shanghai Lujiazui', region: 'Asia', country: 'China', lat: 31.2397, lon: 121.4998, defaultSpanM: 1500, tag: 'Skyline' },
  { id: 'hangzhou-westlake', name: 'Hangzhou West Lake', region: 'Asia', country: 'China', lat: 30.2431, lon: 120.1456, defaultSpanM: 2000, tag: 'Waterfront' },
  { id: 'beijing-cbd', name: 'Beijing Guomao CBD', region: 'Asia', country: 'China', lat: 39.9097, lon: 116.4596, defaultSpanM: 1500, tag: 'Urban' },
  { id: 'singapore-marina', name: 'Singapore Marina Bay', region: 'Asia', country: 'Singapore', lat: 1.2834, lon: 103.8607, defaultSpanM: 1500, tag: 'Waterfront' },
  { id: 'seoul-gangnam', name: 'Seoul Gangnam & COEX', region: 'Asia', country: 'South Korea', lat: 37.5116, lon: 127.0595, defaultSpanM: 1200, tag: 'Urban' },
  { id: 'taipei-101', name: 'Taipei 101 & Xinyi', region: 'Asia', country: 'Taiwan', lat: 25.0339, lon: 121.5645, defaultSpanM: 1000, tag: 'Skyline' },
  { id: 'bangkok-chao', name: 'Bangkok Chao Phraya', region: 'Asia', country: 'Thailand', lat: 13.7469, lon: 100.4927, defaultSpanM: 1500, tag: 'River' },
  { id: 'kl-petronas', name: 'Kuala Lumpur Petronas', region: 'Asia', country: 'Malaysia', lat: 3.1579, lon: 101.7116, defaultSpanM: 1000, tag: 'Skyline' },
  { id: 'mumbai-marine', name: 'Mumbai Marine Drive', region: 'Asia', country: 'India', lat: 18.9438, lon: 72.8234, defaultSpanM: 1500, tag: 'Coastal' },
  { id: 'everest-base', name: 'Khumbu Icefall / Everest', region: 'Asia', country: 'Nepal', lat: 28.0026, lon: 86.8528, defaultSpanM: 4000, tag: 'Mountain' },
  { id: 'hanoi-hoankiem', name: 'Hanoi Hoan Kiem Lake', region: 'Asia', country: 'Vietnam', lat: 21.0287, lon: 105.8524, defaultSpanM: 1000, tag: 'Urban' },
  { id: 'bali-uluwatu', name: 'Bali Uluwatu Cliffs', region: 'Asia', country: 'Indonesia', lat: -8.8291, lon: 115.0849, defaultSpanM: 2000, tag: 'Coastal' },

  // Europe (16)
  { id: 'paris-eiffel', name: 'Paris Eiffel Tower', region: 'Europe', country: 'France', lat: 48.8584, lon: 2.2945, defaultSpanM: 1200, tag: 'Landmark' },
  { id: 'london-tower-bridge', name: 'London Tower Bridge', region: 'Europe', country: 'UK', lat: 51.5055, lon: -0.0754, defaultSpanM: 1200, tag: 'River' },
  { id: 'london-canary', name: 'London Canary Wharf', region: 'Europe', country: 'UK', lat: 51.5054, lon: -0.0235, defaultSpanM: 1200, tag: 'Skyline' },
  { id: 'rome-colosseum', name: 'Rome Colosseum', region: 'Europe', country: 'Italy', lat: 41.8902, lon: 12.4922, defaultSpanM: 1000, tag: 'Historic' },
  { id: 'venice-sanmarco', name: 'Venice Grand Canal', region: 'Europe', country: 'Italy', lat: 45.4342, lon: 12.3385, defaultSpanM: 1200, tag: 'Canals' },
  { id: 'matterhorn', name: 'Matterhorn / Zermatt', region: 'Europe', country: 'Switzerland', lat: 45.9763, lon: 7.6586, defaultSpanM: 4000, tag: 'Alpine' },
  { id: 'zurich-lake', name: 'Zurich Old Town', region: 'Europe', country: 'Switzerland', lat: 47.3717, lon: 8.5422, defaultSpanM: 1200, tag: 'River' },
  { id: 'santorini', name: 'Santorini Oia Caldera', region: 'Europe', country: 'Greece', lat: 36.4618, lon: 25.3753, defaultSpanM: 1500, tag: 'Coastal' },
  { id: 'barcelona-eixample', name: 'Barcelona Sagrada Família', region: 'Europe', country: 'Spain', lat: 41.4036, lon: 2.1744, defaultSpanM: 1000, tag: 'Urban' },
  { id: 'amsterdam-canals', name: 'Amsterdam Canal Ring', region: 'Europe', country: 'Netherlands', lat: 52.3676, lon: 4.8945, defaultSpanM: 1000, tag: 'Canals' },
  { id: 'berlin-mitte', name: 'Berlin Brandenburg & Mitte', region: 'Europe', country: 'Germany', lat: 52.5163, lon: 13.3777, defaultSpanM: 1200, tag: 'Urban' },
  { id: 'prague-charles', name: 'Prague Charles Bridge', region: 'Europe', country: 'Czechia', lat: 50.0865, lon: 14.4114, defaultSpanM: 1000, tag: 'Historic' },
  { id: 'monaco-harbor', name: 'Monaco Port Hercule', region: 'Europe', country: 'Monaco', lat: 43.7347, lon: 7.4212, defaultSpanM: 1200, tag: 'Harbour' },
  { id: 'lofoten-reine', name: 'Lofoten Reine Fjord', region: 'Europe', country: 'Norway', lat: 67.9324, lon: 13.0886, defaultSpanM: 2500, tag: 'Fjord' },
  { id: 'edinburgh-castle', name: 'Edinburgh Castle & Old Town', region: 'Europe', country: 'UK', lat: 55.9486, lon: -3.1999, defaultSpanM: 1200, tag: 'Historic' },
  { id: 'istanbul-bosphorus', name: 'Istanbul Golden Horn', region: 'Europe', country: 'Turkey', lat: 41.0138, lon: 28.9795, defaultSpanM: 1500, tag: 'Harbour' },

  // Americas (16)
  { id: 'nyc-manhattan', name: 'Manhattan Midtown', region: 'Americas', country: 'USA', lat: 40.7549, lon: -73.9840, defaultSpanM: 1500, tag: 'Skyline' },
  { id: 'nyc-lower', name: 'Lower Manhattan & Wall St', region: 'Americas', country: 'USA', lat: 40.7075, lon: -74.0113, defaultSpanM: 1200, tag: 'Skyline' },
  { id: 'sf-golden-gate', name: 'Golden Gate Bridge', region: 'Americas', country: 'USA', lat: 37.8199, lon: -122.4783, defaultSpanM: 2000, tag: 'Bridge' },
  { id: 'sf-alcatraz', name: 'Alcatraz Island', region: 'Americas', country: 'USA', lat: 37.8270, lon: -122.4230, defaultSpanM: 1000, tag: 'Island' },
  { id: 'sf-downtown', name: 'San Francisco Financial', region: 'Americas', country: 'USA', lat: 37.7946, lon: -122.3999, defaultSpanM: 1200, tag: 'Urban' },
  { id: 'grand-canyon', name: 'Grand Canyon South Rim', region: 'Americas', country: 'USA', lat: 36.0544, lon: -112.1401, defaultSpanM: 4000, tag: 'Canyon' },
  { id: 'las-vegas-strip', name: 'Las Vegas Strip', region: 'Americas', country: 'USA', lat: 36.1147, lon: -115.1728, defaultSpanM: 1500, tag: 'Urban' },
  { id: 'chicago-loop', name: 'Chicago Loop & River', region: 'Americas', country: 'USA', lat: 41.8858, lon: -87.6229, defaultSpanM: 1200, tag: 'Skyline' },
  { id: 'miami-brickell', name: 'Miami Brickell Bay', region: 'Americas', country: 'USA', lat: 25.7617, lon: -80.1918, defaultSpanM: 1500, tag: 'Coastal' },
  { id: 'yosemite-valley', name: 'Yosemite El Capitan', region: 'Americas', country: 'USA', lat: 37.7341, lon: -119.6377, defaultSpanM: 4000, tag: 'Mountain' },
  { id: 'seattle-needle', name: 'Seattle Space Needle', region: 'Americas', country: 'USA', lat: 47.6205, lon: -122.3493, defaultSpanM: 1200, tag: 'Urban' },
  { id: 'vancouver-coal', name: 'Vancouver Coal Harbour', region: 'Americas', country: 'Canada', lat: 49.2888, lon: -123.1111, defaultSpanM: 1500, tag: 'Harbour' },
  { id: 'toronto-cn', name: 'Toronto CN Tower', region: 'Americas', country: 'Canada', lat: 43.6426, lon: -79.3871, defaultSpanM: 1200, tag: 'Skyline' },
  { id: 'rio-sugarloaf', name: 'Rio Sugarloaf & Copacabana', region: 'Americas', country: 'Brazil', lat: -22.9492, lon: -43.1545, defaultSpanM: 2500, tag: 'Coastal' },
  { id: 'machu-picchu', name: 'Machu Picchu Citadel', region: 'Americas', country: 'Peru', lat: -13.1631, lon: -72.5450, defaultSpanM: 2000, tag: 'Mountain' },
  { id: 'cdmx-reforma', name: 'Mexico City Reforma', region: 'Americas', country: 'Mexico', lat: 19.4270, lon: -99.1677, defaultSpanM: 1500, tag: 'Urban' },

  // Middle East (6)
  { id: 'dubai-burj', name: 'Dubai Burj Khalifa', region: 'Middle East', country: 'UAE', lat: 25.1972, lon: 55.2744, defaultSpanM: 1500, tag: 'Skyline' },
  { id: 'dubai-marina', name: 'Dubai Marina & Palm', region: 'Middle East', country: 'UAE', lat: 25.0805, lon: 55.1403, defaultSpanM: 2000, tag: 'Waterfront' },
  { id: 'abudhabi-yas', name: 'Abu Dhabi Yas Marina', region: 'Middle East', country: 'UAE', lat: 24.4672, lon: 54.6031, defaultSpanM: 2000, tag: 'Circuit' },
  { id: 'doha-westbay', name: 'Doha West Bay', region: 'Middle East', country: 'Qatar', lat: 25.3213, lon: 51.5290, defaultSpanM: 1500, tag: 'Skyline' },
  { id: 'riyadh-kafd', name: 'Riyadh KAFD District', region: 'Middle East', country: 'Saudi Arabia', lat: 24.7648, lon: 46.6416, defaultSpanM: 1500, tag: 'Skyline' },
  { id: 'petra-jordan', name: 'Petra Canyon', region: 'Middle East', country: 'Jordan', lat: 30.3285, lon: 35.4444, defaultSpanM: 2000, tag: 'Canyon' },

  // Oceania (5)
  { id: 'sydney-opera', name: 'Sydney Opera House', region: 'Oceania', country: 'Australia', lat: -33.8568, lon: 151.2153, defaultSpanM: 1500, tag: 'Harbour' },
  { id: 'melbourne-cbd', name: 'Melbourne Yarra & CBD', region: 'Oceania', country: 'Australia', lat: -37.8183, lon: 144.9671, defaultSpanM: 1200, tag: 'Urban' },
  { id: 'gold-coast', name: 'Gold Coast Surfers Paradise', region: 'Oceania', country: 'Australia', lat: -28.0023, lon: 153.4295, defaultSpanM: 1500, tag: 'Coastal' },
  { id: 'queenstown-nz', name: 'Queenstown Lake Wakatipu', region: 'Oceania', country: 'New Zealand', lat: -45.0312, lon: 168.6626, defaultSpanM: 2500, tag: 'Alpine' },
  { id: 'auckland-sky', name: 'Auckland Viaduct Harbour', region: 'Oceania', country: 'New Zealand', lat: -36.8442, lon: 174.7634, defaultSpanM: 1500, tag: 'Harbour' },

  // Africa (5)
  { id: 'cape-town', name: 'Cape Town Table Mountain', region: 'Africa', country: 'South Africa', lat: -33.9249, lon: 18.4241, defaultSpanM: 2500, tag: 'Coastal' },
  { id: 'cairo-giza', name: 'Giza Plateau & Pyramids', region: 'Africa', country: 'Egypt', lat: 29.9792, lon: 31.1342, defaultSpanM: 2000, tag: 'Historic' },
  { id: 'marrakech', name: 'Marrakech Medina', region: 'Africa', country: 'Morocco', lat: 31.6258, lon: -7.9891, defaultSpanM: 1200, tag: 'Historic' },
  { id: 'nairobi-cbd', name: 'Nairobi Upper Hill', region: 'Africa', country: 'Kenya', lat: -1.2921, lon: 36.8219, defaultSpanM: 1500, tag: 'Urban' },
  { id: 'victoria-falls', name: 'Victoria Falls Gorge', region: 'Africa', country: 'Zambia/Zimbabwe', lat: -17.9243, lon: 25.8572, defaultSpanM: 2500, tag: 'Canyon' },

  // Marine & Underwater
  { id: 'monterey-canyon-head', name: 'Monterey Canyon Head', region: 'Marine', country: 'Pacific / USA', lat: 36.8115, lon: -121.8235, defaultSpanM: 1400, tag: 'Survey', tags: ['Marine', 'Ocean', 'Canyon', 'USGS'] },
  { id: 'monterey-canyon', name: 'Monterey Submarine Canyon', region: 'Marine', country: 'Pacific / USA', lat: 36.7700, lon: -121.9800, defaultSpanM: 3200, tag: 'Trench', tags: ['Marine', 'Ocean', 'Trench', 'Canyon'] },
  { id: 'mariana-challenger', name: 'Mariana Trench Challenger Deep', region: 'Marine', country: 'Western Pacific', lat: 11.3493, lon: 142.1996, defaultSpanM: 4000, tag: 'Trench', tags: ['Marine', 'Ocean', 'Trench'] },
  { id: 'great-barrier-reef', name: 'Great Barrier Reef Outer Shelf', region: 'Marine', country: 'Coral Sea / Australia', lat: -16.8200, lon: 146.2200, defaultSpanM: 3000, tag: 'Reef', tags: ['Marine', 'Ocean', 'Reef'] },
  { id: 'mid-atlantic-azores', name: 'Mid-Atlantic Ridge Azores', region: 'Marine', country: 'North Atlantic', lat: 38.5200, lon: -28.6300, defaultSpanM: 4000, tag: 'Ridge', tags: ['Marine', 'Ocean', 'Ridge'] },
  { id: 'great-blue-hole', name: 'Great Blue Hole Belize', region: 'Marine', country: 'Caribbean / Belize', lat: 17.3160, lon: -87.5351, defaultSpanM: 2000, tag: 'Reef', tags: ['Marine', 'Ocean', 'Reef'] },
  { id: 'sognefjord-basin', name: 'Sognefjord Deep Basin', region: 'Marine', country: 'Norway', lat: 61.1200, lon: 6.2800, defaultSpanM: 3500, tag: 'Fjord', tags: ['Marine', 'Ocean', 'Fjord'] },
  { id: 'santorini-caldera-subsea', name: 'Santorini Underwater Caldera', region: 'Marine', country: 'Aegean / Greece', lat: 36.4050, lon: 25.3960, defaultSpanM: 3000, tag: 'Caldera', tags: ['Marine', 'Ocean', 'Caldera'] },
  { id: 'tokyo-bay-channel', name: 'Tokyo Bay Subsea Channel', region: 'Marine', country: 'Japan', lat: 35.2200, lon: 139.7700, defaultSpanM: 3000, tag: 'Channel', tags: ['Marine', 'Ocean', 'Channel'] },
  { id: 'strait-of-gibraltar', name: 'Strait of Gibraltar', region: 'Marine', country: 'Atlantic / Mediterranean', lat: 35.9800, lon: -5.5800, defaultSpanM: 4000, tag: 'Channel', tags: ['Marine', 'Ocean', 'Channel'] },
  { id: 'florida-straits', name: 'Gulf Stream Florida Straits', region: 'Marine', country: 'Atlantic / USA', lat: 24.6500, lon: -80.4500, defaultSpanM: 4000, tag: 'Ocean', tags: ['Marine', 'Ocean'] },
]
