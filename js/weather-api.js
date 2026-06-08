// ══════════════════════════════════════════════════════════════════════════
// WEATHER API MODULE — OpenWeatherMap integration for environmental context
// Project: ML-Integrated Scrap Moisture Detection System
// ══════════════════════════════════════════════════════════════════════════

const OWM_API_KEY = ''; // User should add their own key
const JAMSHEDPUR_LAT = 22.8046;
const JAMSHEDPUR_LON = 86.2029;

let cachedWeather = null;
let lastFetchTime = 0;
const CACHE_DURATION = 10 * 60 * 1000; // 10 minutes

// ─── FETCH LIVE WEATHER ────────────────────────────────────────────────────
export async function fetchWeather() {
  const now = Date.now();
  if (cachedWeather && (now - lastFetchTime) < CACHE_DURATION) {
    return cachedWeather;
  }

  // If no API key, return simulated realistic data for Jamshedpur
  if (!OWM_API_KEY) {
    return getSimulatedWeather();
  }

  try {
    const url = `https://api.openweathermap.org/data/2.5/weather?lat=${JAMSHEDPUR_LAT}&lon=${JAMSHEDPUR_LON}&appid=${OWM_API_KEY}&units=metric`;
    const res = await fetch(url);
    const data = await res.json();

    cachedWeather = {
      temperature: data.main.temp,
      humidity: data.main.humidity,
      pressure: data.main.pressure,
      windSpeed: data.wind.speed,
      windDir: data.wind.deg,
      description: data.weather[0].description,
      icon: data.weather[0].icon,
      rain: data.rain ? data.rain['1h'] || 0 : 0,
      isRaining: !!data.rain,
      clouds: data.clouds.all,
      feelsLike: data.main.feels_like,
      dewPoint: calculateDewPoint(data.main.temp, data.main.humidity),
      visibility: data.visibility,
      timestamp: new Date().toISOString(),
      source: 'OpenWeatherMap API',
    };
    lastFetchTime = now;
    return cachedWeather;
  } catch (err) {
    console.warn('Weather API failed, using simulation:', err);
    return getSimulatedWeather();
  }
}

// ─── SIMULATED WEATHER (realistic for Jamshedpur / TSM) ───────────────────
function getSimulatedWeather() {
  const hour = new Date().getHours();
  const month = new Date().getMonth(); // 0-11

  // Seasonal temperature profiles for Jamshedpur
  const baseTemps = [18, 20, 25, 32, 35, 33, 30, 29, 30, 28, 23, 19]; // monthly avg
  const baseTemp = baseTemps[month];

  // Diurnal variation
  const diurnalOffset = -5 * Math.cos((hour - 14) * Math.PI / 12); // peaks at 14:00
  const temp = baseTemp + diurnalOffset + (Math.random() - 0.5) * 3;

  // Humidity inversely related to temperature during day
  const baseHumidity = month >= 5 && month <= 8 ? 80 : 55; // monsoon vs dry
  const humidityOffset = hour >= 22 || hour < 6 ? 15 : -10;
  const humidity = Math.min(98, Math.max(30, baseHumidity + humidityOffset + (Math.random() - 0.5) * 15));

  // Rain probability based on season
  const rainProb = month >= 5 && month <= 8 ? 0.4 : 0.05;
  const isRaining = Math.random() < rainProb;

  const weather = {
    temperature: parseFloat(temp.toFixed(1)),
    humidity: Math.round(humidity),
    pressure: Math.round(1010 + (Math.random() - 0.5) * 10),
    windSpeed: parseFloat((Math.random() * 8 + 1).toFixed(1)),
    windDir: Math.round(Math.random() * 360),
    description: isRaining ? 'light rain' : humidity > 80 ? 'overcast clouds' : 'partly cloudy',
    icon: isRaining ? '10d' : '03d',
    rain: isRaining ? parseFloat((Math.random() * 5).toFixed(1)) : 0,
    isRaining,
    clouds: Math.round(Math.random() * 60 + (isRaining ? 40 : 10)),
    feelsLike: parseFloat((temp + (humidity > 70 ? 3 : -1)).toFixed(1)),
    dewPoint: parseFloat(calculateDewPoint(temp, humidity).toFixed(1)),
    visibility: isRaining ? Math.round(3000 + Math.random() * 5000) : 10000,
    timestamp: new Date().toISOString(),
    source: 'Simulated (Jamshedpur Profile)',
  };
  cachedWeather = weather;
  lastFetchTime = Date.now();
  return weather;
}

// ─── DEW POINT CALCULATION ────────────────────────────────────────────────
function calculateDewPoint(tempC, humidity) {
  // Magnus formula
  const a = 17.27;
  const b = 237.7;
  const gamma = (a * tempC) / (b + tempC) + Math.log(humidity / 100);
  return (b * gamma) / (a - gamma);
}

// ─── ENVIRONMENTAL RISK SCORE ─────────────────────────────────────────────
// Returns 0-1 score: how likely environment contributes to false positives
export function getEnvironmentalRisk(weather) {
  let risk = 0;

  // Low ambient temp = higher false positive risk
  if (weather.temperature < 15) risk += 0.35;
  else if (weather.temperature < 22) risk += 0.20;
  else if (weather.temperature < 28) risk += 0.08;

  // High humidity = real moisture risk but also condensation risk
  if (weather.humidity > 85) risk += 0.25;
  else if (weather.humidity > 70) risk += 0.12;

  // Rain = real moisture
  if (weather.isRaining) risk += 0.30;

  // Dew point close to ambient = condensation risk
  const dewDelta = weather.temperature - weather.dewPoint;
  if (dewDelta < 3) risk += 0.20;
  else if (dewDelta < 6) risk += 0.10;

  // Night time = higher risk for thermal artifacts
  const hour = new Date().getHours();
  if (hour >= 22 || hour < 6) risk += 0.15;

  return Math.min(1, risk);
}

// ─── WEATHER COMPENSATION FACTOR ──────────────────────────────────────────
// Returns a multiplier to adjust detection threshold
export function getThresholdCompensation(weather) {
  let factor = 1.0;

  // Cold ambient → raise threshold (less sensitive to avoid false alarms)
  if (weather.temperature < 15) factor *= 1.35;
  else if (weather.temperature < 22) factor *= 1.18;
  else if (weather.temperature > 35) factor *= 0.92;

  // Night shift boost
  const hour = new Date().getHours();
  if (hour >= 22 || hour < 6) factor *= 1.20;

  // High humidity → slight threshold reduction (real moisture more likely)
  if (weather.humidity > 85) factor *= 0.93;

  // Raining → significant threshold reduction
  if (weather.isRaining) factor *= 0.80;

  return parseFloat(factor.toFixed(3));
}

// ─── FORMAT FOR DISPLAY ───────────────────────────────────────────────────
export function getWeatherIcon(description) {
  if (description.includes('rain')) return '🌧️';
  if (description.includes('cloud')) return '☁️';
  if (description.includes('clear')) return '☀️';
  if (description.includes('fog') || description.includes('mist')) return '🌫️';
  if (description.includes('thunder')) return '⛈️';
  return '🌤️';
}
