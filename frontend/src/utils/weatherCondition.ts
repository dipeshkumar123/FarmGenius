// The weather API returns condition labels as English strings (WMO wording), so
// translate the known ones through the locale files and keep anything unknown.
import type { TFunction } from 'i18next';

const CONDITION_KEYS: Record<string, string> = {
  clear: 'clear',
  'mainly clear': 'mainly_clear',
  'partly cloudy': 'partly_cloudy',
  overcast: 'overcast',
  foggy: 'foggy',
  'rime fog': 'rime_fog',
  'light drizzle': 'light_drizzle',
  drizzle: 'drizzle',
  'heavy drizzle': 'heavy_drizzle',
  'freezing drizzle': 'freezing_drizzle',
  'light rain': 'light_rain',
  'moderate rain': 'moderate_rain',
  'heavy rain': 'heavy_rain',
  'freezing rain': 'freezing_rain',
  'light snow': 'light_snow',
  snow: 'snow',
  'heavy snow': 'heavy_snow',
  'snow grains': 'snow_grains',
  'light showers': 'light_showers',
  'rain showers': 'rain_showers',
  'violent showers': 'violent_showers',
  'snow showers': 'snow_showers',
  'heavy snow showers': 'heavy_snow_showers',
  thunderstorm: 'thunderstorm',
  'thunderstorm with hail': 'thunderstorm_hail',
  unknown: 'unknown',
};

export function translateCondition(condition: string | undefined, t: TFunction): string {
  if (!condition) return '';
  const key = CONDITION_KEYS[condition.trim().toLowerCase()];
  return key ? t(`weather.conditions.${key}`, condition) : condition;
}
