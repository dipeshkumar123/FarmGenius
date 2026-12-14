// The weather API returns advisories as fixed English sentences (its contract
// is an array of strings), so translate the known ones through the locale files
// and fall back to the original text for anything new.
import type { TFunction } from 'i18next';

const ADVISORY_KEYS: Record<string, string> = {
  'Heavy rain expected: avoid spraying and check field drainage.':
    'weather.advisories.heavy_rain',
  'Some rain expected: plan irrigation and spraying around it.':
    'weather.advisories.some_rain',
  'High temperatures expected: irrigate early morning or evening.':
    'weather.advisories.high_temp',
  'Conditions look favourable for routine field work.':
    'weather.advisories.favorable',
};

export function translateAdvisory(advisory: string | undefined, t: TFunction): string {
  if (!advisory) return '';
  const key = ADVISORY_KEYS[advisory.trim()];
  return key ? t(key, advisory) : advisory;
}
