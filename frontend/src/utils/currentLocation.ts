// Device location for the weather views.
//
// Coordinates come from the browser Geolocation API and are resolved to a
// city/state with BigDataCloud's free client-side reverse geocoder (no API key,
// CORS-enabled). Results are cached for the tab so navigating between the
// dashboard and the weather page does not re-prompt or re-geocode.
export interface DeviceLocation {
  district: string;
  state: string;
}

const CACHE_KEY = 'fg:device-location';
const CACHE_TTL_MS = 30 * 60 * 1000;
const REVERSE_GEOCODE_URL = 'https://api.bigdatacloud.net/data/reverse-geocode-client';

function readCachedLocation(): (DeviceLocation & { at: number }) | null {
  try {
    const raw = sessionStorage.getItem(CACHE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { district?: string; state?: string; at?: number };
    if (!parsed.district || !parsed.state || typeof parsed.at !== 'number') return null;
    if (Date.now() - parsed.at > CACHE_TTL_MS) return null;
    return { district: parsed.district, state: parsed.state, at: parsed.at };
  } catch {
    return null;
  }
}

function writeCachedLocation(location: DeviceLocation): void {
  try {
    sessionStorage.setItem(CACHE_KEY, JSON.stringify({ ...location, at: Date.now() }));
  } catch {
    // Storage can be unavailable (private mode); detection still works.
  }
}

/** Current permission without triggering a prompt. */
export async function getGeolocationPermission(): Promise<PermissionState | 'unsupported'> {
  if (!('geolocation' in navigator)) return 'unsupported';
  try {
    if (!navigator.permissions?.query) return 'prompt';
    const status = await navigator.permissions.query({ name: 'geolocation' as PermissionName });
    return status.state;
  } catch {
    return 'prompt';
  }
}

function getPosition(): Promise<GeolocationPosition | null> {
  return new Promise((resolve) => {
    if (!('geolocation' in navigator)) {
      resolve(null);
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (position) => resolve(position),
      () => resolve(null),
      { enableHighAccuracy: false, timeout: 8000, maximumAge: 10 * 60 * 1000 },
    );
  });
}

/**
 * Resolve the device's current position to a district and state.
 * Returns null when permission is denied, the device cannot fix a position,
 * or reverse geocoding fails; callers then keep the profile location.
 */
export async function detectDeviceLocation(): Promise<DeviceLocation | null> {
  const cached = readCachedLocation();
  if (cached) return { district: cached.district, state: cached.state };

  const position = await getPosition();
  if (!position) return null;

  const url = new URL(REVERSE_GEOCODE_URL);
  url.searchParams.set('latitude', String(position.coords.latitude));
  url.searchParams.set('longitude', String(position.coords.longitude));
  url.searchParams.set('localityLanguage', 'en');

  try {
    const response = await fetch(url.toString());
    if (!response.ok) return null;
    const data = (await response.json()) as {
      city?: string;
      locality?: string;
      principalSubdivision?: string;
    };
    const district = String(data.city || data.locality || '').trim();
    const state = String(data.principalSubdivision || '').trim();
    if (!district || !state) return null;
    const location = { district, state };
    writeCachedLocation(location);
    return location;
  } catch {
    return null;
  }
}
