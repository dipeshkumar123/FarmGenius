// Resolves the location used for weather: the device's own position when the
// browser already grants it, otherwise the farmer's saved profile location.
//
// The first permission prompt is deliberately not fired on page load (browsers
// and Lighthouse discourage it); `canRequest` tells the UI to offer an explicit
// "use current location" action instead.
import { useCallback, useEffect, useState } from 'react';
import {
  detectDeviceLocation,
  getGeolocationPermission,
  type DeviceLocation,
} from '../utils/currentLocation';

export interface ResolvedLocation extends DeviceLocation {
  /** True when the value came from the device rather than the profile. */
  device: boolean;
  /** False while the silent permission/location check is still running. */
  settled: boolean;
}

export function useCurrentLocation(fallback: DeviceLocation) {
  const fallbackDistrict = fallback.district;
  const fallbackState = fallback.state;

  const [location, setLocation] = useState<ResolvedLocation>({
    district: fallbackDistrict,
    state: fallbackState,
    device: false,
    settled: false,
  });
  const [canRequest, setCanRequest] = useState(false);

  useEffect(() => {
    let cancelled = false;
    setLocation({ district: fallbackDistrict, state: fallbackState, device: false, settled: false });

    (async () => {
      const permission = await getGeolocationPermission();
      if (permission === 'granted') {
        const detected = await detectDeviceLocation();
        if (cancelled) return;
        if (detected) {
          setLocation({ ...detected, device: true, settled: true });
          return;
        }
      }
      if (cancelled) return;
      setCanRequest(permission === 'prompt');
      setLocation({ district: fallbackDistrict, state: fallbackState, device: false, settled: true });
    })();

    return () => {
      cancelled = true;
    };
  }, [fallbackDistrict, fallbackState]);

  /** Ask for permission (prompt) and switch to the device location on success. */
  const requestLocation = useCallback(async () => {
    setCanRequest(false);
    const detected = await detectDeviceLocation();
    if (detected) {
      setLocation({ ...detected, device: true, settled: true });
    }
  }, []);

  return { ...location, canRequest, requestLocation };
}
