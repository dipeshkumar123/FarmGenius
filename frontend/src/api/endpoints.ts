/**
 * Single source of truth for every backend path consumed by the SPA.
 *
 * Paths are relative to the API base URL (`VITE_API_URL`, which already ends
 * in `/api`). They mirror docs/REMEDIATION_SPEC.md §3 exactly — the contract
 * test parses this file and asserts each literal path exists in the backend
 * OpenAPI document. Never call `fetch`/the client with an ad-hoc path.
 *
 * Parameterised paths keep their `{param}` placeholder in the literal and are
 * expanded through `endpoint()` so the literal remains contract-test visible.
 */
export const ENDPOINTS = {
  health: "/health",

  auth: {
    register: "/auth/register",
    login: "/auth/login",
    sendOtp: "/auth/send-otp",
    verifyOtp: "/auth/verify-otp",
    demo: "/auth/demo",
    me: "/auth/me",
    profile: "/auth/profile",
    logout: "/auth/logout",
    changePassword: "/auth/change-password",
    passwordResetRequest: "/auth/password-reset/request",
    passwordResetConfirm: "/auth/password-reset/confirm",
  },

  my: {
    history: "/my/history",
    stats: "/my/stats",
    preferences: "/my/preferences",
    alerts: "/my/alerts",
    priceAlert: "/my/alerts/price",
    weatherAlert: "/my/alerts/weather",
    alertById: "/my/alerts/{alert_id}",
  },

  chat: "/chat",
  chatSpeech: "/chat/speech",
  chatOfflinePack: "/chat/offline-pack",
  cropsRecommend: "/crops/recommend",
      diseaseDetect: "/diseases/detect",
    diseaseClasses: "/diseases/classes",
  weather: "/weather",
  prices: "/prices",
  pricesCommodities: "/prices/commodities",
  pricesTrends: "/prices/trends",
  schemes: "/schemes",
  languages: "/languages",
  languagesDetect: "/languages/detect",
  translate: "/translate",

  admin: {
    users: "/admin/users",
    userRole: "/admin/users/{user_id}/role",
    userStatus: "/admin/users/{user_id}/status",
    userById: "/admin/users/{user_id}",
  },
} as const;

/**
 * Expand a `{placeholder}` path template with URL-encoded values.
 * Throws when a required placeholder is missing so a broken link is loud.
 */
export function endpoint(
  template: string,
  params: Record<string, string | number>,
): string {
  return template.replace(
    /\{([a-zA-Z_][a-zA-Z0-9_]*)\}/g,
    (_match, key: string) => {
      const value = params[key];
      if (value === undefined || value === null || value === "") {
        throw new Error(
          `Missing endpoint parameter "${key}" for path ${template}`,
        );
      }
      return encodeURIComponent(String(value));
    },
  );
}

export default ENDPOINTS;
