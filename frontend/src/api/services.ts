/**
 * Typed service functions — one group per backend domain.
 *
 * Pages call only these helpers; every path comes from `ENDPOINTS` so no page
 * can drift from the §3 contract. Each function returns the typed response
 * body and throws `ApiError` on failure (parsed envelope included).
 */
import { api } from "./client";
import { ENDPOINTS, endpoint } from "./endpoints";
import type {
  AdminUsersQuery,
  AdminUsersResponse,
  AlertsResponse,
  AuthResponse,
  ChangePasswordPayload,
  DeleteAccountPayload,
  ChatRequest,
  ChatResponse,
  SpeechRequest,
  OfflineAnswerPack,
  CommoditiesResponse,
  CreatedAlertResponse,
  CropRecommendResponse,
  DeleteAlertResponse,
  DeleteHistoryResponse,
  DiseaseClassesResponse,
  DiseaseResponse,
  HealthResponse,
  HistoryResponse,
  LanguageDetectResponse,
  LanguagesResponse,
  LoginPayload,
  PreferencesResponse,
  PriceAlert,
  PriceResponse,
  PriceTrendsResponse,
  PriceQuery,
  PasswordResetConfirmPayload,
  ProfileUpdatePayload,
  RegisterPayload,
  Scheme,
  SchemesResponse,
  SendOtpResponse,
  TranslateRequest,
  TranslateResponse,
  User,
  UserRole,
  UserStats,
  VerifyOtpPayload,
  WeatherAlert,
  WeatherQuery,
  WeatherResponse,
} from "./types";

// ─────────────────────────────────────────────────────────────
// Request sharing
// ─────────────────────────────────────────────────────────────
/**
 * Shares one in-flight (and briefly recent) request between callers asking for
 * the same thing. React StrictMode mounts an effect twice in development, so
 * without this the market page fires every price request twice; the official
 * guidance is to deduplicate shared reads rather than to guard effects with
 * refs. Entries expire quickly, so this is request sharing, not a data cache.
 */
const SHARE_TTL_MS = 30_000;
const sharedRequests = new Map<
  string,
  { promise: Promise<unknown>; expiresAt: number }
>();

function shareRequest<T>(key: string, request: () => Promise<T>): Promise<T> {
  const hit = sharedRequests.get(key);
  if (hit && hit.expiresAt > Date.now()) return hit.promise as Promise<T>;

  const promise = request().then(
    (value) => {
      sharedRequests.set(key, {
        promise: Promise.resolve(value),
        expiresAt: Date.now() + SHARE_TTL_MS,
      });
      return value;
    },
    (error) => {
      sharedRequests.delete(key);
      throw error;
    },
  );
  sharedRequests.set(key, { promise, expiresAt: Date.now() + SHARE_TTL_MS });
  return promise;
}

// ─────────────────────────────────────────────────────────────
// Health
// ─────────────────────────────────────────────────────────────

export const healthService = {
  get: () => api.get<HealthResponse>(ENDPOINTS.health, { auth: false }),
};

// ─────────────────────────────────────────────────────────────
// Auth (endpoints #2–#8)
// ─────────────────────────────────────────────────────────────

export const authService = {
  register: (payload: RegisterPayload) =>
    api.post<AuthResponse>(ENDPOINTS.auth.register, payload, { auth: false }),

  login: (payload: LoginPayload) =>
    api.post<AuthResponse>(ENDPOINTS.auth.login, payload, { auth: false }),

  sendOtp: (phone: string) =>
    api.post<SendOtpResponse>(
      ENDPOINTS.auth.sendOtp,
      { phone },
      { auth: false },
    ),

  verifyOtp: (payload: VerifyOtpPayload) =>
    api.post<AuthResponse>(ENDPOINTS.auth.verifyOtp, payload, { auth: false }),

  demo: () =>
    api.post<AuthResponse>(ENDPOINTS.auth.demo, undefined, { auth: false }),

  me: () => api.get<User>(ENDPOINTS.auth.me),

  updateProfile: (payload: ProfileUpdatePayload) =>
    api.put<User>(ENDPOINTS.auth.profile, payload),

  logout: () => api.post<{ message: string }>(ENDPOINTS.auth.logout),

  changePassword: (payload: ChangePasswordPayload) =>
    api.post<AuthResponse>(ENDPOINTS.auth.changePassword, payload),

  requestPasswordReset: (phone: string) =>
    api.post<SendOtpResponse>(
      ENDPOINTS.auth.passwordResetRequest,
      { phone },
      { auth: false },
    ),

  confirmPasswordReset: (payload: PasswordResetConfirmPayload) =>
    api.post<AuthResponse>(ENDPOINTS.auth.passwordResetConfirm, payload, {
      auth: false,
    }),

  deleteAccount: (payload: DeleteAccountPayload) =>
    api.del<{ deleted: boolean }>(ENDPOINTS.auth.me, {
      body: payload,
    }),
};

// ─────────────────────────────────────────────────────────────
// History & stats (endpoints #9–#11)
// ─────────────────────────────────────────────────────────────

export const historyService = {
  list: (limit = 50, offset = 0) =>
    api.get<HistoryResponse>(ENDPOINTS.my.history, {
      query: {
        limit: Math.min(100, Math.max(1, limit)),
        offset: Math.max(0, offset),
      },
    }),

  clear: () => api.del<DeleteHistoryResponse>(ENDPOINTS.my.history),

  stats: () => api.get<UserStats>(ENDPOINTS.my.stats),
};

// ─────────────────────────────────────────────────────────────
// Preferences (endpoints #12–#13)
// ─────────────────────────────────────────────────────────────

export const preferencesService = {
  get: () => api.get<PreferencesResponse>(ENDPOINTS.my.preferences),

  update: (payload: {
    language?: string;
    region?: string;
    crops?: string[];
    notifications_enabled?: boolean;
  }) => api.put<PreferencesResponse>(ENDPOINTS.my.preferences, payload),
};

// ─────────────────────────────────────────────────────────────
// Alerts (endpoints #14–#17)
// ─────────────────────────────────────────────────────────────

export const alertsService = {
  list: () => api.get<AlertsResponse>(ENDPOINTS.my.alerts),

  createPrice: (payload: {
    commodity: string;
    target_price: number;
    is_above?: boolean;
  }) =>
    api.post<CreatedAlertResponse<PriceAlert>>(
      ENDPOINTS.my.priceAlert,
      payload,
    ),

  createWeather: (payload: { location: string; conditions: string }) =>
    api.post<CreatedAlertResponse<WeatherAlert>>(
      ENDPOINTS.my.weatherAlert,
      payload,
    ),

  remove: (alertId: string) =>
    api.del<DeleteAlertResponse>(
      endpoint(ENDPOINTS.my.alertById, { alert_id: alertId }),
    ),
};

// ─────────────────────────────────────────────────────────────
// Chat (endpoint #18)
// ─────────────────────────────────────────────────────────────

export const chatService = {
  send: (payload: ChatRequest, signal?: AbortSignal) =>
    api.post<ChatResponse>(ENDPOINTS.chat, payload, { signal }),
  offlinePack: () => api.get<OfflineAnswerPack>(ENDPOINTS.chatOfflinePack),
  /** Natural Indian voice from the server (MP3). Throws when it is unavailable. */
  speech: (payload: SpeechRequest, signal?: AbortSignal) =>
    api.postBlob(ENDPOINTS.chatSpeech, payload, { signal, timeoutMs: 20000 }),
};

// ─────────────────────────────────────────────────────────────
// Crop recommendation (endpoint #19)
// ─────────────────────────────────────────────────────────────

export interface SoilInput {
  N: number;
  P: number;
  K: number;
  ph: number;
  EC?: number;
  S?: number;
  Cu?: number;
  Fe?: number;
  Mn?: number;
  Zn?: number;
  B?: number;
}

export const cropsService = {
  recommend: (soil: SoilInput) =>
    api.post<CropRecommendResponse>(ENDPOINTS.cropsRecommend, soil, {
      auth: false,
    }),
};

// ─────────────────────────────────────────────────────────────
// Disease detection (endpoint #20)
// ─────────────────────────────────────────────────────────────

export const diseaseService = {
  detect: (file: File) => {
    const formData = new FormData();
    formData.append("file", file, file.name);
    return api.upload<DiseaseResponse>(ENDPOINTS.diseaseDetect, formData, {
      auth: false,
    });
  },

  classes: () =>
    api.get<DiseaseClassesResponse>(ENDPOINTS.diseaseClasses, { auth: false }),
};

// ─────────────────────────────────────────────────────────────
// Weather (endpoint #21)
// ─────────────────────────────────────────────────────────────

export const weatherService = {
  get: ({ district, state, days = 5 }: WeatherQuery) =>
    shareRequest(`weather:${district}|${state}|${days}`, () =>
      api.get<WeatherResponse>(ENDPOINTS.weather, {
        query: { district, state, days },
        auth: false,
      }),
    ),
};

// ─────────────────────────────────────────────────────────────
// Prices (endpoints #22–#24)
// ─────────────────────────────────────────────────────────────

export const priceService = {
  get: ({ commodity, district, state }: PriceQuery) =>
    shareRequest(`prices:${commodity}|${district}|${state}`, () =>
      api.get<PriceResponse>(ENDPOINTS.prices, {
        query: { commodity, district, state },
        auth: false,
      }),
    ),

  commodities: () =>
    api.get<CommoditiesResponse>(ENDPOINTS.pricesCommodities, { auth: false }),

  trends: ({
    commodity,
    district,
    state,
    days = 30,
  }: PriceQuery & { days?: number }) =>
    shareRequest(`trends:${commodity}|${district}|${state}|${days}`, () =>
      api.get<PriceTrendsResponse>(ENDPOINTS.pricesTrends, {
        query: { commodity, district, state, days },
        auth: false,
      }),
    ),
};

// ─────────────────────────────────────────────────────────────
// Schemes (endpoint #25)
// ─────────────────────────────────────────────────────────────

export const schemesService = {
  list: (filters: { crop?: string; state?: string } = {}) =>
    api.get<SchemesResponse>(ENDPOINTS.schemes, {
      query: { crop: filters.crop, state: filters.state },
      auth: false,
    }),
};

export type { Scheme };

// ─────────────────────────────────────────────────────────────
// Languages (endpoints #26–#28)
// ─────────────────────────────────────────────────────────────

export const languageService = {
  list: () => api.get<LanguagesResponse>(ENDPOINTS.languages, { auth: false }),

  detect: (text: string) =>
    api.post<LanguageDetectResponse>(
      ENDPOINTS.languagesDetect,
      { text },
      { auth: false },
    ),

  translate: (payload: TranslateRequest) =>
    api.post<TranslateResponse>(ENDPOINTS.translate, payload, { auth: false }),
};

// ─────────────────────────────────────────────────────────────
// Admin (endpoints #29–#31)
// ─────────────────────────────────────────────────────────────

export const adminService = {
  listUsers: (filters: AdminUsersQuery = {}) =>
    api.get<AdminUsersResponse>(ENDPOINTS.admin.users, {
      query: {
        limit: Math.min(100, Math.max(1, filters.limit ?? 50)),
        offset: Math.max(0, filters.offset ?? 0),
        q: filters.q,
        role: filters.role,
        is_active: filters.is_active,
      },
    }),

  updateRole: (userId: string, role: UserRole) =>
    api.put<User>(endpoint(ENDPOINTS.admin.userRole, { user_id: userId }), {
      role,
    }),

  setStatus: (userId: string, isActive: boolean) =>
    api.put<User>(endpoint(ENDPOINTS.admin.userStatus, { user_id: userId }), {
      is_active: isActive,
    }),

  deactivate: (userId: string) =>
    api.del<User>(endpoint(ENDPOINTS.admin.userById, { user_id: userId })),
};
