/**
 * Typed API contract for FarmGenius (docs/REMEDIATION_SPEC.md §3).
 *
 * These types describe the JSON bodies the backend actually returns. Pages
 * must only render fields declared here — no `any`, no invented fields.
 */

// ─────────────────────────────────────────────────────────────
// Envelopes & errors
// ─────────────────────────────────────────────────────────────

export type ApiErrorCode =
  | "validation_error"
  | "unauthorized"
  | "forbidden"
  | "not_found"
  | "conflict"
  | "rate_limited"
  | "unsupported_media_type"
  | "payload_too_large"
  | "insufficient_data"
  | "internal_error"
  | "network_error"
  | "timeout"
  | "unknown_error";

export interface ApiErrorBody {
  error: {
    code: ApiErrorCode | string;
    message: string;
    request_id?: string;
    [key: string]: unknown;
  };
}

// ─────────────────────────────────────────────────────────────
// Health
// ─────────────────────────────────────────────────────────────

export interface HealthChecks {
  db: "ok" | "error" | string;
  models: {
    crop: "ok" | "error" | string;
    disease: "ok" | "error" | string;
    faq: "ok" | "error" | string;
  };
}

export interface HealthResponse {
  status: "ok" | "degraded";
  version: string;
  checks: HealthChecks;
}

// ─────────────────────────────────────────────────────────────
// Users & auth
// ─────────────────────────────────────────────────────────────

export type UserRole = "farmer" | "expert" | "admin";

export interface User {
  user_id: string;
  email: string;
  display_name: string;
  role: UserRole;
  is_active: boolean;
  /** False for phone-only accounts until they set a password. */
  has_password?: boolean;
  /** Which sign-in system owns the credentials. */
  auth_provider?: "local" | "supabase";
  phone: string | null;
  district: string | null;
  state: string | null;
  farm_size_acres: number | null;
  soil_type: string | null;
  primary_crops: string[];
  farm_coordinates: { lat: number; lng: number } | null;
  language: string;
  preferences: Record<string, unknown>;
  created_at: string;
  last_active: string;
}

export interface AuthResponse {
  token: string;
  user: User;
}

export interface RegisterPayload {
  email: string;
  password: string;
  display_name?: string;
  phone?: string;
  district?: string;
  state?: string;
  farm_size_acres?: number;
  soil_type?: string;
  primary_crops?: string[];
  language?: string;
}

export interface LoginPayload {
  email: string;
  password: string;
}

export interface ChangePasswordPayload {
  current_password: string;
  new_password: string;
}

export interface PasswordResetConfirmPayload {
  phone: string;
  otp: string;
  new_password: string;
}

export interface DeleteAccountPayload {
  password: string;
}

export interface SendOtpResponse {
  message: string;
}

export interface VerifyOtpPayload {
  phone: string;
  otp: string;
}

/** Subset of user fields accepted by PUT /auth/profile. */
export type ProfileUpdatePayload = Partial<
  Pick<
    User,
    | "display_name"
    | "phone"
    | "district"
    | "state"
    | "farm_size_acres"
    | "soil_type"
    | "primary_crops"
    | "language"
  >
>;

// ─────────────────────────────────────────────────────────────
// History / stats
// ─────────────────────────────────────────────────────────────

export type ChatIntent =
  | "faq"
  | "crop"
  | "disease"
  | "weather"
  | "price"
  | "scheme"
  | "general"
  | string;

export type ChatSource = "faq" | "ml" | "llm" | "static" | string;

export interface HistoryEntry {
  id: string;
  query: string;
  response: string;
  intent: ChatIntent;
  confidence: number;
  source: ChatSource;
  timestamp: string;
}

export interface HistoryResponse {
  entries: HistoryEntry[];
  total: number;
}

export interface DeleteHistoryResponse {
  deleted: number;
}

export interface UserStats {
  total_queries: number;
  queries_by_intent: Record<string, number>;
  last_active: string;
  created_at: string;
}

// ─────────────────────────────────────────────────────────────
// Preferences
// ─────────────────────────────────────────────────────────────

export interface Preferences {
  language?: string;
  region?: string;
  crops?: string[];
  notifications_enabled?: boolean;
}

export interface PreferencesResponse {
  preferences: Preferences;
}

// ─────────────────────────────────────────────────────────────
// Alerts
// ─────────────────────────────────────────────────────────────

export interface PriceAlert {
  id: string;
  commodity: string;
  target_price: number;
  is_above: boolean;
  created_at?: string;
}

export interface WeatherAlert {
  id: string;
  location: string;
  conditions: string;
  created_at?: string;
}

export interface AlertsResponse {
  price_alerts: PriceAlert[];
  weather_alerts: WeatherAlert[];
}

export interface CreatedAlertResponse<T> {
  alert: T;
}

export interface DeleteAlertResponse {
  deleted: boolean;
}

// ─────────────────────────────────────────────────────────────
// Chat
// ─────────────────────────────────────────────────────────────

export interface ChatHistoryTurn {
  role: "user" | "bot";
  text: string;
}

export interface ChatRequest {
  query: string;
  language?: string;
  /** Earlier turns, oldest first. The server keeps at most the last 8. */
  history?: ChatHistoryTurn[];
}

export interface ChatResponse {
  response: string;
  intent: ChatIntent;
  confidence: number;
  source: ChatSource;
  /** False when the server rejected the answer; such text is never shown. */
  validated?: boolean;
  /** True when the answer was cut at the token cap and shortened on purpose. */
  truncated?: boolean;
  response_id: string;
  model?: string | null;
  created_at: string;
}

export interface SpeechRequest {
  /** One short sentence group (the server keeps 1200 characters). */
  text: string;
  language?: string;
}

export interface OfflineAnswerPack {
  faq: { q: string; a: string }[];
  schemes: {
    name: string;
    category: string;
    amount: string;
    eligibility: string;
    link: string;
  }[];
  version: string;
}

// ─────────────────────────────────────────────────────────────
// Crop recommendation
// ─────────────────────────────────────────────────────────────

export interface CropModelInfo {
  name: string;
  version: string;
  accuracy: number;
  notes: string;
}

export interface CropRecommendation {
  rank: number;
  crop: string;
  confidence: number;
}

export interface CropRecommendResponse {
  recommendations: CropRecommendation[];
  soil_params: Record<string, number | string | null>;
  model: CropModelInfo;
}

// ─────────────────────────────────────────────────────────────
// Disease detection
// ─────────────────────────────────────────────────────────────

export type DiseaseSeverity = "none" | "low" | "medium" | "high";

export interface DiseaseTreatment {
  organic: string | null;
  chemical: string | null;
  dosage: string | null;
}

export interface DiseaseModelInfo {
  name: string;
  version: string;
  accuracy: number;
  disclaimer: string;
}

export interface DiseasePrediction {
  disease_name: string;
  crop: string;
  disease_type?: string;
  confidence: number;
}

export interface DiseaseCoverage {
  conditions: number;
  crops: string[];
  healthy_check: boolean;
  ready: boolean;
}

export interface DiseaseResponse {
  detected: boolean;
  is_healthy: boolean;
  /** True when the model saw several close matches or scored below its threshold. */
  uncertain?: boolean;
  disease_name: string | null;
  disease_type?: string | null;
  crop: string | null;
  confidence: number;
  severity: DiseaseSeverity;
  treatment: DiseaseTreatment;
  /** Curated (database) guidance lines; empty when no disease was detected. */
  guidance?: string[];
  /** Curated symptoms for the top match, when the model was confident. */
  symptoms?: string[];
  top_predictions: DiseasePrediction[];
  model: DiseaseModelInfo;
  message?: string | null;
}

export interface DiseaseClassesResponse extends DiseaseCoverage {
  model: DiseaseModelInfo;
}

// ─────────────────────────────────────────────────────────────
// Weather
// ─────────────────────────────────────────────────────────────

export interface WeatherLocation {
  district: string;
  state: string;
}

export interface WeatherCurrent {
  temp_c: number;
  humidity: number;
  condition: string;
  wind_kmh: number;
  precipitation_mm: number;
}

export interface WeatherForecastDay {
  date: string;
  max_temp: number;
  min_temp: number;
  rainfall_mm: number;
  wind_kmh: number;
}

export type DataSource = "live" | "synthetic" | "reference" | "estimated";

export interface WeatherResponse {
  location: WeatherLocation;
  current: WeatherCurrent;
  forecast: WeatherForecastDay[];
  advisories: string[];
  source: "live" | "synthetic";
  updated_at: string;
}

export interface WeatherQuery {
  district: string;
  state: string;
  days?: number;
}

// ─────────────────────────────────────────────────────────────
// Prices
// ─────────────────────────────────────────────────────────────

export interface PriceResponse {
  commodity: string;
  district: string | null;
  state: string | null;
  modal_price: number | null;
  min_price: number | null;
  max_price: number | null;
  unit: string;
  date: string;
  available: boolean;
  estimated: boolean;
  source: "live" | "reference";
  /** Reporting mandi when the quote is live. */
  market?: string | null;
  variety?: string | null;
  /** How far the live search widened: district, state or national. */
  scope?: "district" | "state" | "national" | null;
  message?: string | null;
}

export interface Commodity {
  id: string;
  name: string;
  unit: string;
}

export interface CommoditiesResponse {
  commodities: Commodity[];
}

export interface PriceTrendPoint {
  date: string;
  modal_price: number;
}

export interface PriceTrendSummary {
  min: number;
  max: number;
  avg: number;
  change_pct: number;
}

export interface PriceTrendsResponse {
  commodity: string;
  points: PriceTrendPoint[];
  summary: PriceTrendSummary;
  source: string;
}

export interface PriceQuery {
  commodity: string;
  district?: string;
  state?: string;
}

// ─────────────────────────────────────────────────────────────
// Schemes
// ─────────────────────────────────────────────────────────────

export interface Scheme {
  scheme_name: string;
  category: string;
  amount: string;
  eligibility: string;
  description: string;
  link: string;
  state: string;
}

export interface SchemesResponse {
  schemes: Scheme[];
}

// ─────────────────────────────────────────────────────────────
// Languages
// ─────────────────────────────────────────────────────────────

export interface LanguagesResponse {
  languages: Record<string, string>;
}

export interface LanguageDetectResponse {
  language: string;
  confidence: number;
}

export interface TranslateRequest {
  text: string;
  target_lang: string;
  source_lang?: string;
}

export interface TranslateResponse {
  translated_text: string;
  source_lang: string;
  target_lang: string;
}

// ─────────────────────────────────────────────────────────────
// Admin
// ─────────────────────────────────────────────────────────────

export interface AdminUsersResponse {
  users: User[];
  total: number;
  limit: number;
  offset: number;
}

export interface AdminUsersQuery {
  limit?: number;
  offset?: number;
  q?: string;
  role?: UserRole;
  is_active?: boolean;
}
