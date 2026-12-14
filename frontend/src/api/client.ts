/**
 * HTTP client for the FarmGenius API (docs/REMEDIATION_SPEC.md §3).
 *
 * - Base URL comes from `VITE_API_URL` (dev fallback: http://127.0.0.1:8000/api).
 * - Parses the `{ error: { code, message, request_id } }` envelope into ApiError.
 * - A 401 clears the stored token and emits `fg:unauthorized` (the auth store
 *   listens and moves the SPA to /login without a hard reload).
 * - Every request is bounded by a timeout: 30 s default, 120 s for uploads.
 */
import type { ApiErrorBody, ApiErrorCode } from "./types";

export const TOKEN_STORAGE_KEY = "fg_token";
export const UNAUTHORIZED_EVENT = "fg:unauthorized";

const DEV_FALLBACK_BASE_URL = "http://127.0.0.1:8000/api";
const DEFAULT_TIMEOUT_MS = 30_000;
const UPLOAD_TIMEOUT_MS = 120_000;

let cachedBaseUrl: string | null = null;

/**
 * Resolve the API base URL once. Production builds without `VITE_API_URL`
 * fail loudly instead of silently calling a same-origin `/api` that may not
 * exist (the backend never serves the SPA).
 */
export function getApiBaseUrl(): string {
  if (cachedBaseUrl !== null) return cachedBaseUrl;

  const configured = (
    import.meta.env.VITE_API_URL as string | undefined
  )?.trim();
  if (configured) {
    cachedBaseUrl = configured.replace(/\/+$/, "");
    return cachedBaseUrl;
  }

  if (import.meta.env.PROD) {
    throw new Error(
      "[FarmGenius] VITE_API_URL is not set for this production build. " +
        "Set it to the deployed API base URL, e.g. https://api.example.com/api",
    );
  }

  cachedBaseUrl = DEV_FALLBACK_BASE_URL;
  return cachedBaseUrl;
}

// ─────────────────────────────────────────────────────────────
// Token storage
// ─────────────────────────────────────────────────────────────

/**
 * Access token issued by Supabase Auth, kept in memory only (the Supabase
 * client stores its own refresh token). When set it wins over the local JWT.
 */
let supabaseAccessToken: string | null = null;

export function setSupabaseAccessToken(token: string | null): void {
  supabaseAccessToken = token;
}

export function getStoredToken(): string | null {
  if (supabaseAccessToken) return supabaseAccessToken;
  try {
    return window.localStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string): void {
  try {
    window.localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } catch {
    // Storage can be unavailable (private mode / quota). Auth still works in-memory.
  }
}

export function clearStoredToken(): void {
  try {
    window.localStorage.removeItem(TOKEN_STORAGE_KEY);
  } catch {
    // ignore
  }
}

// ─────────────────────────────────────────────────────────────
// Errors
// ─────────────────────────────────────────────────────────────

export class ApiError extends Error {
  readonly status: number;
  readonly code: ApiErrorCode | string;
  readonly requestId?: string;
  readonly details?: unknown;

  constructor(
    message: string,
    options: {
      status?: number;
      code?: ApiErrorCode | string;
      requestId?: string;
      details?: unknown;
    } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status ?? 0;
    this.code = options.code ?? "unknown_error";
    this.requestId = options.requestId;
    this.details = options.details;
  }

  /** True when the backend could not be reached at all (DNS/offline/CORS). */
  get isNetworkError(): boolean {
    return this.code === "network_error";
  }

  get isTimeout(): boolean {
    return this.code === "timeout";
  }

  get isUnauthorized(): boolean {
    return this.status === 401 || this.code === "unauthorized";
  }
}

/** Human-friendly fallback copy when the backend sends no message. */
export function errorMessage(
  error: unknown,
  fallback = "Something went wrong. Please try again.",
): string {
  if (error instanceof ApiError) return error.message || fallback;
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

// ─────────────────────────────────────────────────────────────
// Request plumbing
// ─────────────────────────────────────────────────────────────

export type QueryValue = string | number | boolean | null | undefined;

export interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "DELETE";
  /** JSON body (ignored for FormData uploads). */
  body?: unknown;
  /** Query string parameters; null/undefined/'' entries are skipped. */
  query?: Record<string, QueryValue>;
  /** Send the bearer token when present (default true). */
  auth?: boolean;
  timeoutMs?: number;
  headers?: Record<string, string>;
  signal?: AbortSignal;
}

function buildUrl(path: string, query?: Record<string, QueryValue>): string {
  const base = getApiBaseUrl();
  const url = `${base}${path.startsWith("/") ? path : `/${path}`}`;
  if (!query) return url;

  const search = new URLSearchParams();
  for (const [key, raw] of Object.entries(query)) {
    if (raw === undefined || raw === null || raw === "") continue;
    search.set(key, String(raw));
  }
  const qs = search.toString();
  return qs ? `${url}?${qs}` : url;
}

function parseErrorPayload(payload: unknown): Partial<ApiError> {
  if (payload && typeof payload === "object" && "error" in payload) {
    const body = payload as ApiErrorBody;
    const nested = body.error;
    if (nested && typeof nested === "object") {
      return new ApiError(
        typeof nested.message === "string" && nested.message
          ? nested.message
          : "Request failed.",
        {
          code: typeof nested.code === "string" ? nested.code : "unknown_error",
          requestId:
            typeof nested.request_id === "string"
              ? nested.request_id
              : undefined,
          details: nested,
        },
      );
    }
  }
  return new ApiError("Request failed.");
}

async function parseResponseBody(response: Response): Promise<unknown> {
  if (
    response.status === 204 ||
    response.headers.get("content-length") === "0"
  ) {
    return undefined;
  }
  const contentType = response.headers.get("content-type") ?? "";
  if (contentType.includes("application/json")) {
    try {
      return await response.json();
    } catch {
      return undefined;
    }
  }
  try {
    return await response.text();
  } catch {
    return undefined;
  }
}

function emitUnauthorized(): void {
  clearStoredToken();
  window.dispatchEvent(new CustomEvent(UNAUTHORIZED_EVENT));
}

/**
 * Send a request and return the raw response, or throw ApiError.
 * Shared by the JSON and the blob helpers so timeouts and auth stay in one place.
 */
async function execute(
  path: string,
  options: RequestOptions = {},
): Promise<Response> {
  const {
    method = "GET",
    body,
    query,
    auth = true,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    headers = {},
    signal,
  } = options;

  const url = buildUrl(path, query);
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  // Chain a caller-provided signal (e.g. component unmount) into the timeout signal.
  if (signal) {
    if (signal.aborted) controller.abort();
    else
      signal.addEventListener("abort", () => controller.abort(), {
        once: true,
      });
  }

  const requestHeaders: Record<string, string> = {
    Accept: "application/json",
    ...headers,
  };
  const isFormData =
    typeof FormData !== "undefined" && body instanceof FormData;
  if (body !== undefined && !isFormData) {
    requestHeaders["Content-Type"] = "application/json";
  }

  if (auth) {
    const token = getStoredToken();
    if (token) requestHeaders.Authorization = `Bearer ${token}`;
  }

  let response: Response;
  try {
    response = await fetch(url, {
      method,
      headers: requestHeaders,
      body:
        body === undefined
          ? undefined
          : isFormData
            ? (body as FormData)
            : JSON.stringify(body),
      signal: controller.signal,
      credentials: "omit",
    });
  } catch (error) {
    if (controller.signal.aborted) {
      throw new ApiError(
        "The request timed out. Please check your connection and try again.",
        {
          code: "timeout",
        },
      );
    }
    throw new ApiError(
      "Could not reach the FarmGenius server. Check your connection.",
      {
        code: "network_error",
        details: error,
      },
    );
  } finally {
    window.clearTimeout(timer);
  }

  if (response.status === 401) {
    emitUnauthorized();
  }

  if (!response.ok) {
    const payload = await parseResponseBody(response);
    const parsed = parseErrorPayload(payload) as ApiError;
    const requestId = response.headers.get("X-Request-ID") ?? parsed.requestId;
    throw new ApiError(parsed.message, {
      status: response.status,
      code: parsed.code,
      requestId: requestId ?? undefined,
      details: parsed.details,
    });
  }

  return response;
}

/** Execute a request and return the parsed JSON payload, or throw ApiError. */
export async function request<T>(
  path: string,
  options: RequestOptions = {},
): Promise<T> {
  const response = await execute(path, options);
  return (await parseResponseBody(response)) as T;
}

/** Execute a request and return the raw bytes (for audio), or throw ApiError. */
export async function requestBlob(
  path: string,
  options: RequestOptions = {},
): Promise<Blob> {
  const response = await execute(path, {
    ...options,
    headers: { Accept: "audio/mpeg", ...options.headers },
  });
  return response.blob();
}

/** Convenience wrapper with verb helpers used by the service modules. */
export const api = {
  get: <T>(path: string, options?: Omit<RequestOptions, "method" | "body">) =>
    request<T>(path, { ...options, method: "GET" }),

  post: <T>(
    path: string,
    body?: unknown,
    options?: Omit<RequestOptions, "method" | "body">,
  ) => request<T>(path, { ...options, method: "POST", body }),

  put: <T>(
    path: string,
    body?: unknown,
    options?: Omit<RequestOptions, "method" | "body">,
  ) => request<T>(path, { ...options, method: "PUT", body }),

  del: <T>(path: string, options?: Omit<RequestOptions, "method">) =>
    request<T>(path, { ...options, method: "DELETE" }),

  /** Multipart upload — defaults to the longer 120 s timeout. */
  upload: <T>(
    path: string,
    formData: FormData,
    options?: Omit<RequestOptions, "method" | "body">,
  ) =>
    request<T>(path, {
      ...options,
      method: "POST",
      body: formData,
      timeoutMs: options?.timeoutMs ?? UPLOAD_TIMEOUT_MS,
    }),

  /** POST JSON and return the response as bytes (chat speech audio). */
  postBlob: (
    path: string,
    body?: unknown,
    options?: Omit<RequestOptions, "method" | "body">,
  ) => requestBlob(path, { ...options, method: "POST", body }),
};

export default api;
