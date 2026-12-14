// src/store/appStore.ts
import { create } from "zustand";
import i18n from "../i18n";
import { authService } from "../api/services";
import {
  clearStoredToken,
  getStoredToken,
  setStoredToken,
  setSupabaseAccessToken,
} from "../api/client";
import { isSupabaseEnabled, supabase } from "../lib/supabase";
import type { User } from "../api/types";

export const LANGUAGE_STORAGE_KEY = "fg_language";
export const SUPPORTED_LANGUAGES = [
  "en",
  "hi",
  "kn",
  "mr",
  "ta",
  "te",
] as const;
export type SupportedLanguage = (typeof SUPPORTED_LANGUAGES)[number];

/** idle → loading → authenticated | anonymous */
export type AuthStatus = "idle" | "loading" | "authenticated" | "anonymous";

function readStoredLanguage(): string {
  try {
    const raw = window.localStorage.getItem(LANGUAGE_STORAGE_KEY);
    if (raw && (SUPPORTED_LANGUAGES as readonly string[]).includes(raw))
      return raw;
  } catch {
    // ignore storage access errors
  }
  return "en";
}

function applyLanguage(language: string): void {
  document.documentElement.lang = language;
  void i18n.changeLanguage(language);
}

interface AppState {
  user: User | null;
  token: string | null;
  status: AuthStatus;
  authProvider: "local" | "supabase";
  language: string;
  isOffline: boolean;

  /** Boot-time session hydration via GET /auth/me when a token is present. */
  hydrate: () => Promise<void>;
  setSession: (token: string, user: User) => void;
  updateUser: (user: User) => void;
  logout: () => void;
  setLanguage: (language: string) => void;
  setOffline: (offline: boolean) => void;
}

export const useAppStore = create<AppState>((set, get) => ({
  user: null,
  token: getStoredToken(),
  status: "idle",
  authProvider: isSupabaseEnabled ? "supabase" : "local",
  language: readStoredLanguage(),
  isOffline: typeof navigator !== "undefined" ? !navigator.onLine : false,

  hydrate: async () => {
    const current = get().status;
    if (current === "loading" || current === "authenticated") return;

    if (isSupabaseEnabled && supabase) {
      const { data } = await supabase.auth.getSession();
      const accessToken = data.session?.access_token ?? null;
      setSupabaseAccessToken(accessToken);
      if (!accessToken) {
        set({ token: null, user: null, status: "anonymous" });
        return;
      }
      set({ token: accessToken, status: "loading" });
      try {
        const user = await authService.me();
        set({ user, status: "authenticated" });
      } catch {
        await supabase.auth.signOut().catch(() => undefined);
        setSupabaseAccessToken(null);
        set({ token: null, user: null, status: "anonymous" });
      }
      return;
    }

    const token = getStoredToken();
    if (!token) {
      set({ token: null, user: null, status: "anonymous" });
      return;
    }

    set({ token, status: "loading" });
    try {
      const user = await authService.me();
      set({ user, status: "authenticated" });
      // Adopt the server-side language preference only when the farmer has not
      // already chosen one on this device.
      let stored: string | null = null;
      try {
        stored = window.localStorage.getItem(LANGUAGE_STORAGE_KEY);
      } catch {
        stored = null;
      }
      if (
        !stored &&
        (SUPPORTED_LANGUAGES as readonly string[]).includes(user.language)
      ) {
        get().setLanguage(user.language);
      }
    } catch {
      // Token invalid/expired or server unreachable: start anonymous.
      clearStoredToken();
      set({ token: null, user: null, status: "anonymous" });
    }
  },

  setSession: (token, user) => {
    setSupabaseAccessToken(token);
    setStoredToken(token);
    set({ token, user, status: "authenticated" });
    const stored = window.localStorage.getItem(LANGUAGE_STORAGE_KEY);
    if (
      !stored &&
      (SUPPORTED_LANGUAGES as readonly string[]).includes(user.language)
    ) {
      get().setLanguage(user.language);
    }
  },

  updateUser: (user) => set({ user }),

  logout: () => {
    if (isSupabaseEnabled && supabase) {
      void supabase.auth.signOut().catch(() => undefined);
    }
    setSupabaseAccessToken(null);
    clearStoredToken();
    set({ token: null, user: null, status: "anonymous" });
  },

  setLanguage: (language) => {
    const next = (SUPPORTED_LANGUAGES as readonly string[]).includes(language)
      ? language
      : "en";
    try {
      window.localStorage.setItem(LANGUAGE_STORAGE_KEY, next);
    } catch {
      // ignore storage access errors
    }
    applyLanguage(next);
    set({ language: next });
  },

  setOffline: (offline) => set({ isOffline: offline }),
}));

// Keep the document language in sync on first paint as well.
if (typeof document !== "undefined") {
  applyLanguage(readStoredLanguage());
}

// Loss of signal has to reach the chat while the app is open: without these
// listeners isOffline is only read once at load, so a farmer who drops into a
// dead zone would keep waiting on a request instead of getting cached answers.
if (typeof window !== "undefined") {
  window.addEventListener("offline", () =>
    useAppStore.getState().setOffline(true),
  );
  window.addEventListener("online", () =>
    useAppStore.getState().setOffline(false),
  );
}

// supabase-js refreshes the access token automatically; keep the API client in
// sync so long sessions never send an expired token.
if (supabase) {
  supabase.auth.onAuthStateChange((_event, session) => {
    if (session?.access_token) {
      setSupabaseAccessToken(session.access_token);
      useAppStore.setState({ token: session.access_token });
    }
  });
}
