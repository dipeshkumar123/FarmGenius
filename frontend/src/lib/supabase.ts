/**
 * Supabase Auth client.
 *
 * Enabled only when both VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY are set.
 * The publishable/anon key is safe in the browser; row-level access is not used
 * because all data goes through the FastAPI backend.
 */
import { createClient, type SupabaseClient } from "@supabase/supabase-js";

const url = (import.meta.env.VITE_SUPABASE_URL as string | undefined)?.trim();
const anonKey = (
  import.meta.env.VITE_SUPABASE_ANON_KEY as string | undefined
)?.trim();

export const isSupabaseEnabled = Boolean(url && anonKey);

export const supabase: SupabaseClient | null = isSupabaseEnabled
  ? createClient(url as string, anonKey as string, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
        detectSessionInUrl: true,
        flowType: "pkce",
      },
    })
  : null;

/** Readable message for a Supabase auth error. */
export function supabaseErrorMessage(message: string | undefined): string {
  const text = (message ?? "").toLowerCase();
  if (text.includes("invalid login credentials"))
    return "Invalid email or password.";
  if (text.includes("email not confirmed"))
    return "Confirm your email address first. Check your inbox.";
  if (text.includes("user already registered"))
    return "This email is already registered. Sign in instead.";
  if (text.includes("password should be at least"))
    return "Password must be at least 8 characters.";
  if (text.includes("email address not authorized"))
    return "Supabase cannot send email to this address yet. The built-in mailer only sends to project team addresses. Add custom SMTP in Supabase to send to anyone.";
  if (text.includes("rate limit") || text.includes("too many"))
    return "Supabase email limit reached. The built-in mailer sends 2 emails per hour. Wait up to an hour, or add custom SMTP in Supabase.";
  if (text.includes("failed to fetch"))
    return "Could not reach the sign-in service. Check your connection.";
  return message || "Sign-in failed. Please try again.";
}
