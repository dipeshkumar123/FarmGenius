// src/pages/WeatherPage.tsx
// Live weather for the farmer's district: current conditions and forecast come
// from GET /api/weather (Open-Meteo on the backend). No hardcoded values.
import { useEffect, useState } from "react";
import { PageWrapper, AnimatedSection } from "../components/ui/PageWrapper";
import PageHeader from "../components/ui/PageHeader";
import { MapPin, Drop, Wind, Warning } from "phosphor-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from "recharts";
import { useAppStore } from "../store/appStore";
import { weatherService } from "../api/services";
import type { WeatherCurrent, WeatherForecastDay } from "../api/types";
import { translateAdvisory } from "../utils/weatherAdvisory";
import { translateCondition } from "../utils/weatherCondition";
import { useCurrentLocation } from "../hooks/useCurrentLocation";
import { motion } from "framer-motion";
import { useTranslation } from "react-i18next";

// ─── Helpers ──────────────────────────────────────────────────────────────────

function getWeatherEmoji(condition: string, rainfall = 0, windKph = 0): string {
  const text = condition.toLowerCase();
  if (text.includes("thunder")) return "⛈️";
  if (text.includes("snow")) return "❄️";
  if (
    text.includes("rain") ||
    text.includes("drizzle") ||
    text.includes("shower")
  )
    return "🌧️";
  if (text.includes("fog")) return "🌫️";
  if (text.includes("overcast")) return "☁️";
  if (text.includes("cloud")) return "⛅";
  if (text.includes("clear") || text.includes("sun")) return "☀️";
  if (rainfall > 20) return "🌧️";
  if (rainfall > 5) return "🌥️";
  if (windKph > 30) return "💨";
  return "⛅";
}

function getDayLabel(
  dateStr: string,
  idx: number,
  t: any,
  locale: string,
): string {
  if (idx === 0) return t("weather.today", "Today");
  const date = new Date(dateStr);
  return date.toLocaleDateString(locale, { weekday: "short" });
}

// ─── Skeleton ─────────────────────────────────────────────────────────────────

function WeatherSkeleton() {
  return (
    <div className="animate-pulse space-y-6">
      <div className="bg-surface-variant rounded-md h-48 w-full" />
      <div className="flex gap-3 overflow-hidden">
        {[...Array(7)].map((_, i) => (
          <div
            key={i}
            className="flex-shrink-0 w-24 bg-surface-variant rounded-md h-36"
          />
        ))}
      </div>
      <div className="space-y-3">
        {[1, 2, 3].map((i) => (
          <div key={i} className="bg-surface-variant h-16 rounded-md" />
        ))}
      </div>
    </div>
  );
}

// ─── Main Component ───────────────────────────────────────────────────────────

export default function WeatherPage() {
  const { t, i18n } = useTranslation();
  const user = useAppStore((s) => s.user);
  const { district, state, settled, canRequest, requestLocation } =
    useCurrentLocation({
      district: user?.district ?? "Dharwad",
      state: user?.state ?? "Karnataka",
    });

  const localeMap: Record<string, string> = {
    en: "en-IN",
    hi: "hi-IN",
    kn: "kn-IN",
    te: "te-IN",
    ta: "ta-IN",
    mr: "mr-IN",
  };
  const currentLocale = localeMap[i18n.language] || "en-IN";

  const [current, setCurrent] = useState<WeatherCurrent | null>(null);
  const [forecast, setForecast] = useState<WeatherForecastDay[]>([]);
  const [advisories, setAdvisories] = useState<string[]>([]);
  const [isLive, setIsLive] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => {
    if (!settled) return;
    let cancelled = false;
    setIsLoading(true);
    setError(false);

    weatherService
      .get({ district, state, days: 7 })
      .then((data) => {
        if (cancelled) return;
        setCurrent(data.current);
        setForecast(data.forecast);
        setAdvisories(data.advisories ?? []);
        // The backend labels the payload it actually returned, so "live" here
        // means Open-Meteo answered, not merely that live mode is configured.
        setIsLive(data.source === "live");
        setError(data.source !== "live");
      })
      .catch(() => {
        if (!cancelled) {
          setCurrent(null);
          setForecast([]);
          setAdvisories([]);
          setIsLive(false);
          setError(true);
        }
      })
      .finally(() => {
        if (!cancelled) setIsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [district, state, settled]);

  const today = forecast[0];
  const emoji = current
    ? getWeatherEmoji(
        current.condition,
        current.precipitation_mm,
        current.wind_kmh,
      )
    : "⛅";

  return (
    <PageWrapper className="page-frame">
      <PageHeader
        title={t("dashboard.actions.weather")}
        meta={
          <span className="inline-flex items-center gap-1">
            <MapPin size={14} weight="fill" aria-hidden="true" />
            {district}, {state}
          </span>
        }
      />
      {isLoading ? (
        <WeatherSkeleton />
      ) : (
        <>
          {error && (
            <motion.div
              initial={false}
              animate={{ opacity: 1, y: 0 }}
              className="notice-warning"
            >
              <Warning
                size={18}
                weight="fill"
                className="text-accent-dark shrink-0 mt-0.5"
              />
              <span>
                {t(
                  "weather.estimated_warning",
                  "Using estimated forecast — live weather unavailable.",
                )}
              </span>
            </motion.div>
          )}

          {/* Current conditions */}
          <AnimatedSection custom={0} className="mb-6">
            <div className="rounded-md bg-ink text-surface px-5 py-5 overflow-hidden">
              <div className="flex justify-between items-center mb-4 gap-2">
                <div className="flex items-center space-x-1.5 text-surface/70">
                  <MapPin weight="fill" size={14} aria-hidden="true" />
                  <span className="text-xs font-medium">
                    {district}, {state}
                  </span>
                </div>
                <div className="text-[11px] text-surface/60 border border-white/15 rounded-sm px-2 py-1">
                  {isLive
                    ? `🟢 ${t("weather.live_status", "Live")}`
                    : `📡 ${t("weather.estimated_status", "Estimated")}`}
                </div>
              </div>

              {canRequest && (
                <button
                  type="button"
                  onClick={requestLocation}
                  className="mb-4 w-full min-h-[44px] flex items-center justify-center gap-1.5 bg-white/15 hover:bg-white/25 transition rounded-md px-3 py-2 text-sm font-semibold"
                >
                  <MapPin size={12} weight="fill" />
                  {t("weather.use_current_location", "Use current location")}
                </button>
              )}

              {current && (
                <>
                  <div className="flex justify-between items-center mb-6">
                    <div>
                      <div className="figure text-[4rem] leading-none text-surface">
                        {Math.round(current.temp_c)}°C
                      </div>
                      <div className="mt-1 font-poppins font-semibold text-lg">
                        {translateCondition(current.condition, t)}
                      </div>
                    </div>
                    <div
                      className="text-6xl drop-shadow-md"
                      role="img"
                      aria-label={translateCondition(current.condition, t)}
                    >
                      {emoji}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-y-2.5 gap-x-4 text-[13px] border-t border-dashed border-white/15 pt-3 text-surface/80">
                    <div className="flex items-center space-x-1">
                      <span className="opacity-70 whitespace-nowrap">
                        {t("weather.high_low", "High/Low")}
                      </span>
                      <span className="font-semibold">
                        {today
                          ? `${Math.round(today.max_temp)}°/${Math.round(today.min_temp)}°`
                          : "—"}
                      </span>
                    </div>
                    <div className="flex items-center space-x-1">
                      <span className="opacity-80">
                        {t("weather.rain", "Rain")}
                      </span>
                      <span className="font-semibold">
                        {current.precipitation_mm}mm
                      </span>
                    </div>
                    <div className="flex items-center space-x-1">
                      <Drop
                        size={16}
                        weight="fill"
                        className="text-surface/50"
                      />
                      <span className="font-semibold">
                        {Math.round(current.humidity)}%
                      </span>
                    </div>
                    <div className="flex items-center space-x-1">
                      <Wind
                        size={16}
                        weight="fill"
                        className="text-surface/50"
                      />
                      <span className="font-semibold">
                        {Math.round(current.wind_kmh)}{" "}
                        {t("weather.wind_unit", "km/h")}
                      </span>
                    </div>
                    <div className="flex items-start space-x-1 col-span-2 pt-1 border-t border-white/10">
                      <span className="opacity-80 text-xs">
                        {advisories[0]
                          ? translateAdvisory(advisories[0], t)
                          : t(
                              "weather.advisories.all_clear",
                              "Good conditions for farming activities.",
                            )}
                      </span>
                    </div>
                  </div>
                </>
              )}
            </div>
          </AnimatedSection>

          {/* Daily forecast */}
          <AnimatedSection custom={1} className="mb-6">
            <h2 className="section-title mb-3">
              {t("weather.forecast_title", "7-Day Forecast")}
            </h2>
            <div className="flex overflow-x-auto space-x-3 pb-2 -mx-4 px-4 snap-x hide-scrollbar">
              {forecast.map((day, idx) => (
                <motion.div
                  key={`${day.date}-${idx}`}
                  initial={false}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: idx * 0.05 }}
                  className="flex-shrink-0 w-24 bg-surface rounded-md border border-farm-divider p-3 flex flex-col items-center snap-center hover:border-ink/40 transition-colors"
                >
                  <span className="text-sm font-medium text-ink-mute mb-1">
                    {getDayLabel(day.date, idx, t, currentLocale)}
                  </span>
                  <span className="text-2xl mb-2">
                    {getWeatherEmoji("", day.rainfall_mm, day.wind_kmh)}
                  </span>
                  <div className="flex space-x-2 text-sm mb-3">
                    <span className="font-semibold text-ink">
                      {Math.round(day.max_temp)}°
                    </span>
                    <span className="text-ink-mute">
                      {Math.round(day.min_temp)}°
                    </span>
                  </div>
                  <div className="w-full bg-surface-variant rounded-full h-1.5 mb-1 overflow-hidden">
                    <div
                      className="bg-primary h-full rounded-full"
                      style={{
                        width: `${Math.min(100, day.rainfall_mm * 2)}%`,
                      }}
                    />
                  </div>
                  <span className="text-xs text-primary font-semibold">
                    {day.rainfall_mm > 0
                      ? `${day.rainfall_mm}${t("weather.rain_unit", "mm")} 🌧️`
                      : `${day.rainfall_mm}${t("weather.rain_unit", "mm")}`}
                  </span>
                </motion.div>
              ))}
            </div>
          </AnimatedSection>

          {/* Farming advisories, derived server-side from the forecast */}
          <AnimatedSection custom={2} className="mb-6">
            <h2 className="section-title mb-3">
              {t("weather.advisories_title", "Farming Advisories")}
            </h2>
            <div className="space-y-3">
              {advisories.map((advisory, idx) => (
                <div
                  key={idx}
                  className="bg-surface border border-farm-divider border-l-4 border-l-primary rounded-md p-4 flex items-start space-x-3"
                >
                  <div className="text-2xl flex-shrink-0">🌾</div>
                  <p className="text-sm text-ink leading-relaxed">
                    {translateAdvisory(advisory, t)}
                  </p>
                </div>
              ))}
              {advisories.length === 0 && (
                <div className="bg-surface border border-farm-divider border-l-4 border-l-primary rounded-md p-4 flex items-start space-x-3">
                  <div className="text-2xl">✅</div>
                  <p className="text-sm text-ink leading-relaxed">
                    {t(
                      "weather.advisories.all_clear",
                      "Good conditions for farming activities. Stay updated for any changes.",
                    )}
                  </p>
                </div>
              )}
            </div>
          </AnimatedSection>

          {/* Precipitation chart — only when the week actually has rain */}
          {forecast.some((d) => d.rainfall_mm > 0) && (
            <AnimatedSection custom={3} className="mb-4">
              <h2 className="section-title mb-3">
                {t("weather.precipitation_title", "Precipitation (mm)")}
              </h2>
              <div className="panel p-4 h-64 w-full">
                <ResponsiveContainer width="100%" height={256}>
                  <BarChart
                    data={forecast.map((d, i) => ({
                      day: getDayLabel(d.date, i, t, currentLocale),
                      rain: d.rainfall_mm,
                    }))}
                    margin={{ top: 10, right: 0, left: -20, bottom: 0 }}
                  >
                    <XAxis
                      dataKey="day"
                      axisLine={false}
                      tickLine={false}
                      tick={{ fontSize: 12, fill: "#5B6B5F" }}
                    />
                    <YAxis
                      axisLine={false}
                      tickLine={false}
                      tick={{ fontSize: 12, fill: "#5B6B5F" }}
                    />
                    <Tooltip
                      cursor={{ fill: "#EFF2E7" }}
                      contentStyle={{
                        borderRadius: "6px",
                        border: "1px solid #D3DCC7",
                        background: "#FBFCF6",
                      }}
                      formatter={
                        ((val: any) => [
                          `${Number(val).toFixed(0)} mm`,
                          t("weather.rainfall", "Rainfall"),
                        ]) as any
                      }
                    />
                    <Bar dataKey="rain" radius={[4, 4, 0, 0]}>
                      {forecast.map((entry, index) => (
                        <Cell
                          key={`cell-${index}`}
                          fill={entry.rainfall_mm > 20 ? "#17603A" : "#7FA98F"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </AnimatedSection>
          )}
        </>
      )}
    </PageWrapper>
  );
}
