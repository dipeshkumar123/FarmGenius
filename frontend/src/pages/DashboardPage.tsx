// src/pages/DashboardPage.tsx
import { useEffect, useState, useCallback } from "react";
import { useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  BellSimple,
  MapPin,
  Leaf as Plant,
  Scan,
  ChatCircleDots,
  ChartLineUp,
  CloudSun,
  Bank,
  Drop,
  Wind,
  Warning,
  Robot,
  MagnifyingGlass as Microscope,
  TrendUp,
  CaretRight,
  ArrowUp,
  ArrowDown,
  Minus,
} from "phosphor-react";
import { useTranslation } from "react-i18next";
import { useAppStore } from "../store/appStore";
import PageWrapper from "../components/ui/PageWrapper";
import PageHeader from "../components/ui/PageHeader";
import { historyService, priceService, weatherService } from "../api/services";
import { localizeNumber } from "../utils/localization";
import { translateAdvisory } from "../utils/weatherAdvisory";
import { translateCondition } from "../utils/weatherCondition";
import { useCurrentLocation } from "../hooks/useCurrentLocation";

// ─── Types ────────────────────────────────────────────────────────────────────

interface WeatherData {
  temp: number;
  condition: string;
  humidity: number;
  windKph: number;
  advisory: string;
  emoji: string;
}

interface PriceCard {
  id: string;
  crop: string;
  emoji: string;
  price: number;
  unit: string;
  change: number; // percent, negative = down, 0 = neutral
  source: "live" | "reference";
}

interface ActivityItem {
  id: string;
  icon: "ai" | "scan" | "price";
  text: string;
  timeAgo: string;
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

function iconForIntent(intent: string): ActivityItem["icon"] {
  if (intent.includes("disease")) return "scan";
  if (intent.includes("price")) return "price";
  return "ai";
}

function timeAgo(iso: string, lang: string): string {
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  const rtf = new Intl.RelativeTimeFormat(lang, { numeric: "auto" });
  if (seconds < 60) return rtf.format(-Math.round(seconds), "second");
  if (seconds < 3600) return rtf.format(-Math.round(seconds / 60), "minute");
  if (seconds < 86400) return rtf.format(-Math.round(seconds / 3600), "hour");
  return rtf.format(-Math.round(seconds / 86400), "day");
}

interface QuickAction {
  id: string;
  emoji: string;
  label: string;
  desc: string;
  route: string;
  colorFrom: string;
  colorTo: string;
}

const QUICK_ACTIONS: QuickAction[] = [
  {
    id: "crops",
    emoji: "🌱",
    label: "dashboard.actions.crop_advice",
    desc: "dashboard.actions.crop_desc",
    route: "/crops",
    colorFrom: "#17603A",
    colorTo: "#2E8B57",
  },
  {
    id: "scan",
    emoji: "🔬",
    label: "dashboard.actions.scan_disease",
    desc: "dashboard.actions.scan_desc",
    route: "/scan",
    colorFrom: "#1F5B72",
    colorTo: "#42A5F5",
  },
  {
    id: "chat",
    emoji: "💬",
    label: "dashboard.actions.ask_ai",
    desc: "dashboard.actions.ask_desc",
    route: "/chat",
    colorFrom: "#6A1B9A",
    colorTo: "#AB47BC",
  },
  {
    id: "market",
    emoji: "📈",
    label: "dashboard.actions.market_prices",
    desc: "dashboard.actions.market_desc",
    route: "/market",
    colorFrom: "#E65100",
    colorTo: "#FF8A65",
  },
  {
    id: "weather",
    emoji: "☁️",
    label: "dashboard.actions.weather",
    desc: "dashboard.actions.weather_desc",
    route: "/weather",
    colorFrom: "#006064",
    colorTo: "#26C6DA",
  },
  {
    id: "schemes",
    emoji: "🏛️",
    label: "dashboard.actions.schemes",
    desc: "dashboard.actions.schemes_desc",
    route: "/schemes",
    colorFrom: "#558B2F",
    colorTo: "#8BC34A",
  },
];

// ─── Sub-components ───────────────────────────────────────────────────────────

function ShimmerBlock({ className }: { className: string }) {
  return <div className={`shimmer rounded-md ${className}`} />;
}

function WeatherCardSkeleton() {
  return (
    <div className="panel p-5 flex flex-col gap-3 min-h-[150px]">
      <div className="flex items-start justify-between">
        <div className="space-y-2">
          <ShimmerBlock className="h-3 w-20" />
          <ShimmerBlock className="h-14 w-28" />
          <ShimmerBlock className="h-3.5 w-32" />
        </div>
        <ShimmerBlock className="h-14 w-14 rounded-sm" />
      </div>
      <ShimmerBlock className="h-3 w-3/4 mt-2" />
    </div>
  );
}

function PriceChangeBadge({ change, lang }: { change: number; lang: string }) {
  if (change > 0)
    return (
      <span className="inline-flex items-center gap-0.5 text-[11px] font-poppins font-bold text-farm-success">
        <ArrowUp size={10} weight="bold" aria-hidden="true" />
        {localizeNumber(change, lang)}%
      </span>
    );
  if (change < 0)
    return (
      <span className="inline-flex items-center gap-0.5 text-[11px] font-poppins font-bold text-farm-error">
        <ArrowDown size={10} weight="bold" aria-hidden="true" />
        {localizeNumber(Math.abs(change), lang)}%
      </span>
    );
  return (
    <span className="inline-flex items-center gap-0.5 text-[11px] font-poppins font-bold text-ink-mute">
      <Minus size={10} weight="bold" aria-hidden="true" />
      {localizeNumber(0, lang)}%
    </span>
  );
}

interface ActivityIconProps {
  type: ActivityItem["icon"];
}
function ActivityIcon({ type }: ActivityIconProps) {
  const base =
    "w-7 h-7 rounded-sm border border-farm-divider bg-surface-variant/70 flex items-center justify-center flex-shrink-0 text-ink-soft";
  if (type === "ai")
    return (
      <div className={base}>
        <Robot size={15} weight="regular" aria-hidden="true" />
      </div>
    );
  if (type === "scan")
    return (
      <div className={base}>
        <Microscope size={15} weight="regular" aria-hidden="true" />
      </div>
    );
  return (
    <div className={base}>
      <TrendUp size={15} weight="regular" aria-hidden="true" />
    </div>
  );
}

// ─── Animation Variants ───────────────────────────────────────────────────────

const sectionVariant = {
  hidden: { opacity: 0, y: 18 },
  visible: (i: number) => ({
    opacity: 1,
    y: 0,
    transition: { delay: i * 0.08, duration: 0.42 },
  }),
};

const cardStagger = {
  hidden: {},
  visible: { transition: { staggerChildren: 0.055 } },
};

const cardChild = {
  hidden: { opacity: 0, y: 16, scale: 0.96 },
  visible: { opacity: 1, y: 0, scale: 1, transition: { duration: 0.35 } },
};

// ─── Main Component ───────────────────────────────────────────────────────────

export default function DashboardPage() {
  const navigate = useNavigate();
  const { t, i18n } = useTranslation();
  const user = useAppStore((s) => s.user);
  const isOffline = useAppStore((s) => s.isOffline);

  const [weather, setWeather] = useState<WeatherData | null>(null);
  const [weatherLoading, setWeatherLoading] = useState(true);
  const [prices, setPrices] = useState<PriceCard[]>([]);
  const [pricesLoading, setPricesLoading] = useState(true);
  const [activity, setActivity] = useState<ActivityItem[]>([]);
  const notifCount = 0;

  const getGreeting = () => {
    const h = new Date().getHours();
    if (h < 12) return t("dashboard.good_morning");
    if (h < 17) return t("dashboard.good_afternoon");
    return t("dashboard.good_evening");
  };

  const today = new Date().toLocaleDateString(
    i18n.language === "hi" ? "hi-IN" : "en-IN",
    { day: "numeric", month: "long" },
  );
  const farmerName = user?.display_name ?? "Farmer";
  const {
    district,
    state,
    settled: locationSettled,
  } = useCurrentLocation({
    district: user?.district ?? "Dharwad",
    state: user?.state ?? "Karnataka",
  });

  const fetchWeather = useCallback(async () => {
    setWeatherLoading(true);
    try {
      const data = await weatherService.get({ district, state, days: 5 });
      const current = data.current;
      const rain = current.precipitation_mm;
      setWeather({
        temp: Math.round(current.temp_c),
        condition: current.condition,
        humidity: Math.round(current.humidity),
        windKph: Math.round(current.wind_kmh),
        advisory: data.advisories[0] ?? "",
        emoji:
          rain > 20
            ? "🌧️"
            : rain > 5
              ? "🌥️"
              : current.temp_c > 35
                ? "☀️"
                : "⛅",
      });
    } catch {
      setWeather(null);
    } finally {
      setWeatherLoading(false);
    }
  }, [district, state]);

  useEffect(() => {
    if (locationSettled) fetchWeather();
  }, [fetchWeather, locationSettled]);

  // Real activity from the signed-in user's history.
  useEffect(() => {
    let cancelled = false;
    historyService
      .list(3)
      .then((data) => {
        if (cancelled) return;
        setActivity(
          data.entries.map((entry) => ({
            id: entry.id,
            icon: iconForIntent(entry.intent),
            text: entry.query,
            timeAgo: timeAgo(entry.timestamp, i18n.language),
          })),
        );
      })
      .catch(() => {
        if (!cancelled) setActivity([]);
      });
    return () => {
      cancelled = true;
    };
  }, [i18n.language]);

  // Real mandi prices for a few staples; no fabricated fallback values.
  useEffect(() => {
    let cancelled = false;
    const emoji: Record<string, string> = {
      Wheat: "🌾",
      Rice: "🍚",
      Maize: "🌽",
      Soybean: "🫘",
      Cotton: "🌿",
    };
    Promise.all(
      Object.keys(emoji).map(async (crop) => {
        try {
          const price = await priceService.get({
            commodity: crop,
            district,
            state,
          });
          if (!price.available || price.modal_price === null) return null;
          // The quote endpoint has no previous price, so the day-over-day
          // figure comes from the reference trend series the market uses.
          // Only a reference price ever shows it, so a live quote skips the
          // extra request.
          const trend =
            price.source === "reference"
              ? await priceService
                  .trends({ commodity: crop, district, state, days: 7 })
                  .catch(() => null)
              : null;
          return {
            id: crop,
            crop,
            emoji: emoji[crop],
            price: Math.round(price.modal_price),
            unit: "₹/qtl",
            change: trend?.summary?.change_pct ?? 0,
            source: price.source,
          } as PriceCard;
        } catch {
          return null;
        }
      }),
    ).then((rows) => {
      if (cancelled) return;
      setPrices(rows.filter((row): row is PriceCard => row !== null));
      setPricesLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, [district, state]);

  return (
    <PageWrapper>
      <div className="page-frame space-y-6">
        {/* ── Offline banner ────────────────────────────────────────────── */}
        <AnimatePresence>
          {isOffline && (
            <motion.div
              initial={false}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="border border-accent-dark/40 bg-accent/10 text-soil rounded-md px-4 py-2.5 flex items-center gap-2 text-sm font-noto"
            >
              <Warning size={16} weight="fill" aria-hidden="true" />
              You&apos;re offline. Showing cached data.
            </motion.div>
          )}
        </AnimatePresence>

        {/* ── Masthead ──────────────────────────────────────────────────── */}
        <motion.div
          custom={0}
          variants={sectionVariant}
          initial={false}
          animate="visible"
        >
          <PageHeader
            title={`${getGreeting()}, ${farmerName}`}
            meta={
              <>
                <span className="inline-flex items-center gap-1">
                  <MapPin size={14} weight="fill" aria-hidden="true" />
                  {district}, {state}
                </span>
                <span aria-hidden="true" className="text-ink-mute/50">
                  ·
                </span>
                <span>{today}</span>
              </>
            }
            aside={
              <button
                type="button"
                onClick={() => navigate("/profile#alerts")}
                className="relative w-12 h-12 rounded-md border border-farm-divider bg-surface flex items-center justify-center hover:border-ink/40 transition-colors"
                aria-label={t("accessibility.notifications", "Notifications")}
              >
                <BellSimple
                  size={22}
                  weight="fill"
                  className="text-ink"
                  aria-hidden="true"
                />
                {notifCount > 0 && (
                  <span className="absolute -top-1 -right-1 min-w-[20px] h-5 px-1 rounded-full bg-farm-error text-white text-[11px] font-poppins font-bold flex items-center justify-center">
                    {notifCount}
                  </span>
                )}
              </button>
            }
          />
        </motion.div>

        {/* ── Weather ───────────────────────────────────────────────────── */}
        <motion.section
          custom={1}
          variants={sectionVariant}
          initial={false}
          animate="visible"
          aria-label={t("dashboard.actions.weather")}
        >
          {weatherLoading ? (
            <WeatherCardSkeleton />
          ) : weather ? (
            <button
              type="button"
              onClick={() => navigate("/weather")}
              className="relative w-full text-left rounded-md bg-ink text-surface overflow-hidden px-5 py-4 hover:bg-ink-soft transition-colors"
            >
              <div className="flex items-start justify-between gap-4">
                <div>
                  <p className="font-noto text-[11px] tracking-wide text-surface/55">
                    {t("dashboard.actions.weather")}
                  </p>
                  <p className="mt-1 flex items-baseline gap-0.5">
                    <span className="figure text-[3.6rem] sm:text-[4.25rem] leading-none text-surface">
                      {localizeNumber(weather.temp, i18n.language)}°
                    </span>
                    <span className="font-num text-2xl text-surface/60">C</span>
                  </p>
                  <p className="mt-1 font-poppins font-semibold text-surface text-[15px]">
                    {translateCondition(weather.condition, t)}
                  </p>
                </div>
                <span
                  className="text-5xl sm:text-6xl leading-none select-none"
                  role="img"
                  aria-label={translateCondition(weather.condition, t)}
                >
                  {weather.emoji}
                </span>
              </div>

              <div className="mt-3 flex items-center gap-4 font-noto text-xs text-surface/60">
                <span className="inline-flex items-center gap-1">
                  <Drop size={13} weight="bold" aria-hidden="true" />
                  {localizeNumber(weather.humidity, i18n.language)}%
                </span>
                <span className="inline-flex items-center gap-1">
                  <Wind size={13} weight="bold" aria-hidden="true" />
                  {localizeNumber(weather.windKph, i18n.language)} km/h
                </span>
              </div>

              {weather.advisory && (
                <p className="mt-3 pt-3 border-t border-dashed border-white/15 text-sm font-noto text-surface/75 leading-snug">
                  {translateAdvisory(weather.advisory, t)}
                </p>
              )}
              <span className="mt-3 inline-flex items-center gap-1 text-xs font-poppins font-bold text-accent">
                {t("dashboard.see_forecast")}
                <CaretRight size={12} weight="bold" aria-hidden="true" />
              </span>
            </button>
          ) : (
            <div className="panel px-5 py-6">
              <button
                type="button"
                onClick={fetchWeather}
                className="font-noto text-sm text-primary underline underline-offset-2"
              >
                {t("dashboard.failed_weather")}
              </button>
            </div>
          )}
        </motion.section>

        {/* ── Quick actions ─────────────────────────────────────────────── */}
        <motion.section
          custom={2}
          variants={sectionVariant}
          initial={false}
          animate="visible"
        >
          <div className="flex items-baseline justify-between border-b border-farm-divider pb-1.5 mb-3">
            <h2 className="font-poppins font-extrabold text-lg text-ink">
              {t("dashboard.quick_actions")}
            </h2>
          </div>
          <motion.div
            variants={cardStagger}
            initial={false}
            animate="visible"
            className="grid grid-cols-2 sm:grid-cols-3 gap-2.5"
          >
            {QUICK_ACTIONS.map((action) => (
              <motion.button
                key={action.id}
                variants={cardChild}
                whileTap={{ scale: 0.98 }}
                onClick={() => navigate(action.route)}
                className="group text-left min-h-[104px] p-4 rounded-md bg-surface border border-farm-divider
 hover:border-ink/45 hover:bg-surface-variant/40 transition-colors
 flex flex-col justify-between gap-2"
                aria-label={t(action.label)}
              >
                <span
                  className="w-10 h-10 rounded-md bg-primary/10 border border-primary/20 flex items-center justify-center text-xl leading-none"
                  aria-hidden="true"
                >
                  {action.emoji}
                </span>
                <span className="block">
                  <span className="block font-poppins font-bold text-[15px] text-ink leading-tight">
                    {t(action.label)}
                  </span>
                  <span className="mt-0.5 block font-noto text-xs text-ink-mute leading-snug">
                    {t(action.desc)}
                  </span>
                </span>
              </motion.button>
            ))}
          </motion.div>
        </motion.section>

        {/* ── Mandi prices ─────────────────────────────────────────────── */}
        <motion.section
          custom={3}
          variants={sectionVariant}
          initial={false}
          animate="visible"
        >
          <div className="flex items-baseline justify-between border-b border-farm-divider pb-1.5 mb-3">
            <h2 className="font-poppins font-extrabold text-lg text-ink">
              {t("dashboard.mandi_prices")}
            </h2>
            <button
              type="button"
              onClick={() => navigate("/market")}
              className="inline-flex items-center gap-0.5 px-2 py-3 -my-3 -mr-2 text-primary text-xs font-poppins font-bold hover:underline underline-offset-2"
            >
              {t("dashboard.view_all")}
              <CaretRight size={12} weight="bold" aria-hidden="true" />
            </button>
          </div>

          <div
            className="panel divide-y divide-farm-divider"
            role={pricesLoading ? "status" : undefined}
            aria-busy={pricesLoading || undefined}
            aria-label={
              pricesLoading
                ? t("dashboard.loading_prices", {
                    defaultValue: "Loading mandi prices",
                  })
                : undefined
            }
          >
            {pricesLoading &&
              [0, 1, 2, 3].map((i) => (
                <div
                  key={i}
                  aria-hidden="true"
                  className="flex items-center gap-3 px-4 py-3.5"
                >
                  <div className="shimmer h-6 w-6 rounded-sm" />
                  <div className="flex-1 space-y-1.5">
                    <div className="shimmer h-3 w-20 rounded-sm" />
                    <div className="shimmer h-2.5 w-12 rounded-sm" />
                  </div>
                  <div className="shimmer h-4 w-16 rounded-sm" />
                </div>
              ))}

            {!pricesLoading && prices.length === 0 && (
              <p className="px-4 py-4 font-noto text-sm text-ink-mute">
                {t("dashboard.no_prices", {
                  defaultValue:
                    "No reference prices available for this district right now.",
                })}
              </p>
            )}

            {prices.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => navigate("/market")}
                className="w-full flex items-center gap-3 px-4 py-3 text-left hover:bg-surface-variant/40 transition-colors"
              >
                <span className="text-lg leading-none" aria-hidden="true">
                  {p.emoji}
                </span>
                <span className="flex-1 min-w-0">
                  <span className="block font-poppins font-bold text-sm text-ink leading-tight truncate">
                    {t(`crops.${p.crop.toLowerCase()}` as any, {
                      defaultValue: p.crop,
                    })}
                  </span>
                  <span className="mt-0.5 block font-noto text-[11px] text-ink-mute">
                    {p.source === "live"
                      ? t("market.live_label")
                      : t("market.reference_label")}
                  </span>
                </span>
                <span className="text-right shrink-0">
                  <span className="figure block text-lg leading-none">
                    ₹{localizeNumber(p.price, i18n.language)}
                  </span>
                  <span className="mt-1 flex justify-end">
                    {p.source === "reference" ? (
                      <PriceChangeBadge
                        change={p.change}
                        lang={i18n.language}
                      />
                    ) : (
                      <span className="font-noto text-[10px] text-ink-mute">
                        {p.unit}
                      </span>
                    )}
                  </span>
                </span>
              </button>
            ))}
          </div>
        </motion.section>

        {/* ── Recent activity ───────────────────────────────────────────── */}
        <motion.section
          custom={4}
          variants={sectionVariant}
          initial={false}
          animate="visible"
          className="pb-4"
        >
          <div className="flex items-baseline justify-between border-b border-farm-divider pb-1.5 mb-3">
            <h2 className="font-poppins font-extrabold text-lg text-ink">
              {t("dashboard.recent_activity")}
            </h2>
          </div>

          <div className="panel divide-y divide-farm-divider">
            {activity.length === 0 && (
              <p className="px-4 py-4 font-noto text-sm text-ink-mute">
                {t("dashboard_activities.empty", {
                  defaultValue:
                    "No activity yet — ask the AI or scan a leaf to get started.",
                })}
              </p>
            )}
            {activity.map((item) => (
              <div key={item.id} className="flex items-center gap-3 px-4 py-3">
                <ActivityIcon type={item.icon} />
                <p className="flex-1 min-w-0 font-noto text-sm text-ink leading-snug truncate">
                  {item.text}
                </p>
                <span className="font-noto text-[11px] text-ink-mute shrink-0 ml-2">
                  {item.timeAgo}
                </span>
              </div>
            ))}
          </div>
        </motion.section>
      </div>
    </PageWrapper>
  );
}
