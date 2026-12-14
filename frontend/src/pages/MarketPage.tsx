// src/pages/MarketPage.tsx
import React, { useState, useMemo, useEffect } from "react";
import { useTranslation } from "react-i18next";
import { motion, AnimatePresence } from "framer-motion";
import {
  MagnifyingGlass,
  TrendUp,
  TrendDown,
  Minus,
  CaretDown,
  MapPin,
  X,
} from "phosphor-react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import PageWrapper from "../components/ui/PageWrapper";
import PageHeader from "../components/ui/PageHeader";
import { LoadingCard } from "../components/ui/LoadingCard";
import { useAppStore } from "../store/appStore";
import { priceService } from "../api/services";
import type { PriceResponse, PriceTrendsResponse } from "../api/types";

// ─── Types ────────────────────────────────────────────────────────────────────

interface CommodityPrice {
  id: number;
  name: string;
  emoji: string;
  price: number;
  changePercent: number;
  /** The mandi that actually reported the quote (never the user's district). */
  market: string;
  state: string;
  category: Category;
  unit: string;
  estimated: boolean;
  date: string;
  scope: PriceResponse["scope"];
  /** Loaded with the list; the expanded card reuses it instead of refetching. */
  trend: PriceTrendsResponse | null;
}

type SortKey = "name" | "price" | "change";
type Category =
  | "All"
  | "Cereals"
  | "Pulses"
  | "Vegetables"
  | "Spices"
  | "Oilseeds"
  | "Others";

const CATEGORIES: Category[] = [
  "All",
  "Cereals",
  "Pulses",
  "Vegetables",
  "Spices",
  "Oilseeds",
  "Others",
];

const COMMODITIES: { name: string; category: Category; emoji: string }[] = [
  { name: "Wheat", category: "Cereals", emoji: "🌾" },
  { name: "Maize", category: "Cereals", emoji: "🌽" },
  { name: "Rice", category: "Cereals", emoji: "🍚" },
  { name: "Soybean", category: "Oilseeds", emoji: "🫘" },
  { name: "Cotton", category: "Oilseeds", emoji: "☁️" },
  { name: "Tomato", category: "Vegetables", emoji: "🍅" },
  { name: "Onion", category: "Vegetables", emoji: "🧅" },
  { name: "Chickpea", category: "Pulses", emoji: "🫛" },
];

// ─── Price Change Indicator ───────────────────────────────────────────────────

function PriceChange({ changePercent }: { changePercent: number }) {
  if (changePercent > 0) {
    return (
      <span className="inline-flex items-center gap-1 price-up text-xs">
        <TrendUp size={12} weight="bold" aria-hidden="true" />+
        {changePercent.toFixed(1)}%
      </span>
    );
  }
  if (changePercent < 0) {
    return (
      <span className="inline-flex items-center gap-1 price-down text-xs">
        <TrendDown size={12} weight="bold" aria-hidden="true" />
        {changePercent.toFixed(1)}%
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 price-neutral text-xs">
      <Minus size={12} weight="bold" aria-hidden="true" />
      0.0%
    </span>
  );
}

// ─── Helpers ──────────────────────────────────────────────────────────────────

const getCropKey = (name: string) => {
  return name
    .toLowerCase()
    .replace(/ \( (.+) \)/, "_$1")
    .replace(/ /g, "_");
};

const LOCALES: Record<string, string> = {
  en: "en-IN",
  hi: "hi-IN",
  kn: "kn-IN",
  te: "te-IN",
  ta: "ta-IN",
  mr: "mr-IN",
};

// ─── Ledger Row ───────────────────────────────────────────────────────────────

function CommodityRow({
  item,
  isExpanded,
  onToggle,
}: {
  item: CommodityPrice;
  isExpanded: boolean;
  onToggle: () => void;
}) {
  const { t, i18n } = useTranslation();
  const currentLocale = LOCALES[i18n.language] || "en-IN";

  // Built from the series the list already fetched — no request on expand.
  const trendData = useMemo(
    () =>
      (item.trend?.points ?? []).map((point) => ({
        day: new Date(point.date).toLocaleDateString(currentLocale, {
          weekday: "short",
        }),
        price: point.modal_price,
      })),
    [item.trend, currentLocale],
  );
  const trendChange = item.trend?.summary?.change_pct ?? item.changePercent;
  const trendColor = trendChange >= 0 ? "#1F7047" : "#A82A22";
  const scopeNote =
    !item.estimated && item.scope === "state"
      ? t("market.scope_state", "state-wide")
      : !item.estimated && item.scope === "national"
        ? t("market.scope_national", "national")
        : null;
  const quoteDate = new Date(item.date).toLocaleDateString(currentLocale, {
    day: "2-digit",
    month: "short",
  });

  return (
    <li className="border-b border-farm-divider last:border-b-0">
      <motion.button
        onClick={onToggle}
        aria-expanded={isExpanded}
        className="w-full flex items-center gap-3 sm:gap-5 py-4 text-left hover:bg-surface-variant/40 transition-colors"
        whileTap={{ scale: 0.995 }}
      >
        <span
          className="text-xl sm:text-2xl leading-none shrink-0"
          aria-hidden="true"
        >
          {item.emoji}
        </span>

        <span className="flex-1 min-w-0">
          <span className="block font-poppins font-bold text-ink text-base sm:text-lg leading-tight truncate">
            {t(`crops.${getCropKey(item.name)}`, item.name)}
          </span>
          <span className="mt-0.5 flex items-center gap-1 text-ink-mute">
            <MapPin
              size={11}
              weight="bold"
              aria-hidden="true"
              className="shrink-0"
            />
            <span className="font-noto text-xs truncate">
              {item.market.replace(
                /\s*APMC/g,
                ` ${t("market.apmc_suffix", "APMC")}`,
              )}
              {scopeNote && (
                <span className="text-ink-mute/70"> · {scopeNote}</span>
              )}
              <span className="sm:hidden"> · {quoteDate}</span>
            </span>
          </span>
          {item.estimated && (
            <span className="mt-1 block text-[11px] font-noto text-ink-mute/80">
              {t("market.reference_label", "Reference estimate")}
            </span>
          )}
        </span>

        <span className="text-right shrink-0">
          <span className="figure block text-[1.35rem] sm:text-2xl leading-none">
            ₹{item.price.toLocaleString("en-IN")}
          </span>
          <span className="mt-1 hidden sm:flex items-center justify-end gap-1.5 text-[11px] text-ink-mute">
            <span className="font-noto">
              /{t(`market.unit.${item.unit}`, item.unit)}
            </span>
            {item.estimated ? (
              <PriceChange changePercent={item.changePercent} />
            ) : (
              <span className="font-noto">{quoteDate}</span>
            )}
          </span>
        </span>

        <motion.span
          animate={{ rotate: isExpanded ? 180 : 0 }}
          transition={{ duration: 0.2 }}
          className="shrink-0 text-ink-mute"
        >
          <CaretDown size={14} weight="bold" aria-hidden="true" />
        </motion.span>
      </motion.button>

      {/* Expanded detail panel */}
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={false}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.25 }}
            className="overflow-hidden"
          >
            <div className="px-1 pb-5 pt-3 border-t border-farm-divider">
              <div className="flex items-baseline justify-between gap-3 mb-2">
                <p className="font-poppins font-semibold text-ink text-sm">
                  {t("market.trend_title", {
                    unit: t(`market.unit.${item.unit}`, item.unit),
                  })}
                </p>
                {trendData.length > 0 && (
                  <span className="text-xs font-noto text-ink-mute">
                    {t("market.trend_summary_body", {
                      change: `${trendChange >= 0 ? "+" : ""}${trendChange.toFixed(1)}%`,
                      days: trendData.length,
                      defaultValue: "{{change}} over {{days}} days",
                    })}
                  </span>
                )}
              </div>

              {trendData.length === 0 ? (
                <p className="text-xs font-noto text-ink-mute py-8 text-center">
                  {t(
                    "market.trend_unavailable",
                    "Trend data is not available right now.",
                  )}
                </p>
              ) : (
                <>
                  <ResponsiveContainer width="100%" height={150}>
                    <LineChart
                      data={trendData}
                      margin={{ top: 6, right: 6, left: -18, bottom: 0 }}
                    >
                      <CartesianGrid
                        strokeDasharray="2 4"
                        stroke="#D3DCC7"
                        vertical={false}
                      />
                      <XAxis
                        dataKey="day"
                        tick={{ fontSize: 10, fontFamily: "Mukta" }}
                        tickLine={false}
                        axisLine={{ stroke: "#C9D3BF" }}
                      />
                      <YAxis
                        tick={{ fontSize: 10, fontFamily: "Mukta" }}
                        tickLine={false}
                        axisLine={false}
                        width={52}
                      />
                      <Tooltip
                        formatter={(v: any) => [
                          `₹${Number(v).toLocaleString("en-IN")}`,
                          t(`crops.${getCropKey(item.name)}`, item.name),
                        ]}
                        contentStyle={{
                          fontFamily: "Mukta",
                          fontSize: 12,
                          borderRadius: 6,
                          border: "1px solid #D3DCC7",
                          background: "#FBFCF6",
                        }}
                      />
                      <Line
                        type="monotone"
                        dataKey="price"
                        stroke={trendColor}
                        strokeWidth={2.5}
                        dot={false}
                        activeDot={{ r: 5, fill: trendColor, strokeWidth: 0 }}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                  <p className="text-[11px] text-ink-mute font-noto mt-2">
                    {item.trend?.source === "live"
                      ? t("market.trend_live", "Live market series.")
                      : t(
                          "market.trend_reference",
                          "Reference series derived from the reference price, not observed mandi history.",
                        )}
                  </p>
                </>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </li>
  );
}

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function MarketPage() {
  const { t, i18n } = useTranslation();
  const user = useAppStore((s) => s.user);
  const district = user?.district ?? "Dharwad";
  const state = user?.state ?? "Karnataka";

  const [search, setSearch] = useState("");
  const [category, setCategory] = useState<Category>("All");
  const [sortBy, setSortBy] = useState<SortKey>("name");
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const [showSort, setShowSort] = useState(false);
  // Real prices only; empty until the API answers.
  const [prices, setPrices] = useState<CommodityPrice[]>([]);
  const [pricesLoading, setPricesLoading] = useState(true);
  const [priceError, setPriceError] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const fetched: CommodityPrice[] = [];

    Promise.all(
      COMMODITIES.map((crop, idx) =>
        Promise.all([
          priceService.get({ commodity: crop.name, district, state }),
          priceService
            .trends({ commodity: crop.name, district, state, days: 7 })
            .catch(() => null),
        ])
          .then(([d, trend]) => {
            if (d.available && d.modal_price !== null) {
              fetched.push({
                id: idx + 1,
                name: crop.name,
                emoji: crop.emoji,
                price: Math.round(d.modal_price),
                // The trend is a reference series, so it only labels the
                // reference cards; a live quote must not show its movement.
                changePercent: trend?.summary?.change_pct ?? 0,
                trend,
                market:
                  d.market || `${district} ${t("market.apmc_suffix", "APMC")}`,
                state,
                category: crop.category,
                // API returns "INR/quintal"; the row renders its own ₹ and "/unit".
                unit: (d.unit ?? "quintal")
                  .replace(/^INR\s*\/\s*/i, "")
                  .toLowerCase(),
                estimated: d.estimated,
                date: d.date,
                scope: d.scope ?? null,
              });
            }
          })
          .catch(() => {}),
      ),
    ).then(() => {
      if (cancelled) return;
      setPricesLoading(false);
      if (fetched.length > 0) {
        setPrices(fetched);
      } else {
        setPriceError(true);
      }
    });

    return () => {
      cancelled = true;
    };
  }, [district, state, t]);

  const filtered = useMemo(() => {
    let data = prices;
    const query = search.trim().toLowerCase();
    if (query) {
      // Match the English commodity name and the localised label, so a Hindi
      // or Marathi farmer can search in their own script.
      data = data.filter(
        (d) =>
          d.name.toLowerCase().includes(query) ||
          t(`crops.${getCropKey(d.name)}`, d.name)
            .toLowerCase()
            .includes(query),
      );
    }
    if (category !== "All") {
      data = data.filter((d) => d.category === category);
    }
    return [...data].sort((a, b) => {
      if (sortBy === "name") return a.name.localeCompare(b.name);
      if (sortBy === "price") return b.price - a.price;
      if (sortBy === "change")
        return Math.abs(b.changePercent) - Math.abs(a.changePercent);
      return 0;
    });
  }, [search, category, sortBy, prices, t]);

  const liveCount = prices.filter((p) => !p.estimated).length;

  const topMover = useMemo(() => {
    if (prices.length === 0) return null;
    return prices.reduce((best, p) =>
      Math.abs(p.changePercent) > Math.abs(best.changePercent) ? p : best,
    );
  }, [prices]);

  const sortLabels: Record<SortKey, string> = {
    name: t("market.sort.name"),
    price: t("market.sort.price"),
    change: t("market.sort.change"),
  };

  const today = new Date().toLocaleDateString(
    LOCALES[i18n.language] || "en-IN",
    {
      day: "numeric",
      month: "long",
    },
  );

  return (
    <PageWrapper>
      <div className="page-frame">
        {/* ── Masthead ────────────────────────────────────────────────── */}
        <motion.div initial={false} animate={{ opacity: 1, y: 0 }}>
          <PageHeader
            title={t("market.title")}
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
              <span className="inline-flex items-center gap-1.5 rounded-sm bg-primary/10 border border-primary/25 px-2.5 py-1.5 text-xs font-poppins font-bold text-primary">
                <span
                  className="w-2 h-2 rounded-full bg-primary"
                  aria-hidden="true"
                />
                {liveCount > 0
                  ? t("market.live_count", {
                      count: liveCount,
                      defaultValue: "{{count}} live",
                    })
                  : t("market.reference_badge", "Reference")}
              </span>
            }
          />
        </motion.div>

        {/* ── The day's biggest move — a printed price board ───────────── */}
        {topMover && (
          <motion.section
            initial={false}
            animate={{ opacity: 1 }}
            aria-label={t("market.top_mover", "Top mover")}
            className="relative mb-5 rounded-md bg-ink text-surface overflow-hidden"
          >
            <div
              aria-hidden="true"
              className="absolute inset-y-0 left-0 w-1.5"
              style={{
                background: topMover.changePercent >= 0 ? "#E9A11B" : "#E06A4A",
              }}
            />
            <div className="pl-6 pr-5 py-5 sm:py-6 grid grid-cols-[1fr_auto] items-end gap-4">
              <div className="min-w-0">
                <p className="font-noto text-[11px] tracking-wide text-surface/55">
                  {t("market.top_mover", "Top mover")}
                </p>
                <p className="mt-1 font-poppins font-extrabold text-[1.6rem] sm:text-[2rem] leading-none text-surface truncate">
                  <span aria-hidden="true" className="mr-1.5">
                    {topMover.emoji}
                  </span>
                  {t(`crops.${getCropKey(topMover.name)}`, topMover.name)}
                </p>
                <p className="mt-2 font-noto text-xs sm:text-sm text-surface/60 truncate">
                  {topMover.market.replace(
                    /\s*APMC/g,
                    ` ${t("market.apmc_suffix", "APMC")}`,
                  )}
                </p>
              </div>
              <div className="text-right">
                <p className="figure text-[2.1rem] sm:text-[2.75rem] leading-none text-surface">
                  ₹{topMover.price.toLocaleString("en-IN")}
                </p>
                <p className="mt-1 font-noto text-[11px] text-surface/55">
                  {t("market.per_unit", {
                    unit: t(`market.unit.${topMover.unit}`, topMover.unit),
                    defaultValue: "per {{unit}}",
                  })}
                </p>
                <p
                  className="mt-2 inline-flex items-center gap-1 font-poppins font-bold text-sm"
                  style={{
                    color: topMover.changePercent >= 0 ? "#F0C05A" : "#F0A08C",
                  }}
                >
                  {topMover.changePercent >= 0 ? "▲" : "▼"}{" "}
                  {Math.abs(topMover.changePercent).toFixed(1)}%
                </p>
              </div>
            </div>
          </motion.section>
        )}

        {priceError && (
          <motion.div
            initial={false}
            animate={{ opacity: 1 }}
            className="mb-4 border border-accent-dark/40 bg-accent/10 rounded-md px-3 py-2.5 flex items-start gap-2"
          >
            <span aria-hidden="true">📡</span>
            <span className="font-noto text-xs text-soil">
              {t("market.using_cached")}
            </span>
          </motion.div>
        )}

        {/* ── Search ──────────────────────────────────────────────────── */}
        <motion.div
          initial={false}
          animate={{ opacity: 1 }}
          className="relative mb-3"
        >
          <MagnifyingGlass
            size={18}
            weight="bold"
            aria-hidden="true"
            className="absolute left-4 top-1/2 -translate-y-1/2 text-ink-mute"
          />
          <input
            type="text"
            placeholder={t("market.search_placeholder")}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label={t("market.search_placeholder")}
            className="input-field pl-11 pr-11"
          />
          {search && (
            <button
              type="button"
              onClick={() => setSearch("")}
              aria-label={t("market.clear_search", "Clear search")}
              className="absolute right-3 top-1/2 -translate-y-1/2 w-8 h-8 flex items-center justify-center rounded-sm text-ink-mute hover:text-ink hover:bg-surface-variant transition-colors"
            >
              <X size={16} weight="bold" />
            </button>
          )}
        </motion.div>

        {/* ── Categories + sort ───────────────────────────────────────── */}
        <motion.div
          initial={false}
          animate={{ opacity: 1 }}
          className="flex items-center gap-2 mb-4"
        >
          <div className="flex gap-1.5 overflow-x-auto scrollbar-hide flex-1 min-w-0 -mx-1 px-1">
            {CATEGORIES.map((cat) => {
              const active = category === cat;
              return (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setCategory(cat)}
                  aria-pressed={active}
                  className={`shrink-0 rounded-sm border px-3 py-2 text-sm font-poppins font-bold transition-colors duration-150 min-h-[44px] ${
                    active
                      ? "bg-ink text-surface border-ink"
                      : "bg-transparent text-ink-soft border-farm-divider hover:border-ink/40 hover:bg-surface"
                  }`}
                >
                  {t(`market.categories.${cat}` as any)}
                </button>
              );
            })}
          </div>

          <div className="relative shrink-0">
            <button
              type="button"
              onClick={() => setShowSort(!showSort)}
              aria-expanded={showSort}
              className="flex items-center gap-1 rounded-sm border border-farm-divider bg-surface px-3 py-2 text-sm font-poppins font-bold text-ink-soft hover:border-ink/40 transition-colors min-h-[44px]"
            >
              {sortLabels[sortBy]}
              <motion.span
                animate={{ rotate: showSort ? 180 : 0 }}
                transition={{ duration: 0.2 }}
              >
                <CaretDown size={12} weight="bold" aria-hidden="true" />
              </motion.span>
            </button>
            <AnimatePresence>
              {showSort && (
                <motion.div
                  initial={false}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  className="absolute right-0 top-full mt-1 bg-surface rounded-md border border-ink/25 shadow-card-hover z-20 overflow-hidden min-w-[132px]"
                >
                  {(Object.keys(sortLabels) as SortKey[]).map((key) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => {
                        setSortBy(key);
                        setShowSort(false);
                      }}
                      className={`block w-full text-left px-4 py-2.5 text-xs font-poppins font-semibold whitespace-nowrap hover:bg-surface-variant transition-colors ${
                        sortBy === key ? "text-primary" : "text-ink"
                      }`}
                    >
                      {sortLabels[key]}
                    </button>
                  ))}
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </motion.div>

        {/* ── Ledger ──────────────────────────────────────────────────── */}
        <motion.div initial={false} animate={{ opacity: 1 }} className="panel">
          {pricesLoading && prices.length === 0 ? (
            <div
              className="p-4 flex flex-col gap-3"
              role="status"
              aria-busy="true"
              aria-label={t("market.loading_prices", "Loading market prices")}
            >
              {[0, 1, 2, 3].map((i) => (
                <LoadingCard key={i} height="h-16" />
              ))}
            </div>
          ) : (
            <AnimatePresence mode="popLayout">
              {filtered.length === 0 ? (
                <motion.div
                  key="empty"
                  initial={false}
                  animate={{ opacity: 1 }}
                  className="px-6 py-12 text-center"
                >
                  <p className="font-poppins font-bold text-ink">
                    {t("market.no_results")}
                  </p>
                  <p className="text-ink-mute font-noto text-sm mt-1">
                    {t("market.try_different")}
                  </p>
                </motion.div>
              ) : (
                <ul className="px-4 sm:px-5">
                  {filtered.map((item) => (
                    <CommodityRow
                      key={item.id}
                      item={item}
                      isExpanded={expandedId === item.id}
                      onToggle={() =>
                        setExpandedId(expandedId === item.id ? null : item.id)
                      }
                    />
                  ))}
                </ul>
              )}
            </AnimatePresence>
          )}
        </motion.div>

        {/* ── Source note ─────────────────────────────────────────────── */}
        <p className="mt-4 border-t border-farm-divider pt-3 font-noto text-[11px] leading-snug text-ink-mute">
          {liveCount > 0
            ? t("market.data_source_note_live", {
                count: liveCount,
                total: prices.length,
                defaultValue:
                  "Live Agmarknet quotes for {{count}} of {{total}} commodities; the 7-day chart is a reference series, not observed history.",
              })
            : t("market.data_source_note", {
                defaultValue:
                  "Reference estimates unless a live APMC feed is configured. Not a live mandi quote.",
              })}
        </p>
      </div>
    </PageWrapper>
  );
}
