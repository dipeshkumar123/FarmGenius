import React, { useMemo, useState, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import { PageWrapper, AnimatedSection } from "../components/ui/PageWrapper";
import PageHeader from "../components/ui/PageHeader";
import {
  MagnifyingGlass,
  CheckCircle,
  ArrowRight,
  Spinner,
} from "phosphor-react";
import { motion } from "framer-motion";
import { schemesService } from "../api/services";
import { useAppStore } from "../store/appStore";
import { useTranslation } from "react-i18next";
import { localizeNumber } from "../utils/localization";

interface SchemeCard {
  id: string;
  name: string;
  category: string;
  amount: string;
  eligibility: string;
  description: string;
  applyLink: string;
}

const color = "#17603A";

export default function SchemesPage() {
  const navigate = useNavigate();
  const { t, i18n } = useTranslation();
  const user = useAppStore((s) => s.user);
  const isOffline = useAppStore((s) => s.isOffline);

  const [search, setSearch] = useState("");
  const [activeCategory, setActiveCategory] = useState("All");
  const [schemes, setSchemes] = useState<SchemeCard[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchSchemes = async () => {
      setLoading(true);
      try {
        // The scheme list is national; the API's crop filter only matches words
        // in a scheme's own text, so sending the farmer's crop would hide every
        // scheme whenever that crop is never named.
        const state = user?.state ?? "";
        const res = await schemesService.list({ state });

        setSchemes(
          res.schemes.map((item) => ({
            id: item.scheme_name,
            name: item.scheme_name,
            category: item.category,
            amount: item.amount,
            eligibility: item.eligibility,
            description: item.description,
            applyLink: item.link,
          })),
        );
      } catch (error) {
        console.error("Error fetching schemes", error);
        setSchemes([]);
      } finally {
        setLoading(false);
      }
    };

    if (!isOffline) {
      fetchSchemes();
    } else {
      setSchemes([]);
      setLoading(false);
    }
  }, [user?.state, isOffline]);

  // Chips come from the categories the API actually returns so every one of
  // them can match at least one scheme.
  const categories = useMemo(
    () => ["All", ...Array.from(new Set(schemes.map((s) => s.category)))],
    [schemes],
  );

  const filteredSchemes = schemes.filter((s) => {
    const needle = search.trim().toLowerCase();
    const matchesSearch =
      !needle ||
      s.name.toLowerCase().includes(needle) ||
      s.description.toLowerCase().includes(needle);
    const matchesCategory =
      activeCategory === "All" || s.category === activeCategory;
    return matchesSearch && matchesCategory;
  });

  const handleApply = (link: string) => {
    if (link && (link.startsWith("http://") || link.startsWith("https://"))) {
      window.open(link, "_blank", "noopener,noreferrer");
    } else {
      alert(t("schemes.portal")); // Fallback message if link is missing or invalid
    }
  };

  return (
    <PageWrapper className="page-frame">
      <PageHeader title={t("schemes.title")} subtitle={t("schemes.subtitle")} />

      <AnimatedSection custom={1} className="mb-5">
        <div className="relative">
          <MagnifyingGlass
            size={20}
            className="absolute left-3 top-3 text-[#5B6B5F]"
          />
          <input
            type="text"
            placeholder={t("schemes.search")}
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="input-field pl-11"
          />
        </div>
      </AnimatedSection>

      {!loading && categories.length > 1 && (
        <AnimatedSection custom={2} className="mb-6">
          <div className="flex overflow-x-auto space-x-2 pb-2 -mx-4 px-4 hide-scrollbar">
            {categories.map((cat) => (
              <button
                key={cat}
                onClick={() => setActiveCategory(cat)}
                                  className={`whitespace-nowrap px-3.5 py-2 rounded-sm text-sm font-semibold transition-colors border min-h-[44px] ${
                  activeCategory === cat
                    ? "bg-[#17603A] text-white border-[#17603A]"
                    : "bg-surface text-ink-mute border-farm-divider hover:border-primary hover:text-primary"
                }`}
              >
                {t(`schemes.categories.${cat}` as any, { defaultValue: cat })}
              </button>
            ))}
          </div>
        </AnimatedSection>
      )}

      {loading ? (
        <div className="flex justify-center items-center py-10 text-[#17603A]">
          <Spinner className="animate-spin" size={32} />
          <span className="ml-3 font-medium">{t("schemes.loading")}</span>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 items-start">
          {filteredSchemes.length > 0 ? (
            filteredSchemes.map((scheme, idx) => (
              <AnimatedSection custom={3 + idx * 0.1} key={scheme.id}>
                <div
                  className="bg-surface rounded-md overflow-hidden flex flex-col relative border border-farm-divider border-l-4"
                  style={{ borderLeftColor: color }}
                >
                  <div className="p-4 flex-1">
                    <div className="flex justify-between items-start mb-2">
                      <div className="flex items-center space-x-2">
                        <span className="text-2xl" aria-hidden="true">
                          🏛️
                        </span>
                        <div>
                          <h2 className="font-poppins font-bold text-[#10241A] leading-tight">
                            {scheme.name}
                          </h2>
                          <span className="text-[11px] font-semibold px-2 py-0.5 rounded-sm border border-farm-divider bg-surface-variant/60 text-ink-mute inline-block mt-1">
                            {t(`schemes.categories.${scheme.category}` as any, {
                              defaultValue: scheme.category,
                            })}
                          </span>
                        </div>
                      </div>
                    </div>
                    <p className="text-sm text-[#10241A] mb-4 leading-relaxed line-clamp-2">
                      {scheme.description}
                    </p>

                    <div className="bg-surface-variant/40 border border-farm-divider rounded-sm p-3 grid grid-cols-1 gap-2 mb-4">
                      <div className="flex justify-between items-center text-sm">
                        <span className="text-[#5B6B5F]">
                          {t("schemes.benefit")}
                        </span>
                        <span className="font-semibold text-[#17603A]">
                          {scheme.amount.replace(/[\d,]+/g, (match: string) =>
                            localizeNumber(
                              parseInt(match.replace(/,/g, ""), 10),
                              i18n.language,
                            ),
                          )}
                        </span>
                      </div>
                      <div className="flex justify-between items-start text-sm">
                        <span className="text-[#5B6B5F] whitespace-nowrap mr-2">
                          {t("schemes.eligibility")}
                        </span>
                        <span className="font-medium text-[#10241A] text-right">
                          {scheme.eligibility}
                        </span>
                      </div>
                    </div>

                    <div className="flex space-x-3 mt-auto">
                      <button
                        onClick={() =>
                          navigate("/chat", {
                            state: {
                              prefill: t("schemes.chat_prefill", {
                                name: scheme.name,
                                state: user?.state || "Karnataka",
                              }),
                            },
                          })
                        }
                        className="flex-1 min-h-[48px] border border-primary text-primary rounded-md text-base font-semibold hover:bg-surface-variant transition-colors flex justify-center items-center"
                      >
                        <CheckCircle
                          weight="fill"
                          className="mr-1.5"
                          size={18}
                        />
                        {t("schemes.check_eligibility")}
                      </button>
                      <button
                        onClick={() => handleApply(scheme.applyLink)}
                        className="flex-1 min-h-[48px] bg-primary text-white rounded-md text-base font-semibold hover:bg-primary-dark transition-colors flex justify-center items-center"
                      >
                        {t("schemes.apply_now")}
                        <ArrowRight
                          weight="bold"
                          className="ml-1.5"
                          size={16}
                        />
                      </button>
                    </div>
                  </div>
                </div>
              </AnimatedSection>
            ))
          ) : (
            <motion.div
              initial={false}
              animate={{ opacity: 1 }}
              className="text-center py-10"
            >
              <div className="text-4xl mb-3">🔍</div>
              <h3 className="text-lg font-medium text-[#10241A]">
                {t("schemes.no_schemes")}
              </h3>
              <p className="text-[#5B6B5F]">{t("schemes.try_adjusting")}</p>
            </motion.div>
          )}
        </div>
      )}
    </PageWrapper>
  );
}
