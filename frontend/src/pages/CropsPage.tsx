import React, { useState } from "react";
import { PageWrapper, AnimatedSection } from "../components/ui/PageWrapper";
import PageHeader from "../components/ui/PageHeader";
import {
  Leaf,
  MapPin,
  Drop,
  Info,
  ChatCircleText,
  CaretDown,
  CheckCircle,
} from "phosphor-react";
import { motion, AnimatePresence } from "framer-motion";
import { cropsService } from "../api/services";
import { useTranslation } from "react-i18next";
import { localizeNumber } from "../utils/localization";

export default function CropsPage() {
  const [step, setStep] = useState<1 | 2>(1);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [expandedCrop, setExpandedCrop] = useState<number | null>(null);
  const [recommendations, setRecommendations] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);
  const { t, i18n } = useTranslation();

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSubmitting(true);
    setError(null);

    const formData = new FormData(e.target as HTMLFormElement);
    const location = formData.get("location") as string;
    const soil_type = formData.get("soil_type") as string;
    const water_availability = formData.get("water") as string;
    const farmSizeNum = formData.get("farm_size") as string;
    const farmSizeUnit = formData.get("farm_size_unit") as string;
    const season = formData.get("season") as string;
    const n = formData.get("n") as string;
    const p = formData.get("p") as string;
    const k = formData.get("k") as string;
    const ph = formData.get("ph") as string;

    // The model needs real soil-test values; never submit invented defaults.
    if (!n || !p || !k) {
      setError(
        "Enter your soil test N, P and K values to get a recommendation.",
      );
      setIsSubmitting(false);
      return;
    }

    try {
      const response = await cropsService.recommend({
        N: Number(n),
        P: Number(p),
        K: Number(k),
        ph: ph ? Number(ph) : 6.5,
      });
      setRecommendations(
        response.recommendations.map((row) => ({
          name: row.crop,
          rank: row.rank,
          suitability: row.confidence,
        })),
      );
      setStep(2);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Failed to fetch crop recommendations. Please try again.",
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  const resetForm = () => {
    setStep(1);
    setRecommendations([]);
    setError(null);
  };

  return (
    <PageWrapper className="page-frame">
      <PageHeader
        title={t("crops_page.title")}
        subtitle={t("crops_page.subtitle")}
      />

      <AnimatePresence mode="wait">
        {step === 1 ? (
          <motion.form
            key="form"
            initial={false}
            animate={{ opacity: 1, x: 0 }}
            exit={{ opacity: 0, x: -20 }}
            onSubmit={handleSubmit}
            className="space-y-4"
          >
            <div className="panel p-5">
              <div className="space-y-4">
                {/* Location */}
                <div>
                  <label className="block text-base font-semibold text-ink mb-1.5">
                    {t("crops_page.farm_location")}
                  </label>
                  <div className="flex items-center bg-surface p-4 rounded-md border border-farm-divider focus-within:border-[#17603A]">
                    <MapPin className="text-[#17603A] mr-2" weight="fill" />
                    <input
                      type="text"
                      name="location"
                      required
                      defaultValue="Dharwad, Karnataka"
                      className="bg-transparent border-none outline-none w-full text-sm text-[#10241A]"
                    />
                  </div>
                </div>

                {/* Soil Type */}
                <div>
                  <label className="block text-base font-semibold text-ink mb-1.5">
                    {t("crops_page.soil_type")}
                  </label>
                  <div className="relative">
                    <select
                      name="soil_type"
                      className="w-full bg-surface p-4 rounded-md appearance-none outline-none text-sm text-[#10241A] focus:border-[#17603A] border border-farm-divider"
                    >
                      <option>
                        {t("crops_page.soil_types.Loamy", "Loamy")}
                      </option>
                      <option>
                        {t("crops_page.soil_types.Sandy", "Sandy")}
                      </option>
                      <option>{t("crops_page.soil_types.Clay", "Clay")}</option>
                      <option>
                        {t("crops_page.soil_types.Black", "Black")}
                      </option>
                      <option>{t("crops_page.soil_types.Red", "Red")}</option>
                      <option>
                        {t("crops_page.soil_types.Alluvial", "Alluvial")}
                      </option>
                    </select>
                    <CaretDown className="absolute right-3 top-3.5 text-[#5B6B5F] pointer-events-none" />
                  </div>
                </div>

                {/* Water Availability */}
                <div>
                  <label className="block text-base font-semibold text-ink mb-2">
                    {t("crops_page.water_availability")}
                  </label>
                  <div className="flex space-x-2">
                    {["Rainfed", "Irrigated", "Drip"].map((w) => (
                      <label key={w} className="flex-1">
                        <input
                          type="radio"
                          name="water"
                          value={w}
                          className="peer sr-only"
                          defaultChecked={w === "Rainfed"}
                        />
                        <div className="text-center min-h-[48px] flex items-center justify-center px-2 text-base bg-surface text-ink-mute rounded-md border border-farm-divider cursor-pointer peer-checked:bg-primary peer-checked:text-white transition-colors">
                          {t(`crops_page.water_types.${w}`, w)}
                        </div>
                      </label>
                    ))}
                  </div>
                </div>

                {/* Farm Size */}
                <div>
                  <label className="block text-base font-semibold text-ink mb-1.5">
                    {t("crops_page.farm_size")}
                  </label>
                  <div className="flex space-x-2">
                    <input
                      type="number"
                      name="farm_size"
                      required
                      defaultValue={2}
                      className="flex-1 bg-surface p-4 rounded-md outline-none text-sm text-[#10241A] focus:border-[#17603A] border border-farm-divider"
                    />
                    <div className="relative w-1/3">
                      <select
                        name="farm_size_unit"
                        className="w-full bg-surface p-4 rounded-md appearance-none outline-none text-sm text-[#10241A] focus:border-[#17603A] border border-farm-divider"
                      >
                        <option>
                          {t("crops_page.farm_units.Acres", "Acres")}
                        </option>
                        <option>
                          {t("crops_page.farm_units.Hectares", "Hectares")}
                        </option>
                      </select>
                      <CaretDown className="absolute right-3 top-3.5 text-[#5B6B5F] pointer-events-none" />
                    </div>
                  </div>
                </div>

                {/* Season */}
                <div>
                  <label className="block text-base font-semibold text-ink mb-2">
                    {t("crops_page.target_season")}
                  </label>
                  <div className="flex space-x-2">
                    {["Kharif", "Rabi", "Zaid"].map((s) => (
                      <label key={s} className="flex-1">
                        <input
                          type="radio"
                          name="season"
                          value={s}
                          className="peer sr-only"
                          defaultChecked={s === "Kharif"}
                        />
                        <div className="text-center min-h-[48px] flex items-center justify-center px-2 text-base bg-surface text-ink-mute rounded-md border border-farm-divider cursor-pointer peer-checked:bg-accent peer-checked:text-ink transition-colors font-medium">
                          {t(`crops_page.seasons.${s}`, s)}
                        </div>
                      </label>
                    ))}
                  </div>
                </div>

                {/* NPK Values */}
                <div>
                  <label className="block text-base font-semibold text-ink mb-1.5">
                    {t("crops_page.soil_npk_values")}
                  </label>
                  <div className="flex space-x-2">
                    {["N", "P", "K", "ph"].map((npk) => (
                      <div key={npk} className="flex-1 relative">
                        <span className="absolute left-2.5 top-3.5 text-[#5B6B5F] text-xs font-bold">
                          {npk === "ph" ? "pH" : npk}
                        </span>
                        <input
                          type="number"
                          name={npk.toLowerCase()}
                          step="any"
                          min={0}
                          max={npk === "ph" ? 14 : 2000}
                          placeholder="--"
                          className="w-full bg-surface p-3 pl-8 rounded-md outline-none text-base text-ink focus:border-primary border border-farm-divider"
                        />
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            {error && (
              <div className="notice-error">
                {error}
              </div>
            )}

            <button
              type="submit"
              disabled={isSubmitting}
              className="btn-primary w-full text-lg"
            >
              {isSubmitting ? (
                <div className="flex items-center space-x-2">
                  <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  <span>{t("crops_page.analyzing_data")}</span>
                </div>
              ) : (
                <>
                  <Leaf weight="fill" />
                  <span>{t("crops_page.get_recommendations")}</span>
                </>
              )}
            </button>
          </motion.form>
        ) : (
          <motion.div
            key="results"
            initial={false}
            animate={{ opacity: 1, x: 0 }}
            className="space-y-4"
          >
            <div className="flex justify-between items-center mb-2">
              <h2 className="section-title">
                {t("crops_page.top_recommendations")}
              </h2>
              <button
                onClick={resetForm}
                className="text-sm text-[#17603A] font-medium hover:underline"
              >
                {t("crops_page.edit_details")}
              </button>
            </div>

            {recommendations.map((crop, idx) => {
              const isExpanded = expandedCrop === idx;
              const badgeColors = ["bg-accent", "bg-ink-line", "bg-harvest"];
              const badgeColor = badgeColors[idx] || "bg-ink-line";

              return (
                <motion.div
                  key={idx}
                  initial={false}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: idx * 0.1 }}
                  className={`bg-surface rounded-md border-2 overflow-hidden transition-all ${idx === 0 ? "border-accent" : "border-farm-divider"}`}
                >
                  <div
                    className="p-4 cursor-pointer"
                    onClick={() => setExpandedCrop(isExpanded ? null : idx)}
                  >
                    <div className="flex justify-between items-start mb-3">
                      <div className="flex items-center space-x-3">
                        <div className="text-4xl bg-surface-variant w-14 h-14 rounded-md border border-farm-divider flex items-center justify-center">
                          {crop.emoji || "🌱"}
                        </div>
                        <div>
                          <div className="flex items-center space-x-2">
                            <h3 className="font-poppins font-bold text-lg text-[#10241A]">
                              {t(`crops.${crop.name.toLowerCase()}` as any, {
                                defaultValue: crop.name,
                              })}
                            </h3>
                            {idx < 3 && (
                              <span
                                className={`text-[11px] font-bold text-ink px-2 py-0.5 rounded-sm ${badgeColor}`}
                              >
                                #
                                {localizeNumber(
                                  crop.rank || idx + 1,
                                  i18n.language,
                                )}{" "}
                                {t("crops_page.match")}
                              </span>
                            )}
                          </div>
                          <div className="text-sm text-[#5B6B5F] flex items-center mt-0.5">
                            <span className="font-medium text-[#17603A]">
                              {localizeNumber(
                                Math.round((crop.suitability || 0.8) * 100),
                                i18n.language,
                              )}
                              % {t("crops_page.suitability")}
                            </span>
                          </div>
                        </div>
                      </div>
                      <CaretDown
                        className={`text-[#5B6B5F] transition-transform ${isExpanded ? "rotate-180" : ""}`}
                      />
                    </div>

                    <div className="progress-bar w-full mb-4">
                      <div
                        className="bg-primary h-full rounded-full transition-all duration-1000"
                        style={{ width: `${(crop.suitability || 0.8) * 100}%` }}
                      ></div>
                    </div>

                    <div className="grid grid-cols-2 gap-3 mb-2">
                      <div className="bg-surface-variant p-3 rounded-md">
                        <div className="text-xs text-[#5B6B5F] mb-0.5">
                          {t("crops_page.expected_yield")}
                        </div>
                        <div className="font-semibold text-[#10241A]">
                          {crop.expectedYield || "--"}
                        </div>
                      </div>
                      <div className="bg-accent/10 p-3 rounded-md border border-accent/30">
                        <div className="text-xs text-ink-mute mb-0.5">
                          {t("crops_page.est_profit")}
                        </div>
                        <div className="font-semibold text-harvest-dark">
                          {crop.profitEstimate
                            ? crop.profitEstimate.replace(
                                /[\d,]+/,
                                (match: string) =>
                                  localizeNumber(
                                    parseInt(match.replace(/,/g, ""), 10),
                                    i18n.language,
                                  ),
                              )
                            : "--"}
                        </div>
                      </div>
                    </div>

                    <AnimatePresence>
                      {isExpanded && (
                        <motion.div
                          initial={false}
                          animate={{ opacity: 1, height: "auto" }}
                          exit={{ opacity: 0, height: 0 }}
                          className="pt-3 border-t border-farm-divider mt-3"
                        >
                          <div className="grid grid-cols-2 gap-y-2 gap-x-4 text-sm mb-4">
                            <div className="flex items-center text-[#5B6B5F]">
                              <CheckCircle
                                size={16}
                                className="text-[#17603A] mr-1.5"
                              />{" "}
                              {t("crops_page.season")}:{" "}
                              <span className="text-[#10241A] font-medium ml-1">
                                {crop.season || "--"}
                              </span>
                            </div>
                            <div className="flex items-center text-[#5B6B5F]">
                              <Drop
                                size={16}
                                weight="fill"
                                className="text-sky mr-1.5"
                              />{" "}
                              {t("crops_page.water")}:{" "}
                              <span className="text-[#10241A] font-medium ml-1">
                                {crop.water || "--"}
                              </span>
                            </div>
                            <div className="flex items-center text-[#5B6B5F]">
                              <Info
                                size={16}
                                className="text-[#E9A11B] mr-1.5"
                              />{" "}
                              {t("crops_page.market")}:{" "}
                              <span className="text-[#10241A] font-medium ml-1">
                                {crop.marketPrice || "--"}
                              </span>
                            </div>
                            <div className="flex items-center text-[#5B6B5F]">
                              <CaretDown
                                size={16}
                                weight="bold"
                                className="text-ink-mute mr-1.5 transform -rotate-90"
                              />{" "}
                              {t("crops_page.duration")}:{" "}
                              <span className="text-[#10241A] font-medium ml-1">
                                {crop.duration || "--"}
                              </span>
                            </div>
                          </div>

                          <button className="w-full min-h-[48px] bg-surface-variant text-primary rounded-md font-semibold text-sm flex items-center justify-center hover:bg-primary hover:text-white transition-colors">
                            <ChatCircleText
                              weight="fill"
                              className="mr-2"
                              size={18}
                            />
                            {t("crops_page.ask_ai")}{" "}
                            {t(`crops.${crop.name.toLowerCase()}` as any, {
                              defaultValue: crop.name,
                            })}
                          </button>
                        </motion.div>
                      )}
                    </AnimatePresence>
                  </div>
                </motion.div>
              );
            })}
          </motion.div>
        )}
      </AnimatePresence>
    </PageWrapper>
  );
}
