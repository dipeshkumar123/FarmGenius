// src/pages/ScanPage.tsx
import React, { useState, useCallback, useEffect, useRef } from "react";
import { useTranslation } from "react-i18next";
import { motion, AnimatePresence } from "framer-motion";
import { useDropzone } from "react-dropzone";
import { useNavigate } from "react-router-dom";
import {
  Camera,
  Image as ImageIcon,
  ArrowCounterClockwise,
  Chat,
  CheckCircle,
  WarningCircle,
  ShieldWarning,
  Pill,
  Leaf,
  Sun,
  MagnifyingGlass,
  Info,
  X,
} from "phosphor-react";
import PageWrapper from "../components/ui/PageWrapper";
import PageHeader from "../components/ui/PageHeader";
import { diseaseService } from "../api/services";
import type { DiseaseCoverage } from "../api/types";

// ─── Types ───────────────────────────────────────────────────────────────────

type ScanState = "idle" | "uploaded" | "processing" | "result" | "error";

interface Treatment {
  name: string;
  detail: string;
}

interface Alternative {
  name: string;
  crop: string;
  type: string;
  confidence: number;
}

interface ScanResult {
  /** True only when the backend named a disease above its thresholds. */
  detected: boolean;
  isHealthy: boolean;
  diseaseName: string | null;
  crop: string | null;
  diseaseType: string | null;
  confidence: number;
  severity: "Mild" | "Moderate" | "Severe";
  message: string | null;
  disclaimer: string;
  symptoms: string[];
  treatments: Treatment[];
  alternatives: Alternative[];
}

type ResultTab = "about" | "treatment" | "alternatives";

// ─── Sub-components ──────────────────────────────────────────────────────────

function ConfidenceBar({ value, label }: { value: number; label?: string }) {
  const { t } = useTranslation();
  const pct = Math.round(value * 100);
  const color = pct >= 85 ? "#17603A" : pct >= 70 ? "#E9A11B" : "#A82A22";

  return (
    <div className="w-full">
      {label && (
        <div className="flex justify-between mb-1">
          <span className="text-xs font-noto text-text-secondary">{label}</span>
          <span className="text-xs font-poppins font-bold" style={{ color }}>
            {pct}%
          </span>
        </div>
      )}
      <div className="h-2.5 rounded-full bg-surface-variant overflow-hidden">
        <motion.div
          initial={false}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.9, delay: 0.2 }}
          className="h-full rounded-full"
          style={{ backgroundColor: color }}
        />
      </div>
      {!label && (
        <p
          className="text-right text-xs font-poppins font-bold mt-1"
          style={{ color }}
        >
          {pct}% {t("scan.confidence")}
        </p>
      )}
    </div>
  );
}

function SeverityBadge({ severity }: { severity: ScanResult["severity"] }) {
  const { t } = useTranslation();
  const styles: Record<ScanResult["severity"], string> = {
    Mild: "bg-primary/10 text-primary border border-primary/25",
    Moderate: "bg-accent/20 text-accent-dark border border-accent/40",
    Severe: "bg-farm-error/10 text-farm-error border border-farm-error/30",
  };
  const icons: Record<ScanResult["severity"], React.ReactNode> = {
    Mild: <CheckCircle size={12} weight="fill" />,
    Moderate: <WarningCircle size={12} weight="fill" />,
    Severe: <ShieldWarning size={12} weight="fill" />,
  };

  return (
    <span className={`badge ${styles[severity]} text-xs`}>
      {icons[severity]} {t(`scan.severity.${severity}`)}
    </span>
  );
}

/** Shows the real state of the scan, never a severity for an unnamed result. */
function StateBadge({ result }: { result: ScanResult }) {
  const { t } = useTranslation();
  if (result.isHealthy) {
    return (
      <span className="badge bg-primary/10 text-primary border border-primary/25 text-xs">
        <CheckCircle size={12} weight="fill" /> {t("scan.healthy")}
      </span>
    );
  }
  if (!result.detected) {
    return (
      <span className="badge bg-accent/20 text-accent-dark border border-accent/40 text-xs">
        <Info size={12} weight="fill" /> {t("scan.uncertain")}
      </span>
    );
  }
  return <SeverityBadge severity={result.severity} />;
}

// ─── Upload tips ──────────────────────────────────────────────────────────────

const getTips = (t: any) => [
  { icon: <Sun size={14} weight="fill" aria-hidden="true" />, text: t("scan.tips.lighting") },
  { icon: <Leaf size={14} weight="fill" aria-hidden="true" />, text: t("scan.tips.single") },
  { icon: <MagnifyingGlass size={14} weight="bold" aria-hidden="true" />, text: t("scan.tips.symptoms") },
];

// ─── Main Page ────────────────────────────────────────────────────────────────

export default function ScanPage() {
  const navigate = useNavigate();
  const { t } = useTranslation();
  const tips = getTips(t);
  const [scanState, setScanState] = useState<ScanState>("idle");
  const [preview, setPreview] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [activeTab, setActiveTab] = useState<ResultTab>("about");
  const [coverage, setCoverage] = useState<DiseaseCoverage | null>(null);
  const progressRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Clean up preview URL on unmount
  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
      if (progressRef.current) clearInterval(progressRef.current);
    };
  }, [preview]);

  // Ask the backend what the bundled model really knows, instead of hardcoding.
  useEffect(() => {
    let alive = true;
    diseaseService
      .classes()
      .then((data) => {
        if (alive) setCoverage(data);
      })
      .catch(() => {
        if (alive) setCoverage(null);
      });
    return () => {
      alive = false;
    };
  }, []);

  const [file, setFile] = useState<File | null>(null);

  const onDrop = useCallback((acceptedFiles: File[]) => {
    const next = acceptedFiles[0];
    if (!next) return;
    setFile(next);
    setPreview(URL.createObjectURL(next));
    setScanState("uploaded");
  }, []);

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    accept: { "image/*": [".jpg", ".jpeg", ".png", ".webp"] },
    maxFiles: 1,
    maxSize: 10 * 1024 * 1024,
    noClick: false,
  });

  const [result, setResult] = useState<ScanResult | null>(null);

  const startProcessing = async () => {
    if (!file) return;
    setScanState("processing");
    setProgress(0);

    // Progress animation only; the real result is never fabricated.
    let p = 0;
    progressRef.current = setInterval(() => {
      p += 100 / 30;
      setProgress(Math.min(p, 90));
    }, 100);

    try {
      const data = await diseaseService.detect(file);
      const severityMap: Record<string, ScanResult["severity"]> = {
        none: "Mild",
        low: "Mild",
        medium: "Moderate",
        high: "Severe",
      };

      // Only render guidance the backend actually returned.
      const treatments: Treatment[] = [];
      for (const line of data.guidance ?? []) {
        const name = line === data.treatment.organic
          ? t("scan.organic")
          : line === data.treatment.chemical
            ? t("scan.chemical")
            : t("scan.guidance");
        treatments.push({ name, detail: line });
      }

      const scanRes: ScanResult = {
        detected: data.detected,
        isHealthy: data.is_healthy,
        diseaseName: data.disease_name ?? null,
        crop: data.crop ?? null,
        diseaseType: data.disease_type ?? null,
        confidence: data.confidence,
        severity: severityMap[data.severity] ?? "Mild",
        message: data.message ?? null,
        disclaimer: data.model?.disclaimer ?? "",
        symptoms: data.symptoms ?? [],
        treatments,
        // The named disease is already the headline, so list only the others.
        alternatives: (data.top_predictions ?? [])
          .filter((row) => row.confidence >= 0.01)
          .filter((row) => !data.detected || row.disease_name !== data.disease_name)
          .map((row) => ({
            name: row.disease_name,
            crop: row.crop,
            type: row.disease_type ?? "",
            confidence: row.confidence,
          })),
      };

      setResult(scanRes);
      setActiveTab("about");
      if (progressRef.current) clearInterval(progressRef.current);
      setProgress(100);
      setTimeout(() => setScanState("result"), 400);
    } catch (error) {
      console.error("Disease detection failed:", error);
      if (progressRef.current) clearInterval(progressRef.current);
      setProgress(100);
      setResult(null);
      setScanState("error");
    }
  };

  const reset = () => {
    setScanState("idle");
    setPreview(null);
    setResult(null);
    setFile(null);
    setProgress(0);
    setActiveTab("about");
    if (progressRef.current) clearInterval(progressRef.current);
  };

  const resultTitle = (res: ScanResult) => {
    if (res.detected && res.diseaseName) return res.diseaseName;
    if (res.isHealthy) return t("scan.healthy_title");
    return t("scan.no_diagnosis");
  };

  const askAI = () => {
    if (!result) return;
    navigate("/chat", {
      state: {
        prefill: `I found ${resultTitle(result)} on my plants. What should I do?`,
      },
    });
  };

  const tabLabels: { key: ResultTab; label: string }[] = [
    { key: "about", label: t("scan.tabs.about") },
    ...(result?.detected
      ? [{ key: "treatment" as ResultTab, label: t("scan.tabs.treatment") }]
      : []),
    { key: "alternatives", label: t("scan.tabs.alternatives") },
  ];

  const displayResult = result;

  return (
    <PageWrapper noPadding>
      <div className="page-frame">
        <PageHeader title={t("scan.title")} subtitle={t("scan.subtitle")} />

        <AnimatePresence mode="wait">
          {/* ── IDLE STATE ─────────────────────────────────────────────────── */}
          {scanState === "idle" && (
            <motion.div
              key="idle"
              initial={false}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.35 }}
            >
              {/* Dropzone */}
              <div
                {...(getRootProps() as any)}
                className={`border-2 border-dashed rounded-md p-6 text-center cursor-pointer transition-colors duration-150 min-h-[260px] flex flex-col items-center justify-center gap-4
 ${
   isDragActive
     ? "border-primary bg-surface-variant shadow-inner"
     : "border-farm-divider bg-surface hover:border-primary hover:bg-surface-variant/50"
 }`}
              >
                <input {...getInputProps()} />
                <motion.div
                  animate={
                    isDragActive
                      ? { scale: 1.1, rotate: 5 }
                      : { scale: 1, rotate: 0 }
                  }
                  transition={{ type: "spring", stiffness: 300 }}
                >
                  <Camera
                    size={56}
                    weight="regular"
                    className={
                      isDragActive ? "text-primary" : "text-primary"
                    }
                    aria-hidden="true"
                  />
                </motion.div>
                <div>
                  <p className="font-poppins font-semibold text-text-primary text-base">
                    {isDragActive
                      ? t("scan.drag_active")
                      : t("scan.drag_inactive")}
                  </p>
                  <p className="text-text-secondary font-noto text-sm mt-1">
                    {t("scan.browse_gallery")}
                  </p>
                </div>
                <div className="flex gap-4 mt-2">
                  {tips.map(({ icon, text }) => (
                    <div
                      key={text}
                      className="flex items-center gap-1.5 text-xs font-noto text-text-secondary"
                    >
                      <span>{icon}</span>
                      <span>{text}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Action buttons — use open() so only one dialog opens */}
              <div className="flex gap-3 mt-4">
                <motion.button
                  type="button"
                  onClick={open}
                  whileHover={{ scale: 1.03 }}
                  whileTap={{ scale: 0.96 }}
                  className="flex-1 flex items-center justify-center gap-2 bg-primary text-white font-poppins font-semibold py-3 px-4 rounded-full shadow-card hover:shadow-card-hover transition-all"
                >
                  <Camera size={20} weight="fill" />
                  {t("scan.take_photo")}
                </motion.button>
                <motion.button
                  type="button"
                  onClick={open}
                  whileHover={{ scale: 1.03 }}
                  whileTap={{ scale: 0.96 }}
                  className="flex-1 flex items-center justify-center gap-2 btn-secondary"
                >
                  <ImageIcon size={20} weight="fill" />
                  {t("scan.browse")}
                </motion.button>
              </div>

              {/* Info card — real coverage from the backend */}
              <motion.div
                initial={false}
                animate={{ opacity: 1 }}
                transition={{ delay: 0.3 }}
                className="mt-5 bg-surface-variant rounded-md p-4 flex gap-3"
              >
                <Leaf
                  size={22}
                  weight="fill"
                  className="text-primary shrink-0 mt-0.5"
                />
                <div>
                  <p className="font-poppins font-semibold text-text-primary text-sm">
                    {coverage
                      ? t("scan.detected_count", { total: coverage.conditions })
                      : t("scan.coverage_unavailable")}
                  </p>
                  {coverage && coverage.crops.length > 0 && (
                    <p className="text-text-secondary font-noto text-xs mt-0.5">
                      {t("scan.detected_crops", {
                        crops: coverage.crops.join(", "),
                      })}
                    </p>
                  )}
                </div>
              </motion.div>
            </motion.div>
          )}

          {/* ── UPLOADED STATE ─────────────────────────────────────────────── */}
          {scanState === "uploaded" && preview && (
            <motion.div
              key="uploaded"
              initial={false}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.95 }}
              transition={{ duration: 0.35 }}
              className="flex flex-col gap-4"
            >
              <div className="relative rounded-md overflow-hidden border border-farm-divider">
                <img
                  src={preview}
                  alt="Uploaded leaf"
                  className="w-full max-h-72 object-cover"
                />
                <button
                  onClick={reset}
                  className="absolute top-3 right-3 bg-black/50 text-white rounded-full p-1.5 hover:bg-black/70 transition"
                >
                  <X size={16} weight="bold" />
                </button>
              </div>
              <p className="text-center font-noto text-text-secondary text-sm">
                {t("scan.looks_good")}
              </p>
              <motion.button
                whileHover={{ scale: 1.03 }}
                whileTap={{ scale: 0.97 }}
                onClick={startProcessing}
                className="btn-primary w-full text-base flex items-center justify-center gap-2 py-4"
              >
                {t("scan.analyze")}
              </motion.button>
              <button onClick={reset} className="btn-ghost w-full">
                {t("scan.choose_different")}
              </button>
            </motion.div>
          )}

          {/* ── PROCESSING STATE ───────────────────────────────────────────── */}
          {scanState === "processing" && preview && (
            <motion.div
              key="processing"
              initial={false}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.35 }}
              className="flex flex-col items-center gap-6"
            >
              {/* Blurred image with scanning overlay */}
              <div
                className="relative w-full rounded-md overflow-hidden border border-farm-divider"
                style={{ height: 280 }}
              >
                <img
                  src={preview}
                  alt="Scanning"
                  className="w-full h-full object-cover"
                  style={{ filter: "blur(3px) brightness(0.7)" }}
                />
                {/* Scanning line */}
                <motion.div
                  animate={{ top: ["0%", "100%"] }}
                  transition={{
                    duration: 2,
                    repeat: Infinity,
                    repeatType: "reverse",
                  }}
                  className="absolute left-0 right-0 h-1 bg-primary/80 shadow-lg"
                  style={{ boxShadow: "0 0 16px 4px rgba(46,125,50,0.6)" }}
                />
                {/* Center overlay text */}
                <div className="absolute inset-0 flex flex-col items-center justify-center text-white">
                  <motion.div
                    animate={{ rotate: 360 }}
                    transition={{ duration: 2, repeat: Infinity }}
                    className="w-12 h-12 rounded-full border-4 border-white/30 border-t-white mb-3"
                  />
                  <p className="font-poppins font-bold text-lg drop-shadow">
                    {t("scan.analyzing_title")}
                  </p>
                  <p className="font-noto text-sm text-white/80 drop-shadow">
                    {coverage
                      ? t("scan.analyzing_desc", { total: coverage.conditions })
                      : t("scan.analyzing_patterns")}
                  </p>
                </div>
              </div>

              {/* Progress bar */}
              <div className="w-full">
                <div className="flex justify-between text-xs font-noto text-text-secondary mb-1.5">
                  <span>{t("scan.analyzing_patterns")}</span>
                  <span className="font-poppins font-bold text-primary">
                    {Math.round(progress)}%
                  </span>
                </div>
                <div className="h-3 rounded-full bg-surface-variant overflow-hidden">
                  <motion.div
                    className="h-full rounded-full bg-gradient-primary"
                    style={{ width: `${progress}%` }}
                    transition={{ duration: 0.1 }}
                  />
                </div>
              </div>

              <p className="text-text-secondary font-noto text-sm text-center">
                {t("scan.takes_time")}
              </p>
            </motion.div>
          )}

          {/* ── ERROR STATE ────────────────────────────────────────────────── */}
          {scanState === "error" && (
            <motion.div
              key="error"
              initial={false}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.35 }}
              className="flex flex-col items-center gap-5 py-8 text-center"
            >
              <div className="w-20 h-20 rounded-md bg-farm-error/10 border border-farm-error/25 flex items-center justify-center">
                <WarningCircle
                  size={40}
                  weight="fill"
                  className="text-farm-error"
                />
              </div>
              <div>
                <h2 className="font-poppins font-bold text-lg text-text-primary">
                  {t("scan.failed_title")}
                </h2>
                <p className="font-noto text-sm text-text-secondary mt-1 max-w-xs">
                  {t("scan.failed_desc")}
                </p>
              </div>
              <motion.button
                whileHover={{ scale: 1.03 }}
                whileTap={{ scale: 0.97 }}
                onClick={reset}
                className="btn-primary w-full flex items-center justify-center gap-2 py-4 text-base"
              >
                <ArrowCounterClockwise size={20} weight="bold" />
                {t("scan.try_again")}
              </motion.button>
            </motion.div>
          )}

          {/* ── RESULT STATE ───────────────────────────────────────────────── */}
          {scanState === "result" && displayResult && (
            <motion.div
              key="result"
              initial={false}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45 }}
              className="flex flex-col gap-5"
            >
              {/* Uploaded image (no invented lesion overlay) */}
              {preview && (
                <div className="relative rounded-md overflow-hidden border border-farm-divider">
                  <img
                    src={preview}
                    alt="Scanned crop"
                    className="w-full max-h-60 object-cover"
                  />
                  {/* Overlay badge */}
                  <div className="absolute top-3 left-3">
                    <StateBadge result={displayResult} />
                  </div>
                </div>
              )}

              {/* Disease info card */}
              <motion.div
                initial={false}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.15 }}
                className="card p-4"
              >
                <div className="flex items-start justify-between gap-2 mb-3">
                  <div>
                    <h2 className="font-poppins font-bold text-xl text-text-primary">
                      {resultTitle(displayResult)}
                    </h2>
                    {displayResult.crop && (
                      <p className="text-text-secondary font-noto text-sm mt-0.5">
                        {t("scan.crop")}:{" "}
                        <span className="text-primary font-semibold">
                          {displayResult.crop}
                        </span>
                      </p>
                    )}
                    {displayResult.detected && displayResult.diseaseType && (
                      <p className="text-text-secondary font-noto text-sm">
                        {t("scan.type")}:{" "}
                        <span className="text-primary font-semibold">
                          {displayResult.diseaseType}
                        </span>
                      </p>
                    )}
                  </div>
                  <StateBadge result={displayResult} />
                </div>
                <ConfidenceBar
                  value={displayResult.confidence}
                  label={t("scan.detection_confidence")}
                />
              </motion.div>

              {/* Abstention / healthy explanation from the backend */}
              {displayResult.message && (
                <motion.div
                  initial={false}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.2 }}
                  className={`card p-4 flex gap-3 ${
                    displayResult.isHealthy
                      ? "bg-primary/5 border border-primary/20"
                      : "bg-accent/10 border border-accent/30"
                  }`}
                >
                  {displayResult.isHealthy ? (
                    <CheckCircle
                      size={20}
                      weight="fill"
                      className="text-primary shrink-0 mt-0.5"
                    />
                  ) : (
                    <Info
                      size={20}
                      weight="fill"
                      className="text-accent-dark shrink-0 mt-0.5"
                    />
                  )}
                  <p className="font-noto text-text-primary text-sm leading-relaxed">
                    {displayResult.message}
                  </p>
                </motion.div>
              )}

              {/* Tabs */}
              <motion.div
                initial={false}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.25 }}
              >
                {/* Tab headers */}
                <div className="flex gap-1 bg-surface-variant rounded-md p-1 mb-4 overflow-x-auto scrollbar-hide">
                  {tabLabels.map(({ key, label }) => (
                    <button
                      key={key}
                      onClick={() => setActiveTab(key)}
                      className={`shrink-0 px-3 py-2 rounded-md text-xs font-poppins font-semibold transition-all duration-200 whitespace-nowrap
 ${
   activeTab === key
     ? "bg-surface text-primary "
     : "text-text-secondary hover:text-text-primary"
 }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {/* Tab content */}
                <AnimatePresence mode="wait">
                  <motion.div
                    key={activeTab}
                    initial={false}
                    animate={{ opacity: 1, x: 0 }}
                    exit={{ opacity: 0, x: -10 }}
                    transition={{ duration: 0.22 }}
                  >
                    {activeTab === "about" && (
                      <div className="card p-4 flex flex-col gap-4">
                        {displayResult.symptoms.length > 0 ? (
                          <div>
                            <h3 className="font-poppins font-semibold text-text-primary text-sm mb-2">
                              {t("scan.symptoms")}
                            </h3>
                            <div className="flex flex-col gap-2">
                              {displayResult.symptoms.map((item, i) => (
                                <div
                                  key={i}
                                  className="flex items-start gap-2"
                                >
                                  <CheckCircle
                                    size={16}
                                    weight="fill"
                                    className="text-primary shrink-0 mt-0.5"
                                  />
                                  <p className="font-noto text-text-primary text-sm leading-relaxed">
                                    {item}
                                  </p>
                                </div>
                              ))}
                            </div>
                          </div>
                        ) : (
                          !displayResult.isHealthy && (
                            <p className="font-noto text-text-secondary text-sm leading-relaxed">
                              {t("scan.no_symptoms")}
                            </p>
                          )
                        )}
                        {displayResult.disclaimer && (
                          <p className="font-noto text-text-secondary text-xs leading-relaxed border-t border-farm-divider pt-3">
                            {displayResult.disclaimer}
                          </p>
                        )}
                      </div>
                    )}

                    {activeTab === "treatment" && displayResult.detected && (
                      <div className="flex flex-col gap-3">
                        {displayResult.treatments.length === 0 && (
                          <div className="card p-4">
                            <p className="font-noto text-text-secondary text-sm leading-relaxed">
                              {t("scan.no_treatment")}
                            </p>
                          </div>
                        )}
                        {displayResult.treatments.map((trt, i) => (
                          <motion.div
                            key={`${trt.name}-${i}`}
                            initial={false}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{ delay: i * 0.1 }}
                            className="card p-4"
                          >
                            <div className="flex items-center gap-2 mb-2">
                              <Pill
                                size={18}
                                weight="fill"
                                className="text-primary"
                              />
                              <h3 className="font-poppins font-semibold text-text-primary text-sm">
                                {trt.name}
                              </h3>
                            </div>
                            <p className="font-noto text-text-primary text-sm leading-relaxed">
                              {trt.detail}
                            </p>
                          </motion.div>
                        ))}
                      </div>
                    )}

                    {activeTab === "alternatives" && (
                      <div className="card p-4 flex flex-col gap-3">
                        <p className="font-noto text-text-secondary text-xs">
                          {t("scan.alternatives_hint")}
                        </p>
                        {displayResult.alternatives.length === 0 && (
                          <p className="font-noto text-text-secondary text-sm">
                            {t("scan.no_alternatives")}
                          </p>
                        )}
                        {displayResult.alternatives.map((alt, i) => (
                          <div
                            key={`${alt.name}-${i}`}
                            className="flex items-start justify-between gap-3 border-b border-farm-divider last:border-0 pb-3 last:pb-0"
                          >
                            <div>
                              <p className="font-poppins font-semibold text-text-primary text-sm">
                                {alt.name}
                              </p>
                              <p className="font-noto text-text-secondary text-xs">
                                {alt.crop}
                                {alt.type ? ` · ${alt.type}` : ""}
                              </p>
                            </div>
                            <span className="font-poppins font-bold text-sm text-primary shrink-0">
                              {Math.round(alt.confidence * 100)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </motion.div>
                </AnimatePresence>
              </motion.div>

              {/* Action buttons */}
              <motion.div
                initial={false}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.35 }}
                className="flex flex-col gap-3 pb-4"
              >
                <motion.button
                  whileHover={{ scale: 1.02 }}
                  whileTap={{ scale: 0.97 }}
                  onClick={askAI}
                  className="btn-primary w-full flex items-center justify-center gap-2 py-4 text-base"
                >
                  <Chat size={20} weight="fill" />
                  {t("scan.ask_ai")}
                </motion.button>
                <motion.button
                  whileHover={{ scale: 1.02 }}
                  whileTap={{ scale: 0.97 }}
                  onClick={reset}
                  className="btn-secondary w-full flex items-center justify-center gap-2 py-4"
                >
                  <ArrowCounterClockwise size={20} weight="bold" />
                  {t("scan.scan_another")}
                </motion.button>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </PageWrapper>
  );
}
