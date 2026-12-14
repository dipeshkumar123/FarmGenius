// src/components/layout/AppShell.tsx
import { useState, useRef, useEffect } from "react";
import { Outlet, NavLink, useLocation, useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  House,
  ChatCircleText,
  Scan,
  ChartLineUp,
  UserCircle,
  Leaf,
  WifiSlash,
  Bell,
  CaretDown,
  SignOut,
  Gear,
  Globe,
  Sun,
  Flower,
  FileText,
  Check,
} from "phosphor-react";
import { useTranslation } from "react-i18next";
import { useAppStore } from "../../store/appStore";
import {
  alertsService,
  authService,
  preferencesService,
} from "../../api/services";

// ─────────────────────────────────────────────────────────────
// Types
// ─────────────────────────────────────────────────────────────
interface NavItem {
  to: string;
  icon: React.ElementType;
  label: string;
  isFab?: boolean;
}

interface DesktopNavItem {
  to: string;
  icon: React.ElementType;
  label: string;
}

interface LanguageOption {
  code: string;
  label: string;
  nativeLabel: string;
}

// ─────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────
const mobileNavItems: NavItem[] = [
  { to: "/dashboard", icon: House, label: "nav.home" },
  { to: "/market", icon: ChartLineUp, label: "nav.market" },
  { to: "/scan", icon: Scan, label: "nav.scan" },
  { to: "/chat", icon: ChatCircleText, label: "nav.chat" },
  { to: "/profile", icon: UserCircle, label: "nav.profile" },
];

const desktopNavItems: DesktopNavItem[] = [
  { to: "/dashboard", icon: House, label: "nav.home" },
  { to: "/chat", icon: ChatCircleText, label: "nav.chat" },
  {
    to: "/market",
    icon: ChartLineUp,
    label: "dashboard.actions.market_prices",
  },
  { to: "/weather", icon: Sun, label: "dashboard.actions.weather" },
  { to: "/crops", icon: Flower, label: "nav.crops" },
  { to: "/schemes", icon: FileText, label: "dashboard.actions.schemes" },
];

const languageOptions: LanguageOption[] = [
  { code: "en", label: "English", nativeLabel: "EN" },
  { code: "hi", label: "Hindi", nativeLabel: "हि" },
  { code: "kn", label: "Kannada", nativeLabel: "ಕ" },
  { code: "te", label: "Telugu", nativeLabel: "తె" },
  { code: "ta", label: "Tamil", nativeLabel: "த" },
  { code: "mr", label: "Marathi", nativeLabel: "म" },
];

// ─────────────────────────────────────────────────────────────
// Sub-components
// ─────────────────────────────────────────────────────────────

/** Offline warning banner that slides down from the top */
function OfflineBanner() {
  const { t } = useTranslation();
  return (
    <motion.div
      initial={{ y: -50, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      exit={{ y: -50, opacity: 0 }}
      transition={{ type: "spring", stiffness: 400, damping: 30 }}
      className="bg-accent/15 border-b border-accent/40 px-4 py-2 flex items-center gap-2 text-sm text-soil z-50 relative"
    >
      <WifiSlash size={18} weight="fill" className="shrink-0 text-accent-dark" />
      <span className="font-noto">{t("dashboard.offline_mode")}</span>
      <span className="ml-auto text-xs text-accent-dark font-poppins font-semibold">
        {t("dashboard.no_internet")}
      </span>
    </motion.div>
  );
}

/** Language selector dropdown */
function LanguageSelector() {
  const { t } = useTranslation();
  const { language, setLanguage, status } = useAppStore();
  const [isOpen, setIsOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  const current =
    languageOptions.find((l) => l.code === language) ?? languageOptions[0];

  const chooseLanguage = (code: string) => {
    setLanguage(code);
    setIsOpen(false);
    // Persist the preference server-side when signed in; local choice survives regardless.
    if (status === "authenticated") {
      void preferencesService.update({ language: code }).catch(() => undefined);
    }
  };

  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setIsOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  return (
    <div ref={ref} className="relative">
      <button
        onClick={() => setIsOpen((prev) => !prev)}
        className="flex items-center gap-1.5 px-3 py-1.5 rounded-sm border border-white/25
                   text-sm font-poppins font-semibold text-surface hover:border-white/60 hover:bg-white/10
                   transition-colors duration-150 min-h-[36px]"
        aria-label={t("accessibility.select_language", "Select language")}
        aria-expanded={isOpen}
      >
        <Globe size={14} weight="bold" />
        <span>{current.nativeLabel}</span>
        <motion.span
          animate={{ rotate: isOpen ? 180 : 0 }}
          transition={{ duration: 0.2 }}
        >
          <CaretDown size={12} weight="bold" />
        </motion.span>
      </button>

      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, y: -8, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.95 }}
            transition={{ duration: 0.15 }}
            className="absolute right-0 top-full mt-2 w-40 bg-surface rounded-md shadow-card-hover
                       border border-farm-divider overflow-hidden z-50"
          >
            {languageOptions.map((opt) => (
              <button
                key={opt.code}
                type="button"
                onClick={() => chooseLanguage(opt.code)}
                className="w-full flex items-center justify-between px-4 py-2.5 text-sm font-noto
                           text-text-primary hover:bg-surface-variant transition-colors duration-150"
              >
                <span className="flex items-center gap-2">
                  <span className="w-6 text-center font-semibold text-primary text-xs">
                    {opt.nativeLabel}
                  </span>
                  <span>{opt.label}</span>
                </span>
                {language === opt.code && (
                  <Check size={14} weight="bold" className="text-primary" />
                )}
              </button>
            ))}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

/** Notification bell — badge reflects real alerts from GET /my/alerts. */
function NotificationBell() {
  const { t } = useTranslation();
  const navigate = useNavigate();
  const [alertCount, setAlertCount] = useState(0);

  useEffect(() => {
    let cancelled = false;
    alertsService
      .list()
      .then((data) => {
        if (cancelled) return;
        setAlertCount(data.price_alerts.length + data.weather_alerts.length);
      })
      .catch(() => {
        // A missing badge is an honest state: do not invent notifications.
        if (!cancelled) setAlertCount(0);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const hasAlerts = alertCount > 0;

  return (
    <button
      type="button"
      onClick={() => navigate("/profile#alerts")}
      className="relative flex items-center justify-center w-9 h-9 rounded-full
                 hover:bg-surface-variant text-text-secondary hover:text-primary
                 transition-all duration-200 active:scale-95"
      aria-label={
        hasAlerts
          ? `${t("accessibility.notifications", "Notifications")} (${alertCount})`
          : t("accessibility.notifications", "Notifications")
      }
    >
      <Bell
        size={20}
        weight={hasAlerts ? "fill" : "regular"}
        aria-hidden="true"
      />
      {hasAlerts && (
        <motion.span
          initial={{ scale: 0 }}
          animate={{ scale: 1 }}
          className="absolute top-0 right-0 min-w-[16px] h-4 px-1 rounded-full bg-accent text-white
                     text-[10px] font-poppins font-bold flex items-center justify-center ring-2 ring-white"
        >
          {alertCount > 9 ? "9+" : alertCount}
        </motion.span>
      )}
    </button>
  );
}

/** Farmer avatar + profile dropdown */
function ProfileDropdown() {
  const { user, logout } = useAppStore();
  const [isOpen, setIsOpen] = useState(false);
  const navigate = useNavigate();
  const ref = useRef<HTMLDivElement>(null);
  const { t } = useTranslation();

  const displayName =
    user?.display_name || t("profile.farmer_fallback", "Farmer");
  const initials = user?.display_name
    ? user.display_name
        .split(" ")
        .map((w) => w[0])
        .slice(0, 2)
        .join("")
        .toUpperCase()
    : "F";
  const locality =
    user?.district || user?.state || t("profile.india_fallback", "India");

  const handleSignOut = async () => {
    // End the session on the server; the local session is cleared even if offline.
    try {
      await authService.logout();
    } catch {
      // ignore
    }
    logout();
    navigate("/login");
    setIsOpen(false);
  };

  useEffect(() => {
    function handleClick(e: MouseEvent) {
      if (ref.current && !ref.current.contains(e.target as Node)) {
        setIsOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  return (
    <div ref={ref} className="relative">
      <button
        onClick={() => setIsOpen((prev) => !prev)}
        className="flex items-center gap-2 px-2 py-1 rounded-sm hover:bg-white/10
                   transition-colors duration-150 min-h-[36px]"
        aria-label={t("accessibility.profile_menu", "Profile menu")}
        aria-expanded={isOpen}
      >
        {/* Avatar circle */}
        <div
          className="w-8 h-8 rounded-sm bg-accent flex items-center justify-center
                        text-ink text-xs font-poppins font-extrabold shrink-0"
        >
          {initials}
        </div>
        <div className="hidden xl:block text-left">
          <p className="text-xs font-poppins font-bold text-surface leading-tight">
            {displayName}
          </p>
          <p className="text-xs text-surface/60 leading-tight">{locality}</p>
        </div>
        <motion.span
          animate={{ rotate: isOpen ? 180 : 0 }}
          transition={{ duration: 0.2 }}
          className="hidden xl:block"
        >
          <CaretDown size={12} weight="bold" className="text-surface/60" />
        </motion.span>
      </button>

      <AnimatePresence>
        {isOpen && (
          <motion.div
            initial={{ opacity: 0, y: -8, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -8, scale: 0.95 }}
            transition={{ duration: 0.15 }}
            className="absolute right-0 top-full mt-2 w-52 bg-surface rounded-md shadow-card-hover
                       border border-farm-divider overflow-hidden z-50"
          >
            {/* Profile header */}
            <div className="px-4 py-3 bg-gradient-to-br from-surface-variant to-white border-b border-farm-divider">
              <p className="font-poppins font-semibold text-text-primary text-sm">
                {displayName}
              </p>
              <p className="text-xs text-text-secondary font-noto mt-0.5">
                {user?.phone ?? user?.email ?? ""}
              </p>
            </div>

            {/* Menu items */}
            <button
              type="button"
              onClick={() => {
                navigate("/profile");
                setIsOpen(false);
              }}
              className="w-full flex items-center gap-3 px-4 py-3 text-sm font-noto text-text-primary
                         hover:bg-surface-variant transition-colors duration-150"
            >
              <UserCircle size={16} className="text-primary" />
              {t("profile.title")}
            </button>
            <button
              type="button"
              onClick={() => {
                navigate("/profile");
                setIsOpen(false);
              }}
              className="w-full flex items-center gap-3 px-4 py-3 text-sm font-noto text-text-primary
                         hover:bg-surface-variant transition-colors duration-150"
            >
              <Gear size={16} className="text-text-secondary" />
              {t("profile.settings")}
            </button>
            <div className="border-t border-farm-divider" />
            <button
              type="button"
              onClick={handleSignOut}
              className="w-full flex items-center gap-3 px-4 py-3 text-sm font-noto text-farm-error
                         hover:bg-farm-error/10 transition-colors duration-150"
            >
              <SignOut size={16} />
              {t("profile.sign_out")}
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

/** Desktop top navigation bar — hidden on mobile */
function TopNavBar() {
  const location = useLocation();
  const { t } = useTranslation();

  return (
    <header
      className="hidden lg:flex items-center justify-between px-6 py-2.5 bg-ink
                       border-b-2 border-ink sticky top-0 z-40"
    >
      {/* ── Logo ── */}
      <NavLink
        to="/dashboard"
        className="flex items-center gap-2 group shrink-0"
        aria-label={t("accessibility.home_link", "FarmGenius home")}
      >
        <div
          className="w-9 h-9 rounded-sm bg-accent flex items-center justify-center
                        group-hover:bg-accent-dark transition-colors duration-150"
        >
          <Leaf size={20} weight="fill" className="text-ink" />
        </div>
        <span className="font-poppins font-extrabold text-xl text-surface tracking-tight">
          FarmGenius
        </span>
      </NavLink>

      {/* ── Center nav links ── */}
      <nav
        className="flex items-center gap-1"
        aria-label={t("accessibility.main_navigation", "Main navigation")}
      >
        {desktopNavItems.map((item) => {
          const isActive = location.pathname.startsWith(item.to);
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              className="relative flex items-center gap-1.5 px-3 py-2 rounded-sm text-sm
                         font-poppins font-semibold transition-colors duration-150 group"
              style={{ color: isActive ? "#FBFCF6" : "rgba(251,252,246,0.62)" }}
            >
              <Icon size={16} weight={isActive ? "fill" : "regular"} />
              {t(item.label)}
              {isActive && (
                <motion.span
                  layoutId="desktop-nav-indicator"
                  className="absolute -bottom-2.5 left-2 right-2 h-[3px] bg-accent"
                  transition={{ type: "spring", stiffness: 500, damping: 35 }}
                />
              )}
            </NavLink>
          );
        })}
      </nav>

      {/* ── Right actions ── */}
      <div className="flex items-center gap-2 shrink-0">
        <LanguageSelector />
        <NotificationBell />
        <div className="w-px h-6 bg-white/15 mx-1" />
        <ProfileDropdown />
      </div>
    </header>
  );
}

/** Mobile bottom navigation bar — hidden on desktop */
function BottomNavBar() {
  const location = useLocation();
  const { t } = useTranslation();

  return (
    <nav
      className="lg:hidden fixed bottom-0 left-0 right-0 z-40 bg-surface
                 border-t-2 border-ink"
      aria-label={t("accessibility.mobile_navigation", "Mobile navigation")}
      style={{ paddingBottom: "env(safe-area-inset-bottom, 0px)" }}
    >
      <div className="flex items-end justify-around px-2 pt-1 pb-2">
        {mobileNavItems.map((item) => {
          const isActive = location.pathname.startsWith(item.to);
          const Icon = item.icon;

          // FAB-style Scan button
          if (item.isFab) {
            return (
              <NavLink
                key={item.to}
                to={item.to}
                className="flex flex-col items-center gap-1 -mt-5 focus:outline-none"
                aria-label={t(item.label)}
              >
                <motion.div
                  whileHover={{ scale: 1.08 }}
                  whileTap={{ scale: 0.93 }}
                  className={`w-14 h-14 rounded-full flex items-center justify-center shadow-lg
                             transition-all duration-300
                             ${
                               isActive
                                 ? "bg-gradient-primary shadow-[0_4px_16px_rgba(46,125,50,0.4)]"
                                 : "bg-gradient-primary shadow-[0_4px_12px_rgba(46,125,50,0.3)]"
                             }`}
                >
                  <Icon size={26} weight="bold" className="text-white" />
                </motion.div>
                <span
                  className={`text-[10px] font-poppins font-semibold transition-colors duration-200 ${
                    isActive ? "text-primary" : "text-text-secondary"
                  }`}
                >
                  {t(item.label)}
                </span>
              </NavLink>
            );
          }

          // Regular nav tab
          return (
            <NavLink
              key={item.to}
              to={item.to}
              className="relative flex flex-col items-center gap-1 py-1 px-3 min-w-[52px]
                         focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/30 rounded-md"
              aria-label={t(item.label)}
              aria-current={isActive ? "page" : undefined}
            >
              <motion.div
                className="relative flex items-center justify-center"
                whileTap={{ scale: 0.9 }}
              >
                <Icon
                  size={22}
                  weight={isActive ? "fill" : "regular"}
                  className={`relative z-10 transition-colors duration-150 ${
                    isActive ? "text-primary" : "text-ink-mute"
                  }`}
                />
              </motion.div>

              <span
                className={`text-[11px] leading-tight font-poppins font-bold whitespace-nowrap transition-colors duration-150 ${
                  isActive ? "text-primary" : "text-ink-mute"
                }`}
              >
                {t(item.label)}
              </span>

              {/* Active dot */}
              <AnimatePresence>
                {isActive && (
                  <motion.span
                    key="dot"
                    initial={{ scale: 0, opacity: 0 }}
                    animate={{ scale: 1, opacity: 1 }}
                    exit={{ scale: 0, opacity: 0 }}
                    transition={{ duration: 0.2 }}
                    className="absolute -bottom-0.5 w-4 h-[3px] bg-accent"
                  />
                )}
              </AnimatePresence>
            </NavLink>
          );
        })}
      </div>
    </nav>
  );
}

// ─────────────────────────────────────────────────────────────
// Main AppShell
// ─────────────────────────────────────────────────────────────
export default function AppShell() {
  const isOffline = useAppStore((s) => s.isOffline);
  const { t } = useTranslation();

  return (
    <div className="flex flex-col min-h-screen bg-bg">
      <a href="#main-content" className="skip-link">
        {t("a11y.skip_to_content", "Skip to main content")}
      </a>

      {/* Offline banner */}
      <AnimatePresence>
        {isOffline && <OfflineBanner key="offline-banner" />}
      </AnimatePresence>

      {/* Desktop top bar */}
      <TopNavBar />

      {/* Page content */}
      <main
        className="flex-1 overflow-y-auto pb-20 lg:pb-0"
        id="main-content"
        tabIndex={-1}
      >
        {/*
          AnimatePresence here wraps page transitions.
          Each page's PageWrapper handles its own entry/exit animation.
        */}
        <Outlet />
      </main>

      {/* Mobile bottom bar */}
      <BottomNavBar />
    </div>
  );
}
