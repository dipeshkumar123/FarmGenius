import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { PageWrapper, AnimatedSection } from "../components/ui/PageWrapper";
import PageHeader from "../components/ui/PageHeader";
import {
  User,
  MapPin,
  PencilSimple,
  Translate,
  Bell,
  WifiHigh,
  Moon,
  Question,
  PhoneCall,
  Star,
  ShareNetwork,
  SignOut,
  CaretRight,
  Spinner,
} from "phosphor-react";
import { useTranslation } from "react-i18next";
import { useAppStore } from "../store/appStore";
import toast from "react-hot-toast";
import { authService } from "../api/services";
import {
  isSupabaseEnabled,
  supabase,
  supabaseErrorMessage,
} from "../lib/supabase";

const LANGUAGE_LABELS: Record<string, string> = {
  en: "English",
  hi: "हिंदी",
  kn: "ಕನ್ನಡ",
  te: "తెలుగు",
  ta: "தமிழ்",
  mr: "मराठी",
};

const SOIL_TYPES = ["Clay", "Loam", "Sandy", "Silt", "Peat", "Chalky"];
const POPULAR_CROPS = [
  "Wheat",
  "Rice",
  "Maize",
  "Cotton",
  "Sugarcane",
  "Tomato",
  "Onion",
  "Potato",
  "Soybean",
  "Groundnut",
];

export default function ProfilePage() {
  const navigate = useNavigate();
  const { t } = useTranslation();
  const user = useAppStore((s) => s.user);
  const updateUser = useAppStore((s) => s.updateUser);
  const language = useAppStore((s) => s.language);
  const logout = useAppStore((s) => s.logout);
  const setSession = useAppStore((s) => s.setSession);

  const [isEditing, setIsEditing] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [securityOpen, setSecurityOpen] = useState(false);
  const [pwForm, setPwForm] = useState({
    current: "",
    next: "",
    confirm: "",
  });
  const [pwSaving, setPwSaving] = useState(false);
  const [deletePassword, setDeletePassword] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [editForm, setEditForm] = useState({
    display_name: user?.display_name || "",
    phone: user?.phone || "",
    district: user?.district || "",
    state: user?.state || "",
    farm_size_acres: user?.farm_size_acres?.toString() || "",
    soil_type: user?.soil_type || "",
    primary_crops: user?.primary_crops || [],
  });

  const name = user?.display_name || "Farmer";
  const phone = user?.phone ? `+91 ${user.phone}` : t("profile.not_set");
  const location =
    user?.district && user?.state
      ? `${user.district}, ${user.state}`
      : t("profile.location_not_set");
  const initials = name
    .split(" ")
    .map((part: string) => part[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  const handleSignOut = async () => {
    // End the session on the server too; a network failure must not trap the user.
    try {
      await authService.logout();
    } catch {
      // ignore - the local session is cleared below either way
    }
    logout();
    navigate("/login", { replace: true });
  };

  const handleChangePassword = async () => {
    if (pwForm.next !== pwForm.confirm) {
      toast.error("The new passwords do not match.");
      return;
    }
    if (pwForm.next.length < 8) {
      toast.error("Use at least 8 characters with a letter and a digit.");
      return;
    }
    setPwSaving(true);
    try {
      if (isSupabaseEnabled && supabase) {
        const { error } = await supabase.auth.updateUser({
          password: pwForm.next,
        });
        if (error) throw new Error(supabaseErrorMessage(error.message));
        setPwForm({ current: "", next: "", confirm: "" });
        setSecurityOpen(false);
        toast.success("Password changed.");
        return;
      }
      const data = await authService.changePassword({
        current_password: pwForm.current,
        new_password: pwForm.next,
      });
      // Other sessions are signed out; keep this one with the fresh token.
      setSession(data.token, data.user);
      setPwForm({ current: "", next: "", confirm: "" });
      setSecurityOpen(false);
      toast.success("Password changed. Other devices were signed out.");
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : "Could not change the password",
      );
    } finally {
      setPwSaving(false);
    }
  };

  const handleDeleteAccount = async () => {
    if (!deletePassword) {
      toast.error("Enter your password to delete the account.");
      return;
    }
    if (
      !window.confirm(
        "Delete your account? This removes your profile, chat history and alerts. This cannot be undone.",
      )
    ) {
      return;
    }
    setDeleting(true);
    try {
      await authService.deleteAccount({ password: deletePassword });
      logout();
      toast.success("Your account was deleted.");
      navigate("/login", { replace: true });
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : "Could not delete the account",
      );
      setDeleting(false);
    }
  };

  const handleSaveProfile = async () => {
    setIsSaving(true);
    try {
      const updated = await authService.updateProfile({
        display_name: editForm.display_name || undefined,
        phone: editForm.phone || undefined,
        district: editForm.district || undefined,
        state: editForm.state || undefined,
        farm_size_acres: editForm.farm_size_acres
          ? parseFloat(editForm.farm_size_acres)
          : undefined,
        soil_type: editForm.soil_type || undefined,
        primary_crops:
          editForm.primary_crops.length > 0
            ? editForm.primary_crops
            : undefined,
      });
      updateUser(updated);
      setEditForm((prev) => ({
        ...prev,
        primary_crops: updated.primary_crops,
      }));
      setIsEditing(false);
      setIsSaving(false);
      toast.success("Profile updated!");
    } catch (err) {
      setIsSaving(false);
      toast.error(
        err instanceof Error ? err.message : "Failed to update profile",
      );
    }
  };

  const [notifications, setNotifications] = useState(true);
  const [offlineMode, setOfflineMode] = useState(true);
  const [darkMode, setDarkMode] = useState(false);

  return (
    <PageWrapper className="page-frame">
      <PageHeader
        title={t("profile.title")}
        meta={
          <>
            <span>{phone !== t("profile.not_set") ? phone : user?.email ?? phone}</span>
            <span aria-hidden="true" className="text-ink-mute/50">·</span>
            <span className="inline-flex items-center gap-1">
              <MapPin size={14} weight="fill" aria-hidden="true" />
              {location}
            </span>
          </>
        }
      />

      {/* Header Profile Section */}
      <AnimatedSection
        custom={0}
        className="panel p-5 mb-4 flex items-center space-x-4"
      >
        <div className="w-16 h-16 rounded-sm bg-ink flex items-center justify-center text-surface text-2xl font-extrabold font-poppins">
          {initials || <User size={28} weight="fill" />}
        </div>
        <div className="flex-1">
          <p className="text-xl font-extrabold text-ink font-poppins">{name}</p>
          {phone !== t("profile.not_set") && (
            <p className="text-ink-mute text-sm">{phone}</p>
          )}
          <div className="flex items-center text-ink-mute text-sm mt-1">
            <MapPin size={14} weight="fill" className="mr-1 text-primary" />
            {location}
          </div>
          {user?.role && (
            <span className="inline-block mt-1 px-2 py-0.5 bg-surface-variant text-primary text-xs font-semibold rounded-sm capitalize">
              {user.role}
            </span>
          )}
        </div>
        <button
          onClick={() => {
            setEditForm({
              display_name: user?.display_name || "",
              phone: user?.phone || "",
              district: user?.district || "",
              state: user?.state || "",
              farm_size_acres: user?.farm_size_acres?.toString() || "",
              soil_type: user?.soil_type || "",
              primary_crops: user?.primary_crops || [],
            });
            setIsEditing(!isEditing);
          }}
          className="p-2 min-h-[48px] min-w-[48px] flex items-center justify-center bg-surface-variant text-primary rounded-md border border-farm-divider hover:border-primary transition-colors"
        >
          <PencilSimple size={20} weight="fill" />
        </button>
      </AnimatedSection>

      {/* Edit Profile Form */}
      {isEditing && (
        <AnimatedSection
          custom={0.5}
          className="bg-surface rounded-md p-4 mb-4 border border-farm-divider"
        >
          <h2 className="text-base font-semibold text-ink font-poppins mb-3">
            Edit Profile
          </h2>
          <div className="space-y-3">
            <div>
              <label className="text-sm font-semibold text-ink block mb-1.5">
                Full Name
              </label>
              <input
                type="text"
                value={editForm.display_name}
                onChange={(e) =>
                  setEditForm({ ...editForm, display_name: e.target.value })
                }
                className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
              />
            </div>
            <div>
              <label className="text-sm font-semibold text-ink block mb-1.5">
                Phone
              </label>
              <input
                type="tel"
                value={editForm.phone}
                onChange={(e) =>
                  setEditForm({
                    ...editForm,
                    phone: e.target.value.replace(/\D/g, "").slice(0, 10),
                  })
                }
                className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
              />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="text-sm font-semibold text-ink block mb-1.5">
                  District
                </label>
                <input
                  type="text"
                  value={editForm.district}
                  onChange={(e) =>
                    setEditForm({ ...editForm, district: e.target.value })
                  }
                  className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
                />
              </div>
              <div>
                <label className="text-sm font-semibold text-ink block mb-1.5">
                  Farm Size (acres)
                </label>
                <input
                  type="number"
                  value={editForm.farm_size_acres}
                  onChange={(e) =>
                    setEditForm({
                      ...editForm,
                      farm_size_acres: e.target.value,
                    })
                  }
                  className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
                />
              </div>
            </div>
            <div>
              <label className="text-sm font-semibold text-ink block mb-1.5">
                Soil Type
              </label>
              <select
                value={editForm.soil_type}
                onChange={(e) =>
                  setEditForm({ ...editForm, soil_type: e.target.value })
                }
                className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none bg-surface"
              >
                <option value="">Select soil type</option>
                {SOIL_TYPES.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="text-sm font-semibold text-ink block mb-1.5">
                Primary Crops
              </label>
              <div className="flex flex-wrap gap-1.5">
                {POPULAR_CROPS.map((crop) => (
                  <button
                    key={crop}
                    type="button"
                    onClick={() => {
                      const crops = editForm.primary_crops.includes(crop)
                        ? editForm.primary_crops.filter(
                            (c: string) => c !== crop,
                          )
                        : [...editForm.primary_crops, crop];
                      setEditForm({ ...editForm, primary_crops: crops });
                    }}
                    className={`px-3 py-1.5 min-h-[36px] rounded-sm text-sm font-semibold border transition-colors cursor-pointer ${
                      editForm.primary_crops.includes(crop)
                        ? "bg-primary text-white border-primary"
                        : "bg-surface text-ink-mute border-farm-divider hover:border-primary hover:text-primary"
                    }`}
                  >
                    {crop}
                  </button>
                ))}
              </div>
            </div>
            <div className="flex gap-3 pt-2">
              <button
                onClick={() => setIsEditing(false)}
                className="flex-1 min-h-[48px] border border-farm-divider text-ink-mute rounded-md font-semibold text-sm hover:bg-surface-variant transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={handleSaveProfile}
                disabled={isSaving}
                className="flex-1 min-h-[48px] bg-primary text-white rounded-md font-semibold text-sm hover:bg-primary-dark transition-colors flex items-center justify-center gap-2"
              >
                {isSaving ? (
                  <>
                    <Spinner size={16} className="animate-spin" /> Saving...
                  </>
                ) : (
                  "Save Changes"
                )}
              </button>
            </div>
          </div>
        </AnimatedSection>
      )}

      {/* My Farm Section */}
      <AnimatedSection
        custom={1}
        className="bg-surface rounded-md p-4 mb-4 border border-farm-divider"
      >
        <div className="flex justify-between items-center mb-3">
          <h2 className="text-base font-semibold text-ink font-poppins flex items-center">
            <span className="text-xl mr-2">Farm Details</span>
          </h2>
          <button
            onClick={() => {
              setEditForm({
                ...editForm,
                primary_crops: user?.primary_crops || [],
              });
              setIsEditing(true);
            }}
            className="text-sm text-primary font-medium px-2 py-2 -my-2 min-h-[40px] flex items-center"
          >
            {t("profile.edit")}
          </button>
        </div>
        <div className="space-y-2 text-sm">
          {user?.farm_size_acres && (
            <div className="flex justify-between">
              <span className="text-ink-mute">Farm Size</span>
              <span className="font-medium text-ink">
                {user?.farm_size_acres} acres
              </span>
            </div>
          )}
          {user?.soil_type && (
            <div className="flex justify-between">
              <span className="text-ink-mute">Soil Type</span>
              <span className="font-medium text-ink">
                {user?.soil_type}
              </span>
            </div>
          )}
          {user?.email && (
            <div className="flex justify-between">
              <span className="text-ink-mute">Email</span>
              <span className="font-medium text-ink">{user.email}</span>
            </div>
          )}
        </div>
        <div className="flex flex-wrap gap-2 mt-3">
          {(user?.primary_crops && user.primary_crops.length > 0
            ? user.primary_crops
            : ["No crops set"]
          ).map((crop: string, idx: number) => (
            <span
              key={idx}
              className="bg-surface-variant text-primary px-3 py-1.5 rounded-sm text-sm font-semibold border border-farm-divider"
            >
              {crop}
            </span>
          ))}
        </div>
      </AnimatedSection>

      {/* Settings Section */}
      <AnimatedSection
        custom={2}
        className="bg-surface rounded-md p-2 mb-4 border border-farm-divider"
      >
        <div className="settings-row cursor-pointer hover:bg-surface-variant/50 transition-colors">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-md bg-surface-variant border border-farm-divider flex items-center justify-center text-primary">
              <Translate size={18} weight="fill" />
            </div>
            <span className="text-ink font-medium text-sm">
              {t("profile.language")}
            </span>
          </div>
          <div className="flex items-center space-x-2">
            <span className="text-ink-mute text-sm">
              {LANGUAGE_LABELS[language ?? "en"] ?? "English"}
            </span>
            <CaretRight size={16} weight="bold" className="text-ink-mute" />
          </div>
        </div>

        <div className="settings-row">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-md bg-surface-variant border border-farm-divider flex items-center justify-center text-primary">
              <Bell size={18} weight="fill" />
            </div>
            <span className="text-ink font-medium text-sm">
              {t("profile.notifications")}
            </span>
          </div>
          <label className="relative inline-flex items-center cursor-pointer">
            <input
              type="checkbox"
              className="sr-only peer"
              checked={notifications}
              onChange={() => setNotifications(!notifications)}
            />
            <div className="switch-track"></div>
          </label>
        </div>

        <div className="settings-row">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-md bg-surface-variant border border-farm-divider flex items-center justify-center text-primary">
              <Moon size={18} weight="fill" />
            </div>
            <span className="text-ink font-medium text-sm">
              {t("profile.dark_mode")}
            </span>
          </div>
          <label className="relative inline-flex items-center cursor-pointer">
            <input
              type="checkbox"
              className="sr-only peer"
              checked={darkMode}
              onChange={() => setDarkMode(!darkMode)}
            />
            <div className="switch-track"></div>
          </label>
        </div>
      </AnimatedSection>

      {/* Support & Actions Section */}
      <AnimatedSection
        custom={3}
        className="bg-surface rounded-md p-2 mb-6 border border-farm-divider"
      >
        <button className="w-full settings-row hover:bg-surface-variant/50 transition-colors
">
          <div className="flex items-center space-x-3">
            <Question size={20} className="text-ink-mute" weight="regular" />
            <span className="text-ink font-medium text-sm">
              {t("profile.help")}
            </span>
          </div>
          <CaretRight size={16} weight="bold" className="text-ink-mute" />
        </button>

        <button className="w-full settings-row hover:bg-surface-variant/50 transition-colors">
          <div className="flex items-center space-x-3">
            <PhoneCall size={20} className="text-primary" weight="fill" />
            <div className="text-left">
              <span className="text-ink font-medium text-sm block">
                {t("profile.helpline")}
              </span>
              <span className="text-xs text-ink-mute">
                1800-180-1551 (Toll Free)
              </span>
            </div>
          </div>
        </button>

        <button className="w-full settings-row hover:bg-surface-variant/50 transition-colors">
          <div className="flex items-center space-x-3">
            <ShareNetwork size={20} className="text-primary" weight="fill" />
            <span className="text-ink font-medium text-sm">
              {t("profile.share")}
            </span>
          </div>
        </button>
      </AnimatedSection>

      {/* Security Section */}
      <AnimatedSection
        custom={3.5}
        className="bg-surface rounded-md p-4 mb-4 border border-farm-divider"
      >
        <button
          onClick={() => setSecurityOpen((open) => !open)}
          className="w-full flex items-center justify-between min-h-[44px]"
          aria-expanded={securityOpen}
        >
          <h2 className="text-base font-semibold text-ink font-poppins">
            Account Security
          </h2>
          <CaretRight
            size={16}
            weight="bold"
            className={`text-ink-mute transition-transform ${securityOpen ? "rotate-90" : ""}`}
          />
        </button>

        {securityOpen && (
          <div className="mt-3 space-y-4">
            {user?.has_password === false &&
            user?.auth_provider !== "supabase" ? (
              <p className="text-sm text-ink-mute">
                This account signs in with a phone code. Use "Forgot password"
                on the sign-in screen to set a password.
              </p>
            ) : (
              <div className="space-y-3">
                <h3 className="text-sm font-semibold text-ink">
                  Change password
                </h3>
                {user?.auth_provider !== "supabase" && (
                  <input
                    type="password"
                    placeholder="Current password"
                    autoComplete="current-password"
                    value={pwForm.current}
                    onChange={(e) =>
                      setPwForm({ ...pwForm, current: e.target.value })
                    }
                    className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
                  />
                )}
                <input
                  type="password"
                  placeholder="New password"
                  autoComplete="new-password"
                  value={pwForm.next}
                  onChange={(e) =>
                    setPwForm({ ...pwForm, next: e.target.value })
                  }
                  className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
                />
                <input
                  type="password"
                  placeholder="Repeat new password"
                  autoComplete="new-password"
                  value={pwForm.confirm}
                  onChange={(e) =>
                    setPwForm({ ...pwForm, confirm: e.target.value })
                  }
                  className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
                />
                <button
                  onClick={handleChangePassword}
                  disabled={
                    pwSaving ||
                    !pwForm.next ||
                    !pwForm.confirm ||
                    (user?.auth_provider !== "supabase" && !pwForm.current)
                  }
                  className="w-full min-h-[48px] bg-primary text-white rounded-md font-semibold text-sm hover:bg-primary-dark transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
                >
                  {pwSaving ? (
                    <>
                      <Spinner size={16} className="animate-spin" /> Saving...
                    </>
                  ) : (
                    "Update password"
                  )}
                </button>
              </div>
            )}

            <div className="border-t border-farm-divider pt-3">
              <h3 className="text-sm font-semibold text-ink mb-1">
                Delete account
              </h3>
              <p className="text-xs text-ink-mute mb-2">
                This removes your profile, chat history and alerts for good.
              </p>
              <input
                type="password"
                placeholder="Password to confirm"
                autoComplete="current-password"
                value={deletePassword}
                onChange={(e) => setDeletePassword(e.target.value)}
                className="w-full px-3.5 py-3 min-h-[48px] border border-ink/20 rounded-md text-base font-noto focus:border-primary outline-none"
              />
              <button
                onClick={handleDeleteAccount}
                disabled={deleting || !deletePassword}
                                  className="mt-2 w-full min-h-[48px] border-2 border-farm-error text-farm-error rounded-md font-semibold text-sm hover:bg-farm-error/10 transition-colors flex items-center justify-center gap-2 disabled:opacity-50"
              >
                {deleting ? (
                  <>
                    <Spinner size={16} className="animate-spin" /> Deleting...
                  </>
                ) : (
                  "Delete my account"
                )}
              </button>
            </div>
          </div>
        )}
      </AnimatedSection>

      {/* Sign Out Button */}
      <AnimatedSection custom={4}>
        <button
          onClick={handleSignOut}
          className="w-full min-h-[52px] border-2 border-farm-error text-farm-error rounded-md font-semibold flex items-center justify-center space-x-2 hover:bg-farm-error/10 transition-colors"
        >
          <SignOut weight="bold" size={20} />
          <span>{t("profile.sign_out")}</span>
        </button>
        <p className="text-center text-sm text-ink-mute mt-4">
          FarmGenius v2.0.0
        </p>
      </AnimatedSection>
    </PageWrapper>
  );
}
