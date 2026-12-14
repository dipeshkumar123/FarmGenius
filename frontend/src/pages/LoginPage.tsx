// src/pages/LoginPage.tsx
import { useState, useRef, useEffect } from "react";
import type { KeyboardEvent } from "react";
import { useNavigate } from "react-router-dom";
import { motion, AnimatePresence } from "framer-motion";
import {
  Leaf as Plant,
  Phone,
  ArrowRight,
  ShieldCheck,
  CaretLeft,
  Spinner,
  DeviceMobile,
  CheckCircle,
  CloudSun,
  ChartLine,
  Robot,
} from "phosphor-react";
import toast from "react-hot-toast";
import { useTranslation } from "react-i18next";
import { useAppStore } from "../store/appStore";
import { authService } from "../api/services";
import { setSupabaseAccessToken } from "../api/client";
import {
  isSupabaseEnabled,
  supabase,
  supabaseErrorMessage,
} from "../lib/supabase";

// ─── Types ────────────────────────────────────────────────────────────────────

type AuthStep =
  "phone" | "otp" | "success" | "register" | "login" | "reset" | "recovery";

interface OtpInputProps {
  value: string[];
  onChange: (index: number, value: string) => void;
  onKeyDown: (index: number, e: KeyboardEvent<HTMLInputElement>) => void;
  inputRefs: React.RefObject<HTMLInputElement | null>[];
  hasError: boolean;
}

// ─── Animation Variants ────────────────────────────────────────────────────────

const slideVariants = {
  enterFromRight: {
    x: 40,
    opacity: 0,
  },
  center: {
    x: 0,
    opacity: 1,
    transition: { duration: 0.4 },
  },
  exitToLeft: {
    x: -40,
    opacity: 0,
    transition: { duration: 0.3 },
  },
};

const fadeUp = {
  hidden: { opacity: 0, y: 24 },
  visible: (delay: number = 0) => ({
    opacity: 1,
    y: 0,
    transition: { duration: 0.5, delay },
  }),
};

// ─── OTP Input Component ──────────────────────────────────────────────────────

function OtpInput({
  value,
  onChange,
  onKeyDown,
  inputRefs,
  hasError,
}: OtpInputProps) {
  return (
    <div className="flex gap-3 justify-center">
      {Array.from({ length: 6 }).map((_, i) => (
        <motion.input
          key={i}
          ref={inputRefs[i]}
          type="text"
          inputMode="numeric"
          maxLength={1}
          value={value[i] || ""}
          onChange={(e) => {
            const val = e.target.value.replace(/\D/g, "").slice(-1);
            onChange(i, val);
          }}
          onKeyDown={(e) => onKeyDown(i, e)}
          onFocus={(e) => e.target.select()}
          initial={false}
          animate={{ scale: 1, opacity: 1 }}
          transition={{
            delay: i * 0.06,
            type: "spring",
            stiffness: 300,
            damping: 20,
          }}
          className={`w-11 h-14 sm:w-13 sm:h-16 text-center text-xl font-poppins font-bold rounded-md border-2 transition-all duration-200 outline-none focus:ring-2 focus:ring-primary/30 bg-surface
 ${
   value[i]
     ? hasError
       ? "border-farm-error text-farm-error bg-farm-error/10"
       : "border-primary text-primary bg-surface-variant"
     : "border-farm-divider text-text-primary"
 }
 ${hasError ? "animate-shake" : ""}
 `}
          style={{ width: "3rem", height: "3.5rem" }}
        />
      ))}
    </div>
  );
}

// ─── Left Illustration Panel ──────────────────────────────────────────────────

function LeftPanel() {
  const features = [
    {
      icon: <Robot size={18} weight="fill" />,
      text: "AI Crop Advisor in your language",
    },
    {
      icon: <CloudSun size={18} weight="fill" />,
      text: "7-day farming weather forecast",
    },
    {
      icon: <ChartLine size={18} weight="fill" />,
      text: "Live mandi prices for the crops you grow",
    },
  ];

  return (
    <div
      className="hidden lg:flex flex-col justify-between h-full p-10 relative overflow-hidden"
      style={{ background: "#10241A" }}
    >
      {/* Printed grid, the same paper rule as the app background. */}
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          backgroundImage:
            "radial-gradient(rgba(233,161,27,0.14) 1px, transparent 1px)",
          backgroundSize: "24px 24px",
        }}
      />

      {/* Top: Logo */}
      <motion.div
        initial={false}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6 }}
        className="flex items-center gap-3 relative z-10"
      >
        <div className="w-11 h-11 rounded-sm bg-accent flex items-center justify-center">
          <Plant size={24} weight="fill" className="text-ink" />
        </div>
        <div>
          <span className="font-poppins font-extrabold text-surface text-xl block leading-none">
            FarmGenius
          </span>
          <span className="font-noto text-surface/60 text-xs">
            Smart Farming Assistant
          </span>
        </div>
      </motion.div>

      {/* Middle: Illustration card */}
      <div className="relative z-10 flex-1 flex flex-col justify-center">
        <motion.h2
          initial={false}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.7, delay: 0.2 }}
          className="font-poppins font-extrabold text-surface text-3xl xl:text-4xl leading-[1.05] mb-4"
        >
          Your Smart Farm
          <br />
          Starts Here
        </motion.h2>
        <motion.p
          initial={false}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.6, delay: 0.35 }}
          className="font-noto text-surface/70 text-base leading-relaxed mb-8 max-w-xs"
        >
          Crop advice, disease scans and mandi prices — in the language you read
          them in.
        </motion.p>

        {/* Feature list */}
        <div className="flex flex-col gap-4">
          {features.map((f, i) => (
            <motion.div
              key={f.text}
              initial={false}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.5, delay: 0.5 + i * 0.1 }}
              className="flex items-center gap-3"
            >
              <div className="w-10 h-10 rounded-sm bg-white/10 border border-white/15 flex items-center justify-center shrink-0 text-accent">
                {f.icon}
              </div>
              <span className="font-noto text-surface/80 text-sm">{f.text}</span>
            </motion.div>
          ))}
        </div>

        {/* Mock mini dashboard */}
        <motion.div
          initial={false}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.8 }}
          className="mt-8 bg-white/5 border border-white/15 rounded-md p-4"
        >
          <div className="flex items-center gap-2 mb-3">
            <div className="w-2 h-2 rounded-full bg-accent" />
            <span className="font-noto text-surface/60 text-xs">
              What you get
            </span>
          </div>
          <div className="grid grid-cols-3 gap-2">
            {[
              {
                label: "Wheat Price",
                value: "₹2,180",
                change: "↑ 3%",
                color: "text-accent",
              },
              {
                label: "Rain Today",
                value: "12mm",
                change: "⚠ Plan",
                color: "text-accent",
              },
              {
                label: "Crop Health",
                value: "87%",
                change: "✓ Good",
                color: "text-accent",
              },
            ].map((stat) => (
              <div
                key={stat.label}
                className="bg-white/5 border border-white/10 rounded-sm p-2 text-center"
              >
                <p className={`font-poppins font-bold text-sm ${stat.color}`}>
                  {stat.value}
                </p>
                <p className="font-noto text-surface/50 text-xs mt-0.5">
                  {stat.label}
                </p>
              </div>
            ))}
          </div>
        </motion.div>
      </div>

      {/* Bottom: what it costs / how it works */}
      <motion.div
        initial={false}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 1 }}
        className="relative z-10 bg-white/10 backdrop-blur-sm border border-white/20 rounded-md p-4 flex items-center gap-3"
      >
        <CheckCircle size={20} weight="fill" className="text-accent shrink-0" />
        <p className="font-noto text-white/80 text-sm leading-relaxed">
          Free to use · Works offline · Six Indian languages
        </p>
      </motion.div>
    </div>
  );
}

// ─── Main Login Page ──────────────────────────────────────────────────────────

export default function LoginPage() {
  const navigate = useNavigate();
  const { t } = useTranslation();
  const setSession = useAppStore((s) => s.setSession);

  const [step, setStep] = useState<AuthStep>(
    isSupabaseEnabled ? "login" : "phone",
  );
  const [phoneNumber, setPhoneNumber] = useState("");
  const [otp, setOtp] = useState<string[]>(Array(6).fill(""));
  const [otpError, setOtpError] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [countdown, setCountdown] = useState(0);
  const [agreedToTerms, setAgreedToTerms] = useState(false);
  const navigateTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Registration form state
  const [regForm, setRegForm] = useState({
    email: "",
    password: "",
    confirmPassword: "",
    display_name: "",
    phone: "",
    district: "",
    state: "",
    farm_size_acres: "",
    soil_type: "",
    primary_crops: [] as string[],
  });
  const [regError, setRegError] = useState("");

  // Login form state
  const [loginForm, setLoginForm] = useState({ email: "", password: "" });
  const [loginError, setLoginError] = useState("");
  const [pendingConfirmEmail, setPendingConfirmEmail] = useState<string | null>(
    null,
  );

  // Password reset state (phone code)
  const [resetForm, setResetForm] = useState({
    phone: "",
    email: "",
    code: "",
    newPassword: "",
    confirmPassword: "",
  });
  const [resetSent, setResetSent] = useState(false);
  const [resetError, setResetError] = useState("");
  const [recoveryPassword, setRecoveryPassword] = useState("");
  const [recoveryConfirm, setRecoveryConfirm] = useState("");

  // OTP input refs for auto-advance (6 individual refs — hooks must not be in loops)
  const otpRef0 = useRef<HTMLInputElement>(null);
  const otpRef1 = useRef<HTMLInputElement>(null);
  const otpRef2 = useRef<HTMLInputElement>(null);
  const otpRef3 = useRef<HTMLInputElement>(null);
  const otpRef4 = useRef<HTMLInputElement>(null);
  const otpRef5 = useRef<HTMLInputElement>(null);
  const otpRefs = [otpRef0, otpRef1, otpRef2, otpRef3, otpRef4, otpRef5];

  // Countdown timer for resend OTP
  useEffect(() => {
    if (countdown <= 0) return;
    const timer = setTimeout(() => setCountdown((c) => c - 1), 1000);
    return () => clearTimeout(timer);
  }, [countdown]);

  // Cleanup navigate timeout on unmount
  useEffect(() => {
    return () => {
      if (navigateTimeoutRef.current) {
        clearTimeout(navigateTimeoutRef.current);
      }
    };
  }, []);

  // A recovery link from Supabase opens this page with a recovery session.
  useEffect(() => {
    if (!supabase) return;
    if (window.location.hash.includes("type=recovery")) setStep("recovery");
    const { data } = supabase.auth.onAuthStateChange((event, session) => {
      if (event === "PASSWORD_RECOVERY") {
        if (session?.access_token) setSupabaseAccessToken(session.access_token);
        setStep("recovery");
      }
    });
    return () => data.subscription.unsubscribe();
  }, []);

  // Phone validation
  const isPhoneValid = /^[6-9]\d{9}$/.test(phoneNumber.trim());

  // Handle phone submit
  const handleSendOtp = async () => {
    if (!isPhoneValid) {
      toast.error("Please enter a valid 10-digit Indian mobile number");
      return;
    }
    if (!agreedToTerms) {
      toast.error("Please agree to the Terms & Privacy Policy");
      return;
    }
    setIsLoading(true);
    try {
      await authService.sendOtp(phoneNumber);
      setIsLoading(false);
      setStep("otp");
      setCountdown(30);
      toast.success(`OTP sent to +91 ${phoneNumber}!`);
      // Focus first OTP box after transition
      setTimeout(() => otpRefs[0].current?.focus(), 400);
    } catch (err) {
      setIsLoading(false);
      toast.error("Failed to send OTP. Please try again later.");
    }
  };

  // Handle OTP input change with auto-advance
  const handleOtpChange = (index: number, val: string) => {
    const newOtp = [...otp];
    newOtp[index] = val;
    setOtp(newOtp);
    setOtpError(false);

    if (val && index < 5) {
      otpRefs[index + 1].current?.focus();
    }

    // Auto-verify when all 6 digits filled
    if (val && index === 5) {
      const fullOtp = [...newOtp.slice(0, 5), val].join("");
      if (fullOtp.length === 6) {
        handleVerifyOtp([...newOtp.slice(0, 5), val]);
      }
    }
  };

  // Handle OTP keyboard navigation
  const handleOtpKeyDown = (
    index: number,
    e: KeyboardEvent<HTMLInputElement>,
  ) => {
    if (e.key === "Backspace") {
      if (!otp[index] && index > 0) {
        otpRefs[index - 1].current?.focus();
        const newOtp = [...otp];
        newOtp[index - 1] = "";
        setOtp(newOtp);
      }
    } else if (e.key === "ArrowLeft" && index > 0) {
      otpRefs[index - 1].current?.focus();
    } else if (e.key === "ArrowRight" && index < 5) {
      otpRefs[index + 1].current?.focus();
    }
  };

  // Handle OTP paste
  const handleOtpPaste = (e: React.ClipboardEvent) => {
    e.preventDefault();
    const pasted = e.clipboardData
      .getData("text")
      .replace(/\D/g, "")
      .slice(0, 6);
    if (pasted.length === 6) {
      const newOtp = pasted.split("");
      setOtp(newOtp);
      otpRefs[5].current?.focus();
      handleVerifyOtp(newOtp);
    }
  };

  // Verify OTP (hitting backend)
  const handleVerifyOtp = async (otpValue: string[]) => {
    const code = otpValue.join("");
    if (code.length < 6) return;

    setIsLoading(true);

    try {
      const data = await authService.verifyOtp({
        phone: phoneNumber,
        otp: code,
      });
      setSession(data.token, data.user);
      setIsLoading(false);
      setStep("success");

      navigateTimeoutRef.current = setTimeout(() => {
        navigate("/dashboard");
      }, 1800);
    } catch (err) {
      setIsLoading(false);
      setOtpError(true);
      toast.error(
        err instanceof Error ? err.message : "Incorrect OTP. Please try again.",
      );
      setOtp(Array(6).fill(""));
      otpRefs[0].current?.focus();
    }
  };

  // Handle manual verify button
  const handleVerifyButtonClick = () => {
    handleVerifyOtp(otp);
  };

  // Handle resend OTP
  const handleResendOtp = async () => {
    if (countdown > 0) return;
    setOtp(Array(6).fill(""));
    setOtpError(false);
    setIsLoading(true);
    try {
      await authService.sendOtp(phoneNumber);
      setIsLoading(false);
      setCountdown(30);
      toast.success("OTP resent!");
      setTimeout(() => otpRefs[0].current?.focus(), 300);
    } catch (err) {
      setIsLoading(false);
      toast.error("Failed to resend OTP. Please try again later.");
    }
  };

  // Demo login
  const handleDemoLogin = async () => {
    setIsLoading(true);
    try {
      const data = await authService.demo();
      setSession(data.token, data.user);
      setIsLoading(false);
      toast.success("Welcome to FarmGenius Demo!");
      navigate("/dashboard");
    } catch (err) {
      setIsLoading(false);
      toast.error("Could not connect to backend.");
    }
  };

  // Google login (mock)
  const handleGoogleLogin = async () => {
    setIsLoading(true);
    await new Promise((r) => setTimeout(r, 1200));
    setIsLoading(false);
    toast("Google login coming soon!", { icon: "🚧" });
  };

  // ─── Email/Password Registration ───────────────────────────────────────
  const handleRegister = async () => {
    setRegError("");
    if (!regForm.email || !regForm.password) {
      setRegError("Email and password are required");
      return;
    }
    if (regForm.password !== regForm.confirmPassword) {
      setRegError("Passwords do not match");
      return;
    }
    if (regForm.password.length < 8) {
      setRegError(
        "Password must be at least 8 characters and include a letter and a digit",
      );
      return;
    }
    setIsLoading(true);
    try {
      if (isSupabaseEnabled && supabase) {
        const { data, error } = await supabase.auth.signUp({
          email: regForm.email.trim(),
          password: regForm.password,
          options: {
            emailRedirectTo: `${window.location.origin}/login`,
            data: {
              display_name: regForm.display_name || regForm.email.split("@")[0],
              phone: regForm.phone || null,
              district: regForm.district || null,
              state: regForm.state || null,
              farm_size_acres: regForm.farm_size_acres
                ? parseFloat(regForm.farm_size_acres)
                : null,
              soil_type: regForm.soil_type || null,
              primary_crops: regForm.primary_crops,
              language: "en",
            },
          },
        });
        if (error) throw new Error(supabaseErrorMessage(error.message));
        if (data.session) {
          setSupabaseAccessToken(data.session.access_token);
          const user = await authService.me();
          setSession(data.session.access_token, user);
          toast.success("Account created! Welcome to FarmGenius!");
          navigate("/dashboard");
        } else {
          toast.success(
            "Account created. Check your email to confirm, then sign in.",
          );
          setStep("login");
        }
        setIsLoading(false);
        return;
      }
      const data = await authService.register({
        email: regForm.email,
        password: regForm.password,
        display_name: regForm.display_name || regForm.email.split("@")[0],
        phone: regForm.phone || undefined,
        district: regForm.district || undefined,
        state: regForm.state || undefined,
        farm_size_acres: regForm.farm_size_acres
          ? parseFloat(regForm.farm_size_acres)
          : undefined,
        soil_type: regForm.soil_type || undefined,
        primary_crops:
          regForm.primary_crops.length > 0 ? regForm.primary_crops : undefined,
      });
      setSession(data.token, data.user);
      setIsLoading(false);
      toast.success("Account created! Welcome to FarmGenius!");
      navigate("/dashboard");
    } catch (err) {
      setIsLoading(false);
      setRegError(
        err instanceof Error
          ? err.message
          : "Registration failed. Please try again.",
      );
    }
  };

  // ─── Email/Password Login ──────────────────────────────────────────────
  const handleResendConfirmation = async () => {
    if (!supabase || !pendingConfirmEmail) return;
    setIsLoading(true);
    try {
      const { error } = await supabase.auth.resend({
        type: "signup",
        email: pendingConfirmEmail,
        options: { emailRedirectTo: `${window.location.origin}/login` },
      });
      if (error) throw new Error(supabaseErrorMessage(error.message));
      toast.success("Confirmation email sent. Check your inbox.");
      setPendingConfirmEmail(null);
    } catch (err) {
      setLoginError(
        err instanceof Error ? err.message : "Could not resend the email.",
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleLogin = async () => {
    setLoginError("");
    setPendingConfirmEmail(null);
    if (!loginForm.email || !loginForm.password) {
      setLoginError("Email and password are required");
      return;
    }
    setIsLoading(true);
    try {
      if (isSupabaseEnabled && supabase) {
        const { data, error } = await supabase.auth.signInWithPassword({
          email: loginForm.email.trim(),
          password: loginForm.password,
        });
        if (error) throw new Error(supabaseErrorMessage(error.message));
        if (!data.session) throw new Error("Confirm your email address first.");
        setSupabaseAccessToken(data.session.access_token);
        const user = await authService.me();
        setSession(data.session.access_token, user);
      } else {
        const data = await authService.login({
          email: loginForm.email,
          password: loginForm.password,
        });
        setSession(data.token, data.user);
      }
      setIsLoading(false);
      toast.success("Welcome back!");
      navigate("/dashboard");
    } catch (err) {
      setIsLoading(false);
      const message =
        err instanceof Error
          ? err.message
          : "Login failed. Please check your credentials.";
      setLoginError(message);
      if (/confirm your email/i.test(message)) {
        setPendingConfirmEmail(loginForm.email.trim());
      }
    }
  };

  const handleRecoverySubmit = async () => {
    if (!supabase) return;
    if (recoveryPassword !== recoveryConfirm) {
      setResetError("The new passwords do not match.");
      return;
    }
    if (recoveryPassword.length < 8) {
      setResetError("Password must be at least 8 characters.");
      return;
    }
    setResetError("");
    setIsLoading(true);
    try {
      const { error } = await supabase.auth.updateUser({
        password: recoveryPassword,
      });
      if (error) throw new Error(supabaseErrorMessage(error.message));
      const { data } = await supabase.auth.getSession();
      if (!data.session)
        throw new Error("Please sign in with the new password.");
      setSupabaseAccessToken(data.session.access_token);
      const user = await authService.me();
      setSession(data.session.access_token, user);
      window.history.replaceState(null, "", window.location.pathname);
      toast.success("Password updated. You are signed in.");
      navigate("/dashboard");
    } catch (err) {
      setResetError(
        err instanceof Error ? err.message : "Could not update the password.",
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleResetSendCode = async () => {
    if (isSupabaseEnabled && supabase) {
      const email = resetForm.email.trim();
      if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(email)) {
        setResetError("Enter the email address on your account.");
        return;
      }
      setResetError("");
      setIsLoading(true);
      try {
        const { error } = await supabase.auth.resetPasswordForEmail(email, {
          redirectTo: `${window.location.origin}/login`,
        });
        if (error) throw new Error(supabaseErrorMessage(error.message));
        setResetSent(true);
        toast.success("If this email is registered, a reset link was sent.");
      } catch (err) {
        setResetError(
          err instanceof Error ? err.message : "Could not send the reset link.",
        );
      } finally {
        setIsLoading(false);
      }
      return;
    }

    const phone = resetForm.phone.trim();
    if (!/^[6-9]\d{9}$/.test(phone)) {
      setResetError("Enter a valid 10-digit Indian mobile number.");
      return;
    }
    setResetError("");
    setIsLoading(true);
    try {
      await authService.requestPasswordReset(phone);
      setResetSent(true);
      toast.success("If this number is registered, a reset code was sent.");
    } catch (err) {
      setResetError(
        err instanceof Error ? err.message : "Could not send the reset code.",
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleResetSubmit = async () => {
    if (!/^\d{6}$/.test(resetForm.code.trim())) {
      setResetError("Enter the 6-digit reset code.");
      return;
    }
    if (resetForm.newPassword !== resetForm.confirmPassword) {
      setResetError("The new passwords do not match.");
      return;
    }
    if (resetForm.newPassword.length < 8) {
      setResetError("Use at least 8 characters with a letter and a digit.");
      return;
    }
    setResetError("");
    setIsLoading(true);
    try {
      const data = await authService.confirmPasswordReset({
        phone: resetForm.phone.trim(),
        otp: resetForm.code.trim(),
        new_password: resetForm.newPassword,
      });
      setSession(data.token, data.user);
      toast.success("Password updated. You are signed in.");
      navigate("/dashboard");
    } catch (err) {
      setResetError(
        err instanceof Error ? err.message : "Could not reset the password.",
      );
    } finally {
      setIsLoading(false);
    }
  };

  const otpComplete = otp.every(Boolean);

  const INDIAN_STATES = [
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chhattisgarh",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
  ];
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

  return (
    <div className="min-h-screen flex bg-bg">
      {/* ── Left illustration panel (desktop only) ─────────────────────────── */}
      <div className="lg:w-[48%] xl:w-[45%] lg:min-h-screen shrink-0">
        <LeftPanel />
      </div>

      {/* ── Right: Auth Form ─────────────────────────────────────────────────── */}
      <div className="flex-1 flex flex-col items-center justify-center p-4 sm:p-8 min-h-screen">
        {/* Mobile-only logo */}
        <motion.div
          initial={false}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
          className="lg:hidden flex items-center gap-3 mb-8"
        >
          <div className="w-11 h-11 rounded-sm bg-accent flex items-center justify-center">
            <Plant size={24} weight="fill" className="text-ink" />
          </div>
          <span className="font-poppins font-bold text-text-primary text-xl">
            FarmGenius
          </span>
        </motion.div>

        {/* Card */}
        <motion.div
          initial={false}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="w-full max-w-md bg-surface rounded-md shadow-card-hover border border-farm-divider p-8"
        >
          <AnimatePresence mode="wait">
            {/* ── PHONE STEP ─────────────────────────────────────────────── */}
            {step === "phone" && (
              <motion.div
                key="phone"
                variants={slideVariants}
                initial="enterFromRight"
                animate="center"
                exit="exitToLeft"
                className="flex flex-col gap-6"
              >
                {/* Header */}
                <div>
                  {isSupabaseEnabled && (
                    <button
                      onClick={() => {
                        setStep("login");
                        setPhoneNumber("");
                      }}
                      className="flex items-center gap-1.5 text-text-secondary hover:text-primary transition-colors mb-4 font-noto text-sm min-h-[40px]"
                    >
                      <CaretLeft size={16} weight="bold" />
                      Back to email sign in
                    </button>
                  )}
                  <motion.h1
                    variants={fadeUp}
                    initial={false}
                    animate="visible"
                    custom={0}
                    className="font-poppins font-bold text-text-primary text-2xl sm:text-3xl"
                  >
                    {t("auth.welcome")}
                  </motion.h1>
                  <motion.p
                    variants={fadeUp}
                    initial={false}
                    animate="visible"
                    custom={0.08}
                    className="font-noto text-text-secondary text-base mt-1"
                  >
                    {t("auth.welcome_hi")}
                  </motion.p>
                  <motion.p
                    variants={fadeUp}
                    initial={false}
                    animate="visible"
                    custom={0.16}
                    className="font-noto text-text-secondary text-sm mt-3 leading-relaxed"
                  >
                    {t("auth.enter_desc")}
                  </motion.p>
                </div>

                {/* Phone input */}
                <motion.div
                  variants={fadeUp}
                  initial={false}
                  animate="visible"
                  custom={0.24}
                >
                  <label className="font-poppins font-semibold text-text-primary text-sm block mb-2">
                    {t("auth.mobile")}
                  </label>
                  <div
                    className={`flex items-center border-2 rounded-md overflow-hidden transition-colors duration-200 ${
                      phoneNumber && !isPhoneValid
                        ? "border-farm-error"
                        : phoneNumber && isPhoneValid
                          ? "border-primary"
                          : "border-farm-divider focus-within:border-primary"
                    }`}
                  >
                    {/* Country code */}
                    <div className="flex items-center gap-2 bg-surface-variant px-4 py-4 border-r-2 border-farm-divider shrink-0">
                      <span className="text-lg">🇮🇳</span>
                      <span className="font-poppins font-semibold text-text-primary text-sm">
                        +91
                      </span>
                    </div>
                    {/* Input */}
                    <input
                      type="tel"
                      inputMode="numeric"
                      placeholder="9876543210"
                      value={phoneNumber}
                      onChange={(e) =>
                        setPhoneNumber(
                          e.target.value.replace(/\D/g, "").slice(0, 10),
                        )
                      }
                      onKeyDown={(e) => e.key === "Enter" && handleSendOtp()}
                      className="flex-1 px-4 py-4 font-poppins text-text-primary text-lg outline-none bg-transparent placeholder:text-text-secondary/40 min-h-[56px]"
                    />
                    {/* Indicator */}
                    {phoneNumber && (
                      <div className="pr-4">
                        {isPhoneValid ? (
                          <CheckCircle
                            size={22}
                            weight="fill"
                            className="text-primary"
                          />
                        ) : (
                          <Phone size={22} className="text-text-secondary/40" />
                        )}
                      </div>
                    )}
                  </div>
                  {phoneNumber && !isPhoneValid && (
                    <p className="font-noto text-farm-error text-xs mt-1.5 ml-1">
                      {t("auth.invalid_mobile")}
                    </p>
                  )}
                </motion.div>

                {/* Terms checkbox */}
                <motion.label
                  variants={fadeUp}
                  initial={false}
                  animate="visible"
                  custom={0.32}
                  className="flex items-start gap-3 cursor-pointer"
                >
                  <div
                    role="checkbox"
                    aria-checked={agreedToTerms}
                    aria-labelledby="terms-label"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === " " || e.key === "Enter") {
                        e.preventDefault();
                        setAgreedToTerms(!agreedToTerms);
                      }
                    }}
                    onClick={() => setAgreedToTerms(!agreedToTerms)}
                    className={`w-5 h-5 rounded border-2 shrink-0 mt-0.5 flex items-center justify-center transition-all cursor-pointer outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-2 ${
                      agreedToTerms
                        ? "bg-primary border-primary"
                        : "border-farm-divider bg-surface"
                    }`}
                  >
                    {agreedToTerms && (
                      <svg width="10" height="8" viewBox="0 0 10 8" fill="none">
                        <path
                          d="M1 4L3.5 6.5L9 1"
                          stroke="white"
                          strokeWidth="2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    )}
                  </div>
                  <span
                    id="terms-label"
                    className="font-noto text-text-secondary text-sm leading-relaxed"
                  >
                    {t("auth.agree")}{" "}
                    <a
                      href="#"
                      className="text-primary underline hover:text-primary-dark"
                    >
                      {t("auth.terms")}
                    </a>{" "}
                    {t("auth.and")}{" "}
                    <a
                      href="#"
                      className="text-primary underline hover:text-primary-dark"
                    >
                      {t("auth.privacy")}
                    </a>
                  </span>
                </motion.label>

                {/* Send OTP button */}
                <motion.button
                  variants={fadeUp}
                  initial={false}
                  animate="visible"
                  custom={0.4}
                  whileHover={
                    isPhoneValid && agreedToTerms && !isLoading
                      ? {
                          scale: 1.02,
                          boxShadow: "0 8px 24px rgba(46, 125, 50, 0.3)",
                        }
                      : {}
                  }
                  whileTap={
                    isPhoneValid && agreedToTerms && !isLoading
                      ? { scale: 0.98 }
                      : {}
                  }
                  onClick={handleSendOtp}
                  disabled={!isPhoneValid || !agreedToTerms || isLoading}
                  className={`w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-bold text-base min-h-[56px] transition-all duration-200 ${
                    isPhoneValid && agreedToTerms && !isLoading
                      ? "bg-primary text-white hover:bg-primary-dark shadow-card cursor-pointer"
                      : "bg-farm-divider text-text-secondary cursor-not-allowed"
                  }`}
                >
                  {isLoading ? (
                    <>
                      <Spinner size={20} className="animate-spin" />
                      {t("auth.sending_otp")}
                    </>
                  ) : (
                    <>
                      <DeviceMobile size={20} weight="fill" />
                      {t("auth.send_otp")}
                      <ArrowRight size={18} weight="bold" />
                    </>
                  )}
                </motion.button>

                {/* Divider */}
                <motion.div
                  variants={fadeUp}
                  initial={false}
                  animate="visible"
                  custom={0.48}
                  className="flex items-center gap-4"
                >
                  <div className="flex-1 h-px bg-farm-divider" />
                  <span className="font-noto text-text-secondary text-sm whitespace-nowrap">
                    {t("auth.or_continue")}
                  </span>
                  <div className="flex-1 h-px bg-farm-divider" />
                </motion.div>

                {/* Google button */}
                <motion.button
                  variants={fadeUp}
                  initial={false}
                  animate="visible"
                  custom={0.56}
                  whileHover={{ scale: 1.02, borderColor: "#4285F4" }}
                  whileTap={{ scale: 0.98 }}
                  onClick={handleGoogleLogin}
                  disabled={isLoading}
                  className="w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-semibold text-sm text-text-primary bg-surface border-2 border-farm-divider hover:bg-surface-variant transition-all min-h-[52px] cursor-pointer"
                >
                  {/* Google icon */}
                  <svg width="20" height="20" viewBox="0 0 24 24">
                    <path
                      d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"
                      fill="#4285F4"
                    />
                    <path
                      d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"
                      fill="#34A853"
                    />
                    <path
                      d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"
                      fill="#FBBC05"
                    />
                    <path
                      d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"
                      fill="#EA4335"
                    />
                  </svg>
                  {t("auth.google")}
                </motion.button>

                {/* Email login / Register buttons */}
                <motion.div
                  variants={fadeUp}
                  initial={false}
                  animate="visible"
                  custom={0.6}
                  className="flex gap-3"
                >
                  <button
                    onClick={() => setStep("login")}
                    disabled={isLoading}
                    className="flex-1 py-3 rounded-md font-poppins font-semibold text-sm text-primary border-2 border-primary hover:bg-primary/5 transition-colors cursor-pointer"
                  >
                    Sign In
                  </button>
                  <button
                    onClick={() => setStep("register")}
                    disabled={isLoading}
                    className="flex-1 py-3 rounded-md font-poppins font-semibold text-sm text-white bg-primary hover:bg-primary-dark transition-colors cursor-pointer"
                  >
                    Register
                  </button>
                </motion.div>

                {/* Demo mode */}
                <motion.div
                  variants={fadeUp}
                  initial={false}
                  animate="visible"
                  custom={0.64}
                  className="text-center"
                >
                  <button
                    onClick={handleDemoLogin}
                    disabled={isLoading}
                    className="font-noto text-primary text-sm underline underline-offset-2 hover:text-primary-dark transition-colors cursor-pointer"
                  >
                    {t("auth.try_demo")}
                  </button>
                </motion.div>
              </motion.div>
            )}

            {/* ── OTP STEP ───────────────────────────────────────────────── */}
            {step === "otp" && (
              <motion.div
                key="otp"
                variants={slideVariants}
                initial="enterFromRight"
                animate="center"
                exit="exitToLeft"
                className="flex flex-col gap-6"
              >
                {/* Back button + header */}
                <div>
                  <button
                    onClick={() => {
                      setStep("phone");
                      setOtp(Array(6).fill(""));
                      setOtpError(false);
                    }}
                    className="flex items-center gap-1.5 text-text-secondary hover:text-primary transition-colors mb-4 font-noto text-sm"
                  >
                    <CaretLeft size={16} weight="bold" />
                    {t("auth.change_number")}
                  </button>
                  <h1 className="font-poppins font-bold text-text-primary text-2xl sm:text-3xl">
                    {t("auth.verify_title")}
                  </h1>
                  <p className="font-noto text-text-secondary text-sm mt-2">
                    {t("auth.verify_desc")}{" "}
                    <span className="font-poppins font-semibold text-text-primary">
                      +91 {phoneNumber}
                    </span>
                  </p>
                </div>

                {/* OTP boxes */}
                <div onPaste={handleOtpPaste}>
                  <OtpInput
                    value={otp}
                    onChange={handleOtpChange}
                    onKeyDown={handleOtpKeyDown}
                    inputRefs={otpRefs}
                    hasError={otpError}
                  />
                  {otpError && (
                    <motion.p
                      initial={false}
                      animate={{ opacity: 1, y: 0 }}
                      className="font-noto text-farm-error text-sm text-center mt-3"
                    >
                      {t("auth.invalid_otp")}
                    </motion.p>
                  )}
                </div>

                {/* Info note */}
                <div className="bg-surface-variant border border-farm-divider rounded-md px-4 py-3 flex items-start gap-3">
                  <ShieldCheck
                    size={20}
                    weight="fill"
                    className="text-primary shrink-0 mt-0.5"
                  />
                  <p className="font-noto text-text-secondary text-sm leading-relaxed">
                    {t("auth.demo_note1")}{" "}
                    <span className="font-poppins font-bold text-primary">
                      123456
                    </span>{" "}
                    {t("auth.demo_note2")}
                  </p>
                </div>

                {/* Verify button */}
                <motion.button
                  whileHover={
                    otpComplete && !isLoading
                      ? {
                          scale: 1.02,
                          boxShadow: "0 8px 24px rgba(46, 125, 50, 0.3)",
                        }
                      : {}
                  }
                  whileTap={otpComplete && !isLoading ? { scale: 0.98 } : {}}
                  onClick={handleVerifyButtonClick}
                  disabled={!otpComplete || isLoading}
                  className={`w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-bold text-base min-h-[56px] transition-all duration-200 ${
                    otpComplete && !isLoading
                      ? "bg-primary text-white hover:bg-primary-dark shadow-card cursor-pointer"
                      : "bg-farm-divider text-text-secondary cursor-not-allowed"
                  }`}
                >
                  {isLoading ? (
                    <>
                      <Spinner size={20} className="animate-spin" />
                      {t("auth.verifying")}
                    </>
                  ) : (
                    <>
                      <ShieldCheck size={20} weight="fill" />
                      {t("auth.verify")}
                    </>
                  )}
                </motion.button>

                {/* Resend OTP */}
                <div className="text-center">
                  {countdown > 0 ? (
                    <p className="font-noto text-text-secondary text-sm">
                      {t("auth.resend_in")}{" "}
                      <span className="font-poppins font-semibold text-primary">
                        {countdown}s
                      </span>
                    </p>
                  ) : (
                    <button
                      onClick={handleResendOtp}
                      className="font-noto text-primary text-sm underline underline-offset-2 hover:text-primary-dark transition-colors cursor-pointer"
                    >
                      {t("auth.resend")}
                    </button>
                  )}
                </div>
              </motion.div>
            )}

            {/* ── LOGIN STEP (Email/Password) ──────────────────────────────────── */}
            {step === "login" && (
              <motion.div
                key="login"
                variants={slideVariants}
                initial="enterFromRight"
                animate="center"
                exit="exitToLeft"
                className="flex flex-col gap-5"
              >
                <div>
                  {!isSupabaseEnabled && (
                    <button
                      onClick={() => {
                        setStep("phone");
                        setLoginError("");
                      }}
                      className="flex items-center gap-1.5 text-text-secondary hover:text-primary transition-colors mb-4 font-noto text-sm"
                    >
                      <CaretLeft size={16} weight="bold" />
                      Back
                    </button>
                  )}
                  <h1 className="font-poppins font-bold text-text-primary text-2xl sm:text-3xl">
                    Sign In
                  </h1>
                  <p className="font-noto text-text-secondary text-sm mt-1">
                    Welcome back! Sign in to your FarmGenius account.
                  </p>
                </div>

                {loginError && (
                  <p className="font-noto text-farm-error text-sm bg-farm-error/10 px-3 py-2 rounded-md">
                    {loginError}
                  </p>
                )}

                {pendingConfirmEmail && (
                  <button
                    type="button"
                    onClick={handleResendConfirmation}
                    disabled={isLoading}
                    className="self-start text-sm text-primary font-semibold underline underline-offset-2 hover:text-primary-dark disabled:opacity-60 min-h-[40px]"
                  >
                    Resend confirmation email
                  </button>
                )}

                <div>
                  <label className="font-poppins font-semibold text-text-primary text-sm block mb-1.5">
                    Email
                  </label>
                  <input
                    id="login-email"
                    name="email"
                    type="email"
                    autoComplete="email"
                    placeholder="farmer@example.com"
                    value={loginForm.email}
                    onChange={(e) =>
                      setLoginForm({ ...loginForm, email: e.target.value })
                    }
                    className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                  />
                </div>

                <div>
                  <label className="font-poppins font-semibold text-text-primary text-sm block mb-1.5">
                    Password
                  </label>
                  <input
                    id="login-password"
                    name="password"
                    type="password"
                    autoComplete="current-password"
                    placeholder="Enter your password"
                    value={loginForm.password}
                    onChange={(e) =>
                      setLoginForm({ ...loginForm, password: e.target.value })
                    }
                    onKeyDown={(e) => e.key === "Enter" && handleLogin()}
                    className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                  />
                </div>

                {isSupabaseEnabled && (
                  <button
                    onClick={() => {
                      setStep("phone");
                      setLoginError("");
                    }}
                    className="self-start text-sm text-text-secondary underline underline-offset-2 hover:text-primary cursor-pointer min-h-[40px]"
                  >
                    Sign in with a phone code
                  </button>
                )}

                <button
                  onClick={() => {
                    setStep("reset");
                    setLoginError("");
                    setResetError("");
                    setResetForm({
                      phone: "",
                      email: "",
                      code: "",
                      newPassword: "",
                      confirmPassword: "",
                    });
                    setResetSent(false);
                  }}
                  className="self-start text-sm text-primary font-semibold underline underline-offset-2 hover:text-primary-dark cursor-pointer min-h-[40px]"
                >
                  Forgot password?
                </button>

                <button
                  onClick={handleLogin}
                  disabled={isLoading}
                  className={`w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-bold text-base min-h-[56px] transition-all duration-200 ${
                    !isLoading
                      ? "bg-primary text-white hover:bg-primary-dark shadow-card cursor-pointer"
                      : "bg-farm-divider text-text-secondary cursor-not-allowed"
                  }`}
                >
                  {isLoading ? (
                    <>
                      <Spinner size={20} className="animate-spin" /> Signing
                      in...
                    </>
                  ) : (
                    "Sign In"
                  )}
                </button>

                <p className="text-center text-sm text-text-secondary">
                  Don't have an account?{" "}
                  <button
                    onClick={() => {
                      setStep("register");
                      setLoginError("");
                    }}
                    className="text-primary font-semibold underline underline-offset-2 hover:text-primary-dark cursor-pointer"
                  >
                    Register here
                  </button>
                </p>
              </motion.div>
            )}

            {/* ── PASSWORD RESET STEP ────────────────────────────────────── */}
            {step === "reset" && (
              <motion.div
                key="reset"
                variants={slideVariants}
                initial="enterFromRight"
                animate="center"
                exit="exitToLeft"
                className="flex flex-col gap-5"
              >
                <div>
                  <button
                    onClick={() => {
                      setStep("login");
                      setResetError("");
                    }}
                    className="flex items-center gap-1.5 text-text-secondary hover:text-primary transition-colors mb-4 font-noto text-sm min-h-[40px]"
                  >
                    <CaretLeft size={16} weight="bold" />
                    Back to sign in
                  </button>
                  <h1 className="font-poppins font-bold text-text-primary text-2xl sm:text-3xl">
                    Reset password
                  </h1>
                  <p className="font-noto text-text-secondary text-sm mt-1">
                    {isSupabaseEnabled
                      ? "Enter the email address on your account. We send a reset link to it."
                      : "Enter the phone number on your account. We send a 6-digit code to it."}
                  </p>
                </div>

                {resetError && (
                  <p className="font-noto text-farm-error text-sm bg-farm-error/10 px-3 py-2 rounded-md">
                    {resetError}
                  </p>
                )}

                <div>
                  <label className="font-poppins font-semibold text-text-primary text-sm block mb-1.5">
                    {isSupabaseEnabled ? "Email" : "Phone number"}
                  </label>
                  {isSupabaseEnabled ? (
                    <input
                      id="reset-email"
                      name="email"
                      type="email"
                      autoComplete="email"
                      placeholder="farmer@example.com"
                      value={resetForm.email}
                      onChange={(e) =>
                        setResetForm({ ...resetForm, email: e.target.value })
                      }
                      className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                    />
                  ) : (
                    <input
                      id="reset-phone"
                      name="phone"
                      type="tel"
                      autoComplete="tel"
                      inputMode="numeric"
                      placeholder="9876543210"
                      value={resetForm.phone}
                      onChange={(e) =>
                        setResetForm({
                          ...resetForm,
                          phone: e.target.value.replace(/\D/g, "").slice(0, 10),
                        })
                      }
                      className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                    />
                  )}
                </div>

                {!resetSent ? (
                  <button
                    onClick={handleResetSendCode}
                    disabled={isLoading}
                    className="w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-bold text-base min-h-[56px] bg-primary text-white hover:bg-primary-dark transition-colors disabled:opacity-60"
                  >
                    {isLoading ? (
                      <>
                        <Spinner size={20} className="animate-spin" /> Sending
                        code...
                      </>
                    ) : isSupabaseEnabled ? (
                      "Send reset link"
                    ) : (
                      "Send reset code"
                    )}
                  </button>
                ) : isSupabaseEnabled ? (
                  <div className="bg-surface-variant border border-farm-divider rounded-md px-4 py-4 flex items-start gap-3">
                    <ShieldCheck
                      size={20}
                      weight="fill"
                      className="text-primary shrink-0 mt-0.5"
                    />
                    <div className="space-y-2">
                      <p className="font-noto text-text-secondary text-sm leading-relaxed">
                        Check the inbox for {resetForm.email}. Open the link to
                        choose a new password. The link may take a minute to
                        arrive.
                      </p>
                      <button
                        type="button"
                        onClick={() => {
                          setResetSent(false);
                          setStep("login");
                        }}
                        className="text-primary text-sm font-semibold underline underline-offset-2 min-h-[40px]"
                      >
                        Back to sign in
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <div>
                      <label className="font-poppins font-semibold text-text-primary text-sm block mb-1.5">
                        Reset code
                      </label>
                      <input
                        id="reset-code"
                        name="code"
                        type="text"
                        inputMode="numeric"
                        maxLength={6}
                        placeholder="123456"
                        value={resetForm.code}
                        onChange={(e) =>
                          setResetForm({
                            ...resetForm,
                            code: e.target.value.replace(/\D/g, "").slice(0, 6),
                          })
                        }
                        className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary tracking-widest outline-none focus:border-primary transition-colors"
                      />
                    </div>
                    <div>
                      <label className="font-poppins font-semibold text-text-primary text-sm block mb-1.5">
                        New password
                      </label>
                      <input
                        id="reset-new-password"
                        name="new_password"
                        type="password"
                        autoComplete="new-password"
                        placeholder="At least 8 characters"
                        value={resetForm.newPassword}
                        onChange={(e) =>
                          setResetForm({
                            ...resetForm,
                            newPassword: e.target.value,
                          })
                        }
                        className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                      />
                    </div>
                    <div>
                      <label className="font-poppins font-semibold text-text-primary text-sm block mb-1.5">
                        Repeat new password
                      </label>
                      <input
                        id="reset-confirm-password"
                        name="confirm_password"
                        type="password"
                        autoComplete="new-password"
                        placeholder="Repeat password"
                        value={resetForm.confirmPassword}
                        onChange={(e) =>
                          setResetForm({
                            ...resetForm,
                            confirmPassword: e.target.value,
                          })
                        }
                        onKeyDown={(e) =>
                          e.key === "Enter" && handleResetSubmit()
                        }
                        className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                      />
                    </div>
                    <button
                      onClick={handleResetSubmit}
                      disabled={isLoading}
                      className="w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-bold text-base min-h-[56px] bg-primary text-white hover:bg-primary-dark transition-colors disabled:opacity-60"
                    >
                      {isLoading ? (
                        <>
                          <Spinner size={20} className="animate-spin" />{" "}
                          Saving...
                        </>
                      ) : (
                        "Set new password"
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={handleResetSendCode}
                      disabled={isLoading}
                      className="text-center text-primary text-sm underline underline-offset-2 hover:text-primary-dark transition-colors cursor-pointer min-h-[40px]"
                    >
                      Send a new code
                    </button>
                  </>
                )}
              </motion.div>
            )}

            {/* ── PASSWORD RECOVERY STEP (Supabase email link) ────────────── */}
            {step === "recovery" && (
              <motion.div
                key="recovery"
                variants={slideVariants}
                initial="enterFromRight"
                animate="center"
                exit="exitToLeft"
                className="flex flex-col gap-5"
              >
                <div>
                  <h1 className="font-poppins font-bold text-text-primary text-2xl sm:text-3xl">
                    Set a new password
                  </h1>
                  <p className="font-noto text-text-secondary text-sm mt-1">
                    Your reset link is valid. Choose a new password for your
                    account.
                  </p>
                </div>

                {resetError && (
                  <p className="font-noto text-farm-error text-sm bg-farm-error/10 px-3 py-2 rounded-md">
                    {resetError}
                  </p>
                )}

                <input
                  id="recovery-password"
                  name="new_password"
                  type="password"
                  autoComplete="new-password"
                  placeholder="New password"
                  value={recoveryPassword}
                  onChange={(e) => setRecoveryPassword(e.target.value)}
                  className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                />
                <input
                  id="recovery-confirm-password"
                  name="confirm_password"
                  type="password"
                  autoComplete="new-password"
                  placeholder="Repeat new password"
                  value={recoveryConfirm}
                  onChange={(e) => setRecoveryConfirm(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleRecoverySubmit()}
                  className="w-full px-4 py-3 border-2 border-farm-divider rounded-md font-poppins text-text-primary outline-none focus:border-primary transition-colors"
                />
                <button
                  onClick={handleRecoverySubmit}
                  disabled={isLoading}
                  className="w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-bold text-base min-h-[56px] bg-primary text-white hover:bg-primary-dark transition-colors disabled:opacity-60"
                >
                  {isLoading ? (
                    <>
                      <Spinner size={20} className="animate-spin" /> Saving...
                    </>
                  ) : (
                    "Save new password"
                  )}
                </button>
              </motion.div>
            )}

            {/* ── REGISTER STEP ────────────────────────────────────────────── */}
            {step === "register" && (
              <motion.div
                key="register"
                variants={slideVariants}
                initial="enterFromRight"
                animate="center"
                exit="exitToLeft"
                className="flex flex-col gap-4"
              >
                <div>
                  <button
                    onClick={() => {
                      setStep(isSupabaseEnabled ? "login" : "phone");
                      setRegError("");
                    }}
                    className="flex items-center gap-1.5 text-text-secondary hover:text-primary transition-colors mb-4 font-noto text-sm"
                  >
                    <CaretLeft size={16} weight="bold" />
                    Back
                  </button>
                  <h1 className="font-poppins font-bold text-text-primary text-2xl sm:text-3xl">
                    Create Account
                  </h1>
                  <p className="font-noto text-text-secondary text-sm mt-1">
                    Register as a farmer to get personalized recommendations.
                  </p>
                </div>

                {regError && (
                  <p className="font-noto text-farm-error text-sm bg-farm-error/10 px-3 py-2 rounded-md">
                    {regError}
                  </p>
                )}

                {/* Account details */}
                <div className="grid grid-cols-1 gap-3">
                  <div>
                    <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                      Full Name *
                    </label>
                    <input
                      id="register-name"
                      name="display_name"
                      type="text"
                      autoComplete="name"
                      placeholder="Ramesh Kumar"
                      value={regForm.display_name}
                      onChange={(e) =>
                        setRegForm({ ...regForm, display_name: e.target.value })
                      }
                      className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors"
                    />
                  </div>
                  <div>
                    <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                      Email *
                    </label>
                    <input
                      id="register-email"
                      name="email"
                      type="email"
                      autoComplete="email"
                      placeholder="farmer@example.com"
                      value={regForm.email}
                      onChange={(e) =>
                        setRegForm({ ...regForm, email: e.target.value })
                      }
                      className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors"
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                        Password *
                      </label>
                      <input
                        id="register-password"
                        name="new_password"
                        type="password"
                        autoComplete="new-password"
                        placeholder="Min 8 chars"
                        value={regForm.password}
                        onChange={(e) =>
                          setRegForm({ ...regForm, password: e.target.value })
                        }
                        className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors"
                      />
                    </div>
                    <div>
                      <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                        Confirm *
                      </label>
                      <input
                        id="register-confirm-password"
                        name="confirm_password"
                        type="password"
                        autoComplete="new-password"
                        placeholder="Repeat password"
                        value={regForm.confirmPassword}
                        onChange={(e) =>
                          setRegForm({
                            ...regForm,
                            confirmPassword: e.target.value,
                          })
                        }
                        className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors"
                      />
                    </div>
                  </div>
                </div>

                {/* Farmer details */}
                <div className="border-t border-farm-divider pt-3">
                  <p className="font-poppins font-semibold text-text-primary text-xs mb-2 uppercase tracking-wide">
                    Farm Details (optional)
                  </p>
                  <div className="grid grid-cols-1 gap-3">
                    <div>
                      <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                        Phone
                      </label>
                      <input
                        id="register-phone"
                        name="phone"
                        type="tel"
                        autoComplete="tel"
                        placeholder="9876543210"
                        value={regForm.phone}
                        onChange={(e) =>
                          setRegForm({
                            ...regForm,
                            phone: e.target.value
                              .replace(/\D/g, "")
                              .slice(0, 10),
                          })
                        }
                        className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors"
                      />
                    </div>
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                          District
                        </label>
                        <input
                          id="register-district"
                          name="district"
                          type="text"
                          placeholder="Dharwad"
                          value={regForm.district}
                          onChange={(e) =>
                            setRegForm({ ...regForm, district: e.target.value })
                          }
                          className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors"
                        />
                      </div>
                      <div>
                        <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                          State
                        </label>
                        <select
                          id="register-state"
                          name="state"
                          value={regForm.state}
                          onChange={(e) =>
                            setRegForm({ ...regForm, state: e.target.value })
                          }
                          className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors bg-surface"
                        >
                          <option value="">Select state</option>
                          {INDIAN_STATES.map((s) => (
                            <option key={s} value={s}>
                              {s}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-3">
                      <div>
                        <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                          Farm Size (acres)
                        </label>
                        <input
                          id="register-farm-size"
                          name="farm_size_acres"
                          type="number"
                          inputMode="decimal"
                          min="0"
                          step="0.1"
                          placeholder="e.g. 5"
                          value={regForm.farm_size_acres}
                          onChange={(e) =>
                            setRegForm({
                              ...regForm,
                              farm_size_acres: e.target.value,
                            })
                          }
                          className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors"
                        />
                      </div>
                      <div>
                        <label className="font-poppins font-semibold text-text-primary text-xs block mb-1">
                          Soil Type
                        </label>
                        <select
                          id="register-soil-type"
                          name="soil_type"
                          value={regForm.soil_type}
                          onChange={(e) =>
                            setRegForm({
                              ...regForm,
                              soil_type: e.target.value,
                            })
                          }
                          className="w-full px-3 py-2.5 border-2 border-farm-divider rounded-md font-poppins text-sm text-text-primary outline-none focus:border-primary transition-colors bg-surface"
                        >
                          <option value="">Select soil</option>
                          {SOIL_TYPES.map((s) => (
                            <option key={s} value={s}>
                              {s}
                            </option>
                          ))}
                        </select>
                      </div>
                    </div>
                    <div>
                      <label className="font-poppins font-semibold text-text-primary text-xs block mb-1.5">
                        Primary Crops
                      </label>
                      <div className="flex flex-wrap gap-1.5">
                        {POPULAR_CROPS.map((crop) => (
                          <button
                            key={crop}
                            type="button"
                            onClick={() => {
                              const crops = regForm.primary_crops.includes(crop)
                                ? regForm.primary_crops.filter(
                                    (c) => c !== crop,
                                  )
                                : [...regForm.primary_crops, crop];
                              setRegForm({ ...regForm, primary_crops: crops });
                            }}
                            className={`px-2.5 py-1 rounded-full text-xs font-medium border transition-colors cursor-pointer ${
                              regForm.primary_crops.includes(crop)
                                ? "bg-primary text-white border-primary"
                                : "bg-surface-variant text-text-secondary border-farm-divider hover:border-primary"
                            }`}
                          >
                            {crop}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>

                <button
                  onClick={handleRegister}
                  disabled={isLoading}
                  className={`w-full flex items-center justify-center gap-3 py-4 rounded-md font-poppins font-bold text-base min-h-[56px] transition-all duration-200 ${
                    !isLoading
                      ? "bg-primary text-white hover:bg-primary-dark shadow-card cursor-pointer"
                      : "bg-farm-divider text-text-secondary cursor-not-allowed"
                  }`}
                >
                  {isLoading ? (
                    <>
                      <Spinner size={20} className="animate-spin" /> Creating
                      account...
                    </>
                  ) : (
                    "Create Account"
                  )}
                </button>

                <p className="text-center text-sm text-text-secondary">
                  Already have an account?{" "}
                  <button
                    onClick={() => {
                      setStep("login");
                      setRegError("");
                    }}
                    className="text-primary font-semibold underline underline-offset-2 hover:text-primary-dark cursor-pointer"
                  >
                    Sign in
                  </button>
                </p>
              </motion.div>
            )}

            {/* ── SUCCESS STEP ────────────────────────────────────────────── */}
            {step === "success" && (
              <motion.div
                key="success"
                variants={slideVariants}
                initial="enterFromRight"
                animate="center"
                exit="exitToLeft"
                className="flex flex-col items-center gap-6 py-8"
              >
                <motion.div
                  initial={false}
                  animate={{ scale: 1, rotate: 0 }}
                  transition={{ type: "spring", stiffness: 300, damping: 18 }}
                  className="w-24 h-24 rounded-full bg-gradient-primary flex items-center justify-center shadow-card"
                >
                  <CheckCircle size={52} weight="fill" className="text-white" />
                </motion.div>

                <motion.div
                  initial={false}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.3, duration: 0.5 }}
                  className="text-center"
                >
                  <h2 className="font-poppins font-bold text-text-primary text-2xl mb-2">
                    Welcome to FarmGenius
                  </h2>
                  <p className="font-noto text-text-secondary text-base">
                    You're verified. Redirecting to your dashboard...
                  </p>
                </motion.div>

                <motion.div
                  initial={false}
                  animate={{ width: "100%" }}
                  transition={{ duration: 1.8, delay: 0.2 }}
                  className="h-1.5 bg-gradient-primary rounded-full"
                  style={{ maxWidth: "300px" }}
                />

                <motion.div
                  initial={false}
                  animate={{ opacity: 1 }}
                  transition={{ delay: 0.5 }}
                  className="flex items-center gap-2 text-text-secondary"
                >
                  <Spinner size={18} className="animate-spin text-primary" />
                  <span className="font-noto text-sm">
                    Loading your farm data...
                  </span>
                </motion.div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>

        {/* Bottom note */}
        <motion.p
          initial={false}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.8 }}
          className="font-noto text-ink-mute text-sm text-center mt-6 max-w-sm"
        >
          Your data is secure and encrypted. FarmGenius will never share your
          information with third parties.
        </motion.p>
      </div>
    </div>
  );
}
