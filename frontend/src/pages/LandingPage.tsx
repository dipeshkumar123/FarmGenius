// src/pages/LandingPage.tsx
import { useRef, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import { motion, useInView, type Variants } from "framer-motion";
import {
  Robot,
  Scan,
  CloudSun,
  ChartLine,
  Leaf as Plant,
  Bank,
} from "phosphor-react";

// ─── Motion ───────────────────────────────────────────────────────────────────

const rise: Variants = {
  hidden: { opacity: 0, y: 14 },
  visible: (i = 0) => ({
    opacity: 1,
    y: 0,
    transition: { duration: 0.5, delay: i * 0.07, ease: "easeOut" },
  }),
};

const sectionReveal: Variants = {
  hidden: { opacity: 0, y: 18 },
  visible: { opacity: 1, y: 0, transition: { duration: 0.55 } },
};

function Reveal({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-90px" });
  return (
    <motion.div
      ref={ref}
      initial="hidden"
      animate={inView ? "visible" : "hidden"}
      variants={sectionReveal}
    >
      {children}
    </motion.div>
  );
}

// ─── Small pieces ─────────────────────────────────────────────────────────────

const tools = [
  {
    icon: <Robot size={20} weight="fill" />,
    name: "Farm advisor",
    line: "Ask about a crop, a pest or a dose. The answer stays short.",
    tag: "Chat",
  },
  {
    icon: <Scan size={20} weight="fill" />,
    name: "Leaf scanner",
    line: "Photograph a leaf. Get the disease name, a confidence score and a treatment.",
    tag: "Camera",
  },
  {
    icon: <CloudSun size={20} weight="fill" />,
    name: "Weather outlook",
    line: "Seven days of rain and heat, with a spray window for your block.",
    tag: "7 days",
  },
  {
    icon: <ChartLine size={20} weight="fill" />,
    name: "Mandi prices",
    line: "Today's rate for your crops, from named mandis. Each figure carries its date.",
    tag: "Rates",
  },
  {
    icon: <Plant size={20} weight="fill" />,
    name: "Crop picker",
    line: "A season pick for your soil, your water and your district.",
    tag: "Season",
  },
  {
    icon: <Bank size={20} weight="fill" />,
    name: "Scheme finder",
    line: "PM-KISAN, crop insurance and subsidies you can still apply for.",
    tag: "Money",
  },
];

const steps = [
  {
    n: "1",
    title: "Tell us about your farm",
    body: "District, soil, water and crops. Two minutes, once.",
  },
  {
    n: "2",
    title: "Ask, or scan",
    body: "Type a question, speak it, or take a photo of a leaf.",
  },
  {
    n: "3",
    title: "Act on the answer",
    body: "A short plan: what to do, how much, and when.",
  },
];

const languages = [
  { script: "English", label: "English" },
  { script: "हिंदी", label: "Hindi" },
  { script: "ಕನ್ನಡ", label: "Kannada" },
  { script: "தமிழ்", label: "Tamil" },
  { script: "తెలుగు", label: "Telugu" },
  { script: "मराठी", label: "Marathi" },
];

const prices = [
  { crop: "Wheat", rate: "2,180", move: "+1.2", up: true },
  { crop: "Tomato", rate: "1,420", move: "−0.8", up: false },
  { crop: "Onion", rate: "890", move: "+0.4", up: true },
];

// ─── Today's page panel ───────────────────────────────────────────────────────

function TodayPanel() {
  return (
    <div className="relative">
      <div className="bg-surface border border-ink shadow-stamp">
        <div className="flex items-center justify-between gap-3 px-5 py-3.5 border-b border-farm-divider">
          <div className="flex items-center gap-2.5">
            <span className="w-11 h-11 border border-ink overflow-hidden shrink-0">
              <img
                src="/leaf-specimen.jpg"
                alt="Leaf specimen"
                className="w-full h-full object-cover"
                loading="lazy"
              />
            </span>
            <p className="font-poppins font-bold text-sm">Today in Dharwad</p>
          </div>
          <span className="font-noto text-xs text-text-secondary border border-farm-divider px-1.5 py-0.5">
            Preview
          </span>
        </div>

        {/* Weather */}
        <div className="px-5 py-4 border-b border-farm-divider flex items-end gap-4">
          <span className="font-num text-5xl leading-none tracking-tight">28°</span>
          <div className="pb-1">
            <p className="text-sm">Partly cloudy</p>
            <p className="text-xs text-text-secondary">Rain in 3 days · 12 mm</p>
          </div>
          <p className="ml-auto pb-1 text-right text-xs text-primary font-semibold">
            Irrigate<br />Thursday
          </p>
        </div>

        {/* Prices */}
        <div className="px-5 py-4 border-b border-farm-divider">
          <p className="text-xs text-text-secondary mb-2">
            Reference rate, ₹ per quintal
          </p>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-xs text-text-secondary">
                <th className="font-normal pb-1.5">Crop</th>
                <th className="font-normal pb-1.5 text-right">Today</th>
                <th className="font-normal pb-1.5 text-right">Day</th>
              </tr>
            </thead>
            <tbody>
              {prices.map((p) => (
                <tr key={p.crop} className="border-t border-farm-divider/70">
                  <td className="py-1.5">{p.crop}</td>
                  <td className="py-1.5 text-right font-num tabular-nums">
                    {p.rate}
                  </td>
                  <td
                    className={`py-1.5 text-right font-num tabular-nums ${
                      p.up ? "text-farm-success" : "text-farm-error"
                    }`}
                  >
                    {p.move}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Scan result */}
        <div className="px-5 py-4">
          <div className="flex items-baseline justify-between">
            <p className="font-poppins font-semibold text-sm">Early blight</p>
            <p className="font-num text-sm tabular-nums">92%</p>
          </div>
          <p className="text-xs text-text-secondary mt-1 leading-relaxed">
            Remove the lower leaves. Spray mancozeb 2 g per litre.
          </p>
        </div>
      </div>

      <p className="mt-3 text-xs text-text-secondary leading-relaxed max-w-xs">
        A preview. In the app, every figure shows its source and the time it
        was read.
      </p>
    </div>
  );
}

// ─── Page ─────────────────────────────────────────────────────────────────────

export default function LandingPage() {
  const navigate = useNavigate();

  const dateline = new Date().toLocaleDateString("en-IN", {
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
  });

  return (
    <div className="min-h-screen bg-bg text-ink font-noto">
      {/* ── Masthead ──────────────────────────────────────────────────────── */}
      <header className="fixed inset-x-0 top-0 z-50 bg-ink border-b-2 border-ink">
        <nav className="max-w-7xl mx-auto px-4 sm:px-8 h-16 flex items-center justify-between gap-6">
          <Link to="/" className="flex items-center gap-2.5">
            <span className="w-9 h-9 rounded-sm bg-accent flex items-center justify-center">
              <Plant size={20} weight="fill" className="text-ink" />
            </span>
            <span className="font-poppins font-extrabold tracking-tight text-xl text-surface">
              FarmGenius
            </span>
          </Link>

          <div className="hidden md:flex items-center gap-7 text-sm text-surface/70">
            {[
              ["Features", "#index"],
              ["How it works", "#how"],
              ["Languages", "#languages"],
            ].map(([label, href]) => (
              <a
                key={href}
                href={href}
                className="hover:text-surface transition-colors"
              >
                {label}
              </a>
            ))}
          </div>

          <div className="flex items-center gap-4">
            <Link
              to="/login"
              className="text-sm font-semibold text-surface/80 hover:text-surface transition-colors"
            >
              Log in
            </Link>
            <Link
              to="/login"
              className="h-10 px-4 inline-flex items-center bg-accent text-ink text-sm font-poppins font-bold border border-accent-dark shadow-[0_2px_0_0_#C4800D] hover:bg-accent-dark hover:text-surface transition-colors"
            >
              Get started
            </Link>
          </div>
        </nav>
      </header>

      <main className="pt-16">
        {/* ── Hero ────────────────────────────────────────────────────────── */}
        <section className="border-b border-farm-divider">
          <div className="max-w-7xl mx-auto px-4 sm:px-8 pt-12 pb-16 lg:pt-16 lg:pb-20 grid lg:grid-cols-12 gap-12 lg:gap-16">
            <div className="lg:col-span-7">
              <motion.div
                initial="hidden"
                animate="visible"
                custom={0}
                variants={rise}
                className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-text-secondary border-t-2 border-ink pt-3 max-w-md"
              >
                <span>{dateline}</span>
                <span className="w-px h-3 bg-farm-divider" aria-hidden="true" />
                <span>Rabi season</span>
                <span className="w-px h-3 bg-farm-divider" aria-hidden="true" />
                <span>Six languages</span>
              </motion.div>

              <motion.h1
                initial="hidden"
                animate="visible"
                custom={1}
                variants={rise}
                className="mt-7 text-[2.6rem] leading-[1.02] sm:text-6xl lg:text-7xl font-extrabold tracking-[-0.03em]"
              >
                The whole farm,
                <br />
                on one page.
              </motion.h1>

              <motion.p
                initial="hidden"
                animate="visible"
                custom={2}
                variants={rise}
                className="mt-6 text-base sm:text-lg text-text-secondary leading-relaxed max-w-xl"
              >
                Ask a question in your language, scan a leaf, read today&apos;s
                mandi rate, or check the rain ahead. Six tools for small farms,
                built to be read in the field.
              </motion.p>

              <motion.div
                initial="hidden"
                animate="visible"
                custom={3}
                variants={rise}
                className="mt-8 flex flex-wrap items-center gap-5"
              >
                <button
                  type="button"
                  onClick={() => navigate("/login")}
                  className="h-[52px] px-7 bg-ink text-surface font-poppins font-bold border border-ink shadow-[0_3px_0_0_#E9A11B] hover:bg-primary-dark active:translate-y-px transition-colors"
                >
                  Start free
                </button>
                <a
                  href="#how"
                  className="font-poppins font-semibold text-primary underline decoration-2 underline-offset-[6px] hover:text-primary-dark"
                >
                  See how it works
                </a>
              </motion.div>

              <motion.p
                initial="hidden"
                animate="visible"
                custom={4}
                variants={rise}
                className="mt-8 text-sm text-text-secondary max-w-md leading-relaxed"
              >
                No card, no ads. Every figure is marked live, estimated or
                sample, so you always know what you are reading.
              </motion.p>
            </div>

            <motion.div
              initial="hidden"
              animate="visible"
              custom={2}
              variants={rise}
              className="lg:col-span-5"
            >
              <TodayPanel />
            </motion.div>
          </div>
        </section>

        {/* ── Index of tools ──────────────────────────────────────────────── */}
        <section id="index" className="border-b border-farm-divider">
          <div className="max-w-7xl mx-auto px-4 sm:px-8 py-16 lg:py-20">
            <Reveal>
              <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-8">
                <h2 className="text-3xl sm:text-4xl font-extrabold tracking-[-0.02em] max-w-lg">
                  Six tools, one account
                </h2>
                <p className="text-sm text-text-secondary max-w-sm leading-relaxed">
                  Each one answers a question a farmer asks in the field. None
                  of them needs a manual.
                </p>
              </div>
            </Reveal>

            <Reveal>
              <ol className="border-t-2 border-ink">
                {tools.map((tool, i) => (
                  <li key={tool.name}>
                    <div className="group flex items-center gap-4 sm:gap-6 py-5 border-b border-farm-divider hover:bg-surface transition-colors">
                      <span className="font-num text-sm text-text-secondary tabular-nums w-6 shrink-0">
                        {String(i + 1).padStart(2, "0")}
                      </span>
                      <span className="w-9 h-9 shrink-0 flex items-center justify-center border border-farm-divider text-primary group-hover:border-primary transition-colors">
                        {tool.icon}
                      </span>
                      <div className="min-w-0 flex-1">
                        <h3 className="font-poppins font-bold text-base sm:text-lg">
                          {tool.name}
                        </h3>
                        <p className="text-sm text-text-secondary leading-relaxed mt-0.5">
                          {tool.line}
                        </p>
                      </div>
                      <span className="hidden sm:block shrink-0 text-xs text-text-secondary border border-farm-divider px-2 py-1 group-hover:border-ink transition-colors">
                        {tool.tag}
                      </span>
                    </div>
                  </li>
                ))}
              </ol>
            </Reveal>
          </div>
        </section>

        {/* ── How it works ────────────────────────────────────────────────── */}
        <section id="how" className="bg-surface-variant border-b border-farm-divider">
          <div className="max-w-7xl mx-auto px-4 sm:px-8 py-16 lg:py-20">
            <Reveal>
              <h2 className="text-3xl sm:text-4xl font-extrabold tracking-[-0.02em] max-w-xl">
                Set up once. Then just ask.
              </h2>
            </Reveal>

            <Reveal>
              <div className="mt-10 grid md:grid-cols-3 gap-8 md:gap-10">
                {steps.map((step) => (
                  <div key={step.n} className="border-t-2 border-ink pt-4">
                    <span className="font-num text-2xl tabular-nums text-primary">
                      {step.n}
                    </span>
                    <h3 className="font-poppins font-bold text-lg mt-2">
                      {step.title}
                    </h3>
                    <p className="text-sm text-text-secondary leading-relaxed mt-1.5 max-w-xs">
                      {step.body}
                    </p>
                  </div>
                ))}
              </div>
            </Reveal>
          </div>
        </section>

        {/* ── Languages ───────────────────────────────────────────────────── */}
        <section id="languages" className="border-b border-farm-divider">
          <div className="max-w-7xl mx-auto px-4 sm:px-8 py-16 lg:py-20">
            <Reveal>
              <div className="max-w-2xl">
                <h2 className="text-3xl sm:text-4xl font-extrabold tracking-[-0.02em]">
                  Six languages, the same answer
                </h2>
                <p className="mt-4 text-text-secondary leading-relaxed">
                  Advice arrives in the language you think in. Switch at any
                  time, from the menu.
                </p>
              </div>
            </Reveal>

            <Reveal>
              <ul className="mt-10 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 border-t border-l border-farm-divider">
                {languages.map((lang) => (
                  <li
                    key={lang.label}
                    className="border-r border-b border-farm-divider px-4 py-6 flex flex-col gap-1.5"
                  >
                    <span className="font-num text-2xl leading-none">
                      {lang.script}
                    </span>
                    {lang.label !== lang.script && (
                      <span className="text-xs text-text-secondary">
                        {lang.label}
                      </span>
                    )}
                  </li>
                ))}
              </ul>
            </Reveal>
          </div>
        </section>

        {/* ── Open the page ───────────────────────────────────────────────── */}
        <section id="start" className="border-b border-farm-divider">
          <div className="max-w-7xl mx-auto px-4 sm:px-8 py-16 lg:py-20">
            <Reveal>
              <div className="relative bg-surface border-2 border-ink shadow-stamp px-6 py-8 sm:px-10 sm:py-10 flex flex-col md:flex-row md:items-center gap-8">
                <span className="absolute -top-3 -right-3 bg-accent text-ink font-poppins font-extrabold text-xs px-3 py-1.5 border-2 border-ink rotate-3 shadow-stamp">
                  Free
                </span>
                <div className="flex-1">
                  <h2 className="text-3xl sm:text-4xl font-extrabold tracking-[-0.02em]">
                    Open today&apos;s page
                  </h2>
                  <p className="mt-3 text-text-secondary leading-relaxed max-w-md">
                    Free, with an email address. Your district and crops decide
                    what the page shows first.
                  </p>
                </div>
                <div className="flex flex-col gap-3 md:items-end">
                  <button
                    type="button"
                    onClick={() => navigate("/login")}
                    className="h-[52px] px-7 bg-primary text-white font-poppins font-bold border border-primary-dark shadow-[0_3px_0_0_#0E4227] hover:bg-primary-dark active:translate-y-px transition-colors"
                  >
                    Create an account
                  </button>
                  <p className="text-xs text-text-secondary md:text-right">
                    Takes about a minute
                  </p>
                </div>
              </div>
            </Reveal>
          </div>
        </section>
      </main>

      {/* ── Footer ────────────────────────────────────────────────────────── */}
      <footer className="bg-bg">
        <div className="max-w-7xl mx-auto px-4 sm:px-8 py-12">
          <div className="grid gap-10 sm:grid-cols-2 lg:grid-cols-4">
            <div className="lg:col-span-2">
              <div className="flex items-center gap-2.5">
                <span className="w-8 h-8 border border-ink bg-accent flex items-center justify-center">
                  <Plant size={18} weight="fill" className="text-ink" />
                </span>
                <span className="font-poppins font-extrabold text-lg">
                  FarmGenius
                </span>
              </div>
              <p className="mt-4 text-sm text-text-secondary leading-relaxed max-w-xs">
                Crop advice, leaf scans, weather, mandi prices and schemes for
                Indian farmers, in six languages.
              </p>
            </div>

            {[
              {
                title: "Tools",
                links: [
                  "Farm advisor",
                  "Leaf scanner",
                  "Weather",
                  "Mandi prices",
                  "Crop picker",
                ],
              },
              {
                title: "More",
                links: ["Scheme finder", "Farmer guide", "Privacy", "Terms"],
              },
            ].map((col) => (
              <div key={col.title}>
                <h2 className="font-poppins font-bold text-sm mb-4">
                  {col.title}
                </h2>
                <ul className="flex flex-col gap-2.5">
                  {col.links.map((link) => (
                    <li key={link}>
                      <a
                        href="#"
                        className="text-sm text-text-secondary hover:text-primary transition-colors"
                      >
                        {link}
                      </a>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>

          <div className="mt-10 pt-5 border-t border-farm-divider flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <p className="text-xs text-text-secondary">
              © 2026 FarmGenius. Built for small farms in India.
            </p>
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-farm-success" />
              <span className="text-xs text-text-secondary">
                All systems running
              </span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  );
}
