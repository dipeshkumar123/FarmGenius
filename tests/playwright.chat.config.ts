import { defineConfig } from "@playwright/test";

/**
 * Focused config for the chat answer-quality suite.
 *
 * It targets an already-running dev setup (frontend on 5174, API on 8000) and
 * starts no servers of its own, so the suite can be run while you are working:
 *   cd tests && npx playwright test --config playwright.chat.config.ts
 */
const baseURL = process.env.FG_BASE_URL ?? "http://127.0.0.1:5174";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "chat-quality.spec.ts",
  timeout: 60_000,
  retries: 0,
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL,
    headless: true,
    screenshot: "only-on-failure",
    trace: "off",
    // Set FG_CHROMIUM to reuse a browser already on the machine instead of
    // downloading the exact build this Playwright version expects.
    ...(process.env.FG_CHROMIUM
      ? { launchOptions: { executablePath: process.env.FG_CHROMIUM } }
      : {}),
  },
  projects: [{ name: "chromium", use: { browserName: "chromium" } }],
});
