import { test, expect, type Page } from "@playwright/test";

/**
 * Chat answer-quality E2E.
 *
 * Deliberately uses the deterministic local tiers (price handler, cached
 * offline pack) so the suite needs no provider key and consumes no LLM credit,
 * while still checking the two things a farmer would notice: the answer is
 * complete and in view, and offline chat answers instead of apologising.
 */

const API = process.env.FG_API_URL ?? "http://127.0.0.1:8000";

async function signIn(page: Page) {
  const res = await page.request.post(`${API}/api/auth/register`, {
    data: {
      email: `chatquality_${Date.now()}_${Math.floor(Math.random() * 1000)}@test.com`,
      password: "TestPass123",
      display_name: "Chat Tester",
      phone: `${7000000000 + Math.floor(Math.random() * 99999999)}`,
      district: "Dharwad",
      state: "Karnataka",
    },
  });
  expect(res.ok()).toBeTruthy();
  const { token } = await res.json();
  expect(token).toBeTruthy();

  await page.addInitScript((value) => {
    window.localStorage.setItem("fg_token", value as string);
    window.localStorage.setItem("fg_language", "en");
  }, token);
  return token as string;
}

async function openChat(page: Page) {
  await page.goto("/chat");
  await expect(page.getByRole("log")).toBeVisible();
}

async function send(page: Page, text: string) {
  const composer = page.locator("textarea").first();
  await composer.fill(text);
  await composer.press("Enter");
}

function lastBotMessage(page: Page) {
  return page.locator(".bubble-bot").last();
}

test.describe("chat answers", () => {
  test("a local answer is shown complete and scrolled into view", async ({
    page,
  }) => {
    await signIn(page);
    await openChat(page);

    await send(page, "गेहूं का भाव");

    const reply = lastBotMessage(page);
    await expect(reply).toBeVisible({ timeout: 20_000 });
    await expect(reply).toContainText("Wheat", { timeout: 20_000 });

    // The newest answer must be fully inside the scroll container, not clipped
    // at the fold — the bug this suite exists to catch.
    const geometry = await page.evaluate(() => {
      const list = document.querySelector('[role="log"]') as HTMLElement | null;
      const bubbles = document.querySelectorAll(".bubble-bot");
      const last = bubbles[bubbles.length - 1] as HTMLElement | undefined;
      if (!list || !last) return null;
      const listBox = list.getBoundingClientRect();
      const lastBox = last.getBoundingClientRect();
      return {
        fullyVisible:
          lastBox.bottom <= listBox.bottom + 2 &&
          lastBox.top >= listBox.top - 2,
        atBottom:
          Math.abs(list.scrollHeight - list.scrollTop - list.clientHeight) < 4,
      };
    });
    expect(geometry).not.toBeNull();
    expect(geometry!.fullyVisible).toBe(true);
    expect(geometry!.atBottom).toBe(true);
  });

  test("offline chat answers from the cached curated pack", async ({
    page,
  }) => {
    await signIn(page);
    await openChat(page);

    // The pack is fetched on mount; wait for it before cutting the connection.
    await page.waitForFunction(
      () => !!window.localStorage.getItem("fg_chat_pack"),
      undefined,
      { timeout: 20_000 },
    );

    await page.evaluate(() => window.dispatchEvent(new Event("offline")));
    await send(page, "What is crop rotation?");

    const reply = lastBotMessage(page);
    await expect(reply).toContainText("Crop rotation is the practice", {
      timeout: 15_000,
    });
  });

  test("an English chat answers small talk in English", async ({ page }) => {
    await signIn(page);
    await openChat(page);

    await send(page, "what's up");

    const reply = lastBotMessage(page);
    await expect(reply).toBeVisible({ timeout: 15_000 });
    // The answer is rendered a moment after the bubble appears.
    await expect(reply).toContainText(/[A-Za-z]/);
    const text = (await reply.innerText()).trim();
    expect(text.length).toBeGreaterThan(0);
    // A Hindi answer to an English farmer was the reported bug.
    expect(text).not.toMatch(/[\u0900-\u097F]/);
  });

  test("offline chat admits when there is no saved answer", async ({
    page,
  }) => {
    await signIn(page);
    await openChat(page);
    await page.waitForFunction(
      () => !!window.localStorage.getItem("fg_chat_pack"),
      undefined,
      { timeout: 20_000 },
    );

    await page.evaluate(() => window.dispatchEvent(new Event("offline")));
    await send(page, "zqx vbn mklp wrt");

    const reply = lastBotMessage(page);
    await expect(reply).toContainText(/don't have a saved answer/i, {
      timeout: 15_000,
    });
  });
});
