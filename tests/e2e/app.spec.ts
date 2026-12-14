import { test, expect, type Page } from '@playwright/test';

const BASE = 'http://localhost:8000';
const FRONTEND = 'http://localhost:5173';

// ── Helper: clear auth state ─────────────────────────────────────────────────
async function clearAuth(page: Page) {
  await page.goto(FRONTEND);
  await page.evaluate(() => {
    localStorage.removeItem('fg_token');
    localStorage.removeItem('farmgenius-app');
  });
}

// ═══════════════════════════════════════════════════════════════════════════════
// 1. LANDING PAGE
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Landing Page', () => {
  test('loads and shows key elements', async ({ page }) => {
    await page.goto(FRONTEND);
    await expect(page).toHaveURL(/localhost:5173\/?$/);
    const body = await page.textContent('body');
    expect(body).toContain('FarmGenius');
  });

  test('has a link to login', async ({ page }) => {
    await page.goto(FRONTEND);
    const loginLink = page.getByRole('link', { name: /sign in|login|get started/i });
    if (await loginLink.count() > 0) {
      await loginLink.first().click();
      await expect(page).toHaveURL(/\/login/);
    }
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 2. PROTECTED ROUTES REDIRECT
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Protected Routes', () => {
  const protectedRoutes = ['/dashboard', '/chat', '/scan', '/market', '/weather', '/crops', '/schemes', '/profile'];

  for (const route of protectedRoutes) {
    test(`${route} redirects to /login when unauthenticated`, async ({ page }) => {
      await clearAuth(page);
      await page.goto(`${FRONTEND}${route}`);
      await page.waitForURL(/\/login/, { timeout: 5000 });
      await expect(page).toHaveURL(/\/login/);
    });
  }
});

// ═══════════════════════════════════════════════════════════════════════════════
// 3. BACKEND API TESTS
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Backend API', () => {
  test('health endpoint returns healthy', async ({ request }) => {
    const res = await request.get(`${BASE}/api/health`);
    expect(res.ok()).toBeTruthy();
    const body = await res.json();
    expect(body.status).toBe('healthy');
  });

  test('register creates a new farmer', async ({ request }) => {
    const res = await request.post(`${BASE}/api/auth/register`, {
      data: {
        email: `testfarmer_${Date.now()}@test.com`,
        password: 'TestPass123',
        display_name: 'Test Farmer',
        phone: `${7000000000 + Math.floor(Date.now() % 100000000)}`,
        district: 'Dharwad',
        state: 'Karnataka',
        farm_size_acres: 3.5,
        soil_type: 'Loam',
        primary_crops: ['Wheat', 'Tomato'],
      },
    });
    expect(res.status()).toBe(200);
    const body = await res.json();
    expect(body.token).toBeTruthy();
    expect(body.user.user_id).toBeTruthy();
    expect(body.user.email).toBeTruthy();
  });

  test('login returns token', async ({ request }) => {
    const email = `logintest_${Date.now()}@test.com`;
    // Register first
    await request.post(`${BASE}/api/auth/register`, {
      data: {
        email,
        password: 'TestPass123',
        display_name: 'Login Tester',
      },
    });
    // Login
    const res = await request.post(`${BASE}/api/auth/login`, {
      data: { email, password: 'TestPass123' },
    });
    expect(res.ok()).toBeTruthy();
    const body = await res.json();
    expect(body.token).toBeTruthy();
    expect(body.user.user_id).toBeTruthy();
  });

  test('login rejects wrong password', async ({ request }) => {
    const email = `wrongpass_${Date.now()}@test.com`;
    await request.post(`${BASE}/api/auth/register`, {
      data: { email, password: 'CorrectPass1', display_name: 'Wrong Pass Tester' },
    });
    const res = await request.post(`${BASE}/api/auth/login`, {
      data: { email, password: 'WrongPass999' },
    });
    expect(res.status()).toBeGreaterThanOrEqual(400);
  });

  test('profile endpoint requires auth', async ({ request }) => {
    const res = await request.get(`${BASE}/api/auth/me`);
    expect(res.status()).toBeGreaterThanOrEqual(401);
  });

  test('profile endpoint returns user data with valid token', async ({ request }) => {
    const email = `profiletest_${Date.now()}@test.com`;
    const regRes = await request.post(`${BASE}/api/auth/register`, {
      data: {
        email,
        password: 'ProfileTest1',
        display_name: 'Profile Tester',
        phone: `${7100000000 + Math.floor(Date.now() % 100000000)}`,
        district: 'Bangalore',
        state: 'Karnataka',
      },
    });
    const { token } = await regRes.json();

    const res = await request.get(`${BASE}/api/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    expect(res.ok()).toBeTruthy();
    const body = await res.json();
    expect(body.email).toBe(email);
    expect(body.role).toBe('farmer');
    expect(body.is_active).toBeTruthy();
  });

  test('profile update works', async ({ request }) => {
    const email = `updatetest_${Date.now()}@test.com`;
    const regRes = await request.post(`${BASE}/api/auth/register`, {
      data: {
        email,
        password: 'UpdateTest1',
        display_name: 'Update Tester',
      },
    });
    const { token } = await regRes.json();

    const res = await request.put(`${BASE}/api/auth/profile`, {
      headers: { Authorization: `Bearer ${token}` },
      data: {
        display_name: 'Updated Farmer',
        district: 'Mysore',
        farm_size_acres: 10,
        soil_type: 'Clay',
        crops: ['Rice', 'Cotton'],
      },
    });
    expect(res.ok()).toBeTruthy();
    const body = await res.json();
    expect(body.district).toBe('Mysore');
    expect(body.farm_size_acres).toBe(10);
  });

  test('verify-otp endpoint works for demo', async ({ request }) => {
    const res = await request.post(`${BASE}/api/auth/verify-otp`, {
      data: { phone: '9999999999', otp: '123456' },
    });
    expect(res.status()).toBe(200);
    const body = await res.json();
    expect(body.token).toBeTruthy();
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 4. LOGIN PAGE — DEMO LOGIN FLOW
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('LoginPage — Demo', () => {
  test('demo login navigates to dashboard', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');

    // Capture console logs for debugging
    const logs: string[] = [];
    page.on('console', msg => logs.push(`[${msg.type()}] ${msg.text()}`));
    page.on('pageerror', err => logs.push(`[ERROR] ${err.message}`));

    const demoBtn = page.getByRole('button', { name: /Try Demo/i });
    await expect(demoBtn).toBeVisible({ timeout: 10000 });
    await demoBtn.click();

    // Wait a bit for the API call and potential navigation
    await page.waitForTimeout(5000);

    // Log what happened
    const url = page.url();
    console.log(`Current URL after demo click: ${url}`);
    console.log(`Console logs: ${JSON.stringify(logs.slice(-10))}`);

    // Check for error toast
    const body = await page.textContent('body');
    const hasError = body.includes('Could not connect') || body.includes('error') || body.includes('Error');
    console.log(`Has error text: ${hasError}`);

    // Take screenshot
    await page.screenshot({ path: 'test-results/demo-debug.png' });

    await page.waitForURL(/\/dashboard/, { timeout: 10000 });
    await expect(page).toHaveURL(/\/dashboard/);
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 5. LOGIN PAGE — EMAIL/PASSWORD FLOW
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('LoginPage — Email/Password', () => {
  test('register then login via email/password', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');

    // Click Register button
    const registerBtn = page.getByRole('button', { name: /^Register$/ });
    await expect(registerBtn).toBeVisible({ timeout: 10000 });
    await registerBtn.click();

    // Fill registration form
    await page.getByPlaceholder('Ramesh Kumar').fill('Playwright Test Farmer');
    await page.getByPlaceholder('farmer@example.com').fill(`pw_test_${Date.now()}@test.com`);
    const passwordFields = page.getByPlaceholder('Min 6 chars');
    await passwordFields.fill('TestPass123');
    await page.getByPlaceholder('Repeat password').fill('TestPass123');

    // Submit
    await page.getByRole('button', { name: /Create Account/i }).click();

    // Should navigate to dashboard (or show success)
    await page.waitForURL(/\/dashboard|\/login/, { timeout: 10000 });
  });

  test('Sign In tab shows email/password form', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');

    const signInBtn = page.getByRole('button', { name: /^Sign In$/ });
    await expect(signInBtn).toBeVisible({ timeout: 10000 });
    await signInBtn.click();

    // Email/password fields should be visible
    await expect(page.getByPlaceholder('farmer@example.com')).toBeVisible({ timeout: 5000 });
    await expect(page.getByPlaceholder('Enter your password')).toBeVisible();
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 6. DASHBOARD PAGE
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Dashboard Page', () => {
  test('shows greeting and quick actions after demo login', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');

    // Demo login
    const demoBtn = page.getByRole('button', { name: /Try Demo/i });
    await expect(demoBtn).toBeVisible({ timeout: 10000 });
    await demoBtn.click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    // Wait for the dashboard to render its content
    await expect(page.getByRole('heading', { name: /Demo Farmer/ })).toBeVisible({ timeout: 15000 });
    const body = await page.textContent('body');
    expect(body).toContain('Demo Farmer');
    expect(body).toContain('Quick Actions');
  });

  test('weather card is visible', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');
    await page.getByRole('button', { name: /Try Demo/i }).click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    const body = await page.textContent('body');
    // Weather section should exist (temperature or forecast)
    expect(body).toMatch(/weather|forecast|°C|humidity/i);
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 7. PROFILE PAGE
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Profile Page', () => {
  test('shows farmer details after demo login', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');
    await page.getByRole('button', { name: /Try Demo/i }).click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    // Navigate to profile
    await page.goto(`${FRONTEND}/profile`);
    await page.waitForLoadState('networkidle');

    const body = await page.textContent('body');
    expect(body).toContain('Demo Farmer');
    expect(body).toContain('Farm Details');
  });

  test('sign out button exists', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');
    await page.getByRole('button', { name: /Try Demo/i }).click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    await page.goto(`${FRONTEND}/profile`);
    await page.waitForLoadState('networkidle');

    const signOut = page.getByRole('button', { name: /Sign Out/i });
    await expect(signOut).toBeVisible({ timeout: 5000 });
  });

  test('sign out returns to login', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');
    await page.getByRole('button', { name: /Try Demo/i }).click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    await page.goto(`${FRONTEND}/profile`);
    await page.waitForLoadState('networkidle');

    await page.getByRole('button', { name: /Sign Out/i }).click();
    await page.waitForURL(/\/login/, { timeout: 5000 });
    await expect(page).toHaveURL(/\/login/);
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 8. CHAT PAGE
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Chat Page', () => {
  test('loads chat interface after demo login', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');
    await page.getByRole('button', { name: /Try Demo/i }).click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    await page.goto(`${FRONTEND}/chat`);
    await page.waitForLoadState('networkidle');

    // Chat page should have an input field or send button
    const body = await page.textContent('body');
    expect(body).toMatch(/ask|chat|message|send/i);
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 9. WEATHER PAGE
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Weather Page', () => {
  test('loads weather page after demo login', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');
    await page.getByRole('button', { name: /Try Demo/i }).click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    await page.goto(`${FRONTEND}/weather`);
    await page.waitForLoadState('networkidle');

    const body = await page.textContent('body');
    expect(body).toMatch(/weather|temperature|forecast|°C/i);
  });
});

// ═══════════════════════════════════════════════════════════════════════════════
// 10. NAVIGATION
// ═══════════════════════════════════════════════════════════════════════════════
test.describe('Navigation', () => {
  test('bottom nav works after demo login', async ({ page }) => {
    await clearAuth(page);
    await page.goto(`${FRONTEND}/login`);
    await page.waitForLoadState('networkidle');
    await page.getByRole('button', { name: /Try Demo/i }).click();
    await page.waitForURL(/\/dashboard/, { timeout: 10000 });

    // Profile nav link
    const profileLink = page.locator('a[href="/profile"]').first();
    if (await profileLink.isVisible()) {
      await profileLink.click();
      await page.waitForURL(/\/profile/, { timeout: 5000 });
      await expect(page).toHaveURL(/\/profile/);
    }
  });
});
