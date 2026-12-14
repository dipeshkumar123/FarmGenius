// src/App.tsx
import { Component, Suspense, lazy, useEffect, type ReactNode } from 'react';
import {
  BrowserRouter,
  Navigate,
  Route,
  Routes,
  useLocation,
  useNavigate,
} from 'react-router-dom';
import { Toaster } from 'react-hot-toast';
import { AnimatePresence, MotionConfig } from 'framer-motion';
import { useAppStore } from './store/appStore';
import { UNAUTHORIZED_EVENT } from './api/client';
import { LoadingPage } from './components/ui/LoadingCard';
import AppShell from './components/layout/AppShell';

// Route-level code splitting: each page becomes its own chunk.
const LandingPage = lazy(() => import('./pages/LandingPage'));
const LoginPage = lazy(() => import('./pages/LoginPage'));
const DashboardPage = lazy(() => import('./pages/DashboardPage'));
const ChatPage = lazy(() => import('./pages/ChatPage'));
const ScanPage = lazy(() => import('./pages/ScanPage'));
const MarketPage = lazy(() => import('./pages/MarketPage'));
const WeatherPage = lazy(() => import('./pages/WeatherPage'));
const CropsPage = lazy(() => import('./pages/CropsPage'));
const SchemesPage = lazy(() => import('./pages/SchemesPage'));
const ProfilePage = lazy(() => import('./pages/ProfilePage'));

// ─────────────────────────────────────────────────────────────
// Error boundary
// ─────────────────────────────────────────────────────────────

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
}

class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: React.ErrorInfo) {
    console.error('FarmGenius UI error:', error, errorInfo);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-bg p-4">
          <div className="text-center max-w-md">
            <div className="text-6xl mb-4" aria-hidden="true">🌾</div>
            <h1 className="font-poppins font-bold text-xl text-text-primary mb-2">
              Something went wrong
            </h1>
            <p className="font-noto text-text-secondary mb-4">
              We&apos;re sorry for the inconvenience. Please refresh the page to continue.
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="btn-primary"
            >
              Refresh Page
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

// ─────────────────────────────────────────────────────────────
// Route guards
// ─────────────────────────────────────────────────────────────

/** Wraps each lazily-loaded page in its own Suspense boundary. */
function LazyPage({ children }: { children: ReactNode }) {
  return <Suspense fallback={<LoadingPage />}>{children}</Suspense>;
}

/**
 * Requires an authenticated session. While the boot-time /auth/me hydration is
 * in flight it renders a neutral loading page instead of bouncing to /login.
 */
function ProtectedRoute({ children }: { children: ReactNode }) {
  const status = useAppStore((s) => s.status);
  const token = useAppStore((s) => s.token);
  const location = useLocation();

  if (status === 'loading' || (status === 'idle' && token)) {
    return <LoadingPage />;
  }

  if (status !== 'authenticated') {
    const next = encodeURIComponent(`${location.pathname}${location.search}`);
    return <Navigate to={`/login?next=${next}`} replace />;
  }

  return <>{children}</>;
}

/** Sends signed-in farmers away from the auth screen. */
function PublicOnlyRoute({ children }: { children: ReactNode }) {
  const status = useAppStore((s) => s.status);
  if (status === 'authenticated') return <Navigate to="/dashboard" replace />;
  return <>{children}</>;
}

// ─────────────────────────────────────────────────────────────
// Routes
// ─────────────────────────────────────────────────────────────

function AppRoutes() {
  const navigate = useNavigate();
  const hydrate = useAppStore((s) => s.hydrate);
  const logout = useAppStore((s) => s.logout);
  const setOffline = useAppStore((s) => s.setOffline);

  // Boot: restore the session from GET /auth/me when a token is stored.
  useEffect(() => {
    void hydrate();
  }, [hydrate]);

  // Connectivity banner (informational only — data freshness is per-page).
  useEffect(() => {
    const handleOnline = () => setOffline(false);
    const handleOffline = () => setOffline(true);
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);
    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, [setOffline]);

  // A 401 from any API call clears the session and returns to /login with `next`.
  useEffect(() => {
    const handleUnauthorized = () => {
      if (useAppStore.getState().status !== 'authenticated') return;
      logout();
      const next = encodeURIComponent(
        `${window.location.pathname}${window.location.search}`,
      );
      navigate(`/login?next=${next}`, { replace: true });
    };
    window.addEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, handleUnauthorized);
  }, [navigate, logout]);

  return (
    <>
      <AnimatePresence mode="wait">
        <Routes>
          {/* Public */}
          <Route
            path="/"
            element={
              <LazyPage>
                <LandingPage />
              </LazyPage>
            }
          />
          <Route
            path="/login"
            element={
              <PublicOnlyRoute>
                <LazyPage>
                  <LoginPage />
                </LazyPage>
              </PublicOnlyRoute>
            }
          />

          {/* Protected — inside the app shell */}
          <Route
            element={
              <ProtectedRoute>
                <AppShell />
              </ProtectedRoute>
            }
          >
            <Route
              path="/dashboard"
              element={<LazyPage><DashboardPage /></LazyPage>}
            />
            <Route path="/chat" element={<LazyPage><ChatPage /></LazyPage>} />
            <Route path="/scan" element={<LazyPage><ScanPage /></LazyPage>} />
            <Route path="/market" element={<LazyPage><MarketPage /></LazyPage>} />
            <Route path="/weather" element={<LazyPage><WeatherPage /></LazyPage>} />
            <Route path="/crops" element={<LazyPage><CropsPage /></LazyPage>} />
            <Route path="/schemes" element={<LazyPage><SchemesPage /></LazyPage>} />
            <Route path="/profile" element={<LazyPage><ProfilePage /></LazyPage>} />
          </Route>

          {/* Fallback */}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AnimatePresence>
      <Toaster
        position="top-center"
        toastOptions={{
          style: {
            fontFamily: 'Poppins, sans-serif',
            fontSize: '14px',
            borderRadius: '100px',
            padding: '12px 20px',
          },
          success: { iconTheme: { primary: '#17603A', secondary: '#fff' } },
        }}
      />
    </>
  );
}

function App() {
  return (
    <BrowserRouter>
      <ErrorBoundary>
        <MotionConfig reducedMotion="user">
          <AppRoutes />
        </MotionConfig>
      </ErrorBoundary>
    </BrowserRouter>
  );
}

export default App;
