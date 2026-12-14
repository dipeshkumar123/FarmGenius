import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * FarmGenius SPA build.
 *
 * - target es2020 for broad mobile browser support.
 * - manualChunks keeps the entry chunk small: React/router, animation+charts,
 *   and i18n runtime are split into cacheable vendor chunks.
 * - Locale JSON files are dynamic imports (see src/i18n.ts) and therefore land
 *   in their own per-language chunks automatically.
 */
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: false,
  },
  preview: {
    port: 4173,
    strictPort: false,
  },
  build: {
    target: 'es2020',
    sourcemap: false,
    reportCompressedSize: true,
    chunkSizeWarningLimit: 700,
    rollupOptions: {
      output: {
        // Vite 8 / Rolldown expects a function, not an object map.
        manualChunks(id: string) {
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('recharts')) return 'charts';
          if (id.includes('i18next')) return 'i18n';
          if (id.includes('framer-motion') || id.includes('phosphor-react') || id.includes('react-hot-toast')) {
            return 'ui-vendor';
          }
          if (id.includes('react-router') || id.includes('react-dom') || id.includes('/react/')) {
            return 'react-vendor';
          }
          return undefined;
        },
      },
    },
  },
});
