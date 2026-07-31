import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    // FastAPI serves this directory as static files in production, so the
    // build output lives outside src/ where the Python app already looks.
    outDir: 'dist',
  },
  server: {
    // Forward API calls to the local FastAPI dev server so the frontend never
    // needs CORS headers, in dev or in production (same-origin either way).
    proxy: {
      '/api': 'http://127.0.0.1:7860',
      '/health': 'http://127.0.0.1:7860',
    },
  },
})
