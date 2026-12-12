import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'
export default defineConfig({
  base: './',
  plugins: [tailwindcss()],
  worker: { format: 'es' },
  build: { sourcemap: false },
})
