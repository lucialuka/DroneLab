import path from 'node:path'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { version } from './package.json'

// GitHub Pages serves this project at /DroneLab/. Desktop and Railway builds stay at /.
const pagesBase = process.env.DRONELAB_PAGES_BASE || '/'

export default defineConfig({
  base: pagesBase,
  define: { __DRONELAB_VERSION__: JSON.stringify(version) },
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: [
      { find: '@', replacement: path.resolve(__dirname, './src') },
      { find: /^three-core$/, replacement: path.resolve(__dirname, './node_modules/three/build/three.module.js') },
      { find: /^three$/, replacement: path.resolve(__dirname, './src/shims/three-compat.js') },
    ],
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8420',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://127.0.0.1:8420',
        ws: true,
        changeOrigin: true,
      },
    },
  },
})
