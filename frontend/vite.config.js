import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { VitePWA } from 'vite-plugin-pwa'

export default defineConfig({
  plugins: [
    react(),
    VitePWA({
      registerType: 'autoUpdate',

      devOptions: {
        enabled: true,
        type: "module"
      },
      
      includeAssets: [
        'favicon.ico',
        'apple-touch-icon.png'
      ],

      manifest: {
        name: 'Machine Learning Dashboard',
        short_name: 'MLDashboard',
        description: 'Hotel booking machine learning dashboard',
        theme_color: '#17365d',
        background_color: '#17365d',
        display: 'standalone',
        orientation: 'any',

        icons: [
          {
            src: '/pwa-48x48.png',
            sizes: '48x48',
            type: 'image/png'
          },
          {
            src: '/pwa-256x256.png',
            sizes: '256x256',
            type: 'image/png'
          },
          {
            src: '/pwa-256x256.png',
            sizes: '256x256',
            type: 'image/png',
            purpose: 'any maskable'
          }
        ]
      }
    })
  ]
})