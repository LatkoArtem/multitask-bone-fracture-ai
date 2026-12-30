export default {
  base: '/multitask-bone-fracture-ai/',
  build: { target: 'es2022', assetsInlineLimit: 0, chunkSizeWarningLimit: 700 },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  preview: { port: 4172, strictPort: true },
}
