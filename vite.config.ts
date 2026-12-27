import fs from 'node:fs';
import path from 'node:path';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

function servePublicOrtMjsPlugin(): Plugin {
  return {
    name: 'serve-public-ort-mjs',
    configureServer(server) {
      server.middlewares.use('/ort', (req, res, next) => {
        const cleanUrl = (req.url ?? '').split('?')[0].replace(/^\/+/, '');
        if (!cleanUrl.includes('..') && cleanUrl.endsWith('.mjs')) {
          const filePath = path.resolve(process.cwd(), 'public/ort', cleanUrl);
          if (fs.existsSync(filePath)) {
            res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
            fs.createReadStream(filePath).pipe(res);
            return;
          }
        }
        next();
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), servePublicOrtMjsPlugin()],
  server: {
    port: 3000,
    host: '0.0.0.0',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@lofcz/deepfilternet-web'],
  },
});
