import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/jetbrains-mono';
import '@fontsource-variable/newsreader';
import '@fontsource-variable/plus-jakarta-sans';
import './index.css';
import App from './App';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
);

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => {
    navigator.serviceWorker
      .register('/sw.js?v=2', { updateViaCache: 'none' })
      .then((reg) => {
        // Trigger background update check so existing installs pick up Web Push immediately
        reg.update().catch(() => {});
      })
      .catch(() => {});
  });
}
