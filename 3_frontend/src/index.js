import React from 'react';
import ReactDOM from 'react-dom/client';
import './index.css';
import App from './App';

// ── Dismiss the pre-React splash screen ─────────────────────
// index.html renders a pure-CSS splash so there's no white flash
// while the JS bundle loads. Once React is ready, we fade it out.
function dismissSplash() {
  const splash = document.getElementById('splash');
  if (!splash) return;

  // Update status text just before fade
  const statusEl = splash.querySelector('.splash-status');
  if (statusEl) statusEl.textContent = 'Ready';

  // Short delay so "Ready" is readable for a moment
  setTimeout(() => {
    splash.classList.add('hidden');
    // Remove from DOM after the CSS transition completes (0.4s)
    setTimeout(() => splash.remove(), 450);
  }, 300);
}

// ── Mount React app ─────────────────────────────────────────
const root = ReactDOM.createRoot(document.getElementById('root'));

root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

// Dismiss splash after first render
dismissSplash();
