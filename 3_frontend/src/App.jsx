/**
 * App.jsx
 * Root layout for the Federated Learning Dashboard.
 * Two panels: FL Training History (Dashboard) + Transaction Tester (TestForm)
 */

import React, { useState, useEffect } from 'react';
import Dashboard from './components/Dashboard';
import TestForm  from './components/TestForm';

const API = 'http://localhost:8000';

// ── System status bar ────────────────────────────────────────
function StatusBar({ health }) {
  if (!health) return (
    <div style={{
      background: 'var(--bg-panel)',
      borderBottom: '1px solid var(--border)',
      padding: '8px 32px',
      display: 'flex', alignItems: 'center', gap: 8,
      fontFamily: 'var(--font-mono)', fontSize: 11,
      color: 'var(--text-muted)'
    }}>
      <span style={{ animation: 'pulse-glow 1s ease infinite', color: 'var(--accent-amber)' }}>●</span>
      Connecting to backend...
    </div>
  );

  return (
    <div style={{
      background: 'var(--bg-panel)',
      borderBottom: '1px solid var(--border)',
      padding: '8px 32px',
      display: 'flex', alignItems: 'center', gap: 24,
      fontFamily: 'var(--font-mono)', fontSize: 11,
      color: 'var(--text-muted)',
      overflowX: 'auto'
    }}>
      <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
        <span style={{ color: 'var(--accent-green)', animation: 'pulse-glow 2s ease-in-out infinite' }}>●</span>
        <span style={{ color: 'var(--accent-green)' }}>BACKEND ONLINE</span>
      </span>
      <span>MODEL: <span style={{ color: 'var(--text-primary)' }}>master_model.h5</span></span>
      <span>FL ROUNDS: <span style={{ color: 'var(--accent-blue)' }}>{health.fl_rounds}</span></span>
      {health.best_auc && (
        <span>BEST AUC: <span style={{ color: 'var(--accent-green)' }}>{(health.best_auc * 100).toFixed(2)}%</span></span>
      )}
      <span>TF: <span style={{ color: 'var(--text-secondary)' }}>{health.tf_version}</span></span>
    </div>
  );
}

// ── Tab button ───────────────────────────────────────────────
function TabButton({ label, sublabel, icon, active, onClick }) {
  return (
    <button
      onClick={onClick}
      style={{
        background: active ? 'var(--bg-elevated)' : 'transparent',
        border: 'none',
        borderBottom: `2px solid ${active ? 'var(--accent-green)' : 'transparent'}`,
        color: active ? 'var(--text-primary)' : 'var(--text-muted)',
        fontFamily: 'var(--font-sans)',
        fontSize: 14,
        padding: '14px 24px',
        cursor: 'pointer',
        transition: 'all 0.2s',
        display: 'flex', alignItems: 'center', gap: 10,
        whiteSpace: 'nowrap'
      }}
    >
      <span style={{ fontSize: 16 }}>{icon}</span>
      <span>
        <span style={{ display: 'block', fontWeight: active ? 500 : 400 }}>{label}</span>
        <span style={{ display: 'block', fontSize: 10, fontFamily: 'var(--font-mono)', opacity: 0.6 }}>{sublabel}</span>
      </span>
    </button>
  );
}

// ── Main App ─────────────────────────────────────────────────
export default function App() {
  const [tab, setTab]       = useState('dashboard');
  const [health, setHealth] = useState(null);

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res  = await fetch(`${API}/health`);
        const data = await res.json();
        setHealth(data);
      } catch {
        setHealth(null);
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>

      {/* ── Top Header ── */}
      <header style={{
        background: 'var(--bg-panel)',
        borderBottom: '1px solid var(--border)',
        padding: '0 32px',
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        minHeight: 64
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
          {/* Logo mark */}
          <div style={{
            width: 36, height: 36,
            background: 'linear-gradient(135deg, var(--accent-green), var(--accent-blue))',
            borderRadius: 8,
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            fontSize: 16, fontWeight: 700, color: '#000',
            fontFamily: 'var(--font-mono)',
            boxShadow: 'var(--glow-green)',
            flexShrink: 0
          }}>FL</div>

          <div>
            <h1 style={{
              fontFamily: 'var(--font-mono)',
              fontSize: 14, fontWeight: 600,
              color: 'var(--text-primary)',
              letterSpacing: '0.05em'
            }}>
              Federated Learning System
            </h1>
            <p style={{
              fontFamily: 'var(--font-mono)',
              fontSize: 10, color: 'var(--text-muted)',
              letterSpacing: '0.08em'
            }}>
              PRIVACY-PRESERVING DISTRIBUTED TRAINING · 5 CLIENT NODES · FEDAVG
            </p>
          </div>
        </div>

        {/* Architecture badges */}
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
          <span className="tag tag-green">Privacy-Preserving</span>
          <span className="tag tag-blue">TensorFlow</span>
          <span className="tag tag-purple">FastAPI</span>
          <span className="tag tag-amber">React</span>
        </div>
      </header>

      {/* ── Status Bar ── */}
      <StatusBar health={health} />

      {/* ── Tab Bar ── */}
      <nav style={{
        background: 'var(--bg-panel)',
        borderBottom: '1px solid var(--border)',
        padding: '0 32px',
        display: 'flex', gap: 4
      }}>
        <TabButton
          icon="📊"
          label="Training Dashboard"
          sublabel="FL METRICS · ROUND HISTORY"
          active={tab === 'dashboard'}
          onClick={() => setTab('dashboard')}
        />
        <TabButton
          icon="🔬"
          label="Inference Tester"
          sublabel="LIVE INFERENCE · MODEL SCORING"
          active={tab === 'test'}
          onClick={() => setTab('test')}
        />
      </nav>

      {/* ── Main Content ── */}
      <main style={{
        flex: 1,
        padding: '32px',
        maxWidth: 1200,
        width: '100%',
        margin: '0 auto',
        alignSelf: 'stretch'
      }}>
        {tab === 'dashboard' && <Dashboard />}
        {tab === 'test'      && <TestForm />}
      </main>

      {/* ── Footer ── */}
      <footer style={{
        background: 'var(--bg-panel)',
        borderTop: '1px solid var(--border)',
        padding: '12px 32px',
        display: 'flex', justifyContent: 'space-between', alignItems: 'center',
        flexWrap: 'wrap', gap: 8
      }}>
        <p style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>
          Federated Learning Demo · Example domain: Credit Card Fraud Detection (Kaggle)
        </p>
        <p style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>
          Raw data never left client nodes ·{' '}
          <span style={{ color: 'var(--accent-green)' }}>Privacy-Preserving ML</span>
        </p>
      </footer>
    </div>
  );
}