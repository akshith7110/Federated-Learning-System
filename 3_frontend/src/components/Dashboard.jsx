/**
 * Dashboard.jsx
 * Shows the FL training history: AUC, F1, Precision, Recall per round.
 * Data is fetched from GET /training-history on the FastAPI backend.
 */

import React, { useEffect, useState } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, ReferenceLine
} from 'recharts';

const API = 'http://localhost:8000';

// ── Custom tooltip ──────────────────────────────────────────
const CustomTooltip = ({ active, payload, label }) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{
      background: 'var(--bg-elevated)',
      border: '1px solid var(--border-bright)',
      borderRadius: 'var(--radius-md)',
      padding: '10px 14px',
      fontFamily: 'var(--font-mono)',
      fontSize: 12
    }}>
      <p style={{ color: 'var(--text-secondary)', marginBottom: 6 }}>Round {label}</p>
      {payload.map(p => (
        <p key={p.name} style={{ color: p.color }}>
          {p.name.toUpperCase()}: <strong>{(p.value * 100).toFixed(2)}%</strong>
        </p>
      ))}
    </div>
  );
};

// ── Metric card ─────────────────────────────────────────────
const MetricCard = ({ label, value, accent, description }) => (
  <div style={{
    background: 'var(--bg-card)',
    border: `1px solid var(--border)`,
    borderTop: `2px solid ${accent}`,
    borderRadius: 'var(--radius-md)',
    padding: '16px 20px',
    flex: 1,
    minWidth: 130
  }}>
    <p style={{
      fontFamily: 'var(--font-mono)',
      fontSize: 10,
      color: 'var(--text-muted)',
      letterSpacing: '0.1em',
      textTransform: 'uppercase',
      marginBottom: 6
    }}>{label}</p>
    <p style={{
      fontFamily: 'var(--font-mono)',
      fontSize: 28,
      fontWeight: 600,
      color: accent,
      lineHeight: 1
    }}>
      {value !== null ? `${(value * 100).toFixed(2)}%` : '—'}
    </p>
    <p style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>{description}</p>
  </div>
);

// ── Client status badges ─────────────────────────────────────
const ClientBadges = ({ lastRound }) => {
  const clients = [1, 2, 3, 4, 5];
  const participating = lastRound?.n_clients ?? 5;

  return (
    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
      {clients.map(id => {
        const active = id <= participating;
        return (
          <div key={id} style={{
            display: 'flex', alignItems: 'center', gap: 6,
            background: 'var(--bg-elevated)',
            border: `1px solid ${active ? 'var(--accent-green)' : 'var(--border)'}`,
            borderRadius: 'var(--radius-sm)',
            padding: '4px 10px',
            fontFamily: 'var(--font-mono)',
            fontSize: 11,
            color: active ? 'var(--accent-green)' : 'var(--text-muted)',
            transition: 'all 0.3s ease'
          }}>
            <span style={{
              width: 6, height: 6,
              borderRadius: '50%',
              background: active ? 'var(--accent-green)' : 'var(--text-muted)',
              boxShadow: active ? 'var(--glow-green)' : 'none',
              animation: active ? 'pulse-glow 2s ease-in-out infinite' : 'none'
            }} />
            NODE_{id.toString().padStart(2, '0')}
          </div>
        );
      })}
    </div>
  );
};

// ── Main Dashboard Component ─────────────────────────────────
export default function Dashboard() {
  const [rounds, setRounds]       = useState([]);
  const [loading, setLoading]     = useState(true);
  const [error, setError]         = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [histRes, infoRes] = await Promise.all([
          fetch(`${API}/training-history`),
          fetch(`${API}/model-info`)
        ]);

        const histData = await histRes.json();
        const infoData = await infoRes.json();

        setRounds(histData.rounds || []);
        setModelInfo(infoData);
      } catch (e) {
        setError('Could not connect to backend. Is FastAPI running on port 8000?');
      } finally {
        setLoading(false);
      }
    };

    fetchData();
    const interval = setInterval(fetchData, 30000); // refresh every 30s
    return () => clearInterval(interval);
  }, []);

  const lastRound = rounds[rounds.length - 1];
  const bestAUC   = rounds.length ? Math.max(...rounds.map(r => r.auc)) : null;

  if (loading) return (
    <div style={{ padding: 40, fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>
      <span style={{ animation: 'pulse-glow 1s ease infinite' }}>⟳ Loading FL metrics...</span>
    </div>
  );

  if (error) return (
    <div style={{
      padding: 20, background: 'rgba(255,61,87,0.08)',
      border: '1px solid var(--accent-red)',
      borderRadius: 'var(--radius-md)',
      fontFamily: 'var(--font-mono)', fontSize: 12,
      color: 'var(--accent-red)'
    }}>⚠ {error}</div>
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>

      {/* ── Header ── */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 12 }}>
        <div>
          <h2 style={{
            fontFamily: 'var(--font-mono)',
            fontSize: 13,
            color: 'var(--text-secondary)',
            letterSpacing: '0.12em',
            textTransform: 'uppercase',
            marginBottom: 4
          }}>
            Federated Training History
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: 12 }}>
            {rounds.length} rounds completed · FedAvg algorithm · 5 simulated client nodes
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span className="tag tag-green">LIVE</span>
          <span className="tag tag-blue">FEDAVG</span>
          <span className="tag tag-purple">TF 2.x</span>
        </div>
      </div>

      {/* ── Metric Cards ── */}
      {lastRound && (
        <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
          <MetricCard
            label="Best AUC"
            value={bestAUC}
            accent="var(--accent-green)"
            description="Peak global model"
          />
          <MetricCard
            label="Final AUC"
            value={lastRound.auc}
            accent="var(--accent-blue)"
            description={`Round ${lastRound.round}`}
          />
          <MetricCard
            label="Recall"
            value={lastRound.recall}
            accent="var(--accent-amber)"
            description="Positive class detection rate"
          />
          <MetricCard
            label="F1 Score"
            value={lastRound.f1}
            accent="var(--accent-purple)"
            description="Harmonic mean"
          />
        </div>
      )}

      {/* ── Client Status ── */}
      <div>
        <p style={{
          fontFamily: 'var(--font-mono)', fontSize: 10,
          color: 'var(--text-muted)', letterSpacing: '0.1em',
          textTransform: 'uppercase', marginBottom: 10
        }}>Participating Nodes — Last Round</p>
        <ClientBadges lastRound={lastRound} />
      </div>

      {/* ── Training Chart ── */}
      {rounds.length > 0 ? (
        <div style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: 'var(--radius-lg)',
          padding: '24px 16px 16px'
        }}>
          <p style={{
            fontFamily: 'var(--font-mono)', fontSize: 10,
            color: 'var(--text-muted)', letterSpacing: '0.1em',
            textTransform: 'uppercase', marginBottom: 20, paddingLeft: 8
          }}>Global Model Performance Per FL Round</p>

          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={rounds} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis
                dataKey="round"
                tick={{ fill: 'var(--text-muted)', fontSize: 11, fontFamily: 'var(--font-mono)' }}
                label={{ value: 'FL Round', position: 'insideBottom', offset: -2, fill: 'var(--text-muted)', fontSize: 11 }}
              />
              <YAxis
                domain={[0.7, 1.0]}
                tick={{ fill: 'var(--text-muted)', fontSize: 11, fontFamily: 'var(--font-mono)' }}
                tickFormatter={v => `${(v * 100).toFixed(0)}%`}
              />
              <Tooltip content={<CustomTooltip />} />
              <Legend
                wrapperStyle={{ fontFamily: 'var(--font-mono)', fontSize: 11, paddingTop: 12 }}
              />
              <ReferenceLine y={0.95} stroke="var(--border-bright)" strokeDasharray="4 4" />
              <Line type="monotone" dataKey="auc"       stroke="var(--accent-green)"  strokeWidth={2} dot={{ r: 3 }} name="auc" />
              <Line type="monotone" dataKey="f1"        stroke="var(--accent-purple)" strokeWidth={2} dot={{ r: 3 }} name="f1" />
              <Line type="monotone" dataKey="recall"    stroke="var(--accent-amber)"  strokeWidth={2} dot={{ r: 3 }} name="recall" />
              <Line type="monotone" dataKey="precision" stroke="var(--accent-blue)"   strokeWidth={2} dot={{ r: 3 }} name="precision" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div style={{
          background: 'var(--bg-card)', border: '1px solid var(--border)',
          borderRadius: 'var(--radius-lg)', padding: 32,
          textAlign: 'center', color: 'var(--text-muted)',
          fontFamily: 'var(--font-mono)', fontSize: 12
        }}>
          No training history found.<br />
          Place <strong style={{ color: 'var(--accent-amber)' }}>training_history.json</strong> in <code>2_backend/models/</code>
        </div>
      )}

      {/* ── Model Info ── */}
      {modelInfo && (
        <div style={{
          background: 'var(--bg-card)', border: '1px solid var(--border)',
          borderRadius: 'var(--radius-md)', padding: '16px 20px',
          fontFamily: 'var(--font-mono)', fontSize: 11,
          color: 'var(--text-muted)', lineHeight: 1.8
        }}>
          <p style={{ color: 'var(--text-secondary)', marginBottom: 8, fontSize: 10, letterSpacing: '0.1em', textTransform: 'uppercase' }}>
            Model Metadata
          </p>
          <p>Architecture: <span style={{ color: 'var(--text-primary)' }}>{modelInfo.architecture}</span></p>
          <p>Training: <span style={{ color: 'var(--accent-green)' }}>{modelInfo.training_type} · {modelInfo.num_clients} clients · {modelInfo.fl_rounds} rounds</span></p>
          <p style={{ color: 'var(--accent-amber)', marginTop: 6, fontSize: 10 }}>
            ⚡ {modelInfo.note}
          </p>
        </div>
      )}
    </div>
  );
}