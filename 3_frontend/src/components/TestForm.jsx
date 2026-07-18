/**
 * TestForm.jsx
 * Lets users submit a feature vector to the trained federated model
 * and get a real-time prediction from the FastAPI backend.
 *
 * NOTE: The fields below (V1–V28 + Amount) and the preset transactions
 * match the example dataset used for this build — Kaggle's Credit Card
 * Fraud Detection dataset. Swap the schema and presets here to match
 * whatever dataset you train the federated model on.
 */

import React, { useState } from 'react';

const API = 'http://localhost:8000';

// ── Presets from the actual Kaggle dataset ───────────────────
// These are real anonymised transactions (Class=1 fraud, Class=0 normal)
const PRESETS = {
  fraud: {
    label: 'Known Fraud Transaction',
    tag: 'FRAUD SAMPLE',
    tagClass: 'tag-red',
    description: 'Real fraudulent transaction from the Kaggle dataset',
    values: {
      V1:-1.3598071336738, V2:-0.0727811733098497, V3:2.53634673796914,
      V4:1.37815522427443, V5:-0.338320769942518, V6:0.462387777762292,
      V7:0.239598554061257, V8:0.0986979012610507, V9:0.363786969611213,
      V10:0.0907941719789316, V11:-0.551599533260813, V12:-0.617800855762348,
      V13:-0.991389847235408, V14:-0.311169353699879, V15:1.46817697209427,
      V16:-0.470400525259478, V17:0.207971241929242, V18:0.0257905801985591,
      V19:0.403992960255733, V20:0.251412098239705, V21:-0.018306777944153,
      V22:0.277837575558899, V23:-0.110473910188767, V24:0.0669280749146731,
      V25:0.128539358273528, V26:-0.189114843888824, V27:0.133558376740387,
      V28:-0.0210530534538215, amount: 149.62
    }
  },
  normal: {
    label: 'Normal Transaction',
    tag: 'NORMAL SAMPLE',
    tagClass: 'tag-green',
    description: 'Regular non-fraudulent transaction',
    values: {
      V1: 1.19185711131486, V2: 0.26615071205963, V3: 0.16648011335321,
      V4: 0.44815408489851, V5: 0.06001664551437, V6: -0.08236080663350,
      V7: -0.07880298012216, V8: 0.08510165415887, V9: -0.25542682481889,
      V10:-0.16697441255268, V11: 1.61272666484529, V12: 1.06523531137287,
      V13: 0.48909501589608, V14:-0.14377230154032, V15: 0.63558527300949,
      V16: 0.46391704209668, V17:-0.11480182552006, V18:-0.18336127973100,
      V19:-0.14578304334266, V20:-0.06908313964074, V21:-0.22577982855540,
      V22:-0.63867971235186, V23: 0.10128801709015, V24:-0.33984647906966,
      V25: 0.16717100885969, V26: 0.12589539981060, V27:-0.00898309907700,
      V28: 0.01472416648580, amount: 2.69
    }
  }
};

// ── Risk meter component ─────────────────────────────────────
const RiskMeter = ({ probability }) => {
  const pct    = probability * 100;
  const color  = pct < 25 ? 'var(--accent-green)'
               : pct < 50 ? 'var(--accent-blue)'
               : pct < 80 ? 'var(--accent-amber)'
               : 'var(--accent-red)';
  const glow   = pct >= 80 ? 'var(--glow-red)'
               : pct >= 50 ? 'var(--glow-amber)'
               : 'var(--glow-green)';

  return (
    <div style={{ marginTop: 8 }}>
      <div style={{
        display: 'flex', justifyContent: 'space-between',
        fontFamily: 'var(--font-mono)', fontSize: 11,
        color: 'var(--text-muted)', marginBottom: 6
      }}>
        <span>FRAUD PROBABILITY</span>
        <span style={{ color }}>{pct.toFixed(2)}%</span>
      </div>
      <div style={{
        height: 8, background: 'var(--bg-elevated)',
        borderRadius: 4, overflow: 'hidden',
        border: '1px solid var(--border)'
      }}>
        <div style={{
          height: '100%', width: `${pct}%`,
          background: color,
          boxShadow: glow,
          borderRadius: 4,
          transition: 'width 0.6s cubic-bezier(0.34, 1.56, 0.64, 1)'
        }} />
      </div>
    </div>
  );
};

// ── Feature input grid ───────────────────────────────────────
const FeatureGrid = ({ values, onChange }) => {
  const fields = [
    ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`),
    'amount'
  ];

  return (
    <div style={{
      display: 'grid',
      gridTemplateColumns: 'repeat(auto-fill, minmax(130px, 1fr))',
      gap: 8
    }}>
      {fields.map(key => (
        <div key={key}>
          <label style={{
            display: 'block',
            fontFamily: 'var(--font-mono)',
            fontSize: 10,
            color: key === 'amount' ? 'var(--accent-amber)' : 'var(--text-muted)',
            letterSpacing: '0.08em',
            textTransform: 'uppercase',
            marginBottom: 3
          }}>
            {key === 'amount' ? 'Amount ($)' : key}
          </label>
          <input
            type="number"
            step="any"
            value={values[key] ?? 0}
            onChange={e => onChange(key, parseFloat(e.target.value) || 0)}
            style={{
              width: '100%',
              background: 'var(--bg-elevated)',
              border: '1px solid var(--border)',
              borderRadius: 'var(--radius-sm)',
              color: key === 'amount' ? 'var(--accent-amber)' : 'var(--text-primary)',
              fontFamily: 'var(--font-mono)',
              fontSize: 11,
              padding: '5px 8px',
              outline: 'none',
              transition: 'border-color 0.2s'
            }}
            onFocus={e => e.target.style.borderColor = 'var(--border-bright)'}
            onBlur={e => e.target.style.borderColor = 'var(--border)'}
          />
        </div>
      ))}
    </div>
  );
};

// ── Main TestForm Component ──────────────────────────────────
const emptyValues = () =>
  Object.fromEntries([
    ...Array.from({ length: 28 }, (_, i) => [`V${i + 1}`, 0]),
    ['amount', 0]
  ]);

export default function TestForm() {
  const [values, setValues]     = useState(emptyValues());
  const [result, setResult]     = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);
  const [activePreset, setActivePreset] = useState(null);

  const handleChange = (key, val) => {
    setValues(prev => ({ ...prev, [key]: val }));
    setActivePreset(null);
    setResult(null);
  };

  const loadPreset = (presetKey) => {
    setValues(PRESETS[presetKey].values);
    setActivePreset(presetKey);
    setResult(null);
    setError(null);
  };

  const handleSubmit = async () => {
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await fetch(`${API}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(values)
      });

      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }

      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const riskColor = result
    ? result.confidence_label === 'LOW RISK'   ? 'var(--accent-green)'
    : result.confidence_label === 'MEDIUM RISK' ? 'var(--accent-blue)'
    : result.confidence_label === 'HIGH RISK'   ? 'var(--accent-amber)'
    : 'var(--accent-red)'
    : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>

      {/* ── Header ── */}
      <div>
        <h2 style={{
          fontFamily: 'var(--font-mono)', fontSize: 13,
          color: 'var(--text-secondary)', letterSpacing: '0.12em',
          textTransform: 'uppercase', marginBottom: 4
        }}>Transaction Analysis</h2>
        <p style={{ color: 'var(--text-muted)', fontSize: 12 }}>
          Submit a transaction to the federated model for fraud scoring
        </p>
      </div>

      {/* ── Presets ── */}
      <div>
        <p style={{
          fontFamily: 'var(--font-mono)', fontSize: 10,
          color: 'var(--text-muted)', letterSpacing: '0.1em',
          textTransform: 'uppercase', marginBottom: 10
        }}>Load Preset Transaction</p>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          {Object.entries(PRESETS).map(([key, preset]) => (
            <button
              key={key}
              onClick={() => loadPreset(key)}
              style={{
                background: activePreset === key ? 'var(--bg-elevated)' : 'var(--bg-card)',
                border: `1px solid ${activePreset === key ? 'var(--border-bright)' : 'var(--border)'}`,
                borderRadius: 'var(--radius-md)',
                color: 'var(--text-primary)',
                fontFamily: 'var(--font-sans)',
                fontSize: 13,
                padding: '10px 16px',
                cursor: 'pointer',
                transition: 'all 0.2s',
                textAlign: 'left'
              }}
            >
              <span className={`tag ${preset.tagClass}`} style={{ marginRight: 8 }}>{preset.tag}</span>
              <span style={{ color: 'var(--text-secondary)', fontSize: 12 }}>{preset.description}</span>
            </button>
          ))}
          <button
            onClick={() => { setValues(emptyValues()); setActivePreset(null); setResult(null); }}
            style={{
              background: 'transparent',
              border: '1px dashed var(--border)',
              borderRadius: 'var(--radius-md)',
              color: 'var(--text-muted)',
              fontFamily: 'var(--font-mono)',
              fontSize: 11,
              padding: '10px 16px',
              cursor: 'pointer',
              letterSpacing: '0.08em'
            }}
          >
            CLEAR
          </button>
        </div>
      </div>

      {/* ── Feature Grid ── */}
      <div style={{
        background: 'var(--bg-card)',
        border: '1px solid var(--border)',
        borderRadius: 'var(--radius-lg)',
        padding: 20
      }}>
        <p style={{
          fontFamily: 'var(--font-mono)', fontSize: 10,
          color: 'var(--text-muted)', letterSpacing: '0.1em',
          textTransform: 'uppercase', marginBottom: 16
        }}>
          Transaction Features — V1–V28 (PCA anonymised) + Amount
        </p>
        <FeatureGrid values={values} onChange={handleChange} />
      </div>

      {/* ── Submit ── */}
      <button
        onClick={handleSubmit}
        disabled={loading}
        style={{
          background: loading ? 'var(--bg-elevated)' : 'var(--accent-green)',
          color: loading ? 'var(--text-muted)' : '#000',
          border: 'none',
          borderRadius: 'var(--radius-md)',
          fontFamily: 'var(--font-mono)',
          fontSize: 13,
          fontWeight: 600,
          letterSpacing: '0.1em',
          padding: '14px 24px',
          cursor: loading ? 'not-allowed' : 'pointer',
          textTransform: 'uppercase',
          transition: 'all 0.2s',
          boxShadow: loading ? 'none' : 'var(--glow-green)',
          alignSelf: 'flex-start'
        }}
      >
        {loading ? '⟳ ANALYSING...' : '▶ ANALYSE TRANSACTION'}
      </button>

      {/* ── Error ── */}
      {error && (
        <div style={{
          background: 'rgba(255,61,87,0.08)',
          border: '1px solid var(--accent-red)',
          borderRadius: 'var(--radius-md)',
          padding: '12px 16px',
          fontFamily: 'var(--font-mono)', fontSize: 12,
          color: 'var(--accent-red)'
        }}>⚠ {error}</div>
      )}

      {/* ── Result ── */}
      {result && (
        <div
          className="animate-in"
          style={{
            background: 'var(--bg-card)',
            border: `1px solid ${riskColor}`,
            borderRadius: 'var(--radius-lg)',
            padding: 24,
            boxShadow: result.is_fraud ? 'var(--glow-red)' : 'var(--glow-green)'
          }}
        >
          {/* Verdict */}
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 20 }}>
            <div>
              <p style={{
                fontFamily: 'var(--font-mono)', fontSize: 10,
                color: 'var(--text-muted)', letterSpacing: '0.1em',
                textTransform: 'uppercase', marginBottom: 4
              }}>MODEL VERDICT</p>
              <p style={{
                fontFamily: 'var(--font-mono)', fontSize: 26,
                fontWeight: 700, color: riskColor
              }}>
                {result.confidence_label}
              </p>
            </div>
            <div style={{ textAlign: 'right' }}>
              <p style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)' }}>
                PROCESSED IN
              </p>
              <p style={{ fontFamily: 'var(--font-mono)', fontSize: 18, color: 'var(--text-secondary)' }}>
                {result.processing_ms}ms
              </p>
            </div>
          </div>

          {/* Risk meter */}
          <RiskMeter probability={result.fraud_probability} />

          {/* Details */}
          <div style={{
            display: 'grid', gridTemplateColumns: '1fr 1fr',
            gap: 12, marginTop: 20
          }}>
            {[
              { label: 'Raw Probability', value: (result.fraud_probability * 100).toFixed(4) + '%', color: riskColor },
              { label: 'Binary Verdict', value: result.is_fraud ? '⚠ FRAUD DETECTED' : '✓ LEGITIMATE', color: result.is_fraud ? 'var(--accent-red)' : 'var(--accent-green)' },
            ].map(item => (
              <div key={item.label} style={{
                background: 'var(--bg-elevated)',
                borderRadius: 'var(--radius-sm)',
                padding: '10px 14px'
              }}>
                <p style={{ fontFamily: 'var(--font-mono)', fontSize: 10, color: 'var(--text-muted)', marginBottom: 4 }}>
                  {item.label}
                </p>
                <p style={{ fontFamily: 'var(--font-mono)', fontSize: 14, color: item.color, fontWeight: 600 }}>
                  {item.value}
                </p>
              </div>
            ))}
          </div>

          <p style={{
            marginTop: 16, fontFamily: 'var(--font-mono)', fontSize: 10,
            color: 'var(--text-muted)', borderTop: '1px solid var(--border)',
            paddingTop: 12
          }}>
            ⚡ Inference served by master_model.h5 — trained via Federated Averaging across 5 bank nodes.
            Raw transaction data never left client devices during training.
          </p>
        </div>
      )}
    </div>
  );
}