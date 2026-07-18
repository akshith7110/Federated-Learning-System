# Federated Learning System

A full-stack, privacy-preserving machine learning system that trains a neural network across multiple distributed client nodes **without any raw data ever leaving the clients.** Built as a working demonstration of the Federated Averaging (FedAvg) algorithm.

> **Example domain used:** Credit Card Fraud Detection (Kaggle dataset) — the architecture is dataset-agnostic and can be applied to any supervised learning problem where data privacy is a constraint (healthcare, finance, enterprise security, etc.)

---

## The Core Idea

In traditional ML, you collect all your data in one place and train a model on it. This is a problem when the data is sensitive — hospitals can't share patient records, banks can't share transaction logs.

**Federated Learning solves this.** Instead of moving data to the model, you move the model to the data:

```
Central Server
      │
      │  sends initial model weights
      ▼
┌─────────────────────────────────────────┐
│  Node 1   Node 2   Node 3   Node 4   Node 5  │
│  trains   trains   trains   trains   trains   │
│  locally  locally  locally  locally  locally  │
└─────────────────────────────────────────┘
      │
      │  sends back weight updates only (not raw data)
      ▼
Central Server
      │
      │  averages all weights via FedAvg
      ▼
  Improved Global Model
      │
      │  broadcasts back to all nodes
      ▼
   Next Round...
```

After N rounds, the global model has learned from all clients' data — **without ever seeing it.**

---

## Architecture

The project is split into three layers:

```
Federated-Learning-System/
│
├── 1_ml_pipeline/          # Runs on Google Colab (GPU)
│   ├── FL_Simulation.ipynb # Main training loop — 20 FL rounds × 5 clients
│   ├── data_partitioner.py # Splits dataset into Non-IID client shards
│   └── README.md
│
├── 2_backend/              # Runs locally — FastAPI
│   ├── main.py             # REST API + WebSocket server
│   ├── requirements.txt
│   └── models/
│       ├── master_model.h5          # Trained model (from Colab)
│       └── training_history.json    # Per-round metrics (from Colab)
│
└── 3_frontend/             # Runs locally — React
    └── src/
        ├── App.jsx
        └── components/
            ├── Dashboard.jsx   # FL training history chart
            └── TestForm.jsx    # Live inference tester
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| ML Training | TensorFlow 2.x | Neural network + FedAvg implementation |
| Data Processing | Pandas, NumPy, scikit-learn | Non-IID data partitioning |
| Training Environment | Google Colab (T4 GPU) | GPU-accelerated FL simulation |
| Backend API | FastAPI + Uvicorn | Serves model inference via REST |
| Frontend | React + Recharts | Live dashboard + inference UI |
| Communication | WebSocket | Real-time streaming demo mode |

---

## How It Works — FedAvg

The core aggregation algorithm implemented from scratch (no FL libraries):

$$w_{t+1} = \sum_{k=1}^{K} \frac{n_k}{n} \cdot w_{t+1}^k$$

Where:
- $w$ = model weights (matrices, not raw data)
- $K$ = number of participating clients
- $n_k$ = number of data points on client $k$
- $n$ = total data points across all clients

Each client's contribution is weighted proportionally to how much data it holds. A client with more data has more influence on the global model.

---

## Key Features

- **FedAvg implemented from scratch** — no TensorFlow Federated or similar libraries; the weight extraction, averaging, and broadcasting logic is written manually
- **Non-IID data simulation** — each client shard has a different class distribution, mimicking real-world scenarios where different institutions have different data profiles
- **Fault tolerance** — the server waits for a minimum number of clients before aggregating; randomly drops clients in later rounds to simulate network failures
- **Live inference** — FastAPI backend serves the trained model with sub-10ms response times
- **Real-time dashboard** — React frontend plots AUC, F1, Precision, and Recall improving across rounds
- **WebSocket stream** — optional live demo mode that simulates incoming predictions in real time

---

## Running Locally

### Prerequisites
- Python 3.12+
- Node.js 18+
- Trained model files in `2_backend/models/` (see Colab instructions below)

### Terminal 1 — Backend
```bash
cd 2_backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### Terminal 2 — Frontend
```bash
cd 3_frontend
npm install
npm start
```

App runs at `http://localhost:3000` · API at `http://localhost:8000`

> **Windows users:** use `py -m pip` and `py -m uvicorn` instead of `pip` and `uvicorn`

---

## Training the Model (Google Colab)

1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Upload it to `MyDrive/FL_Project/` in Google Drive along with `data_partitioner.py`
3. Open `FL_Simulation.ipynb` in Colab → set runtime to **T4 GPU**
4. Run all cells (~20 minutes)
5. Download `master_model.h5` and `training_history.json` from Drive
6. Place both in `2_backend/models/`

See `1_ml_pipeline/README.md` for detailed instructions.

### Expected Training Results

| Metric | Typical Range |
|--------|--------------|
| ROC-AUC | 0.96 – 0.99 |
| Recall | 0.80 – 0.92 |
| Precision | 0.75 – 0.90 |
| F1 Score | 0.82 – 0.91 |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Server status + model info |
| POST | `/predict` | Run inference on a feature vector |
| GET | `/training-history` | Per-round FL metrics |
| GET | `/model-info` | Model architecture metadata |
| WS | `/ws/live-demo` | WebSocket stream of simulated predictions |

---

## Privacy Guarantee

The central server in this system **only ever receives arrays of floating point numbers** (model weight matrices). It never receives, stores, or processes raw input data. All training happens locally on each client node before weight updates are transmitted.
