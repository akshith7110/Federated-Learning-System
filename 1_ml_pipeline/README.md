# 1_ml_pipeline — Google Colab Phase

This folder contains everything that runs **on Google Colab (GPU)**. Nothing here touches your local machine.

---

## Prerequisites

1. Download `creditcard.csv` from [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Upload it to Google Drive at the path: `MyDrive/FL_Project/creditcard.csv`
3. Upload both files from this folder to the same Drive location:
   - `data_partitioner.py` → `MyDrive/FL_Project/data_partitioner.py`
   - `FL_Simulation.ipynb` → open directly in Colab

---

## Step-by-Step Execution

### Step 1 — Open the Notebook
Go to [colab.research.google.com](https://colab.research.google.com), click **File → Open Notebook → Google Drive** and select `FL_Simulation.ipynb`.

### Step 2 — Enable GPU
`Runtime → Change runtime type → T4 GPU → Save`

### Step 3 — Run All Cells in Order

| Cell | What it does |
|------|-------------|
| Cell 1 | Mounts your Google Drive |
| Cell 2 | Installs TensorFlow, Pandas, scikit-learn |
| Cell 3 | Runs `data_partitioner.py` — splits the CSV into 5 Non-IID client shards |
| Cell 4 | Defines the neural network architecture |
| Cell 5 | Defines data-loading helpers |
| Cell 6 | Defines the client local training function |
| Cell 7 | Defines FedAvg aggregation + evaluation |
| Cell 8 | **Main FL loop** — 20 rounds × 5 clients |
| Cell 9 | Plots AUC / F1 / Precision / Recall per round |
| Cell 10 | Exports `master_model.h5` + `training_history.json` to Drive |

### Step 4 — Download Outputs
After Cell 10 completes, download from `MyDrive/FL_Project/`:
- `master_model.h5`
- `training_history.json`

Place both files in `2_backend/models/`.

---

## Expected Runtime
~15–25 minutes on a T4 GPU for 20 FL rounds with 5 clients.

## Expected Output Metrics
| Metric | Typical range |
|--------|--------------|
| ROC-AUC | 0.96 – 0.99 |
| Recall (fraud) | 0.80 – 0.92 |
| Precision | 0.75 – 0.90 |
| F1 Score | 0.82 – 0.91 |

---

## Architecture Note — Why Sequential FL?
The notebook runs FL **sequentially** (one client at a time) rather than truly in parallel. This is intentional for a laptop demo — it produces identical mathematical results to parallel FL (the FedAvg formula is the same) while requiring zero distributed infrastructure.
