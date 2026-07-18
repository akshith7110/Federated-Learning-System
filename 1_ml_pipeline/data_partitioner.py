"""
data_partitioner.py
--------------------
Run this ONCE in Colab (or locally) before FL_Simulation.ipynb.
It slices the Kaggle Credit Card Fraud CSV into 5 Non-IID client shards
and saves them to your Google Drive.

Usage (in Colab cell):
    !python data_partitioner.py \
        --input  "/content/drive/MyDrive/FL_Project/creditcard.csv" \
        --output "/content/drive/MyDrive/FL_Project/client_data/" \
        --num_clients 5
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# CLI arguments
# ─────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Partition credit card fraud data into Non-IID client shards.")
parser.add_argument("--input",       type=str, required=True,  help="Path to creditcard.csv")
parser.add_argument("--output",      type=str, required=True,  help="Output directory for client CSVs")
parser.add_argument("--num_clients", type=int, default=5,      help="Number of simulated bank clients")
parser.add_argument("--val_split",   type=float, default=0.15, help="Fraction held out as global validation set")
parser.add_argument("--seed",        type=int, default=42)
args = parser.parse_args()

np.random.seed(args.seed)
os.makedirs(args.output, exist_ok=True)

# ─────────────────────────────────────────────
# 1. Load & basic preprocessing
# ─────────────────────────────────────────────
print(f"[Partitioner] Loading data from: {args.input}")
df = pd.read_csv(args.input)

# Normalise 'Amount' (only non-anonymised feature beside 'Time')
df["Amount"] = (df["Amount"] - df["Amount"].mean()) / df["Amount"].std()
df = df.drop(columns=["Time"])          # 'Time' adds no signal for fraud detection
df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)  # shuffle

print(f"[Partitioner] Total samples: {len(df):,}  |  Fraud rate: {df['Class'].mean()*100:.3f}%")

# ─────────────────────────────────────────────
# 2. Carve out a GLOBAL validation set (held by server, never sent to clients)
# ─────────────────────────────────────────────
train_df, val_df = train_test_split(df, test_size=args.val_split,
                                     stratify=df["Class"], random_state=args.seed)

val_path = os.path.join(args.output, "global_validation.csv")
val_df.to_csv(val_path, index=False)
print(f"[Partitioner] Global validation set saved → {val_path}  ({len(val_df):,} rows)")

# ─────────────────────────────────────────────
# 3. Non-IID split across clients
#    Strategy: each client gets a DIFFERENT fraud-rate skew
#    (mimics real banks having different transaction profiles)
# ─────────────────────────────────────────────
fraud_df  = train_df[train_df["Class"] == 1].copy()
normal_df = train_df[train_df["Class"] == 0].copy()

# Fraud skew ratios per client (must sum ≈ 1.0)
fraud_skew  = [0.30, 0.25, 0.20, 0.15, 0.10]   # client-1 sees the most fraud
normal_skew = [0.15, 0.20, 0.20, 0.22, 0.23]   # clients share normal transactions

fraud_splits  = []
normal_splits = []
f_start = n_start = 0

for i, (fs, ns) in enumerate(zip(fraud_skew, normal_skew)):
    f_end = f_start + int(len(fraud_df) * fs)
    n_end = n_start + int(len(normal_df) * ns)

    client_fraud  = fraud_df.iloc[f_start:f_end]
    client_normal = normal_df.iloc[n_start:n_end]

    client_df = pd.concat([client_fraud, client_normal]).sample(frac=1, random_state=args.seed)
    out_path  = os.path.join(args.output, f"client_{i+1}_data.csv")
    client_df.to_csv(out_path, index=False)

    print(f"[Partitioner]  client_{i+1}: {len(client_df):,} rows  |  "
          f"fraud={len(client_fraud)}  normal={len(client_normal)}  "
          f"fraud_rate={len(client_fraud)/len(client_df)*100:.2f}%")

    f_start = f_end
    n_start = n_end

print("\n[Partitioner] ✅  All client shards written. Ready for FL_Simulation.ipynb")
