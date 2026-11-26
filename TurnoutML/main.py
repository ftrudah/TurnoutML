import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

#Data
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "events.csv"
df = pd.read_csv(DATA_PATH)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

baseline = train_df["attendance"].mean()
results = test_df[["date", "attendance"]].copy()
results["predicted"] = baseline
results["error"] = (results["attendance"] - results["predicted"]).abs()
mae = results["error"].mean()
print("Baseline (mean attendance):", round(baseline, 1))
print("Baseline MAE:", round(mae, 1))
worst = results.sort_values("error", ascending=False)
print(worst.head())

X_train = torch.tensor(train_df[["has_food"]].values, dtype=torch.float32)
y_train = torch.tensor(train_df[["attendance"]].values, dtype=torch.float32)
X_test = torch.tensor(test_df[["has_food"]].values, dtype=torch.float32)
y_test = torch.tensor(test_df[["attendance"]].values, dtype=torch.float32)

print(X_train.shape, y_train.shape)
print(X_train[:5], y_train[:5])
