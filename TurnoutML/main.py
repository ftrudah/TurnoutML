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

torch.manual_seed(42)
model = nn.Linear(1, 1)

print(model)
print("Weight (food effect):", model.weight.item())
print("Bias (no-food attendance):", model.bias.item())

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)


for epoch in range(1000):
    predictions = (X_train)
    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: loss = {loss.item():.1f}")

print("Learned weight (food effect):", round(model.weight.item(), 1))
print("Learned bias (no-food attendance):", round(model.bias.item(), 1))
