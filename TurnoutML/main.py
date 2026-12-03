import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def train_model(model, X, y, epochs=1000, lr=0.1):
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        predictions = model(X)
        loss = loss_fn(predictions, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 200 == 0:
            print(f"Epoch {epoch}: loss = {loss.item():.1f}")

    return loss.item()

def evaluate_mae(model, X, y):
    with torch.no_grad():
        predictions = model(X)
    return (predictions - y).abs().mean().item()


#Data
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "events.csv"
df = pd.read_csv(DATA_PATH)
df["day"] = pd.to_datetime(df["date"]).dt.day_name()

print(df[["date", "day"]].head(3))
print(df["day"].value_counts())

day_dummies = pd.get_dummies(df["day"], dtype=int)
day_dummies = day_dummies.drop(columns="Monday")
df = pd.concat([df, day_dummies], axis=1)

print(df[["date", "day", "Tuesday", "Wednesday", "Friday"]].head(3))

start = pd.to_datetime(df["start_time"], format="%H:%M")
df["hour"] = start.dt.hour + start.dt.minute / 60

print(df[["start_time", "hour"]].head(3))
print(df["hour"].value_counts().sort_index())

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
    predictions = model(X_train)
    loss = loss_fn(predictions, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: loss = {loss.item():.1f}")

#print("Learned weight (food effect):", round(model.weight.item(), 1))
#print("Learned bias (no-food attendance):", round(model.bias.item(), 1))

with torch.no_grad():
    test_predictions = model(X_test)

test_mae = (test_predictions - y_test).abs().mean().item()

print("Baseline MAE:", round(mae, 1))
print("Food-only MAE:", round(test_mae, 1))
print("Improvement:", round(mae-test_mae, 1), "people")

with torch.no_grad():
    no_food = model(torch.tensor([[0.0]])).item()
    with_food = model(torch.tensor([[1.0]])).item()

print("Predicted without food:", round(no_food, 1))
print("Predicted with food:", round(with_food, 1))
print("Food effect:", round(with_food - no_food, 1))
#Results so far (test MAE): baseline 9.3 | food only 8.1

features = ["has_food", "joint_event"]

X_train = torch.tensor(train_df[features].values, dtype=torch.float32)
X_test = torch.tensor(test_df[features].values, dtype=torch.float32)

print(X_train.shape, X_test.shape)
print(X_train[:5])

torch.manual_seed(42)
model_2 = nn.Linear(2, 1)

final_loss = train_model(model_2, X_train, y_train)
train_mae_2 = evaluate_mae(model_2, X_train, y_train)
test_mae_2 = evaluate_mae(model_2, X_test, y_test)

print("Final training loss:", round(final_loss, 1))
print("Train MAE:", round(train_mae_2, 1))
print("Test MAE:", round(test_mae_2, 1))

print("Food weight:", round(model_2.weight[0, 0].item(), 1))
print("Joint weight:", round(model_2.weight[0, 1].item(), 1))
print("Bias (no food, not joint):", round(model_2.bias.item(), 1))

# Results (test MAE): baseline 9.3 | food 8.1 | food+joint 8.7 (unlucky test split, see train MAE)

combos = torch.tensor([[0.0, 0.0],
                       [1.0, 0.0],
                       [0.0, 1.0],
                       [1.0, 1.0]])

with torch.no_grad():
    for i in range(4):
        combo_preds = model_2(combos)

print("[food, joint] -> model prediction")
for i in range(4):
    print(combos[i].tolist(), "->", round(combo_preds[i].item(), 1))

print(train_df.groupby(features) ["attendance"].mean().round(1))

#Step 4: + day of week

features = ["has_food", "joint_event",
             "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

X_train = torch.tensor(train_df[features].values, dtype=torch.float32)
X_test = torch.tensor(test_df[features].values, dtype=torch.float32)
print(X_train.shape)

torch.manual_seed(42)
model_3 = nn.Linear(len(features), 1)

final_loss = train_model(model_3, X_train, y_train, epochs=3000)
train_mae_3 = evaluate_mae(model_3, X_train, y_train)
test_mae_3 = evaluate_mae(model_3, X_test, y_test)

print("Final training loss:", round(final_loss, 1))
print("Train MAE:", round(train_mae_3, 1))
print("Test MAE:", round(test_mae_3, 1))

for i in range(len(features)):
    print(features[i], round(model_3.weight[0, i].item(), 1))
print("Bias (Monday, no food, not joint):", round(model_3.bias.item(), 1))

answer_key = {"Tuesday": 3, "Wednesday": 5, "Thursday": 4,
              "Friday": -4, "Saturday": -8, "Sunday": -6}

for i in range(2, len(features)):
    day = features[i]
    learned = model_3.weight[0, i].item()
    gap = learned - answer_key[day]
    print(day, "learned:", round(learned, 1), "key:", answer_key[day], "gap:", 
          round(gap, 1))

start_hour = train_df["start_time"].str[:2].astype(int)
print(start_hour.groupby(train_df["day"]).mean().round(1))

# Test MAE: baseline 9.3 | food 8.1 | +joint 8.7 | +day 6.4  (weekend weights confounded with midday start times)



# Step 5: + start time:

features = ["has_food", "joint_event",
            "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
            "hour"]

X_train = torch.tensor(train_df[features].values, dtype=torch.float32)
X_test = torch.tensor(test_df[features].values, dtype=torch.float32)

torch.manual_seed(42)
model_4 = nn.Linear(len(features), 1)

final_loss = train_model(model_4, X_train, y_train, epochs=3000)
train_mae_4 = evaluate_mae(model_4, X_train, y_train)
test_mae_4 = evaluate_mae(model_4, X_test, y_test)

print("Final training loss:", round(final_loss, 1))
print("Train MAE:", round(train_mae_4, 1))
print("Test MAE:", round(test_mae_4, 1))

for i in range(len(features)):
    print(features[i], round(model_4.weight[0, i].item(), 1))
print("Bias:", round(model_4.bias.item(), 1))

for i in range(2, 8):
    day = features[i]
    learned = model_4.weight[0, i].item()
    print(day, "learned:", round(learned, 1), "key:", answer_key[day],
          "gap:", round(learned - answer_key[day], 1))

CHART_DIR = DATA_PATH.parent.parent / "charts"
CHART_DIR.mkdir(exist_ok=True)

steps = ["Baseline", "Food", "+ Joint", "+ Day", "+ Time"]
test_maes = [mae, test_mae, test_mae_2, test_mae_3, test_mae_4]

plt.figure(figsize=(8, 5))
bars = plt.bar(steps, test_maes, color="#2a78d6", width=0.6)
plt.bar_label(bars, fmt="%.1f", padding=3)
plt.ylabel("Average error (people)")
plt.title("Prediction error on test events at each step")
plt.gca().spines[["top", "right"]].set_visible(False)
plt.savefig(CHART_DIR / "mae_by_step.png", dpi=200, bbox_inches="tight")
plt.show()

# Graph 2: predicted vs actual attendance (final model, test events)
with torch.no_grad():
    final_predictions = model_4(X_test)

actual = y_test.squeeze().tolist()
predicted = final_predictions.squeeze().tolist()
limits = [min(actual + predicted) - 2, max(actual + predicted) + 2]

plt.figure(figsize=(6, 6))
plt.plot(limits, limits, color="#8a8984", linestyle="--", linewidth=1, label="Perfect prediction")
plt.scatter(actual, predicted, color="#2a78d6", edgecolors="white", s=60, label="Test event")
plt.xlim(limits)
plt.ylim(limits)
plt.xlabel("Actual attendance")
plt.ylabel("Predicted attendance")
plt.title("Predicted vs actual attendance (final model)")
plt.legend(frameon=False)
plt.gca().spines[["top", "right"]].set_visible(False)
plt.savefig(CHART_DIR / "predicted_vs_actual.png", dpi=200, bbox_inches="tight")
plt.show()

# Graph 3: day effects before and after adding start time
day_names = list(answer_key.keys())
day_effects = pd.DataFrame({
    "Answer key": list(answer_key.values()),
    "Model without start time": model_3.weight[0, 2:8].tolist(),
    "Model with start time": model_4.weight[0, 2:8].tolist(),
}, index=day_names)

day_effects.plot.bar(figsize=(9, 5), width=0.75, rot=0, edgecolor="white",
                     color=["#8a8984", "#eb6834", "#2a78d6"])
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("Effect compared with Monday (people)")
plt.title("Adding start time fixed the weekend effects")
plt.legend(frameon=False)
plt.gca().spines[["top", "right"]].set_visible(False)
plt.savefig(CHART_DIR / "day_effects.png", dpi=200, bbox_inches="tight")
plt.show()
