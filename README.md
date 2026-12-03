# TurnoutML

A club project that predicts how many people will attend an event, so we can pick a big enough room and order the right amount of food.

> **The data is mock.** `data/events.csv` is invented. The results below show that the method works, not what our club's events will draw.

## What it uses to predict

- Day of the week
- Start time
- Whether there is food
- Whether it is a joint event with another club

## How it works

TurnoutML uses **supervised learning**: it learns from past events where the attendance is already known. Because it predicts a number, this is a **regression** problem.

The model is **linear regression** built and trained in PyTorch. It is a single `nn.Linear` layer with **no hidden layers**:

    attendance = bias + (weight × input) + (weight × input) + ...

There are nine inputs: food, joint event, six day columns (Monday is the reference day) and the start hour. Each weight can be read directly as how many people that input adds or removes.

The data is split once, 80% for training and 20% for testing (`random_state=42`). Training minimizes mean squared error with the Adam optimizer. Results are reported as mean absolute error (MAE), the average miss in people.

## Results

Factors were added one at a time:

| Model | Test MAE (people) |
|---|---|
| Baseline (always guess the average) | 9.3 |
| + Food | 8.1 |
| + Joint event | 8.7 |
| + Day of week | 6.4 |
| + Start time | 4.4 |

The best possible score on this mock data is about 3.5, because of the random noise built into it. The rise at "+ Joint event" comes from the particular test split; training error still improved.

![Prediction error at each step](charts/mae_by_step.png)

## Limitations

- Mock data only, and a single train/test split.
- Start time is treated as a straight line, but turnout in the mock data peaks around 6:30 pm.
- A linear model cannot learn that food and a joint event together add extra turnout.
- Nothing stops it from predicting fewer than zero people.

## Setup

Requires Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python TurnoutML/main.py
```

This trains each model, prints its results and saves the charts to `charts/`. Each chart also opens in a window; close it to continue.

## Project layout

| Path | Contents |
|---|---|
| `TurnoutML/main.py` | Data preparation, training, evaluation and charts |
| `data/events.csv` | 252 mock events |
| `charts/` | Charts created by `main.py` |
| `requirements.txt` | Pinned library versions |

The columns in `events.csv` are `event_id`, `date`, `start_time`, `has_food`, `joint_event` and `attendance`.
