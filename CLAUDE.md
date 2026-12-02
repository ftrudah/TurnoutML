# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

TurnoutML is a club project that uses a neural network to predict event turnout. The stack is PyTorch, pandas, and NumPy.

## Working style

The user is writing this project themselves to learn, and asks Claude for help when needed. Answer the question that was asked, and prefer explaining over writing a full implementation unless code is requested.

## Layout

- `TurnoutML/main.py`: entry point (just started).
- `data/events.csv`: 252 rows of mock data. Columns: `event_id, date (YYYY-MM-DD), start_time (HH:MM), has_food (0/1), joint_event (0/1), attendance` (the target). Day of week is derived from `date` and is not stored.

## Mock data answer key

Attendance = 22 + day effect − 0.4·(hour − 18.5)² + 10·food + 14·joint + 5·food·joint + noise (normal, standard deviation 5), with a floor of 3.
The day effects are Mon 0, Tue +3, Wed +5, Thu +4, Fri −4, Sat −8, Sun −6. Because of the noise, the best possible mean absolute error (MAE) is about 4.

## Roadmap (agreed order: add one factor at a time)

1. Baseline: always predict the mean attendance (MAE ≈ 10). Every model must beat it.
2. `has_food` only: the model should learn about +10.
3. Add `joint_event`: about +14, plus the +5 food×joint interaction.
4. Add day of week, one-hot encoded.
5. Add start time: a curved effect, where the neural network should beat linear regression.

Evaluation uses a single `train_test_split(test_size=0.2, random_state=42)`. The user decided against cross-validation, so don't re-propose it. In this split, the test set has no events with both food and a joint event, and its joint events have unusually low turnout. So report train MAE next to test MAE, and treat test-MAE differences under about 1 as noise.

Results (test MAE / train MAE): baseline 9.3 / 10.6 · food only 8.1 / 9.8 · food+joint 8.7 / 8.1 · +day 6.4 / 5.8 · +start time 4.4 / 4.4. The best possible (answer key) is 3.5 / 3.8.

The roadmap is complete, and the final model is the linear `model_4` (9 inputs). The user chose to keep the project simple: the curved start-time effect (peak at 18:30) is NOT modeled. It is only a note for their presentation, so don't propose hidden layers, regenerating the data, or (hour − 18.5)² features unless asked.

At each step, check what the model learned against the answer key. If the model can't fit a step, regenerate the data with zero noise to tell a code bug from noise.

## Environment

```bash
source .venv/bin/activate                 # Python 3.13 venv
python -m pip install -r requirements.txt # torch, pandas, numpy (pinned)
```

- The venv is built from Homebrew's Python 3.13 (`/opt/homebrew/bin/python3.13`). Stay on 3.13: the system also has Python 3.15, but PyTorch support there isn't guaranteed. To rebuild the venv: `rm -rf .venv && /opt/homebrew/bin/python3.13 -m venv .venv`, then install the requirements.
- Pin new dependencies in `requirements.txt`.
- The machine is Apple Silicon, so PyTorch's `mps` backend is available. Choose the device with a fallback (`"mps" if torch.backends.mps.is_available() else "cpu"`) so the code also runs on other club members' machines.
