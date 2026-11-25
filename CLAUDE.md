# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

TurnoutML is a club project that uses a neural network to predict event turnout. The stack is PyTorch, pandas, and NumPy.

## Current state

No source code, tests, or linter config yet. Update this file as those are added.

## Environment

```bash
source .venv/bin/activate                 # Python 3.13 venv
python -m pip install -r requirements.txt # torch, pandas, numpy (pinned)
```

- The venv is built from Homebrew's Python 3.13 (`/opt/homebrew/bin/python3.13`). Stay on 3.13: the system also has Python 3.15, but PyTorch support there isn't guaranteed. To rebuild the venv: `rm -rf .venv && /opt/homebrew/bin/python3.13 -m venv .venv`, then install the requirements.
- Pin new dependencies in `requirements.txt`.
- The machine is Apple Silicon, so PyTorch's `mps` backend is available. Choose the device with a fallback (`"mps" if torch.backends.mps.is_available() else "cpu"`) so the code also runs on other club members' machines.
