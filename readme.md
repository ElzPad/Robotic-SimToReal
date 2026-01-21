# Robot Learning: Domain Randomization with PPO on Custom Hopper

## 1. Project Overview

This project implements domain randomization techniques for robust reinforcement learning using PPO (Proximal Policy Optimization) on a custom Hopper environment (based on MuJoCo and Gymnasium). The codebase supports training, evaluation, hyperparameter optimization, and policy rendering, with several domain randomization strategies.

---

## 2. Directory Structure

```
codice/
├── dr/                  # Domain randomization controllers
│   ├── auto_dr.py       # Automatic Domain Randomization
│   ├── base.py          # Base DR controller superclass
│   ├── no_dr.py         # No Domain Randomization
│   ├── uniform_dr.py    # Uniform Domain Randomization
│   └── __init__.py
├── env/                 # Custom Hopper environment and wrappers
│   ├── assets/
│   │   └── hopper.xml   # MuJoCo XML for Hopper
│   ├── custom_hopper.py # Custom Hopper environment
│   └── wrappers.py      # Domain Randomization wrapper
├── train_ppo.py         # Main training script
├── eval_ppo.py          # Model evaluation script
├── optuna_search.py     # Hyperparameter optimization with Optuna
├── render_policy.py     # Render trained policy in the environment
├── requirements.txt     # Python dependencies
└── readme.md            # This file
```

---

## 3. Setup

1. **Install Python and MuJoCo dependencies**
2. **Create and activate a virtual environment (recommended):**
   ```sh
   python -m venv .venv
   source .venv\Scripts\activate on Windows # or .venv/bin/activate on MacOS
   ```
3. **Install required packages:**
   ```sh
   pip install -r requirements.txt
   ```

---

## 4. Scripts & Usage

### 4.1. Training PPO

Train a PPO agent on the custom Hopper environment with configurable domain randomization:

```sh
python train_ppo.py
```

- Edit `Config` in `train_ppo.py` to change hyperparameters, DR mode (`none`, `udr`, `autodr`), logging directory, etc

### 4.2. Hyperparameter Optimization (Optuna)

Run Optuna to search for the best PPO hyperparameters:

```sh
python optuna_search.py --dr_mode [none|udr|autodr] --n_trials 20
```

- Results are saved in `results/optuna/`
- You can adjust the search space in `optuna_search.py`

### 4.3. Evaluating a Trained Model

Evaluate a saved PPO model on both source and target environments:

```sh
python eval_ppo.py --model_path results/ppo_hopper/ppo_hopper.zip --n_eval_episodes 200
```

- Replace the argument of `--model_path` with your model file path
- Outputs average returns for both source and target environment

### 4.4. Rendering a Policy

Visualize a trained policy in the Hopper environment:

```sh
python render_policy.py --model_path results/ppo_hopper/ppo_hopper.zip
```

- Shows environment info and runs episodes with rendering enabled.

---

## 5. Custom Hopper Environment

- Defined in `env/custom_hopper.py` and uses `env/assets/hopper.xml`
- Supports domain randomization via wrappers and controllers in `dr/`

---

## 6. Domain Randomization Modes

Currently supported modes are:
- **none**: No domain randomization
- **udr**: Uniform domain randomization (randomizes link masses)
- **autodr**: Automatic domain randomization (expands randomization bounds based on performance)

Controllers are implemented in `dr/` and selected via config or CLI.

---

## 7. Requirements

See `requirements.txt` for all dependencies.

---