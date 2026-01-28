import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataclasses import dataclass, field
import gymnasium as gym
import matplotlib.pyplot as plt
import os
import pandas as pd
from typing import Optional

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from env.custom_hopper import *
from dr.mistake_adr import MistakeADRController, MistakeADRCallback
from env.wrappers import DomainRandomizationWrapper

@dataclass
class Config:
    train_env_type: str = "source"  # Options: "source", "target"
    seed: int = 0
    total_timesteps: int = 2_000_000

    # PPO hyperparams
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 128
    n_epochs: int = 10
    clip_range: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01

    # Eval
    n_eval_episodes: int = 200

    # Logging
    log_dir: str = "training_results/mistake_adr"
    model_name: str = "ppo_hopper"

    # AutomaticDR hyperparams (shared with other ADR methods)
    auto_dr_expansion_rate: float = 0.05
    auto_dr_expand_every: int = 5
    auto_dr_threshold_up: float = 1550.0  # performance trigger
    auto_dr_threshold_down: float = 1250.0  # performance trigger

    # MistakeADR-specific hyperparams
    mistake_adr_n_bins: int = 10  # Number of bins per parameter
    mistake_adr_temperature: float = 1.0  # Softmax temperature (lower = more aggressive sampling of weak bins)
    mistake_adr_min_samples: int = 5  # Minimum samples before using performance-based sampling

    def get_env_id(self):
        return f"CustomHopper-{self.train_env_type}-v0"

def get_dr_controller(cfg):
    return MistakeADRController(cfg)

def train(cfg: Config):
    os.makedirs(cfg.log_dir, exist_ok=True)

    dr_controller = get_dr_controller(cfg)

    def make_dr_env(env_id: str, seed: int, rank: int = 0):
        def _init():
            env = gym.make(env_id)
            env = DomainRandomizationWrapper(env, dr_controller)
            env = Monitor(env)
            env.reset(seed=seed + rank)
            return env
        return _init

    n_envs = 6
    env_fns = [make_dr_env(cfg.get_env_id(), cfg.seed, i) for i in range(n_envs)]
    train_env = DummyVecEnv(env_fns)
    train_env = VecMonitor(train_env, filename=os.path.join(cfg.log_dir, "monitor.csv"))

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        seed=cfg.seed,
        verbose=1,
        tensorboard_log=cfg.log_dir,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        clip_range=cfg.clip_range,
        gae_lambda=cfg.gae_lambda,
        gamma=cfg.gamma,
        ent_coef=cfg.ent_coef,
    )

    model.learn(total_timesteps=cfg.total_timesteps, tb_log_name=cfg.model_name, callback=MistakeADRCallback(dr_controller))
    model.save(os.path.join(cfg.log_dir, cfg.model_name))
    train_env.close()

    try:
        monitor_path = os.path.join(cfg.log_dir, "monitor.csv")
        if os.path.exists(monitor_path):
            df = pd.read_csv(monitor_path, comment='#')
            if 'r' in df.columns and 'l' in df.columns and 't' in df.columns:
                # Cumulative timesteps
                df['timesteps'] = df['l'].cumsum()
                plt.figure(figsize=(8,4))
                plt.plot(df['timesteps'], df['r'], label='Episode reward')
                # Optionally, smooth with rolling mean
                if len(df) > 10:
                    plt.plot(df['timesteps'], df['r'].rolling(10).mean(), label='Reward (rolling mean)')
                plt.xlabel('Timesteps')
                plt.ylabel('Episode Reward')
                plt.title('Reward vs Timesteps')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(cfg.log_dir, 'reward.png'))
                plt.close()
    except Exception as e:
        print(f"[WARN] Could not save reward graph: {e}")
    return model

def evaluate(model: PPO, env_id: str, n_episodes: int = 50, seed: Optional[int] = None):
    env = Monitor(gym.make(env_id))
    reward, std =  evaluate_policy(model, env, n_episodes, deterministic=True)
    print(f"Evaluation on {env_id} - Return: {reward:-6.2f} +- {std:.2f}")
    return reward, std

def main():
    cfg = Config()
    model = train(cfg)

    print("\n[OK] Evaluating trained model:")
    evaluate(model, "CustomHopper-source-v0", n_episodes=cfg.n_eval_episodes)
    evaluate(model, "CustomHopper-target-v0", n_episodes=cfg.n_eval_episodes)

if __name__ == '__main__':
    main()
