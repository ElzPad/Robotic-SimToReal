import argparse
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from typing import Optional

from env.custom_hopper import *

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the PPO model zip file")
    parser.add_argument("--n_eval_episodes", type=int, default=200, help="Number of episodes for evaluation")
    args = parser.parse_args()

    source_env = Monitor(gym.make("CustomHopper-source-v0"))
    target_env = Monitor(gym.make("CustomHopper-target-v0"))
    model = PPO.load(args.model_path)

    print("\n[OK] Evaluating loaded model:")

    source_reward, source_std = evaluate_policy(model, source_env, args.n_eval_episodes, deterministic=True)
    print(f"Evaluation on CustomHopper-source-v0 - Return: {source_reward:-6.2f} +- {source_std:.2f}")
    
    target_reward, target_std = evaluate_policy(model, target_env, args.n_eval_episodes, deterministic=True)
    print(f"Evaluation on CustomHopper-target-v0 - Return: {target_reward:-6.2f} +- {target_std:.2f}")

if __name__ == '__main__':
    main()
