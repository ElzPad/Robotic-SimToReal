import argparse
import gymnasium as gym
from stable_baselines3 import PPO
from typing import Optional

from env.custom_hopper import *

def evaluate(model: PPO, env_id: str, n_episodes: int = 50, seed: Optional[int] = None):
    env = gym.make(env_id)
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed)
        done = False
        ep_return = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_return += reward
        returns.append(ep_return)
    env.close()
    avg_return = sum(returns) / len(returns)
    print(f"Evaluation on {env_id} - Avg return: {avg_return:.2f}")
    return avg_return

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to the PPO model zip file")
    parser.add_argument("--n_eval_episodes", type=int, default=200, help="Number of episodes for evaluation")
    args = parser.parse_args()

    model = PPO.load(args.model_path)

    print("\n[OK] Evaluating loaded model:")
    evaluate(model, "CustomHopper-source-v0", n_episodes=args.n_eval_episodes)
    evaluate(model, "CustomHopper-target-v0", n_episodes=args.n_eval_episodes)

if __name__ == '__main__':
    main()
