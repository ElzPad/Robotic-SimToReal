"""
    Render a policy on the Gym Hopper environment

"""
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import gymnasium as gym
from stable_baselines3 import PPO

from env.custom_hopper import *


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    args = parser.parse_args()

    render = True
    model = PPO.load(args.model_path)

    if render:
        env_source = gym.make("CustomHopper-source-v0", render_mode="human")
    else:
        env_source = gym.make("CustomHopper-source-v0")
    
    env_target = gym.make("CustomHopper-target-v0")

    print("____________________  SOURCE ENVIRONMENT  ____________________")
    print("State space:", env_source.observation_space)  # state-space
    print("Action space:", env_source.action_space)  # action-space
    print("Dynamics parameters:", env_source.unwrapped.get_parameters())  # masses of each link of the Hopper
    print("Bodies defined in the environment:", env_source.unwrapped.model.body)
    print("Mass of all the corresponding bodies:", env_source.unwrapped.model.body_mass)
    print("Number of degrees of freedom (DoFs) of the robot:", env_source.unwrapped.model.nv)
    print("Number of DoFs for each body:", env_source.unwrapped.model.body_dofnum)
    print("Number of actuators:", env_source.unwrapped.model.nu)

    print("\n____________________  TARGET ENVIRONMENT  ____________________")
    print("State space:", env_target.observation_space)  # state-space
    print("Action space:", env_target.action_space)  # action-space
    print("Dynamics parameters:", env_target.unwrapped.get_parameters())  # masses of each link of the Hopper
    print("Bodies defined in the environment:", env_target.unwrapped.model.body)
    print("Mass of all the corresponding bodies:", env_target.unwrapped.model.body_mass)
    print("Number of degrees of freedom (DoFs) of the robot:", env_target.unwrapped.model.nv)
    print("Number of DoFs for each body:", env_target.unwrapped.model.body_dofnum)
    print("Number of actuators:", env_target.unwrapped.model.nu)

    n_episodes = 500

    for ep in range(n_episodes):  
        done = False
        state, info = env_source.reset()  # Reset environment to initial state

        while not done:  # Until the episode is over
            action, _states = model.predict(state, deterministic=True)

            state, reward, terminated, truncated, _ = env_source.step(action)  # Step the simulator to the next timestep
            done = terminated or truncated

            if render:
                env_source.render()


if __name__ == "__main__":
    main()