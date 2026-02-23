import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import PPO

from wrappers import SuccessInfoWrapper

ENV_ID = "FetchReach-v4"
MODEL_PATHS = [
    "results/ensemble/models/ppo_seed_0.zip",
    "results/ensemble/models/ppo_seed_1.zip",
    "results/ensemble/models/ppo_seed_2.zip",
]

def evaluate_ensemble(n_episodes=50):
    env = gym.make(ENV_ID)
    env = SuccessInfoWrapper(env)

    models = [PPO.load(p) for p in MODEL_PATHS]

    rewards = []
    successes = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        done = False
        total_reward = 0
        last_success = 0

        while not done:
            actions = []
            for model in models:
                action, _ = model.predict(obs, deterministic=True)
                actions.append(action)

            # average actions
            mean_action = np.mean(actions, axis=0)

            obs, reward, terminated, truncated, info = env.step(mean_action)
            total_reward += reward
            if "is_success" in info:
                last_success = float(info["is_success"])

            done = terminated or truncated

        rewards.append(total_reward)
        successes.append(last_success)

    env.close()

    print(" Ensemble Evaluation")
    print(f"Episodes: {n_episodes}")
    print(f"Success Rate: {np.mean(successes):.3f}")
    print(f"Mean Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")

if __name__ == "__main__":
    evaluate_ensemble(n_episodes=50)
