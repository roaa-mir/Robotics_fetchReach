import time
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO

ENV_ID = "FetchReach-v4"
#MODEL_PATH = "results/ensemble/models/ppo_seed_2.zip"  
#MODEL_PATH = "results/models/ppo_baseline_fetchreach.zip" #bad, slow
#MODEL_PATH = "results/tuning/models/baseline_like.zip"
MODEL_PATH = "results/ensembleSeed_v2/models/ppo_seed_2.zip"

def main():
    env = gym.make(ENV_ID, render_mode="human")
    model = PPO.load(MODEL_PATH)

    obs, _ = env.reset()
    done = False

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        time.sleep(0.02)  # slow down for visualization

        if done:
            obs, _ = env.reset()

if __name__ == "__main__":
    main()
