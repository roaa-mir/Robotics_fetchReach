import gymnasium as gym
import gymnasium_robotics  # IMPORTANT: registers Fetch envs
import numpy as np
from stable_baselines3 import PPO

ENV_ID = "FetchReach-v4"
MODEL_PATH = "results/ensemble/models/ppo_seed_2.zip"  # change if needed

def main():
    env = gym.make(ENV_ID, render_mode="human")  # show the robot
    model = PPO.load(MODEL_PATH)

    obs, info = env.reset()  # new random goal each run

    done = False
    truncated = False

    while not (done or truncated):
        # obs is a dict: {"observation", "achieved_goal", "desired_goal"}
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        env.render()

    desired = obs["desired_goal"]
    achieved = obs["achieved_goal"]
    dist = np.linalg.norm(desired - achieved)

    print("\n--- Episode Finished ---")
    print("Desired goal (target):", desired)
    print("Achieved goal (end-effector):", achieved)
    print("Distance:", dist)
    print("is_success:", info.get("is_success", "N/A"))

    env.close()

if __name__ == "__main__":
    main()
