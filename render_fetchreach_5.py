import numpy as np
import gymnasium as gym
import gymnasium_robotics  # registers Fetch envs
from stable_baselines3 import PPO

# =========================
# CONFIG
# =========================
MODEL_PATH = "results/ensemble/models/ppo_seed_2.zip"
ENV_ID = "FetchReach-v4"
EPISODES = 5
SUCCESS_THRESHOLD = 0.03  # ~3 cm

def extract_goals(obs):
    """
    Works for goal-based dict observations:
      obs = {"observation": ..., "achieved_goal": (3,), "desired_goal": (3,)}
    If obs is flattened (np.ndarray), we can't reliably extract goals unless
    you know the exact indices. In that case we return None, None.
    """
    if isinstance(obs, dict):
        desired = np.array(obs.get("desired_goal", None))
        achieved = np.array(obs.get("achieved_goal", None))
        if desired is not None and achieved is not None:
            return desired, achieved
    return None, None

def main():
    env = gym.make(ENV_ID, render_mode="human")
    model = PPO.load(MODEL_PATH)

    print("\n=== FetchReach Visual Evaluation (5 Episodes) ===\n")

    try:
        for ep in range(1, EPISODES + 1):
            obs, info = env.reset()
            done = False

            # We'll keep latest goals from obs
            last_desired, last_achieved = extract_goals(obs)

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                d, a = extract_goals(obs)
                if d is not None and a is not None:
                    last_desired, last_achieved = d, a

                env.render()

            print(f"--- Episode {ep} Finished ---")

            if last_desired is None or last_achieved is None:
                print("Could not read desired/achieved goal from obs (maybe flattened obs).")
                print("Fix: do NOT use FlattenObservation when rendering/evaluating.\n")
                continue

            distance = float(np.linalg.norm(last_desired - last_achieved))
            is_success = float(distance < SUCCESS_THRESHOLD)

            print(f"Desired goal (target):        {last_desired}")
            print(f"Achieved goal (end-effector): {last_achieved}")
            print(f"Distance: {distance:.4f}")
            print(f"is_success: {is_success}\n")

    finally:
        env.close()

if __name__ == "__main__":
    main()
