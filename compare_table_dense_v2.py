import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import gymnasium as gym
import gymnasium_robotics  # registers Fetch envs

from stable_baselines3 import PPO


def make_env(env_id: str):
    return gym.make(env_id)


def evaluate_model(model_path: str, env_id: str, episodes: int = 200, deterministic: bool = True):
    env = make_env(env_id)

    model = PPO.load(model_path)

    rewards = []
    successes = 0

    for _ in range(episodes):
        obs, info = env.reset()
        done = False
        ep_rew = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_rew += float(r)

        rewards.append(ep_rew)

        # Gymnasium robotics provides is_success inside info
        if "is_success" in info and float(info["is_success"]) == 1.0:
            successes += 1

    env.close()

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(successes / episodes),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_id", default="FetchReachDense-v4")
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()

   
    baseline_path = "results/models/ppo_baseline_fetchreach.zip"         # you said baseline is here
    tuned_path = "results/tuning/models/baseline_like.zip"          # change if different name
    ensemble_dir = "results/ensembleSeed_v2/models"                 # your new ensemble v2

    rows = []

    # Baseline
    if os.path.exists(baseline_path):
        m = evaluate_model(baseline_path, args.env_id, args.episodes)
        rows.append(["Baseline PPO", m["success_rate"], m["mean_reward"], m["std_reward"]])
    else:
        print(f"[WARN] Baseline model not found: {baseline_path}")

    # Tuned
    if os.path.exists(tuned_path):
        m = evaluate_model(tuned_path, args.env_id, args.episodes)
        rows.append(["Tuned PPO", m["success_rate"], m["mean_reward"], m["std_reward"]])
    else:
        print(f"[WARN] Tuned model not found: {tuned_path}")

    # Ensemble v2 (3 seeds)
    seed_paths = [
        os.path.join(ensemble_dir, "ppo_seed_0.zip"),
        os.path.join(ensemble_dir, "ppo_seed_1.zip"),
        os.path.join(ensemble_dir, "ppo_seed_2.zip"),
    ]
    seed_metrics = []
    for p in seed_paths:
        if not os.path.exists(p):
            print(f"[WARN] Missing seed model: {p}")
            continue
        seed_metrics.append(evaluate_model(p, args.env_id, args.episodes))

    if seed_metrics:
        # Aggregate ensemble as mean across seeds (simple average)
        mean_reward = float(np.mean([m["mean_reward"] for m in seed_metrics]))
        std_reward = float(np.mean([m["std_reward"] for m in seed_metrics]))
        success_rate = float(np.mean([m["success_rate"] for m in seed_metrics]))
        rows.append(["Ensemble PPO v2 (3 seeds)", success_rate, mean_reward, std_reward])

    df = pd.DataFrame(rows, columns=["Model", "Success Rate", "Mean Reward", "Std Reward"])

    os.makedirs("results", exist_ok=True)
    out_csv = "results/task11_comparison_dense_v2.csv"
    df.to_csv(out_csv, index=False)

    print("\nComparison Table\n")
    print(df)

    print(f"\n[Saved] {out_csv}")

    # ---- Plots ----
    # Success Rate
    plt.figure()
    plt.bar(df["Model"], df["Success Rate"])
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Success Rate")
    plt.title(f"Success Rate Comparison ({args.env_id})")
    plt.tight_layout()
    plt.savefig("results/task11_success_rate_dense_v2.png")
    plt.close()

    # Mean Reward
    plt.figure()
    plt.bar(df["Model"], df["Mean Reward"])
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Mean Reward")
    plt.title(f"Mean Reward Comparison ({args.env_id})")
    plt.tight_layout()
    plt.savefig("results/task11_mean_reward_dense_v2.png")
    plt.close()

    print("[Saved] results/task11_success_rate_dense_v2.png")
    print("[Saved] results/task11_mean_reward_dense_v2.png")


if __name__ == "__main__":
    main()
