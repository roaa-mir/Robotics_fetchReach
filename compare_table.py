#compare_table.py
import os
import csv
import argparse
import numpy as np

import gymnasium as gym
import gymnasium_robotics  
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env


def make_env(env_id: str, seed: int = 123):
    """Create vec env without Flatten (FetchReach returns Dict obs and PPO was trained on that)."""
    def _make():
        return gym.make(env_id)
    return make_vec_env(_make, n_envs=1, seed=seed)


def evaluate_single(model_path: str, env_id: str, episodes: int = 200, seed: int = 123, deterministic: bool = True):
    """Evaluate ONE PPO model and return mean/std reward + success rate."""
    env = make_env(env_id, seed=seed)
    model = PPO.load(model_path)

    ep_rewards, ep_lengths = [], []
    successes = 0

    obs = env.reset()
    cur_rew, cur_len = 0.0, 0

    while len(ep_rewards) < episodes:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = env.step(action)

        cur_rew += float(rewards[0])
        cur_len += 1

        if dones[0]:
            ep_rewards.append(cur_rew)
            ep_lengths.append(cur_len)

            info = infos[0]
            if "is_success" in info and float(info["is_success"]) == 1.0:
                successes += 1

            obs = env.reset()
            cur_rew, cur_len = 0.0, 0

    mean_rew = float(np.mean(ep_rewards))
    std_rew = float(np.std(ep_rewards))
    success_rate = float(successes / episodes)
    mean_len = float(np.mean(ep_lengths))

    env.close()
    return mean_rew, std_rew, success_rate, mean_len


def evaluate_ensemble(model_paths, env_id: str, episodes: int = 200, seed: int = 123, deterministic: bool = True):
    """
    Simple ensemble by averaging actions from multiple PPO policies.
    Works for continuous actions (FetchReach).
    """
    env = make_env(env_id, seed=seed)
    models = [PPO.load(p) for p in model_paths]

    ep_rewards, ep_lengths = [], []
    successes = 0

    obs = env.reset()
    cur_rew, cur_len = 0.0, 0

    while len(ep_rewards) < episodes:
        # average actions from all models
        actions = []
        for m in models:
            a, _ = m.predict(obs, deterministic=deterministic)
            actions.append(a)
        action = np.mean(np.stack(actions, axis=0), axis=0)

        obs, rewards, dones, infos = env.step(action)

        cur_rew += float(rewards[0])
        cur_len += 1

        if dones[0]:
            ep_rewards.append(cur_rew)
            ep_lengths.append(cur_len)

            info = infos[0]
            if "is_success" in info and float(info["is_success"]) == 1.0:
                successes += 1

            obs = env.reset()
            cur_rew, cur_len = 0.0, 0

    mean_rew = float(np.mean(ep_rewards))
    std_rew = float(np.std(ep_rewards))
    success_rate = float(successes / episodes)
    mean_len = float(np.mean(ep_lengths))

    env.close()
    return mean_rew, std_rew, success_rate, mean_len


def print_markdown_table(rows):
    print("\nComparison Table (Markdown)\n")
    print("| Model | Success Rate | Mean Reward | Std Reward |")
    print("|---|---:|---:|---:|")
    for r in rows:
        print(f"| {r['model']} | {r['success_rate']:.3f} | {r['mean_reward']:.2f} | {r['std_reward']:.2f} |")
    print()


def save_csv(rows, out_csv="results/comparison.csv"):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "success_rate", "mean_reward", "std_reward"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"[Saved] {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="Task 11: Compare baseline vs tuned vs ensemble PPO on FetchReach.")
    parser.add_argument("--env_id", default="FetchReach-v4")
    parser.add_argument("--episodes", type=int, default=200)

    # update these paths with your real files
    parser.add_argument("--baseline", default="results/models/ppo_baseline_fetchreach.zip", help="Path to baseline .zip")
    parser.add_argument("--tuned", default="results/tuning/models/baseline_like.zip", help="Path to tuned(best) .zip")

    # ensemble seeds (your paths)
    parser.add_argument("--seed0", default="results/ensemble/models/ppo_seed_0.zip")
    parser.add_argument("--seed1", default="results/ensemble/models/ppo_seed_1.zip")
    parser.add_argument("--seed2", default="results/ensemble/models/ppo_seed_2.zip")

    parser.add_argument("--out_csv", default="results/task11_comparison.csv")
    args = parser.parse_args()

    rows = []

    # Baseline
    if os.path.exists(args.baseline):
        m, s, sr, _ = evaluate_single(args.baseline, args.env_id, episodes=args.episodes)
        rows.append({"model": "Baseline PPO", "success_rate": sr, "mean_reward": m, "std_reward": s})
    else:
        print(f"[WARN] Baseline model not found: {args.baseline}")

    # Tuned
    if os.path.exists(args.tuned):
        m, s, sr, _ = evaluate_single(args.tuned, args.env_id, episodes=args.episodes)
        rows.append({"model": "Tuned PPO", "success_rate": sr, "mean_reward": m, "std_reward": s})
    else:
        print(f"[WARN] Tuned model not found: {args.tuned}")

    # Ensemble
    seed_paths = [args.seed0, args.seed1, args.seed2]
    seed_paths = [p for p in seed_paths if os.path.exists(p)]
    if len(seed_paths) >= 2:
        m, s, sr, _ = evaluate_ensemble(seed_paths, args.env_id, episodes=args.episodes)
        rows.append({"model": f"Ensemble PPO ({len(seed_paths)} seeds)", "success_rate": sr, "mean_reward": m, "std_reward": s})
    else:
        print(f"[WARN] Need at least 2 ensemble models. Found: {seed_paths}")

    # Print + save
    print_markdown_table(rows)
    save_csv(rows, args.out_csv)


if __name__ == "__main__":
    main()
