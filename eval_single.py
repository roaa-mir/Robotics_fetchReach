import argparse
import numpy as np

import gymnasium as gym
import gymnasium_robotics  # registers Fetch envs

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from gymnasium.wrappers import FlattenObservation


def make_env(env_id: str, seed: int, flatten: bool):
    def _make():
        env = gym.make(env_id)
        if flatten:
            env = FlattenObservation(env)
        return env

    return make_vec_env(_make, n_envs=1, seed=seed)


def _unwrap_reset(reset_out):
    # Gymnasium env.reset() -> (obs, info)
    # VecEnv usually -> obs
    if isinstance(reset_out, tuple) and len(reset_out) == 2:
        return reset_out[0]
    return reset_out


def _unwrap_step(step_out):
    # Gymnasium env.step() -> (obs, reward, terminated, truncated, info)
    # VecEnv -> (obs, rewards, dones, infos)
    if isinstance(step_out, tuple) and len(step_out) == 5:
        obs, rew, terminated, truncated, info = step_out
        done = bool(terminated or truncated)
        return obs, np.array([rew], dtype=np.float32), np.array([done], dtype=bool), [info]
    return step_out


def evaluate(model, env, episodes=50, deterministic=True):
    ep_rewards, ep_lengths = [], []
    successes = 0

    obs = _unwrap_reset(env.reset())
    current_rew = 0.0
    current_len = 0

    while len(ep_rewards) < episodes:
        action, _ = model.predict(obs, deterministic=deterministic)

        step_out = env.step(action)
        obs, rewards, dones, infos = _unwrap_step(step_out)

        current_rew += float(rewards[0])
        current_len += 1

        if bool(dones[0]):
            ep_rewards.append(current_rew)
            ep_lengths.append(current_len)

            info = infos[0] if isinstance(infos, (list, tuple)) and len(infos) > 0 else {}
            if info.get("is_success", 0.0) >= 1.0:
                successes += 1

            obs = _unwrap_reset(env.reset())
            current_rew = 0.0
            current_len = 0

    return (
        float(np.mean(ep_rewards)),
        float(np.std(ep_rewards)),
        successes / episodes,
        float(np.mean(ep_lengths)),
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate a PPO model on FetchReach.")
    parser.add_argument("--model", required=True, help="Path to .zip model")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--env_id", default="FetchReach-v4")
    args = parser.parse_args()

    model = PPO.load(args.model)

    # Auto-detect whether model expects Dict obs or flattened Box obs
    # If Dict -> DO NOT flatten. If Box -> flatten.
    flatten = model.observation_space.__class__.__name__ != "Dict"

    env = make_env(env_id=args.env_id, seed=123, flatten=flatten)

    mean_rew, std_rew, success_rate, mean_len = evaluate(
        model, env, episodes=args.episodes, deterministic=True
    )

    print("\nEvaluation Results")
    print(f"Model: {args.model}")
    print(f"Env: {args.env_id}")
    print(f"Flatten used: {flatten}")
    print(f"Episodes: {args.episodes}")
    print(f"Mean Reward: {mean_rew:.2f} ± {std_rew:.2f}")
    print(f"Success Rate: {success_rate:.3f}")
    print(f"Mean Episode Length: {mean_len:.2f}")


if __name__ == "__main__":
    main()
