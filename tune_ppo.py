import os
import gymnasium as gym
import gymnasium_robotics
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from wrappers import SuccessInfoWrapper

ENV_ID = "FetchReach-v4"

def make_env():
    env = gym.make(ENV_ID)
    env = SuccessInfoWrapper(env)
    env = Monitor(env)
    return env

def evaluate(model, n_episodes=30):
    env = gym.make(ENV_ID)
    env = SuccessInfoWrapper(env)

    successes = []
    rewards = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=1000 + ep)
        done = False
        total_reward = 0.0
        last_success = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if "is_success" in info:
                last_success = float(info["is_success"])
            done = terminated or truncated
        successes.append(last_success)
        rewards.append(total_reward)

    env.close()
    return float(np.mean(successes)), float(np.mean(rewards)), float(np.std(rewards))

def run_experiment(name, params, total_timesteps=80_000):
    os.makedirs("results/tuning/models", exist_ok=True)
    os.makedirs(f"results/tuning/logs/{name}", exist_ok=True)

    env = DummyVecEnv([make_env])

    logger = configure(f"results/tuning/logs/{name}", ["stdout", "csv", "tensorboard"])

    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=0,
        seed=0,
        device="cpu",
        **params
    )
    model.set_logger(logger)
    model.learn(total_timesteps=total_timesteps)
    model.save(f"results/tuning/models/{name}")

    success_rate, mean_reward, std_reward = evaluate(model, n_episodes=30)

    print(f"\n {name}")
    print("Params:", params)
    print(f"Eval Success Rate: {success_rate:.3f}")
    print(f"Eval Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")

    env.close()
    return (name, success_rate, mean_reward, std_reward, params)

def main(): 
    experiments = [ #lists of experiments
        ("baseline_like", dict(learning_rate=3e-4, n_steps=2048, batch_size=64, gamma=0.99, clip_range=0.2)),
        ("lr_1e4",       dict(learning_rate=1e-4, n_steps=2048, batch_size=64, gamma=0.99, clip_range=0.2)),
        ("lr_1e3",       dict(learning_rate=1e-3, n_steps=2048, batch_size=64, gamma=0.99, clip_range=0.2)),
        ("nsteps_1024",  dict(learning_rate=3e-4, n_steps=1024, batch_size=64, gamma=0.99, clip_range=0.2)),
        ("batch_128",    dict(learning_rate=3e-4, n_steps=2048, batch_size=128, gamma=0.99, clip_range=0.2)),
        ("gamma_0_98",   dict(learning_rate=3e-4, n_steps=2048, batch_size=64, gamma=0.98, clip_range=0.2)),
        ("clip_0_1",     dict(learning_rate=3e-4, n_steps=2048, batch_size=64, gamma=0.99, clip_range=0.1)),
    ]

    results = []
    for name, params in experiments:
        results.append(run_experiment(name, params, total_timesteps=80_000))

    # Print summary table
    print("\n\n===== SUMMARY =====")
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    for name, sr, mr, stdr, params in results_sorted:
        print(f"{name:12s} | success={sr:.3f} | reward={mr:.2f} ± {stdr:.2f}")

if __name__ == "__main__":
    main()
