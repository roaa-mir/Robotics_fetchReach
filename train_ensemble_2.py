# Train improved ensemble PPO models (new experiment)
# File: train_ensemble_2.py

import os
import gymnasium as gym
import gymnasium_robotics

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from wrappers import SuccessInfoWrapper

# =========================
# CONFIG
# =========================
ENV_ID = "FetchReachDense-v4"   # better distance learning
SEEDS = [0, 1, 2]

TOTAL_TIMESTEPS = 600_000       # longer training
BASE_DIR = "results/ensembleSeed_v2"

# =========================
# ENV FACTORY
# =========================
def make_env_fn(env_id, seed):
    def _init():
        env = gym.make(env_id)
        env.reset(seed=seed)
        env = SuccessInfoWrapper(env)
        env = Monitor(env)
        return env
    return _init


# =========================
# TRAIN ONE SEED
# =========================
def train_one(seed):
    log_dir = f"{BASE_DIR}/logs/seed_{seed}"
    model_dir = f"{BASE_DIR}/models"

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    env = make_vec_env(
        make_env_fn(ENV_ID, seed),
        n_envs=1,
        seed=seed
    )

    logger = configure(log_dir, ["stdout", "csv", "tensorboard"])

    model = PPO(
        policy="MultiInputPolicy",
        env=env,
        seed=seed,
        verbose=1,
        device="cpu",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.98,
        clip_range=0.2,
        ent_coef=0.0,      # reduce noise → tighter reach
    )

    model.set_logger(logger)
    model.learn(total_timesteps=TOTAL_TIMESTEPS)

    save_path = f"{model_dir}/ppo_seed_{seed}.zip"
    model.save(save_path)

    env.close()
    print(f"[OK] Saved new ensemble_v2 model (seed {seed}) → {save_path}")



def main():
    print("=== Training NEW Ensemble v2 ===")
    print(f"Env: {ENV_ID}")
    print(f"Timesteps: {TOTAL_TIMESTEPS}")

    for seed in SEEDS:
        train_one(seed)


if __name__ == "__main__":
    main()
