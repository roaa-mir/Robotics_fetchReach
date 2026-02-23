# Train 3 tuned PPO models (different seeds)
import os
import gymnasium as gym
import gymnasium_robotics
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.logger import configure

from wrappers import SuccessInfoWrapper

ENV_ID = "FetchReach-v4"
SEEDS = [0, 1, 2]

def make_env():
    env = gym.make(ENV_ID)
    env = SuccessInfoWrapper(env)
    env = Monitor(env)
    return env

def train_one(seed):
    log_dir = f"results/ensemble/logs/seed_{seed}"
    model_dir = "results/ensemble/models"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    env = DummyVecEnv([make_env])
    logger = configure(log_dir, ["stdout", "csv", "tensorboard"])

    model = PPO(
        "MultiInputPolicy",
        env,
        seed=seed,
        verbose=1,
        device="cpu",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.98,      # tuned
        clip_range=0.2,
    )
    model.set_logger(logger)

    model.learn(total_timesteps=150_000)
    model.save(f"{model_dir}/ppo_seed_{seed}")

    env.close()
    print(f" Saved model seed {seed}")

def main():
    for seed in SEEDS:
        train_one(seed)

if __name__ == "__main__":
    main()
