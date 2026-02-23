import os
import gymnasium as gym
import gymnasium_robotics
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

def main():
    os.makedirs("results/final/models", exist_ok=True)
    os.makedirs("results/final/logs/tuned_gamma098", exist_ok=True)

    env = DummyVecEnv([make_env])

    logger = configure("results/final/logs/tuned_gamma098", ["stdout", "csv", "tensorboard"])

    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        seed=0,
        device="cpu",
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.98,        #  tuned
        clip_range=0.2,
    )
    model.set_logger(logger)

    model.learn(total_timesteps=200_000)  # long training
    model.save("results/final/models/ppo_tuned_gamma098")
    print("Saved tuned model!")

    env.close()

if __name__ == "__main__":
    main()
