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
    print("-> make_env(): creating env...", flush=True)
    env = gym.make(ENV_ID)
    print("-> make_env(): wrapping env...", flush=True)
    env = SuccessInfoWrapper(env)
    env = Monitor(env)
    print("-> make_env(): done", flush=True)
    return env

def main():
    print("=== START train_baseline ===", flush=True)
    print("CWD:", os.getcwd(), flush=True)

    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/baseline_logs", exist_ok=True)

    print("-> building DummyVecEnv...", flush=True)
    env = DummyVecEnv([make_env])

    print("-> configuring logger...", flush=True)
    logger = configure("results/baseline_logs", ["stdout", "csv", "tensorboard"])

    print("-> creating PPO model...", flush=True)
    model = PPO(
        policy="MultiInputPolicy",
        env=env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        clip_range=0.2,
        ent_coef=0.0,
        seed=0,
        device="cpu",
    )
    model.set_logger(logger)

    print("-> starting learning...", flush=True)
    model.learn(total_timesteps=50_000)  # small for first test

    print("-> saving model...", flush=True)
    model.save("results/models/ppo_baseline_fetchreach")
    print("Saved baseline model!", flush=True)

    env.close()
    print("=== END train_baseline ===", flush=True)

if __name__ == "__main__":
    main()
