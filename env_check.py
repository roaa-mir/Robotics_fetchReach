import gymnasium as gym
import gymnasium_robotics  # registers robotics envs

def main():
    env_id = "FetchReach-v4"
    env = gym.make(env_id)

    obs, info = env.reset(seed=0)

    print(" Environment:", env_id)
    print("Observation type:", type(obs))

    if isinstance(obs, dict):
        print("Obs keys:", obs.keys())
        for k, v in obs.items():
            print(f"  - {k}: shape={v.shape}, dtype={v.dtype}")

    print("Action space:", env.action_space)
    print("Action sample:", env.action_space.sample())

    for t in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if "is_success" in info:
            print(f"step {t} | reward={reward} | success={info['is_success']}")
        else:
            print(f"step {t} | reward={reward}")

        if terminated or truncated:
            obs, info = env.reset()
            print("Episode ended -> reset")

    env.close()
    print(" Done. Env runs correctly!")

if __name__ == "__main__":
    main()
