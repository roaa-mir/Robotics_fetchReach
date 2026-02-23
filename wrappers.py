import gymnasium as gym

class SuccessInfoWrapper(gym.Wrapper):
    """
    Adds episode-level 'success' info so SB3 can log it easily.
    It records the last is_success seen in an episode.
    """
    def __init__(self, env):
        super().__init__(env)
        self._episode_success = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._episode_success = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # FetchReach provides is_success in info
        if "is_success" in info:
            self._episode_success = float(info["is_success"])

        # When episode ends, add final success into info for logging
        if terminated or truncated:
            info = dict(info)
            info["episode_success"] = self._episode_success

        return obs, reward, terminated, truncated, info
