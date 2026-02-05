import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import BaseCallback


class PPOCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episode_rewards = []
        self.value_losses = []
        self.success_history = []
        self.success_reward = None

    def init_success_reward(self, success_reward):
        self.success_reward = success_reward

    def _on_step(self) -> bool:

        info = self.locals["infos"][0]
        if "episode" in info:
            self.episode_rewards.append(info["episode"]["r"])

            if self.success_reward is not None:
                success = 1 if info["episode"]["r"] >= self.success_reward else 0
                self.success_history.append(success)

        if "train" in self.locals:
            if "value_loss" in self.locals["train"]:
                self.value_losses.append(self.locals["train"]["value_loss"])

        return True


def train_PPO(
        env: gym.Env,
        timesteps: int = 200_000,
        policy: str = "MlpPolicy",
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        success_reward: int = 1
):
    env = Monitor(env)

    model = PPO(
        policy,
        env,
        learning_rate=learning_rate,
        gamma=gamma,
        verbose=1
    )

    callback = PPOCallback()
    callback.init_success_reward(success_reward)

    model.learn(total_timesteps=timesteps, callback=callback)

    return model, callback


# Evaluate PPO
def evaluate_PPO(model, env: gym.Env, success_reward: int, episodes: int = 1000):
    successes = 0
    for _ in range(episodes):
        state, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(state, deterministic=True)
            next_state, reward, terminated, truncated, _ = env.step(int(action))
            done = terminated or truncated
            if reward == success_reward:
                successes += 1
            state = next_state
    return successes / episodes


# PPO Visualization
def plot_ppo_training(callback, title_prefix="PPO"):

    plt.figure(figsize=(10, 5))
    plt.plot(callback.episode_rewards, linewidth=1)
    plt.title(f"{title_prefix}: Episode Rewards", fontsize=14)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    if len(callback.success_history) > 0:
        window = 200
        rolling = [
            np.mean(callback.success_history[max(0, i - window): i + 1])
            for i in range(len(callback.success_history))
        ]

        plt.figure(figsize=(10, 5))
        plt.plot(rolling, linewidth=2)
        plt.title(f"{title_prefix}: Rolling Success Rate ({window} eps)", fontsize=14)
        plt.xlabel("Episode")
        plt.ylabel("Success Rate")
        plt.ylim(0, 1.05)
        plt.grid(True)
        plt.tight_layout()
        plt.show()
