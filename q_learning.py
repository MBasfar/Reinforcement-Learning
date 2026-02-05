import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt



def Q_learning(
        env: gym.Env,
        step_size: float = 0.1,
        episodes: int = 20_000,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.0005,
        success_reward: int = 1
):
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions))

    epsilon = epsilon_start

    q_history = []
    success_history = []
    rewards_history = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:
            # ε-greedy action selection
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[state])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Log raw reward
            episode_reward += reward

            best_next = np.max(Q[next_state])
            Q[state, action] += step_size * (reward + gamma * best_next - Q[state, action])

            state = next_state

        # epsilon decay
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-epsilon_decay * ep)

        q_history.append(np.mean(np.abs(Q)))         # average |Q|
        rewards_history.append(episode_reward)       # raw reward per episode
        success_history.append(1 if reward == success_reward else 0)  # successful episode?

    return Q, q_history, rewards_history, success_history


def determine_policy_from_Q(Q: np.ndarray) -> np.ndarray:
    return np.argmax(Q, axis=1)



def plot_training(q_hist, rewards_hist, success_hist, title_prefix="Q-Learning"):
    plt.figure(figsize=(8,5))
    plt.plot(rewards_hist, linewidth=1)
    plt.title(f"{title_prefix}: Episode Rewards", fontsize=14)
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Reward", fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.show()



    window = 200
    rolling = [
        np.mean(success_hist[max(0, i - window): i + 1])
        for i in range(len(success_hist))
    ]

    plt.figure(figsize=(8,5))
    plt.plot(rolling, linewidth=2)
    plt.title(f"{title_prefix}: Rolling Success Rate ({window} eps)", fontsize=14)
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Success Rate", fontsize=12)
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
