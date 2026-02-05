import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


def double_Q_learning(
        env: gym.Env,
        step_size: float = 0.1,
        episodes: int = 20_000,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.0005,
        success_reward: int = 1
):
    """
    Double Q-learning implementation following Algorithm 1 (van Hasselt, 2010).
    Uses two independent Q-tables (QA, QB) to reduce overestimation bias.
    """

    n_states = env.observation_space.n
    n_actions = env.action_space.n

    QA = np.zeros((n_states, n_actions))
    QB = np.zeros((n_states, n_actions))

    epsilon = epsilon_start

    q_history = []
    rewards_history = []
    success_history = []

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:

            # ε-greedy using the average Q-table
            Qavg = (QA[state] + QB[state]) / 2
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Qavg)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward


            if np.random.rand() < 0.5:
                # Update QA, evaluate using QB
                a_star = np.argmax(QA[next_state])
                td_target = reward + gamma * QB[next_state, a_star]
                QA[state, action] += step_size * (td_target - QA[state, action])
            else:
                # Update QB, evaluate using QA
                b_star = np.argmax(QB[next_state])
                td_target = reward + gamma * QA[next_state, b_star]
                QB[state, action] += step_size * (td_target - QB[state, action])
            # --------------------------

            state = next_state

        # epsilon decay
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-epsilon_decay * ep)

        # Logging
        Qavg_all = (QA + QB) / 2
        q_history.append(np.mean(np.abs(Qavg_all)))
        rewards_history.append(episode_reward)
        success_history.append(1 if reward == success_reward else 0)

    # Return the averaged Q-table for policy extraction
    Q_final = (QA + QB) / 2
    return Q_final, q_history, rewards_history, success_history



def determine_policy_from_Q(Q: np.ndarray) -> np.ndarray:
    return np.argmax(Q, axis=1)

def determine_policy_from_doubleQ(QA, QB):

    Q_total = QA + QB
    return np.argmax(Q_total, axis=1)


def plot_training(q_hist, rewards_hist, success_hist, title_prefix="Double Q-Learning"):

    # Plot rewards
    plt.figure(figsize=(8,5))
    plt.plot(rewards_hist, linewidth=1)
    plt.title(f"{title_prefix}: Episode Rewards", fontsize=14)
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Reward", fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Rolling success rate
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
