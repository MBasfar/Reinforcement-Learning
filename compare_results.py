import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
import csv

from q_learning import Q_learning
from double_q_learning import double_Q_learning
from PPO import train_PPO



def rolling_success(success_hist, window=200):
    return np.array([
        np.mean(success_hist[max(0, i - window): i + 1])
        for i in range(len(success_hist))
    ])


def compute_accuracy(success_hist):
    if len(success_hist) == 0:
        return 0.0
    return float(np.mean(success_hist))


def save_results_to_csv(env_name, q_acc, dq_acc, ppo_acc):
    """
    Appends a row of results to rl_results.csv.
    CSV columns:
    Environment, Q-learning Accuracy, Double Q Accuracy, PPO Accuracy
    """
    filename = "rl_results.csv"
    file_exists = os.path.isfile(filename)

    with open(filename, mode='a', newline='') as f:
        writer = csv.writer(f)

        # Write header only if file does not exist
        if not file_exists:
            writer.writerow(["Environment", "Q-learning", "Double Q-learning", "PPO"])

        writer.writerow([env_name, q_acc, dq_acc, ppo_acc])



def plot_rs_comparison(success_q, success_doubleq, success_ppo, title):
    roll_q = rolling_success(success_q)
    roll_dq = rolling_success(success_doubleq)
    roll_ppo = rolling_success(success_ppo)

    plt.figure(figsize=(10,5))
    plt.plot(roll_q, label="Q-learning", linewidth=2)
    plt.plot(roll_dq, label="Double Q-learning", linewidth=2)
    plt.plot(roll_ppo, label="PPO", linewidth=2)

    plt.title(title, fontsize=14)
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Rolling Success Rate (200 eps)", fontsize=12)
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_reward_comparison(reward_q, reward_doubleq, reward_ppo, title):
    plt.figure(figsize=(10,5))
    plt.plot(reward_q, label="Q-learning", linewidth=1)
    plt.plot(reward_doubleq, label="Double Q-learning", linewidth=1)
    plt.plot(reward_ppo, label="PPO", linewidth=1)
    plt.title(title, fontsize=14)
    plt.xlabel("Episode", fontsize=12)
    plt.ylabel("Episode Reward", fontsize=12)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()



def compare_frozenlake_deterministic():
    import gymnasium as gym
    env = gym.make("FrozenLake-v1", is_slippery=False)
    SUCCESS_REWARD = 1

    # Q-learning
    Q, qh_q, rh_q, sh_q = Q_learning(env, success_reward=SUCCESS_REWARD)

    # Double Q-learning
    Qd, qh_d, rh_d, sh_d = double_Q_learning(env, success_reward=SUCCESS_REWARD)

    # PPO
    model, cb = train_PPO(env, timesteps=200_000, success_reward=SUCCESS_REWARD)
    sh_ppo = cb.success_history

    # Accuracy
    q_acc = compute_accuracy(sh_q)
    dq_acc = compute_accuracy(sh_d)
    ppo_acc = compute_accuracy(sh_ppo)

    print("\n=== FrozenLake Deterministic Accuracy ===")
    print(f"Q-learning accuracy:        {q_acc:.3f}")
    print(f"Double Q-learning accuracy: {dq_acc:.3f}")
    print(f"PPO accuracy:               {ppo_acc:.3f}")

    # Save to CSV
    save_results_to_csv("FrozenLake_Deterministic", q_acc, dq_acc, ppo_acc)

    # Plots
    plot_rs_comparison(sh_q, sh_d, sh_ppo,
                       "FrozenLake Deterministic: Q vs Double Q vs PPO")
    plot_reward_comparison(rh_q, rh_d, cb.episode_rewards,
                           "FrozenLake Deterministic: Episode Rewards Comparison")


# 2. FROZENLAKE – STOCHASTIC

def compare_frozenlake_stochastic():
    import gymnasium as gym
    env = gym.make("FrozenLake-v1", is_slippery=True)
    SUCCESS_REWARD = 1

    # Q-learning
    Q, qh_q, rh_q, sh_q = Q_learning(env, success_reward=SUCCESS_REWARD)

    # Double Q-learning
    Qd, qh_d, rh_d, sh_d = double_Q_learning(env, success_reward=SUCCESS_REWARD)

    # PPO
    model, cb = train_PPO(env, timesteps=300_000, success_reward=SUCCESS_REWARD)
    sh_ppo = cb.success_history

    # Accuracy
    q_acc = compute_accuracy(sh_q)
    dq_acc = compute_accuracy(sh_d)
    ppo_acc = compute_accuracy(sh_ppo)

    print("\n=== FrozenLake Stochastic Accuracy ===")
    print(f"Q-learning accuracy:        {q_acc:.3f}")
    print(f"Double Q-learning accuracy: {dq_acc:.3f}")
    print(f"PPO accuracy:               {ppo_acc:.3f}")

    # Save to CSV
    save_results_to_csv("FrozenLake_Stochastic", q_acc, dq_acc, ppo_acc)

    # Plots
    plot_rs_comparison(sh_q, sh_d, sh_ppo,
                       "FrozenLake Stochastic: Q vs Double Q vs PPO")
    plot_reward_comparison(rh_q, rh_d, cb.episode_rewards,
                           "FrozenLake Stochastic: Episode Rewards Comparison")


# 3. TAXI ENVIRONMENT

def compare_taxi():
    import gymnasium as gym
    env = gym.make("Taxi-v3")
    SUCCESS_REWARD = 20

    # Q-learning
    Q, qh_q, rh_q, sh_q = Q_learning(env, success_reward=SUCCESS_REWARD)

    # Double Q-learning
    Qd, qh_d, rh_d, sh_d = double_Q_learning(env, success_reward=SUCCESS_REWARD)

    # PPO
    model, cb = train_PPO(env, timesteps=300_000, success_reward=SUCCESS_REWARD)
    sh_ppo = cb.success_history  # Not a meaningful success metric for Taxi-v3

    # Accuracy (tabular only)
    q_acc = compute_accuracy(sh_q)
    dq_acc = compute_accuracy(sh_d)

    print("\n=== Taxi-v3 Accuracy (Tabular only) ===")
    print(f"Q-learning accuracy:        {q_acc:.3f}")
    print(f"Double Q-learning accuracy: {dq_acc:.3f}")
    print("PPO accuracy is not comparable due to shaped rewards.")

    # Save to CSV (PPO marked as NaN)
    save_results_to_csv("Taxi_v3", q_acc, dq_acc, np.nan)

    # Plots
    plot_rs_comparison(sh_q, sh_d, sh_ppo,
                       "Taxi-v3: Q vs Double Q vs PPO")
    plot_reward_comparison(rh_q, rh_d, cb.episode_rewards,
                           "Taxi-v3: Episode Rewards Comparison")



if __name__ == "__main__":
    compare_frozenlake_deterministic()
    compare_frozenlake_stochastic()
    compare_taxi()
