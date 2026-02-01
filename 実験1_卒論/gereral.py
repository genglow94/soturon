import gymnasium as gym
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from prioritized_replay_buffer import PrioritizedReplayBuffer
import random
import matplotlib.pyplot as plt
import time
from MMP import form_01,form_03,form_06
from NN import dqn

# ====== ハイパーパラメータ ======
num_seeds = 1
num_episodes = 2000
batch_size = 64
gamma = 0.99
epsilon_decay = 0.995
min_epsilon = 0.01
target_update_freq = 1000
threshold = 475
stable_length = 20
lr = 3e-4
alpha = 0.6
beta_start = 0.4
buffer_size = 20000
WARMUP_STEPS = 1000
total_steps = 0

# ====== GPU設定 ======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ====== モードとネットの対応 ======
modes = ["general"]

results = {}

for mode in modes:
    print(f"\n========== {mode} モデル開始 ==========")
    final_avg_rewards = []
    converge_episodes = []
    avg100_list_all = []
    max_avg_rewards = []
     
    #シード開始
    for seed in range(num_seeds):
        print(f"\n=== {mode} Run {seed+1} ===")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)#乱数を固定

        env = gym.make("CartPole-v1", render_mode="none")
        obs_dim = env.observation_space.shape[0]
        n_actions = env.action_space.n
        
        # ======== ネットワーク ========
        q_net = dqn(obs_dim, n_actions).to(device)
        target_net = dqn(obs_dim, n_actions).to(device)
        target_net.load_state_dict(q_net.state_dict())

        optimizer = optim.Adam(q_net.parameters(), lr)
        buffer = PrioritizedReplayBuffer(buffer_size)

        epsilon = 1.0
        episode_rewards = []
        avg100_list = []
        stable_count = 0
        converge_episode = None
        total_steps = 0
        
        start_time = time.time()
        
        # ======== 学習ループ ========
        for episode in range(num_episodes):
            state, info = env.reset()
            done = False
            total_reward = 0
            
            beta = beta_start + (1.0 - beta_start) * episode / num_episodes
            beta = min(1.0, beta)

            #step開始
            while not done:
                if random.random() < epsilon:
                    action = env.action_space.sample()
                else:
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                    q_values = q_net(state_tensor)
                    action = q_values.argmax().item()

                # 1ステップ実行
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                total_steps += 1

                # バッファに保存
                buffer.push(state, action,reward, next_state, done)
                state = next_state
                total_reward += reward

                # ---- 学習ステップ ----
                if len(buffer) >= max(batch_size, WARMUP_STEPS):
                    states, actions, rewards, next_states, dones, indices, weights = buffer.sample(batch_size, beta)

                    states_tensor = torch.FloatTensor(states).to(device)
                    actions_tensor = torch.LongTensor(actions).unsqueeze(1).to(device)
                    rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1).to(device)
                    next_states_tensor = torch.FloatTensor(next_states).to(device)
                    dones_tensor = torch.FloatTensor(dones).unsqueeze(1).to(device)
                    weights_tensor = torch.FloatTensor(weights).unsqueeze(1).to(device)

                    q_values = q_net(states_tensor).gather(1, actions_tensor)

                    with torch.no_grad():
                        next_actions = q_net(next_states_tensor).argmax(1, keepdim=True)
                        next_q_values = target_net(next_states_tensor).gather(1, next_actions)
                        target = rewards_tensor + gamma * next_q_values * (1 - dones_tensor)

                    td_errors = (q_values - target).detach().cpu().numpy().squeeze()   # => shape (batch,)

                    new_priorities = np.abs(td_errors) + 1e-6
                    buffer.update_priorities(indices, new_priorities)

                    loss = F.smooth_l1_loss(q_values, target, reduction='none')
                    loss = (weights_tensor * loss).mean()

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                if total_steps % target_update_freq == 0:
                   target_net.load_state_dict(q_net.state_dict())               

        # ===== エピソード後処理 =====
            epsilon = max(min_epsilon, epsilon * epsilon_decay)

            episode_rewards.append(total_reward)
            avg100 = np.mean(episode_rewards[-100:])
            avg100_list.append(avg100)

            # ===== 収束判定 =====
            if avg100 >= threshold:
                stable_count += 1
                if stable_count >= stable_length:
                 converge_episode = episode - stable_length + 1
            else:
                stable_count = 0

        final_avg_rewards.append(avg100_list[-1])
        converge_episodes.append(converge_episode)
        avg100_list_all.append(avg100_list)
        max_avg100 = max(avg100_list)
        max_avg_rewards.append(max_avg100)
        env.close()

        end_time = time.time()
        print(f"{mode} Run {seed+1} 完了: 最終報酬={avg100_list[-1]:.1f},最大平均報酬= {max_avg100:.2f}, 収束={converge_episode}")
        print(f"時間={end_time-start_time:.1f}s")

    results[mode] = {
        "final": final_avg_rewards,
        "converge": converge_episodes,
        "curves": avg100_list_all,
        "max_list": max_avg_rewards
    }

# ===== 結果出力 =====
print("\n========== 結果まとめ ==========")
for name, res in results.items():
    print(f"\n{name} モデル:")
    print(f"最終平均報酬: 平均={np.mean(res['final']):.2f}, σ={np.std(res['final']):.2f}")
    print(f"最大平均報酬: 平均={np.mean(res['max_list']):.2f}, σ={np.std(res['max_list']):.2f}")

    valid = [c for c in res["converge"] if c is not None]
    if valid:
        print(f"収束エピソード: 平均={np.mean(valid):.1f}, σ={np.std(valid):.1f}")
    else:
        print("収束なし")

# ===== 学習曲線 =====
plt.figure(figsize=(10,6))
for name, res in results.items():
    avg_curve = np.mean(np.array([np.pad(c, (0, num_episodes - len(c)), 'edge') for c in res["curves"]]), axis=0)
    plt.plot(avg_curve, linewidth=2, label=f"{name}")
plt.title("MMP-NN DQN")
plt.xlabel("Episode")
plt.ylabel("Avg100 reward")
plt.xlim(0, num_episodes)
plt.ylim(0, 500)
plt.grid()
plt.legend()
plt.show()