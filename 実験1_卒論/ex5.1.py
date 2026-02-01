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
num_seeds = 5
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
normalize_interval = 10000
total_steps = 0
normalize_sample_size = 20000

# ====== GPU設定 ======
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ====== モードとネットの対応 ======
modes = ["form_01","form_03","form_06","general"]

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
        if mode == "form_06":
         q_net = form_06(obs_dim, n_actions).to(device)
         target_net = form_06(obs_dim, n_actions).to(device)
         target_net.load_state_dict(q_net.state_dict())
        elif mode == "form_03":
         q_net = form_03(obs_dim, n_actions).to(device)
         target_net = form_03(obs_dim, n_actions).to(device)
         target_net.load_state_dict(q_net.state_dict())
        elif mode == "form_01":
         q_net = form_01(obs_dim, n_actions).to(device)
         target_net = form_01(obs_dim, n_actions).to(device)
         target_net.load_state_dict(q_net.state_dict())
        elif mode == "general":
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
            lr = 3e-4
            
            beta = beta_start + (1.0 - beta_start) * episode / num_episodes
            beta = min(1.0, beta)

            if mode == "general":
               lr = 1e-4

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
                 
                #制限付き正規化(5000)
                if mode!= "general" and total_steps % normalize_interval == 0 and len(buffer) >= batch_size:
                   sample_size = min(normalize_sample_size, len(buffer))
                   valid_indices = [i for i in range(buffer.capacity)if isinstance(buffer.tree.data[i], tuple)]
                   sampled_indices = np.random.choice(valid_indices,size=min(sample_size, len(valid_indices)),replace=False)

                   all_states = []
                   for idx in sampled_indices:
                        s, a, r, ns, d = buffer.tree.data[idx]
                        all_states.append(s)

                   D = torch.FloatTensor(np.array(all_states, dtype=np.float32)).to(device)

                   if mode == "form_06":
                    f_func_fc_in = lambda x: q_net.fc_in(x)
                    g_func_max1  = lambda x: q_net.max1(f_func_fc_in(x))
                    g_func_min1  = lambda x: q_net.min1(g_func_max1(x))
                    g_func_max2  = lambda x: q_net.max2(g_func_min1(x))
                    g_func_min2  = lambda x: q_net.min2(g_func_max2(x))
                    g_func_fc_out = lambda x: q_net.fc_out(g_func_min2(x))
                    q_net.min1.restricted_normalize(D, g_func_max1, g_func_min1)                    
                    q_net.max1.restricted_normalize(D,f_func_fc_in, g_func_max1)
                    q_net.min2.restricted_normalize(D, g_func_max2, g_func_min2)
                    q_net.max2.restricted_normalize(D, g_func_min1, g_func_max2)
                   elif mode == "form_03":
                    f_func_fc_in = lambda x: q_net.fc_in(x)  
                    g_func_min1  = lambda x: q_net.min1(f_func_fc_in(x)) 
                    g_func_max1  = lambda x: q_net.max1(g_func_min1(x)) 
                    g_func_min2  = lambda x: q_net.min2(g_func_max1(x))
                    g_func_max2  = lambda x: q_net.max2(g_func_min2(x))
                    q_net.min1.restricted_normalize(D, f_func_fc_in, g_func_min1)
                    q_net.max1.restricted_normalize(D, g_func_min1, g_func_max1)          
                    q_net.min2.restricted_normalize(D, g_func_max1, g_func_min2)
                    q_net.max2.restricted_normalize(D, g_func_min2, g_func_max2)
                   elif mode == "form_01":
                    f_func_fc_in = lambda x: q_net.fc_in(x)  
                    g_func_min1  = lambda x: q_net.min1(f_func_fc_in(x)) 
                    g_func_max1  = lambda x: q_net.max1(g_func_min1(x))
                    g_func_fc    = lambda x: q_net.fc(g_func_max1(x)) 
                    g_func_min2  = lambda x: q_net.min2(g_func_fc(x)) 
                    g_func_max2  = lambda x: q_net.max2(g_func_min2(x))
                    q_net.min1.restricted_normalize(D, f_func_fc_in, g_func_min1)
                    q_net.min2.restricted_normalize(D, g_func_fc, g_func_min2)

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
plt.title(" MMP-NN DQN VS /general")
plt.xlabel("Episode")
plt.ylabel("Avg100 reward")
plt.xlim(0, num_episodes)
plt.ylim(0, 500)
plt.grid()
plt.legend()
plt.show()