import numpy as np
import random

class SumTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float32)
        self.data = np.zeros(capacity, dtype=object)
        self.write = 0

    def add(self, priority, data):
        idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(idx, priority)

        self.write = (self.write + 1) % self.capacity

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority

        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def get(self, s):
        idx = 0
        left = 2 * idx + 1
        right = left + 1

        while left < len(self.tree):
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right

            left = 2 * idx + 1
            right = left + 1

        data_idx = idx - (self.capacity - 1)
        return idx, self.tree[idx], self.data[data_idx]

    @property
    def total(self):
        return self.tree[0]

    def __len__(self):
        return np.count_nonzero(self.data)

class PrioritizedReplayBuffer:
    def __init__(self, capacity, alpha=0.6):
        self.alpha = alpha
        self.capacity = capacity
        self.tree = SumTree(capacity)
        self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done):
        data = (state, action, reward, next_state, bool(done))
        priority = self.max_priority ** self.alpha
        priority = self.max_priority
        self.tree.add(priority, data)

    def sample(self, batch_size, beta=0.4):
        batch = []
        idxs = []
        priorities = []

        n_data = len(self)
        if n_data == 0:
            raise ValueError("Replay buffer is empty. Push some experiences first.")

        batch_size = min(batch_size, n_data)
        segment = self.tree.total / batch_size

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)
            idx, prio, data = self.tree.get(s)

            # 未初期化データをスキップ
            if not isinstance(data, tuple) or len(data) != 5:
                continue

            batch.append(data)
            idxs.append(idx)
            priorities.append(prio)

        if len(batch) == 0:
            raise RuntimeError("No valid data sampled from the buffer.")

        # 重要度サンプリング重み
        sampling_probs = np.array(priorities) / self.tree.total
        weights = (len(self) * sampling_probs) ** (-beta)
        weights = weights / weights.max()
        weights = weights.astype(np.float32)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            idxs,
            weights
        )

    def update_priorities(self, idxs, td_errors):
        for idx, td_err in zip(idxs, td_errors):
            priority = (abs(td_err) + 1e-5)
            self.tree.update(idx, priority ** self.alpha)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self):
        return len(self.tree)
