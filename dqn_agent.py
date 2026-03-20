import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque


# =========================
# Q-Network
# =========================

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(QNetwork, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim)
        )

    def forward(self, x):
        return self.net(x)


# =========================
# Replay Buffer
# =========================

class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state):
        self.buffer.append((state, action, reward, next_state))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states = zip(*batch)

        return (
            torch.FloatTensor(states),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(next_states)
        )

    def __len__(self):
        return len(self.buffer)


# =========================
# DQN Agent
# =========================

class DQNAgent:

    def __init__(self,
                 state_dim,
                 num_clients,
                 select_ratio=0.1,
                 device="cuda"):

        self.device = device

        self.num_clients = num_clients
        self.action_dim = num_clients

        self.select_ratio = select_ratio
        self.select_num = int(num_clients * select_ratio)

        self.q_net = QNetwork(state_dim, self.action_dim).to(device)
        self.target_net = QNetwork(state_dim, self.action_dim).to(device)

        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=1e-3)

        self.memory = ReplayBuffer()

        self.gamma = 0.9
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

        self.update_target_steps = 10
        self.step_count = 0


# =========================
# Build State S_t
# =========================

    def build_state(self, weights, data_sizes, malicious_scores, global_acc):

        """
        weights: list of flattened w_i
        data_sizes: n_i
        malicious_scores: m_i
        global_acc: acc_g
        """

        state = []

        for i in range(len(weights)):
            state.extend(weights[i])
            state.append(data_sizes[i])
            state.append(malicious_scores[i])

        state.append(global_acc)

        return np.array(state, dtype=np.float32)


# =========================
# Action selection (Top-P)
# =========================

    def select_action(self, state):

        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        if random.random() < self.epsilon:
            selected = np.random.choice(
                self.num_clients,
                self.select_num,
                replace=False
            )
            return selected

        with torch.no_grad():
            q_values = self.q_net(state).cpu().numpy().flatten()

        # chọn top-P Q values
        selected = np.argsort(q_values)[-self.select_num:]

        return selected


# =========================
# Reward function
# =========================

    def compute_reward(self,
                       prev_reward,
                       local_weights,
                       global_weights,
                       global_acc,
                       prev_acc,
                       malicious_scores):

        alpha = 0.2
        beta = 0.5
        lam = 0.3

        # ===== Utility =====
        distance = 0

        for lw, gw in zip(local_weights, global_weights):
            distance += np.linalg.norm(lw - gw)

        distance /= len(local_weights)

        if global_acc > prev_acc:
            utility = np.exp(-distance) + global_acc
        else:
            utility = 1 - np.exp(-distance)

        # ===== Malicious penalty =====
        penalty = np.mean([1 - np.exp(-abs(m)) for m in malicious_scores])

        reward = alpha * prev_reward + beta * utility - lam * penalty

        return reward


# =========================
# Store experience
# =========================

    def remember(self, state, action, reward, next_state):
        self.memory.push(state, action, reward, next_state)


# =========================
# Train DQN
# =========================

    def train(self, batch_size=32):

        if len(self.memory) < batch_size:
            return

        states, actions, rewards, next_states = self.memory.sample(batch_size)

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)

        # Q(s,a)
        q_values = self.q_net(states)

        # gather theo action
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze()

        # target
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]

        target = rewards + self.gamma * next_q

        loss = nn.MSELoss()(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # epsilon decay
        self.epsilon = max(self.epsilon * self.epsilon_decay,
                           self.epsilon_min)

        # update target network
        self.step_count += 1

        if self.step_count % self.update_target_steps == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())