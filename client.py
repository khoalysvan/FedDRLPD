import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
from copy import deepcopy
from malicious_score import (
    flatten_weights,
    compute_malicious_scores,
    update_attacker_history
)

# =========================
# Local Client
# =========================

class Client:

    def __init__(self, client_id, dataset, model, device="cuda"):

        self.client_id = client_id
        self.dataset = dataset
        self.device = device

        self.model = deepcopy(model).to(device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)

        self.data_loader = DataLoader(dataset, batch_size=32, shuffle=True)

        self.prev_weights = None  # θ_i^(t-1)
        self.attacker_count = 0   # P(ui)
        

# =========================
# Receive global model
# =========================

    def set_global_weights(self, global_weights):

        self.model.load_state_dict(global_weights)


# =========================
# Train local model
# =========================

    def train(self, epochs=1):

        self.model.train()

        # lưu θ_i^(t-1)
        prev_state = deepcopy(self.model.state_dict())

        for _ in range(epochs):

            for images, labels in self.data_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        # θ_i^t
        new_state = self.model.state_dict()

        # w_i^t = θ_i^t - θ_i^(t-1)
        weight_update = {}

        for key in new_state.keys():
            weight_update[key] = new_state[key] - prev_state[key]

        self.prev_weights = prev_state

        return weight_update


# =========================
# Flatten weights (for MD)
# =========================

    def flatten_weights(self, weight_dict):

        return torch.cat([
            v.view(-1) for v in weight_dict.values()
        ]).detach().cpu().numpy()


# =========================
# Mahalanobis Distance
# =========================

def compute_mahalanobis(weights_list):

    """
    weights_list: list of flattened weight vectors
    """

    W = np.stack(weights_list)

    mu = np.mean(W, axis=0)

    cov = np.cov(W, rowvar=False)

    # tránh singular matrix
    cov += np.eye(cov.shape[0]) * 1e-6

    inv_cov = np.linalg.inv(cov)

    distances = []

    for w in W:
        diff = w - mu
        md = np.sqrt(diff.T @ inv_cov @ diff)
        distances.append(md)

    return distances


# =========================
# Client Manager (quan trọng)
# =========================

class ClientManager:

    def __init__(self, clients, dqn_agent=None):

        self.clients = clients
        self.dqn_agent = dqn_agent


# =========================
# Step 2: DQN chọn client
# =========================

    def select_clients(self, state):

        if self.dqn_agent is None:
            # random fallback
            return np.random.choice(
                len(self.clients),
                size=int(len(self.clients) * 0.1),
                replace=False
            )

        return self.dqn_agent.select_action(state)


# =========================
# Train selected clients
# =========================

    def train_clients(self, global_weights, round_idx):

        # broadcast global model
        for client in self.clients:
            client.set_global_weights(global_weights)

        # ===== Step 2: DQN chọn client =====
        state = None
        selected_ids = self.select_clients(state)

        selected_clients = [self.clients[i] for i in selected_ids]

        local_updates = []
        weights_list = []

        # ===== Step 3: Train local =====
        for client in selected_clients:

            w = client.train()

            local_updates.append({
                "client": client,
                "weights": w,
                "data_size": len(client.dataset)
            })

            weights_list.append(flatten_weights(w))

        # ===== Step 4: Malicious score (CHÍNH LÀ ĐOẠN CỦA BẠN) =====

        malicious_scores, md_scores, att_ip = compute_malicious_scores(
            weights_list,
            self.client_history,
            round_idx
        )

        # update history
        self.client_history = update_attacker_history(
            md_scores,
            self.client_history
        )

        # gán vào update
        for i in range(len(local_updates)):
            local_updates[i]["malicious_score"] = malicious_scores[i]

        return local_updates