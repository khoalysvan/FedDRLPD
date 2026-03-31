import torch
import numpy as np
from sklearn.decomposition import PCA

from server import FederatedServer
from client import Client, ClientManager
from dqn_agent import DQNAgent
from dataset import get_datasets
from model import get_model
from malicious_score import flatten_weights


# =========================
# CONFIG
# =========================

NUM_USERS = 50
BATCH_SIZE = 16
LOCAL_EPOCH = 5
PCA_COMPONENTS = 20
REPLAY_BUFFER_RANGE = (5000, 10000)
REPLAY_BUFFER_CAPACITY = 8000

NUM_CLIENTS = NUM_USERS
ROUNDS = 20
DATASET = "cifar100"
IID = False
ALPHA = 0.5
DQN_BATCH_SIZE = BATCH_SIZE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DQN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================
# PCA UTILS
# =========================

def reduce_updates_with_pca(delta_updates, output_dim):
    """
    delta_updates: list[np.ndarray], mỗi phần tử là vector delta full-dim.
    Trả về list[np.ndarray] với cùng độ dài list đầu vào và chiều cố định output_dim.
    """

    if len(delta_updates) == 0:
        return []

    x = np.stack(delta_updates).astype(np.float32)
    n_samples, n_features = x.shape

    # PCA cần >=2 samples để fit ổn định.
    max_components = min(output_dim, n_samples, n_features)

    if max_components >= 1 and n_samples >= 2:
        pca = PCA(
            n_components=max_components,
            svd_solver="randomized",
            random_state=42
        )
        x_reduced = pca.fit_transform(x).astype(np.float32)
    else:
        x_reduced = x[:, :max_components].astype(np.float32)

    if max_components < output_dim:
        pad = np.zeros((x_reduced.shape[0], output_dim - max_components), dtype=np.float32)
        x_reduced = np.concatenate([x_reduced, pad], axis=1)

    return [x_reduced[i] for i in range(x_reduced.shape[0])]


# =========================
# INIT DATASET
# =========================

client_datasets = get_datasets(
    name=DATASET,
    num_clients=NUM_CLIENTS,
    iid=IID,
    alpha=ALPHA
)


# =========================
# INIT MODEL
# =========================

global_model = get_model(DATASET)


# =========================
# INIT SERVER
# =========================

server = FederatedServer(
    num_clients=NUM_CLIENTS,
    device=DEVICE,
    dataset_name=DATASET
)

server.global_model = global_model.to(DEVICE)


# =========================
# INIT CLIENTS
# =========================

clients = []

for i in range(NUM_CLIENTS):
    clients.append(
        Client(
            i,
            client_datasets[i],
            global_model,
            device=DEVICE,
            batch_size=BATCH_SIZE
        )
    )


# =========================
# INIT DQN
# =========================

# mỗi client đóng góp: PCA_COMPONENTS + data_size + malicious_score
state_dim = NUM_CLIENTS * (PCA_COMPONENTS + 2) + 1

dqn = DQNAgent(
    state_dim=state_dim,
    num_clients=NUM_CLIENTS,
    select_ratio=0.5,
    device=DQN_DEVICE,
    replay_capacity=REPLAY_BUFFER_CAPACITY
)


# =========================
# CLIENT MANAGER
# =========================

client_manager = ClientManager(clients, dqn_agent=None)


# =========================
# TRAIN LOOP
# =========================

prev_acc = 0
prev_reward = 0
current_state = np.zeros(state_dim, dtype=np.float32)

print("=== Runtime Config ===")
print(f"NUM_USERS: {NUM_USERS}")
print(f"BATCH_SIZE: {BATCH_SIZE}")
print(f"LOCAL_EPOCH: {LOCAL_EPOCH}")
print(f"PCA_COMPONENTS: {PCA_COMPONENTS}")
print(
    f"REPLAY_BUFFER: {REPLAY_BUFFER_RANGE[0]}~{REPLAY_BUFFER_RANGE[1]} "
    f"(using {REPLAY_BUFFER_CAPACITY})"
)

for round_idx in range(1, ROUNDS + 1):

    print(f"\n========== ROUND {round_idx} ==========")

    # ===== Step 1: Broadcast global model =====
    global_weights = server.broadcast_model()

    # ===== Step 2: DQN select top-P clients =====
    selected_ids = dqn.select_action(current_state)

    # ép ClientManager dùng đúng action đã chọn từ DQN
    client_manager.select_clients = lambda _state, ids=selected_ids: np.array(ids, dtype=np.int64)

    # ===== Step 3-4: Local train + malicious scoring =====
    updates_pack = client_manager.train_clients(
        global_weights,
        round_idx,
        local_epochs=LOCAL_EPOCH
    )
    updates = updates_pack["updates"]
    selected_ids = updates_pack["selected_ids"]

    # ===== Step 5: Aggregate + evaluate + feedback =====
    result = server.training_round(updates_pack)

    global_acc = result["accuracy"]
    global_loss = result["loss"]
    feedback = result["dqn_feedback"]

    print(f"Accuracy: {global_acc:.4f} | Loss: {global_loss:.4f}")

    # =========================
    # BUILD NEXT STATE (S_{t+1})
    # =========================

    full_delta_list = []
    data_sizes = []
    malicious_scores = []
    client_ids = []

    # local absolute weights -> delta wrt global model at round start
    global_flat_before = flatten_weights(global_weights)

    for u in updates:
        local_abs = flatten_weights(u["weights"]).astype(np.float32)
        local_delta = local_abs - global_flat_before
        full_delta_list.append(local_delta)
        data_sizes.append(float(u["data_size"]))
        malicious_scores.append(float(u["malicious_score"]))
        client_ids.append(int(u["client_id"]))

    weights_list = reduce_updates_with_pca(full_delta_list, PCA_COMPONENTS)

    next_state = dqn.build_state(
        weights_list,
        data_sizes,
        malicious_scores,
        global_acc,
        client_ids=client_ids
    )

    # =========================
    # REWARD
    # =========================

    # dùng vector zero làm mốc global cho local_delta
    if len(weights_list) > 0:
        global_refs = [np.zeros(PCA_COMPONENTS, dtype=np.float32) for _ in range(len(weights_list))]
    else:
        global_refs = []

    reward = dqn.compute_reward(
        prev_reward,
        weights_list,
        global_refs,
        feedback["round_accuracy"],
        feedback["prev_accuracy"],
        feedback["malicious_scores"]
    )

    print(f"Reward: {reward:.4f}")

    # =========================
    # DQN UPDATE
    # =========================

    dqn.update_transition(
        curr_state=current_state,
        action=selected_ids,
        reward=reward,
        next_state=next_state,
        done=(round_idx == ROUNDS)
    )
    loss = dqn.train(batch_size=DQN_BATCH_SIZE)

    replay_size = len(dqn.memory)

    if loss is not None:
        print(
            f"DQN Loss: {loss:.6f} | Epsilon: {dqn.epsilon:.4f} "
            f"| Replay: {replay_size}"
        )
    else:
        print(
            f"DQN Loss: warming up replay buffer ({replay_size}/{DQN_BATCH_SIZE}) "
            f"| Epsilon: {dqn.epsilon:.4f}"
        )

    prev_acc = global_acc
    prev_reward = reward
    current_state = next_state