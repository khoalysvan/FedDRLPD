import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# =========================
# Global Model (CNN)
# =========================

class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# =========================
# Federated Server
# =========================

class FederatedServer:

    def __init__(self, num_clients=100, device="cuda", dataset_name="cifar10"):

        self.num_clients = num_clients
        self.device = device
        self.dataset_name = dataset_name.lower()

        self.global_model = CNNModel().to(device)

        self.criterion = nn.CrossEntropyLoss()

        # test dataset
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        if self.dataset_name == "cifar10":
            test_dataset = datasets.CIFAR10(
                root="./data",
                train=False,
                download=True,
                transform=transform
            )
        elif self.dataset_name == "cifar100":
            test_dataset = datasets.CIFAR100(
                root="./data",
                train=False,
                download=True,
                transform=transform
            )
        elif self.dataset_name == "fashionmnist":
            test_dataset = datasets.FashionMNIST(
                root="./data",
                train=False,
                download=True,
                transform=transform
            )
        else:
            raise ValueError(f"Unsupported dataset_name: {dataset_name}")

        self.test_loader = DataLoader(
            test_dataset,
            batch_size=128,
            shuffle=False
        )

        self.global_accuracy = 0
        self.prev_global_accuracy = 0
        self.last_round_info = None


# =========================
# Broadcast model to clients
# =========================

    def broadcast_model(self):

        return self.global_model.state_dict()


# =========================
# Parse updates from clients
# =========================

    def receive_local_updates(self, updates_pack):

        """
        Hỗ trợ 2 kiểu input:
        1) list[dict] trực tiếp (legacy)
        2) dict có key "updates" và metadata khác (new)
        """

        if isinstance(updates_pack, dict):
            client_updates = updates_pack.get("updates", [])
            selected_ids = updates_pack.get("selected_ids", [])
        else:
            client_updates = updates_pack
            selected_ids = [u.get("client_id", i) for i, u in enumerate(client_updates)]

        if client_updates is None:
            client_updates = []

        local_weights = []
        local_sizes = []
        malicious_scores = []
        client_ids = []

        for i, update in enumerate(client_updates):
            if "weights" not in update:
                raise KeyError("Each client update must contain 'weights'.")

            data_size = int(update.get("data_size", 0))
            if data_size < 0:
                raise ValueError("'data_size' must be non-negative.")

            local_weights.append(update["weights"])
            local_sizes.append(data_size)
            malicious_scores.append(float(update.get("malicious_score", 0.0)))
            client_ids.append(int(update.get("client_id", selected_ids[i] if i < len(selected_ids) else i)))

        return {
            "client_updates": client_updates,
            "local_weights": local_weights,
            "local_sizes": local_sizes,
            "malicious_scores": malicious_scores,
            "client_ids": client_ids,
            "selected_ids": [int(i) for i in selected_ids],
        }


# =========================
# FedAvg Aggregation
# =========================

    def aggregate(self, local_weights, local_data_sizes):

        if len(local_weights) == 0:
            raise ValueError("No local weights provided for aggregation.")

        total_data = sum(local_data_sizes)
        if total_data <= 0:
            raise ValueError("Sum of client data sizes must be > 0 for FedAvg.")

        new_weights = {}

        for key in local_weights[0].keys():

            weighted_sum = None
            for i in range(len(local_weights)):
                coeff = local_data_sizes[i] / total_data
                term = local_weights[i][key] * coeff
                weighted_sum = term if weighted_sum is None else (weighted_sum + term)

            new_weights[key] = weighted_sum

        self.global_model.load_state_dict(new_weights)

        return new_weights


# =========================
# Evaluate Global Model
# =========================

    def evaluate(self):

        self.global_model.eval()

        correct = 0
        total = 0
        total_loss = 0.0

        with torch.no_grad():

            for images, labels in self.test_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.global_model(images)
                loss = self.criterion(outputs, labels)

                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                total_loss += loss.item() * labels.size(0)

        accuracy = correct / total
        avg_loss = total_loss / total

        self.global_accuracy = accuracy

        return {
            "accuracy": accuracy,
            "loss": avg_loss
        }


# =========================
# Build DQN feedback
# =========================

    def build_dqn_feedback(self,
                           parsed_updates,
                           eval_result,
                           aggregated_weights):

        acc = float(eval_result["accuracy"])
        prev_acc = float(self.prev_global_accuracy)

        feedback = {
            "round_accuracy": acc,
            "prev_accuracy": prev_acc,
            "accuracy_gain": acc - prev_acc,
            "round_loss": float(eval_result["loss"]),
            "client_ids": parsed_updates["client_ids"],
            "selected_ids": parsed_updates["selected_ids"],
            "data_sizes": parsed_updates["local_sizes"],
            "malicious_scores": parsed_updates["malicious_scores"],
            "aggregated_weights": aggregated_weights,
        }

        return feedback


# =========================
# One FL Round
# =========================

    def training_round(self, client_updates):

        """
        client_updates:
        [
            {
                "weights": local_model_weights,
                "data_size": n_i
            }
        ]
        """

        parsed = self.receive_local_updates(client_updates)

        # FedAvg
        new_global_weights = self.aggregate(
            parsed["local_weights"],
            parsed["local_sizes"]
        )

        # evaluate global model
        eval_result = self.evaluate()

        dqn_feedback = self.build_dqn_feedback(
            parsed_updates=parsed,
            eval_result=eval_result,
            aggregated_weights=new_global_weights
        )

        self.last_round_info = dqn_feedback
        self.prev_global_accuracy = eval_result["accuracy"]

        return {
            "global_weights": self.global_model.state_dict(),
            "accuracy": eval_result["accuracy"],
            "loss": eval_result["loss"],
            "selected_ids": parsed["selected_ids"],
            "dqn_feedback": dqn_feedback
        }


# =========================
# Run Federated Training
# =========================

    def train(self, rounds, client_manager):

        for r in range(rounds):

            print(f"\nRound {r}")

            global_weights = self.broadcast_model()

            # send model -> client
            client_updates = client_manager.train_clients(global_weights)

            # aggregate
            result = self.training_round(client_updates)

            print("Global Accuracy:", result["accuracy"])