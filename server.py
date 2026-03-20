import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np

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

    def __init__(self, num_clients=100, device="cuda"):

        self.num_clients = num_clients
        self.device = device

        self.global_model = CNNModel().to(device)

        self.criterion = nn.CrossEntropyLoss()

        # test dataset
        transform = transforms.Compose([
            transforms.ToTensor()
        ])

        test_dataset = datasets.CIFAR10(
            root="./data",
            train=False,
            download=True,
            transform=transform
        )

        self.test_loader = DataLoader(
            test_dataset,
            batch_size=128,
            shuffle=False
        )

        self.global_accuracy = 0


# =========================
# Broadcast model to clients
# =========================

    def broadcast_model(self):

        return self.global_model.state_dict()


# =========================
# FedAvg Aggregation
# =========================

    def aggregate(self, local_weights, local_data_sizes):

        new_weights = {}

        total_data = sum(local_data_sizes)

        for key in local_weights[0].keys():

            new_weights[key] = sum(
                local_weights[i][key] * (local_data_sizes[i] / total_data)
                for i in range(len(local_weights))
            )

        self.global_model.load_state_dict(new_weights)

        return new_weights


# =========================
# Evaluate Global Model
# =========================

    def evaluate(self):

        self.global_model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in self.test_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.global_model(images)

                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = correct / total

        self.global_accuracy = accuracy

        return accuracy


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

        local_weights = []
        local_sizes = []

        for update in client_updates:

            local_weights.append(update["weights"])
            local_sizes.append(update["data_size"])

        # FedAvg
        self.aggregate(local_weights, local_sizes)

        # evaluate global model
        acc = self.evaluate()

        return {
            "global_weights": self.global_model.state_dict(),
            "accuracy": acc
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