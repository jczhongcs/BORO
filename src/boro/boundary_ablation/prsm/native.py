import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .loss import AdaptiveRankLoss


def set_global_seed(value):
    random.seed(value)
    torch.manual_seed(value)
    np.random.seed(value)


def clamp_probability(predictions):
    return predictions.clamp(1e-6, 1.0 - 1e-6)


class TrainingLossAdapter:
    tau_value = None

    def initialize_history(self, labels):
        return None

    def __call__(self, predictions, labels, model, indices=None):
        raise NotImplementedError

    def end_epoch(self, predictions, labels):
        return {}

    def metadata(self):
        return {}


class BOROLossAdapter(TrainingLossAdapter):
    def __init__(self, loss_config):
        self.loss_config = loss_config
        self.criterion = AdaptiveRankLoss(**loss_config)

    def initialize_history(self, labels):
        self.criterion.initialize_history(labels)

    def __call__(self, predictions, labels, model, indices=None):
        return self.criterion(
            current_scores=predictions,
            current_labels=labels.float(),
            margin=model.margin,
        )

    def end_epoch(self, predictions, labels):
        self.criterion.update_history(predictions.float(), labels.float())
        self.tau_value = self.criterion.get_cached_tau()
        return {"tau": self.tau_value}


class BCELossAdapter(TrainingLossAdapter):
    def __call__(self, predictions, labels, model, indices=None):
        return F.binary_cross_entropy(clamp_probability(predictions), labels.float())


class ResNeXtBlock(nn.Module):
    def __init__(self, in_features, out_features, cardinality=32):
        super(ResNeXtBlock, self).__init__()
        self.cardinality = cardinality
        self.group_width = out_features // self.cardinality

        self.fc1 = nn.Linear(in_features, out_features)
        self.fc2 = nn.Linear(out_features, out_features)
        self.fc3 = nn.Linear(out_features, out_features)

        self.shortcut = nn.Sequential()
        if in_features != out_features:
            self.shortcut = nn.Sequential(
                nn.Linear(in_features, out_features),
            )

    def forward(self, x):
        residual = x

        out = self.fc1(x)
        out = self.fc2(out)
        out = self.fc3(out)

        out += self.shortcut(residual)
        return out


class ResNeXt(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes, num_blocks, cardinality=8):
        super(ResNeXt, self).__init__()
        self.fc_input = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.residual_blocks = nn.ModuleList(
            [ResNeXtBlock(hidden_size, hidden_size, cardinality) for _ in range(num_blocks)]
        )
        self.fc_output = nn.Linear(hidden_size, 1)

        self.margin = nn.Parameter(torch.tensor(0.2), requires_grad=True)

    def forward(self, x):
        x = x.to(torch.float32)
        x = self.fc_input(x)
        x = self.relu(x)
        for block in self.residual_blocks:
            x = block(x)
        return torch.sigmoid(self.fc_output(x)).squeeze(-1)
