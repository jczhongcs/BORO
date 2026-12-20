from __future__ import annotations
import copy
import hashlib
import random
import numpy as np
import torch
from torch import nn
from .dataset import generate_dataset
from .loss import BOROLoss, GlobalQuantileBORO, require_finite
from .randomness import epoch_permutation, history_indices

METHOD_ORDER = ('boro_q50', 'bce', 'boro')


class LinearScoreHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.linear = nn.Linear(dimension, 1)

    def forward(self, x):
        return self.linear(x).squeeze(1)


def train_model(data, seed, method, config):
    torch.set_num_threads(config['runtime']['threads'])
    torch.use_deterministic_algorithms(True, warn_only=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    recipe = config['methods'][method]
    x = torch.from_numpy(data['train_x'])
    y = torch.from_numpy(data['train_y'])
    model = LinearScoreHead(config['data']['n_features'])
    with torch.no_grad():
        model.linear.weight.copy_(torch.from_numpy(data['initial_weight'].reshape(1, -1)))
        model.linear.bias.copy_(torch.from_numpy(data['initial_bias'].reshape(-1)))
    optimizer_config = recipe['optimizer']
    if method == 'bce':
        loss = nn.BCEWithLogitsLoss(reduction='mean')
        parameters = model.parameters()
    else:
        loss = (GlobalQuantileBORO if method == 'boro_q50' else BOROLoss)(**config['loss'])
        loss.initialize_history(y, seed=0)
        parameters = [
            {'params': list(model.parameters()), 'lr': optimizer_config['lr'], 'weight_decay': optimizer_config['weight_decay']},
            {'params': [loss.margin], 'lr': recipe['margin_lr'], 'weight_decay': 0.0},
        ]
    optimizer = torch.optim.AdamW(parameters, lr=optimizer_config['lr'], weight_decay=optimizer_config['weight_decay'], betas=tuple(optimizer_config['betas']), eps=optimizer_config['eps'], foreach=None, fused=None)
    update = 0
    for epoch in range(1, recipe['epochs'] + 1):
        permutation = epoch_permutation(seed, epoch, len(y))
        for start in range(0, len(y), config['batch_size']):
            ids = permutation[start:start + config['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            model.train()
            scores = model(x[ids])
            if method != 'bce':
                indices = history_indices(loss.prev_labels, {'positive': loss.max_prev_positives, 'negative': loss.max_prev_negatives}, seed, update)
                loss.set_history_indices(indices)
            scalar = loss(scores, y[ids])
            require_finite('loss', scalar)
            scalar.backward()
            for parameter in list(model.parameters()) + ([] if method == 'bce' else [loss.margin]):
                require_finite('gradient', parameter.grad)
            optimizer.step()
            if method != 'bce':
                loss.clamp_margin_()
            for parameter in model.parameters():
                require_finite('parameter', parameter)
            update += 1
        model.eval()
        if method != 'bce':
            with torch.no_grad():
                scores = model(x)
            require_finite('history refresh', scores)
            loss.update_history(scores, y)
    assert update == recipe['epochs'] * 40
    return model, loss


def recall_at_precision(labels, scores, target=.95):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError('Invalid test labels or scores')
    order = np.argsort(-scores, kind='mergesort')
    tp = np.cumsum(labels[order])
    precision = tp / np.arange(1, len(labels) + 1)
    feasible = tp[precision >= target]
    return float(feasible.max() / max(int(labels.sum()), 1)) if len(feasible) else 0.0


def _fingerprint(data):
    return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in data.items()}


def run_experiment(config, progress=None, seeds=None):
    complete = config['seeds']
    assert len(complete) == len(set(complete)) == 20
    seeds = complete if seeds is None else seeds
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(complete):
        raise ValueError("Expected a nonempty subset of the 20 protocol seeds")
    assert set(config['methods']) == {'boro', 'boro_q50', 'bce'}
    assert config['runtime'] == {'device': 'cpu', 'dtype': 'float32', 'threads': 4}
    assert config['data']['split_sizes'] == {'train': 10000, 'validation': 20000, 'test': 30000}
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    frozen_models, input_fingerprints = {}, {}
    completed = 0
    for seed in seeds:
        data = generate_dataset(seed, config['data'], include_test=False)
        input_fingerprints[seed] = _fingerprint(data)
        for method in ('boro', 'boro_q50', 'bce'):
            model, loss = train_model(data, seed, method, config)
            frozen_models[seed, method] = copy.deepcopy(model.state_dict())
            completed += 1
            if progress is not None:
                progress(f'[{completed}/{3 * len(seeds)}] seed={seed} method={method}')
    scores_by_key = {}
    for seed in seeds:
        data = generate_dataset(seed, config['data'], include_test=True)
        assert _fingerprint({k: data[k] for k in input_fingerprints[seed]}) == input_fingerprints[seed]
        for method in METHOD_ORDER:
            model = LinearScoreHead(config['data']['n_features'])
            model.load_state_dict(frozen_models[seed, method])
            model.eval()
            with torch.no_grad():
                scores = model(torch.from_numpy(data['test_x'])).numpy()
            scores_by_key[seed, method] = 100 * recall_at_precision(data['test_y'], scores, config['evaluation']['precision'])
    return [{'seed': seed, 'method': method, 'recall_percent': scores_by_key[seed, method]} for method in METHOD_ORDER for seed in seeds]
