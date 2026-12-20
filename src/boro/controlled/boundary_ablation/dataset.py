from __future__ import annotations
import math
import numpy as np


def _orthogonal(rng, dimension):
    q, r = np.linalg.qr(rng.normal(size=(dimension, dimension)))
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q * signs


def _draw_split(rng, config, means, rotation, size):
    labels = rng.binomial(1, config['prevalence'], size=size).astype(np.int64)
    probability = np.where(labels == 1, config['positive_overlap_fraction'], config['negative_overlap_fraction'])
    overlap = rng.binomial(1, probability).astype(bool)
    informative = np.empty((size, 2), dtype=np.float64)
    for label, name in ((0, 'negative'), (1, 'positive')):
        for is_overlap, suffix in ((False, 'easy'), (True, 'overlap')):
            mask = (labels == label) & (overlap == is_overlap)
            informative[mask] = rng.normal(loc=means[f'{name}_{suffix}'], scale=config['informative_sd'], size=(int(mask.sum()), 2))
    nuisance = rng.normal(loc=0.0, scale=config['nuisance_sd'], size=(size, config['n_features'] - 2))
    latent = np.concatenate([informative, nuisance], axis=1)
    observed = latent @ rotation
    return observed.astype(np.float32), labels.astype(np.float32)


def generate_dataset(seed, config, *, include_test=False):
    seed = int(seed)
    world_rng = np.random.default_rng(config['world_seed'])
    sample_rng = np.random.default_rng(seed)
    easy_axis = world_rng.normal(size=2)
    easy_axis /= np.linalg.norm(easy_axis)
    secondary_axis = np.array([-easy_axis[1], easy_axis[0]])
    easy_jitter = world_rng.uniform(0.90, 1.10)
    overlap_jitter = world_rng.uniform(0.90, 1.10)
    secondary_sign = world_rng.choice((-1.0, 1.0))
    means = {
        'positive_easy': config['easy_separation'] * easy_jitter * easy_axis - secondary_sign * config['easy_secondary_conflict'] * secondary_axis,
        'negative_easy': -config['easy_separation'] * easy_jitter * easy_axis + secondary_sign * config['easy_secondary_conflict'] * secondary_axis,
        'positive_overlap': config['overlap_location'] * overlap_jitter * easy_axis + secondary_sign * config['secondary_separation'] * secondary_axis,
        'negative_overlap': config['overlap_location'] * overlap_jitter * easy_axis - secondary_sign * config['secondary_separation'] * secondary_axis,
    }
    rotation = _orthogonal(world_rng, config['n_features'])
    splits = {}
    for role in ('train', 'validation', 'test') if include_test else ('train', 'validation'):
        splits[role] = _draw_split(sample_rng, config, means, rotation, config['split_sizes'][role])
    train_x = splits['train'][0]
    train_mean = train_x.mean(axis=0, dtype=np.float64)
    train_sd = train_x.std(axis=0, dtype=np.float64)
    train_sd = np.where(train_sd < 1e-6, 1.0, train_sd)
    arrays = {}
    for role, (x, y) in splits.items():
        arrays[f'{role}_x'] = ((x - train_mean) / train_sd).astype(np.float32)
        arrays[f'{role}_y'] = y
    init_rng = np.random.default_rng(1000000 + seed)
    bound = 1.0 / math.sqrt(config['n_features'])
    arrays['initial_weight'] = init_rng.uniform(-bound, bound, size=config['n_features']).astype(np.float32)
    arrays['initial_bias'] = np.asarray(init_rng.uniform(-bound, bound), dtype=np.float32)
    return arrays
