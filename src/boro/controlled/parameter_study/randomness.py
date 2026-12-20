from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

import torch


def derive_seed(namespace: str, *keys) -> int:

    if not isinstance(namespace, str) or not namespace:
        raise ValueError("Random stream namespace must be a nonempty string")
    raw = json.dumps(["boro_controlled_rng_v3", namespace, *keys],
                     ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big", signed=False) % (2**63)


def generator(namespace: str, *keys) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(derive_seed(namespace, *keys))


def epoch_permutation(data_seed: int, epoch: int, n: int) -> torch.Tensor:
    if isinstance(n, bool) or int(n) != n or n < 0:
        raise ValueError("Permutation length must be a nonnegative integer")
    if isinstance(epoch, bool) or int(epoch) != epoch or epoch < 0:
        raise ValueError("Epoch must be a nonnegative integer")
    return torch.randperm(int(n), generator=generator("minibatch", int(data_seed), 0, int(epoch)))


def _caps(caps) -> tuple[int, int]:
    if isinstance(caps, Mapping):
        if "positive" in caps and "negative" in caps:
            values = caps["positive"], caps["negative"]
        elif "max_prev_positives" in caps and "max_prev_negatives" in caps:
            values = caps["max_prev_positives"], caps["max_prev_negatives"]
        else:
            raise ValueError("Caps need positive/negative or max_prev_positives/max_prev_negatives")
    elif isinstance(caps, Sequence) and not isinstance(caps, (str, bytes)) and len(caps) == 2:
        values = caps
    else:
        raise ValueError("Caps must be a two-item sequence or a role mapping")
    if any(isinstance(v, bool) or int(v) != v for v in values):
        raise ValueError("History caps must be integers; <=0 denotes the full pool")
    return int(values[0]), int(values[1])


def history_indices(labels, caps, data_seed: int, global_update: int) -> dict[str, torch.Tensor]:

    if isinstance(global_update, bool) or int(global_update) != global_update or global_update < 0:
        raise ValueError("Global update must be a nonnegative integer")
    labels = torch.as_tensor(labels).detach().cpu().reshape(-1)
    positive = labels >= .5
    cap_pos, cap_neg = _caps(caps)
    result = {}
    for role, mask, cap in (("positive", positive, cap_pos), ("negative", ~positive, cap_neg)):
        ids = torch.nonzero(mask, as_tuple=False).reshape(-1).to(dtype=torch.long)
        if cap > 0 and ids.numel() > cap:
            rng = generator("history_sampling", int(data_seed), 0, int(global_update), role)
            ids = ids[torch.randperm(ids.numel(), generator=rng)[:cap]]
        result[role] = ids
    return result
