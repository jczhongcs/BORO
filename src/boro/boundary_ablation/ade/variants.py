import hashlib
import torch
from .loss import BOROLoss


def parameters(cfg):
    return dict(
        target_precision=cfg.loss_target_precision,
        initial_margin=0.2,
        positive_pair_weight=1.0,
        negative_pair_weight=1.0,
        history_pair_weight=cfg.boro_history_pair_weight,
        current_pair_weight=cfg.boro_current_pair_weight,
        scale_mode="boundary_band",
        upper_temperature=1.0,
        lower_temperature=1.0,
        lower_band=cfg.boro_lower_band,
        min_pos_weight=cfg.boro_min_pos_weight,
        far_below_suppression=cfg.boro_far_below_suppression,
        boundary_start_epoch=3,
        threshold_momentum=0.5,
        max_prev_positives=5000,
        max_prev_negatives=5000,
        use_negative_scale=False,
        current_hard_negatives=cfg.boro_current_hard_negatives,
        soft_rank_temperature=cfg.boro_soft_rank_temperature,
        boundary_negative_weight=cfg.boro_boundary_negative_weight,
        boundary_gap_weight=cfg.boro_boundary_gap_weight,
    )


def rank(scores_p, selected, margin, T, weights):
    logits = (
        torch.cat(
            [
                scores_p[:, None],
                selected[None, :] + margin + T * torch.log(weights.clamp(min=1e-12)),
            ],
            dim=1,
        )
        / T
    )
    return -torch.log_softmax(logits, dim=1)[:, 0]


class BoundaryFree(BOROLoss):
    def __init__(self, seed, **kw):
        super().__init__(**kw)
        self.selection_seed = seed
        self.update = 0
        for k in ["raw_tau_p", "tau_p", "history_update_count"]:
            delattr(self, k)

    def initialize_history(self, labels, seed=0):
        labels = labels.detach().float().view(-1).cpu()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        self.prev_scores = torch.rand(labels.numel(), generator=generator).float().cpu() * 0.5
        self.prev_labels = labels

    def update_history(self, scores, labels):
        self.prev_scores = scores.detach().float().cpu()
        self.prev_labels = labels.detach().float().cpu()

    def _compute_precision_threshold(self, *a):
        raise AssertionError("A000 must not estimate a boundary")

    def _adaptive_scale(self, *a):
        raise AssertionError("A000 must not use boundary positive weights")

    def _negative_scale(self, *a):
        raise AssertionError("A000 must not use boundary negative weights")

    def _boundary_value(self, *a):
        raise AssertionError("A000 must not use boundary gap or fallback")

    def _select_current_negatives(self, u):
        generator = torch.Generator(device=u.device)
        key = f"ade_boundary_free_random_negative:{self.selection_seed}:{self.update}"
        generator.manual_seed(
            int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (2**63 - 1)
        )
        k = (
            min(self.current_hard_negatives, u.numel())
            if self.current_hard_negatives > 0
            else u.numel()
        )
        ids = torch.randperm(u.numel(), generator=generator, device=u.device)[:k]
        self.last_selected = ids.detach().clone()
        return u[ids]

    def forward(self, s, y):
        p = s[y >= 0.5]
        u = s[y < 0.5]
        margin = self.margin.clamp(min=0)
        parts = []
        zero = s.sum() * 1e-9
        counts = [0, 0]
        if self.prev_scores is not None and self.prev_labels is not None:
            h = self.prev_scores.to(s.device)
            hy = self.prev_labels.to(s.device)
            hp = self._sample_history(h[hy >= 0.5], self.max_prev_positives)
            hn = self._sample_history(h[hy < 0.5], self.max_prev_negatives)
            counts = [hp.numel(), hn.numel()]
            if p.numel() and hn.numel():
                parts.append(
                    self.positive_pair_weight
                    * (hn[None, :] - p[:, None] + margin).clamp(min=0).square().mean()
                )
            if u.numel() and hp.numel():
                parts.append(
                    self.negative_pair_weight
                    * (u[:, None] - hp[None, :] + margin).clamp(min=0).square().mean()
                )
        hist = torch.stack(parts).sum() if parts else zero
        cur = p.sum() * 1e-9 if p.numel() else u.sum() * 1e-9
        wm = 1.0
        if p.numel() and u.numel():
            neg = self._select_current_negatives(u)
            with torch.no_grad():
                v = torch.sigmoid((neg[None, :] - p[:, None] + margin) / self.lower_temperature)
                w = 1 + self.boundary_negative_weight * v
            cur = rank(p, neg, margin, self.soft_rank_temperature, w).mean()
            wm = float(w.mean())
        self.update += 1
        self.last_components = dict(
            history=float(hist.detach()),
            current=float(cur.detach()),
            gap=0.0,
            scale_mean=1.0,
            scale_min=1.0,
            scale_max=1.0,
            weight_mean=wm,
            boundary=None,
            fallback=False,
            ref_pos=counts[0],
            ref_neg=counts[1],
        )
        return torch.nan_to_num(
            self.history_pair_weight * hist + self.current_pair_weight * cur,
            nan=0.0,
            posinf=1e6,
            neginf=0.0,
        )


class BatchOnly(BOROLoss):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.epoch = 0
        for k in ["prev_scores", "prev_labels", "raw_tau_p", "tau_p", "history_update_count"]:
            delattr(self, k)

    def initialize_history(self, *a, **kw):
        pass

    def update_history(self, *a, **kw):
        self.epoch += 1

    def _sample_history(self, *a):
        raise AssertionError("A001 must not sample history")

    def _adaptive_scale(self, *a):
        raise AssertionError("A001 uses batch-local weights only")

    def _boundary_value(self, *a):
        raise AssertionError("A001 must not use a cached boundary")

    def batch_weights(self, p, b):
        detached = p.detach()
        if self.epoch < self.boundary_start_epoch:
            return torch.exp(-(detached - b).clamp(min=0) / self.upper_temperature)
        above = torch.exp(-(detached - b).clamp(min=0) / self.upper_temperature)
        gate = torch.sigmoid((b - detached - self.lower_band) / self.lower_temperature)
        return ((1 - self.far_below_suppression * gate) * above).clamp(self.min_pos_weight, 1.0)

    def forward(self, s, y):
        p = s[y >= 0.5]
        u = s[y < 0.5]
        margin = self.margin.clamp(min=0)
        zero = s.sum() * 1e-9
        if not p.numel() or not u.numel():
            hist = zero
            cur = p.sum() * 1e-9 if p.numel() else u.sum() * 1e-9
            self.last_components = dict(
                history=float(hist.detach()),
                current=float(cur.detach()),
                gap=0.0,
                scale_mean=None,
                scale_min=None,
                scale_max=None,
                weight_mean=None,
                boundary=None,
                fallback=True,
                ref_pos=p.numel(),
                ref_neg=u.numel(),
            )
            return torch.nan_to_num(
                self.history_pair_weight * hist + self.current_pair_weight * cur,
                nan=0.0,
                posinf=1e6,
                neginf=0.0,
            )

        with torch.no_grad():
            from sklearn.metrics import precision_recall_curve
            import numpy as np

            precision, recall, thresholds = precision_recall_curve(
                y.detach().cpu().numpy().astype(int), s.detach().cpu().numpy().astype(float)
            )
            valid = np.flatnonzero(precision[:-1] >= self.target_precision)
            fallback = not bool(valid.size)
            raw = (
                float(thresholds[valid[np.argmax(recall[:-1][valid])]])
                if valid.size
                else float(p.detach().max())
            )
            b = torch.tensor(raw, device=s.device, dtype=s.dtype)
            a = self.batch_weights(p, b)
        pos_pairs = (u.detach()[None, :] - p[:, None] + margin).clamp(min=0).square()
        neg_pairs = (u[:, None] - p.detach()[None, :] + margin).clamp(min=0).square()
        hist = (
            self.positive_pair_weight * (a[:, None] * pos_pairs).mean()
            + self.negative_pair_weight * neg_pairs.mean()
        )
        neg = self._select_current_negatives(u)
        with torch.no_grad():
            r = torch.exp(-(neg.detach() - b).abs() / max(abs(self.lower_band), 1e-6))
            v = torch.sigmoid(
                (neg.detach()[None, :] - p.detach()[:, None] + margin.detach())
                / self.lower_temperature
            )
            w = 1 + self.boundary_negative_weight * r[None, :] * v
        ranked = rank(p, neg, margin, self.soft_rank_temperature, w)
        gap = self.soft_rank_temperature * torch.nn.functional.softplus(
            (b + margin - p) / self.soft_rank_temperature
        )
        cur = (a * (ranked + self.boundary_gap_weight * gap)).mean()
        self.last_boundary = b
        self.last_scale = a
        self.last_weight = w
        self.last_components = dict(
            history=float(hist.detach()),
            current=float(cur.detach()),
            gap=float((a * gap).mean().detach()),
            scale_mean=float(a.mean()),
            scale_min=float(a.min()),
            scale_max=float(a.max()),
            weight_mean=float(w.mean()),
            boundary=raw,
            fallback=fallback,
            ref_pos=p.numel(),
            ref_neg=u.numel(),
        )
        return torch.nan_to_num(
            self.history_pair_weight * hist + self.current_pair_weight * cur,
            nan=0.0,
            posinf=1e6,
            neginf=0.0,
        )


def make_loss(cfg, group, seed):
    kw = parameters(cfg)
    if group == "A000":
        return BoundaryFree(seed, **kw)
    if group == "A001":
        return BatchOnly(**kw)
    if group == "A002":
        return BOROLoss(**kw)
    raise ValueError(group)
