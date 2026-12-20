import hashlib, math
import torch
from .loss import AdaptiveRankLoss


class BoundaryFree(AdaptiveRankLoss):
    def __init__(self, seed, **config):
        super().__init__(**config)
        self.selection_seed = seed
        self.update = 0

        for key in ["cached_tau", "raw_tau", "threshold_history", "history_update_count"]:
            delattr(self, key)

    def _compute_adaptive_scale(self, *a):
        raise AssertionError("000 cannot use boundary weights")

    def _estimate_operating_threshold(self, *a):
        raise AssertionError("000 cannot estimate boundary")

    def _update_cached_threshold(self, *a):
        raise AssertionError("000 cannot update boundary")

    def get_cached_tau(self):
        return float("nan")

    def update_history(self, scores, labels):
        self.prev_scores = scores.detach().float().cpu()
        self.prev_labels = labels.detach().float().cpu()

    def forward(self, current_scores, current_labels, margin):
        s, y = current_scores, current_labels
        p = s[y >= 0.5]
        u = s[y < 0.5]
        zero = s.sum() * 0 + margin * 0
        historical = zero
        if p.numel() and u.numel() and self.prev_scores is not None:
            h = self.prev_scores.detach().to(s)
            hy = self.prev_labels.to(y)
            hp, hn = self._subsample_history(h[hy >= 0.5], h[hy < 0.5], s.device)
            if hn.numel():
                historical = historical + (hn[None, :] - p[:, None] + margin).clamp(
                    min=0
                ).square().sum() / max(1, self.max_prev_targets)
            if hp.numel():
                historical = historical + (u[:, None] - hp[None, :] + margin).clamp(
                    min=0
                ).square().sum() / max(1, self.max_prev_decoys)
        ranked = zero
        if p.numel() and u.numel():
            generator = torch.Generator(device=s.device)
            key = f"prsm_boundary_free_random_negative:{self.selection_seed}:{self.update}"
            generator.manual_seed(
                int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (2**63 - 1)
            )
            ids = torch.randperm(u.numel(), generator=generator, device=s.device)[
                : min(self.current_hard_negatives, u.numel())
            ]
            neg = u[ids]
            self.last_selected = ids.detach().clone()
            with torch.no_grad():
                v = torch.sigmoid((neg[None, :] - p[:, None] + margin) / self.violation_temperature)
                w = 1 + self.boundary_negative_weight * v
            logits = (neg[None, :] - p[:, None] + margin) / self.soft_rank_temperature + torch.log(
                w
            )
            ranked = torch.logsumexp(torch.cat([torch.zeros_like(p[:, None]), logits], 1), 1).mean()
        self.update += 1
        self.last_components = {
            "history": historical.detach(),
            "current_listwise": ranked.detach(),
            "current_gap": zero.detach(),
            "current_weighted": (self.current_pair_weight * ranked).detach(),
        }
        return self.history_pair_weight * historical + self.current_pair_weight * ranked


class BatchOnly(AdaptiveRankLoss):
    def __init__(self, **config):
        super().__init__(**config)
        self.epoch = 0
        for key in [
            "prev_scores",
            "prev_labels",
            "cached_tau",
            "raw_tau",
            "threshold_history",
            "history_update_count",
        ]:
            delattr(self, key)

    def initialize_history(self, *a):
        pass

    def update_history(self, *a):
        self.epoch += 1

    def get_cached_tau(self):
        return float("nan")

    def _update_cached_threshold(self, *a):
        raise AssertionError("local cannot update history/EMA")

    def _subsample_history(self, *a):
        raise AssertionError("local cannot sample history")

    def _compute_adaptive_scale(self, *a):
        raise AssertionError("use batch-local weights only")

    def forward(self, current_scores, current_labels, margin):
        s, y = current_scores, current_labels
        p = s[y >= 0.5]
        u = s[y < 0.5]
        zero = s.sum() * 0 + margin * 0
        if not p.numel() or not u.numel():
            self.last_components = {
                k: zero.detach()
                for k in ["history", "current_listwise", "current_gap", "current_weighted"]
            }
            self.last_fallback = False
            return zero
        with torch.no_grad():

            order = torch.argsort(s.detach(), descending=True)
            sy = y[order]
            tp = (sy >= 0.5).float().cumsum(0)
            fp = (sy < 0.5).float().cumsum(0)
            valid = (fp / (tp + self.eps) <= self.constraint_value) & (
                tp >= self.min_required_targets
            )
            self.last_fallback = not bool(valid.any())
            b = (
                s.detach()[order[torch.nonzero(valid, as_tuple=False)[-1].item()]]
                if valid.any()
                else torch.quantile(u.detach().float(), self.fallback_quantile)
            )
            if self.epoch < self.boundary_start_epoch:
                a = torch.exp(-(p.detach() - b).clamp(min=0))
            else:
                a = (
                    1
                    - self.far_below_suppression
                    * torch.sigmoid((b - p.detach() - self.lower_band) / self.lower_temperature)
                ) * torch.exp(-((p.detach() - b) / self.upper_temperature).clamp(min=0))
                a = a.clamp(self.min_pos_weight, 1)
        hist = (
            a[:, None] * (u.detach()[None, :] - p[:, None] + margin).clamp(min=0).square()
        ).sum() / max(1, self.max_prev_targets)
        hist = hist + (u[:, None] - p.detach()[None, :] + margin).clamp(min=0).square().sum() / max(
            1, self.max_prev_decoys
        )
        ids = torch.argsort(u.detach(), descending=True, stable=True)[: self.current_hard_negatives]
        neg = u[ids]
        with torch.no_grad():
            r = torch.exp(-torch.abs(neg.detach() - b) / self.lower_band)
            v = torch.sigmoid(
                (neg.detach()[None, :] - p.detach()[:, None] + margin.detach())
                / self.violation_temperature
            )
            w = 1 + self.boundary_negative_weight * r[None, :] * v
        T = self.soft_rank_temperature
        logits = (neg[None, :] - p[:, None] + margin) / T + torch.log(w)
        ranked = (
            a * torch.logsumexp(torch.cat([torch.zeros_like(p[:, None]), logits], 1), 1)
        ).mean()
        gap = (a * T * torch.nn.functional.softplus((b - p + margin) / T)).mean()
        current = self.current_pair_weight * (ranked + self.boundary_gap_weight * gap)
        self.last_boundary = b.detach()
        self.last_scale = a.detach()
        self.last_weight = w.detach()
        self.last_components = {
            "history": hist.detach(),
            "current_listwise": ranked.detach(),
            "current_gap": gap.detach(),
            "current_weighted": current.detach(),
        }
        return self.history_pair_weight * hist + current


def make_loss(config, variant, seed):
    if variant == "P002":
        return AdaptiveRankLoss(**config)
    if variant == "P000":
        return BoundaryFree(seed, **config)
    if variant == "P001":
        return BatchOnly(**config)
    raise ValueError(variant)
