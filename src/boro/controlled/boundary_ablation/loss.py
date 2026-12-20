from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_curve

class NumericalFailure(RuntimeError):
    pass

def require_finite(name, *values):
    for value in values:
        if value is not None and isinstance(value, torch.Tensor) and (not torch.isfinite(value).all()):
            raise NumericalFailure('Nonfinite before sanitization: ' + name)

class BOROLoss(nn.Module):

    def __init__(self, target_precision: float=0.95, initial_margin: float=0.2, positive_pair_weight: float=1.0, negative_pair_weight: float=1.0, history_pair_weight: float=1.0, current_pair_weight: float=1.0, scale_mode: str='boundary_band', upper_temperature: float=1.0, lower_temperature: float=1.0, lower_band: float=0.5, min_pos_weight: float=0.35, far_below_suppression: float=0.1, boundary_start_epoch: int=3, threshold_momentum: float=0.5, max_prev_positives: int=5000, max_prev_negatives: int=5000, use_negative_scale: bool=False, negative_temperature: float=1.0, min_negative_weight: float=0.05, current_hard_negatives: int=64, soft_rank_temperature: float=1.0, boundary_negative_weight: float=1.0, boundary_gap_weight: float=1.0):
        super().__init__()
        min_pos_weight = float(min_pos_weight)
        if not 0.0 < min_pos_weight <= 1.0:
            raise ValueError('min_pos_weight must satisfy 0 < min_pos_weight <= 1 for BORO.')
        self.target_precision = float(target_precision)
        self.positive_pair_weight = float(positive_pair_weight)
        self.negative_pair_weight = float(negative_pair_weight)
        self.history_pair_weight = float(history_pair_weight)
        self.current_pair_weight = float(current_pair_weight)
        self.scale_mode = str(scale_mode)
        self.upper_temperature = max(float(upper_temperature), 1e-06)
        self.lower_temperature = max(float(lower_temperature), 1e-06)
        self.lower_band = float(lower_band)
        self.min_pos_weight = min_pos_weight
        self.far_below_suppression = float(np.clip(far_below_suppression, 0.0, 0.95))
        self.boundary_start_epoch = int(max(boundary_start_epoch, 0))
        self.threshold_momentum = float(threshold_momentum)
        self.max_prev_positives = int(max_prev_positives)
        self.max_prev_negatives = int(max_prev_negatives)
        self.use_negative_scale = bool(use_negative_scale)
        self.negative_temperature = max(float(negative_temperature), 1e-06)
        self.min_negative_weight = float(np.clip(min_negative_weight, 0.0, 1.0))
        self.current_hard_negatives = int(max(current_hard_negatives, 0))
        self.soft_rank_temperature = max(float(soft_rank_temperature), 1e-06)
        self.boundary_negative_weight = float(max(boundary_negative_weight, 0.0))
        self.boundary_gap_weight = float(max(boundary_gap_weight, 0.0))
        self.margin = nn.Parameter(torch.tensor(float(initial_margin), dtype=torch.float32))
        self.prev_scores: torch.Tensor | None = None
        self.prev_labels: torch.Tensor | None = None
        self.raw_tau_p: float | None = None
        self.tau_p: float | None = None
        self.history_update_count = 0
        self.fixed_history_indices = None

    def update_history(self, scores: torch.Tensor, labels: torch.Tensor) -> float:
        self.prev_scores = scores.detach().float().cpu()
        self.prev_labels = labels.detach().float().cpu()
        raw_tau = self._compute_precision_threshold(self.prev_scores, self.prev_labels)
        self.raw_tau_p = raw_tau
        if self.tau_p is None or self.threshold_momentum <= 0.0:
            self.tau_p = raw_tau
        else:
            self.tau_p = self.threshold_momentum * self.tau_p + (1.0 - self.threshold_momentum) * raw_tau
        self.history_update_count += 1
        return float(self.tau_p)

    def clamp_margin_(self) -> None:
        with torch.no_grad():
            self.margin.clamp_(min=0.0)

    def initialize_history(self, labels: torch.Tensor, seed: int=0) -> None:
        labels = labels.detach().float().view(-1).cpu()
        generator = torch.Generator(device='cpu')
        generator.manual_seed(int(seed))
        self.prev_scores = torch.rand(labels.numel(), generator=generator).float().cpu() * 0.5
        self.prev_labels = labels
        self.raw_tau_p = None
        self.tau_p = None
        self.history_update_count = 0

    def _compute_precision_threshold(self, scores: torch.Tensor, labels: torch.Tensor) -> float:
        y = labels.detach().cpu().numpy().astype(int)
        s = scores.detach().cpu().numpy().astype(float)
        precision, recall, thresholds = precision_recall_curve(y, s)
        valid = np.flatnonzero(precision[:-1] >= self.target_precision)
        if valid.size > 0:
            best = valid[np.argmax(recall[:-1][valid])]
            return float(thresholds[best])
        positives = s[y == 1]
        if positives.size > 0:
            return float(np.max(positives))
        return float(np.max(s))

    def _adaptive_scale(self, current_pos: torch.Tensor) -> torch.Tensor:
        if current_pos.numel() == 0 or self.tau_p is None:
            return torch.ones_like(current_pos)
        tau = torch.tensor(float(self.tau_p), device=current_pos.device, dtype=current_pos.dtype)
        scale_scores = current_pos.detach()
        if self.scale_mode == 'operating_exp' or self.history_update_count < self.boundary_start_epoch:
            excess = torch.clamp(scale_scores - tau, min=0.0)
            return torch.exp(-excess / self.upper_temperature)
        if self.scale_mode != 'boundary_band':
            raise ValueError(f'Unsupported scale_mode: {self.scale_mode}')
        above_decay = torch.exp(-torch.clamp(scale_scores - tau, min=0.0) / self.upper_temperature)
        far_below_gate = torch.sigmoid((tau - scale_scores - self.lower_band) / self.lower_temperature)
        below_factor = 1.0 - self.far_below_suppression * far_below_gate
        scale = below_factor * above_decay
        return torch.clamp(scale, min=self.min_pos_weight, max=1.0)

    def _negative_scale(self, current_neg: torch.Tensor) -> torch.Tensor:
        if not self.use_negative_scale or current_neg.numel() == 0 or self.tau_p is None:
            return torch.ones_like(current_neg)
        tau = torch.tensor(float(self.tau_p), device=current_neg.device, dtype=current_neg.dtype)
        gate = torch.sigmoid((current_neg.detach() - tau) / self.negative_temperature)
        scale = self.min_negative_weight + (1.0 - self.min_negative_weight) * gate
        return torch.clamp(scale, min=self.min_negative_weight, max=1.0)

    def _boundary_value(self, reference_neg: torch.Tensor, fallback_scores: torch.Tensor) -> torch.Tensor:
        if self.tau_p is not None:
            return torch.tensor(float(self.tau_p), device=fallback_scores.device, dtype=fallback_scores.dtype)
        if reference_neg.numel() > 0:
            return torch.quantile(reference_neg.detach().float().to(fallback_scores.device), q=0.95).to(fallback_scores.dtype)
        return fallback_scores.detach().mean()

    def set_history_indices(self, indices):
        self.fixed_history_indices = None if indices is None else {k: v.detach().long().cpu().clone() for k, v in indices.items()}

    def _history_subset(self, prev_scores, prev_labels, role, cap):
        mask = prev_labels >= 0.5 if role == 'positive' else prev_labels < 0.5
        available = torch.nonzero(mask, as_tuple=False).view(-1)
        if self.fixed_history_indices is None:
            indices = available
            if cap > 0 and available.numel() > cap:
                indices = available[torch.randperm(available.numel(), device=available.device)[:cap]]
        else:
            indices = self.fixed_history_indices[role].to(prev_scores.device)
            expected = available.numel() if cap <= 0 else min(available.numel(), cap)
            if indices.numel() != expected or torch.unique(indices).numel() != indices.numel():
                raise ValueError('History index count/uniqueness mismatch')
            if indices.numel() and (indices.min() < 0 or indices.max() >= prev_scores.numel() or (not mask[indices].all())):
                raise ValueError('History index label/range mismatch')
            if expected == available.numel() and (not torch.equal(indices, available)):
                raise ValueError('Full-pool history must preserve source order')
        return (prev_scores[indices], indices)

    def forward(self, current_scores, current_labels):
        require_finite('input', current_scores, self.margin)
        labels = current_labels.float()
        require_finite('labels', labels, self.prev_labels)
        positive = labels >= 0.5
        pi = torch.nonzero(positive, as_tuple=False).view(-1)
        ni = torch.nonzero(~positive, as_tuple=False).view(-1)
        p = current_scores[positive]
        u = current_scores[~positive]
        margin = torch.clamp(self.margin, min=0.0)
        zero = current_scores.sum() * 0.0
        hp = hn = zero
        history_components = []
        prev_neg = u.detach()
        prev_pos = current_scores.new_empty((0,))
        hip = hin = torch.empty(0, dtype=torch.long, device=current_scores.device)
        hinge_p = current_scores.new_empty((p.numel(), 0))
        hinge_n = current_scores.new_empty((u.numel(), 0))
        a = self._adaptive_scale(p)
        if self.prev_scores is not None and self.prev_labels is not None:
            ps = self.prev_scores.to(current_scores.device)
            pl = self.prev_labels.to(current_scores.device)
            require_finite('history', ps)
            prev_pos, hip = self._history_subset(ps, pl, 'positive', self.max_prev_positives)
            prev_neg, hin = self._history_subset(ps, pl, 'negative', self.max_prev_negatives)
            if p.numel() > 0 and prev_neg.numel() > 0:
                diff = prev_neg.view(1, -1) - p.view(-1, 1) + margin
                hinge_p = torch.clamp(diff, min=0.0)
                hinge_sq = hinge_p.pow(2)
                scale = self._adaptive_scale(p).view(-1, 1)
                hp = self.positive_pair_weight * (hinge_sq * scale).mean()
                history_components.append(hp)
            if u.numel() > 0 and prev_pos.numel() > 0:
                diff = u.view(-1, 1) - prev_pos.view(1, -1) + margin
                hinge_n = torch.clamp(diff, min=0.0)
                hinge_sq = hinge_n.pow(2)
                if self.use_negative_scale:
                    hinge_sq = hinge_sq * self._negative_scale(u).view(-1, 1)
                hn = self.negative_pair_weight * hinge_sq.mean()
                history_components.append(hn)
        history_loss = torch.stack(history_components).sum() if history_components else current_scores.sum() * 1e-09
        lr = lg = zero
        boundary = None
        r = current_scores.new_empty((0,))
        v = w = current_scores.new_empty((p.numel(), 0))
        logits = current_scores.new_empty((p.numel(), 0))
        listwise = gap = current_scores.new_empty((0,))
        selected = ni[:0]
        residual = self.history_pair_weight * history_loss if not history_components else zero
        if p.numel() == 0 or u.numel() == 0:
            current_loss = p.sum() * 1e-09 if p.numel() else u.sum() * 1e-09
            residual = residual + self.current_pair_weight * current_loss
        else:
            if self.current_hard_negatives <= 0 or u.numel() <= self.current_hard_negatives:
                selected_local = torch.arange(u.numel(), device=u.device)
                selected_neg = u
            else:
                top = torch.topk(u, k=self.current_hard_negatives)
                selected_neg = top.values
                selected_local = top.indices
            selected = ni[selected_local]
            margin = torch.clamp(self.margin, min=0.0)
            temperature = torch.tensor(self.soft_rank_temperature, device=p.device, dtype=p.dtype)
            boundary = self._boundary_value(prev_neg, u)
            scale = self._adaptive_scale(p)
            a = scale
            band_width = max(abs(self.lower_band), 1e-06)
            with torch.no_grad():
                r = torch.exp(-torch.abs(selected_neg.detach() - boundary) / band_width)
                v = torch.sigmoid((selected_neg.detach().view(1, -1) - p.detach().view(-1, 1) + margin.detach()) / self.lower_temperature)
                w = 1.0 + self.boundary_negative_weight * r.view(1, -1) * v
                logw = torch.log(torch.clamp(w, min=1e-12))
            pos_logits = p.view(-1, 1)
            neg_logits = selected_neg.view(1, -1) + margin + temperature * logw
            logits = torch.cat([pos_logits, neg_logits], dim=1) / temperature
            listwise = -torch.log_softmax(logits, dim=1)[:, 0]
            gap = temperature * torch.nn.functional.softplus((boundary + margin - p) / temperature)
            current_loss = (scale * (listwise + self.boundary_gap_weight * gap)).mean()
        raw = self.history_pair_weight * history_loss + self.current_pair_weight * current_loss
        require_finite('pre_sanitize', raw, hp, hn, current_loss, logits, a, w, hinge_p, hinge_n)
        return torch.nan_to_num(raw, nan=0.0, posinf=1000000.0, neginf=0.0)

class GlobalQuantileBORO(BOROLoss):
    def _compute_precision_threshold(self, scores, labels):
        return float(torch.quantile(scores.detach().float().cpu(), .5, interpolation="linear"))

    def _boundary_value(self, reference_neg, fallback_scores):
        if self.tau_p is not None:
            return super()._boundary_value(reference_neg, fallback_scores)
        source = self.prev_scores if self.prev_scores is not None and self.prev_scores.numel() else fallback_scores
        return torch.quantile(source.detach().float().to(fallback_scores.device), .5, interpolation="linear").to(fallback_scores.dtype)
