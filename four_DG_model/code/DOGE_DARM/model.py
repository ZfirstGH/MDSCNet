"""Dependency-free implementation of the DARM objective.

The upstream implementation treats the final-layer weights as prototypes and
jointly optimizes ItP, ItI and PtP distances.  The public forward interface is
used only by this folder's training script; the distance losses are kept intact.
"""
import torch
from torch import nn
import torch.nn.functional as F


class LeNet1D(nn.Module):
    def __init__(self, feat_dim=84):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(1, 6, 5), nn.BatchNorm1d(6),
                                   nn.ReLU(), nn.MaxPool1d(2, 2))
        self.conv2 = nn.Sequential(nn.Conv1d(6, 16, 5), nn.BatchNorm1d(16),
                                   nn.ReLU(), nn.AdaptiveMaxPool1d(25))
        self.fc = nn.Sequential(nn.Linear(16 * 25, 120), nn.ReLU(),
                                nn.Linear(120, feat_dim), nn.ReLU())
        self.n_outputs = feat_dim

    def forward(self, x):
        return self.fc(self.conv2(self.conv1(x)).flatten(1))


class DARMNet(nn.Module):
    def __init__(self, n_classes=10, n_domains=2, input_length=1024, feat_dim=84,
                 distance="l2", temperature=1.0, base_temperature=1.0,
                 pair_reserve_rate=0.0, loss_ii_weight=1.0,
                 loss_pp_weight=1.0, warm_up_ii=100, warm_up_pp=100,
                 prototype_device=None):
        super().__init__()
        self.n_classes, self.n_domains = n_classes, n_domains
        self.distance = distance
        self.temperature, self.base_temperature = temperature, base_temperature
        self.pair_reserve_rate = pair_reserve_rate
        self.loss_ii_weight, self.loss_pp_weight = loss_ii_weight, loss_pp_weight
        self.warm_up_ii, self.warm_up_pp = warm_up_ii, warm_up_pp
        self.register_buffer('update_count', torch.tensor([0]))
        self.featurizer = LeNet1D(feat_dim)
        # Released get_nets initializes an ordinary Linear head and discards
        # it before constructing PrototypeClassifier. Preserve those CPU RNG
        # draws without adding the unused head to this model or optimizer.
        nn.Linear(feat_dim, n_classes)
        # The author draws randn on CPU, moves it to CUDA, then performs
        # Kaiming initialization on CUDA. Training passes the selected device;
        # CPU execution keeps the same sequence with a CPU fallback.
        initial = torch.randn(n_classes, feat_dim)
        if prototype_device is not None:
            initial = initial.to(prototype_device)
        self.prototypes = nn.Parameter(initial)
        nn.init.kaiming_normal_(self.prototypes)

    def _dist(self, a, b):
        if self.distance == "l1":
            return torch.cdist(a, b, p=1)
        if self.distance == "cosine":
            return 1.0 - F.normalize(a, dim=1) @ F.normalize(b, dim=1).T
        return torch.cdist(a, b, p=2)

    def _loss_pp(self):
        logits = -self._dist(self.prototypes, self.prototypes) / self.temperature
        mask = ~torch.eye(self.n_classes, dtype=torch.bool, device=logits.device)
        logits = logits - logits.max(1, keepdim=True).values.detach()
        # Reference code averages the non-self partition before log1p.
        return torch.log(1 + (torch.exp(logits) * mask).sum(1).mean())

    def _loss_ii(self, z, y, domains):
        n = len(z)
        if n < 2:
            return z.new_zeros(())
        same_cls = y[:, None].eq(y[None, :])
        diff_dom = domains[:, None].ne(domains[None, :])
        no_self = ~torch.eye(n, dtype=torch.bool, device=z.device)
        reserve = torch.rand(n, n, device=z.device) < self.pair_reserve_rate
        positive = no_self & same_cls & (diff_dom | reserve)
        if not positive.any():
            return z.new_zeros(())
        logits = (-self._dist(z, z) / self.temperature) * no_self
        logits = logits - logits.max(1, keepdim=True).values.detach()
        denom = (torch.exp(logits) * no_self).sum(1, keepdim=True)
        log_prob = torch.log(denom) - logits
        count = positive.sum(1)
        valid = count > 0
        per_anchor = ((log_prob[valid] * positive[valid]).sum(1) /
                      count[valid]) * (self.temperature / self.base_temperature)
        # Match the released implementation's ``finite_mean``.  A single
        # degenerate anchor must not turn an otherwise valid batch into NaN.
        finite = torch.isfinite(per_anchor)
        if not finite.any():
            return z.new_zeros(())
        return per_anchor[finite].mean()

    def forward(self, x, context=None):
        z = self.featurizer(x)
        logits = -self._dist(z, self.prototypes)
        if context is None:
            return logits
        y, domains = context
        ip = F.cross_entropy(logits, y)
        ii = self._loss_ii(z, y, domains)
        pp = self._loss_pp()
        self.last_loss_terms = {"ip": ip, "ii": ii, "pp": pp}
        w_ii = self.loss_ii_weight if self.update_count >= self.warm_up_ii else 1.0
        w_pp = self.loss_pp_weight if self.update_count >= self.warm_up_pp else 1.0
        self.update_count += 1
        # The local training script supplies the pooled ERM CE.  The upstream
        # DARM update is CE + weighted ItI + weighted PtP, so return only the
        # two non-ERM terms here (returning ``ip`` would double-count CE).
        return logits, w_ii * ii + w_pp * pp
