"""SCRL: author augmentation, causal factorization and affinity mining."""
import torch
import copy
from torch import nn
import torch.nn.functional as F
from layers import Residual1D
from CIR_data_utils import amplitude_intervention
from indicator import train_indicator


class SCRLNet(nn.Module):
    def __init__(self, n_classes=10, n_domains=2, input_length=1024,
                 feat_dim=32, sigma=2.0, q=0.7, xi=0.001,
                 alpha=1.0, beta=1.0, mask_ratio=0.2):
        super().__init__()
        self.sigma, self.q, self.xi = sigma, q, xi
        self.alpha, self.beta, self.mask_ratio = alpha, beta, mask_ratio
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 16, 3, padding=1, bias=False), nn.BatchNorm1d(16), nn.ReLU(inplace=True),
            Residual1D(16, 16), Residual1D(16, 32, stride=2),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            # The released ResNet1D returns the 32 pooled channels directly;
            # there is no post-GAP projection. Keep a projection only for an
            # explicitly non-author feature width.
            nn.Identity() if int(feat_dim) == 32 else nn.Linear(32, feat_dim))
        self.classifier = nn.Sequential(nn.Linear(feat_dim, 16), nn.BatchNorm1d(16),
                                        nn.ReLU(inplace=True), nn.Linear(16, n_classes))
        # The released pipeline pretrains a *separate* SCRL-shaped indicator
        # network with GCE, then uses its class posteriors for triplet mining.
        self.indicator_encoder = copy.deepcopy(self.encoder)
        # Copy both parts: the public indicator entry initializes ONE fresh
        # encoder/classifier. A second randomly initialized head here would
        # consume extra RNG draws and change indicator/trial initialization.
        self.indicator = copy.deepcopy(self.classifier)
        self._pool_x = self._pool_y = self._pool_prob = None

    def train(self, mode=True):
        super().train(mode)
        # The indicator supplies fixed precomputed posteriors. Parent train()
        # must not reactivate its BatchNorm after auxiliary pretraining.
        indicator_parameters = (list(self.indicator_encoder.parameters()) +
                                list(self.indicator.parameters()))
        if not any(parameter.requires_grad for parameter in indicator_parameters):
            self.indicator_encoder.eval()
            self.indicator.eval()
        return self

    def pretrain(self, loaders, device, validation_loaders=None,
                 evaluation_device='cpu'):
        """Pretrain the biased similarity indicator with generalized CE."""
        xs, ys = [], []
        for dl in loaders:
            # Use every source-training sample exactly once when building
            # the indicator/probability pool.  Iterating the class-balanced
            # sampler here would duplicate some samples and omit others,
            # unlike the author's entropy_dataloader over the full pool.
            tensors = getattr(dl.dataset, "tensors", None)
            if tensors is not None and len(tensors) >= 2:
                xs.append(tensors[0]); ys.append(tensors[1])
            else:
                for xb, yb, _ in dl:
                    xs.append(xb); ys.append(yb)
        if not xs:
            return
        pool_x, pool_y = torch.cat(xs), torch.cat(ys)
        pool_prob, self.indicator_history = train_indicator(
            self.indicator_encoder, self.indicator, pool_x, pool_y, device,
            epochs=int(getattr(self, 'indicator_epochs', 20)),
            batch_size=int(getattr(self, 'indicator_batch_size', 128)),
            lr=float(getattr(self, 'indicator_lr', .01)), q=self.q,
            step_size=int(getattr(self, 'indicator_scheduler_step_size', 100)),
            gamma=float(getattr(self, 'indicator_scheduler_gamma', .5)),
            validation_loaders=validation_loaders, evaluation_device=evaluation_device)
        self._pool_x, self._pool_y, self._pool_prob = pool_x.cpu(), pool_y.cpu(), pool_prob

    def _intervene(self, x):
        return amplitude_intervention(x, self.sigma)

    @staticmethod
    def _clip_probability(p, rate=0.75):
        """Exact torch equivalent of the released clip_probability()."""
        if not torch.isfinite(p).all():
            raise FloatingPointError(
                "SCRL affinity sampling received non-finite probabilities"
            )
        zero_rate = (p == 0).float().mean().item()
        hi_q, lo_q = max(zero_rate, rate), max(zero_rate, 1.0 - rate)
        hi = torch.quantile(p, hi_q).clamp_min(1e-20)
        lo = torch.quantile(p, lo_q).clamp_min(1e-20)
        p = p.clamp(lo, hi)
        p = torch.exp(p / p.max().clamp_min(1e-20))
        p = p / p.sum().clamp_min(1e-20)
        if not torch.isfinite(p).all() or (p < 0).any():
            raise FloatingPointError(
                "SCRL affinity sampling produced invalid probabilities"
            )
        return p

    def _factorization_loss(self, z, z_aug):
        # Exact released feature_masking + factorization_loss implementation.
        mask = (torch.rand(z.shape) > self.mask_ratio).float().to(z.device)
        a, b = z * mask, z_aug * mask
        a = (a - a.mean(0)) / (a.std(0) + 1e-6)
        b = (b - b.mean(0)) / (b.std(0) + 1e-6)
        c = a.T @ b / max(len(a), 1)
        diag = torch.diagonal(c).add_(-1).pow_(2).mean()
        off = c.flatten()[:-1].view(c.shape[0] - 1, c.shape[0] + 1)[:, 1:].flatten().pow_(2).mean()
        return diag + 0.005 * off

    def _affinity_loss(self, z, y, sample_indices=None):
        anchors, pos, neg = [], [], []
        pos_raw, neg_raw = [], []
        pool_ready = self._pool_x is not None and self._pool_prob is not None
        for i in range(len(y)):
            if pool_ready:
                yi = int(y[i])
                same = torch.nonzero(self._pool_y == yi, as_tuple=False).flatten()
                # CIR_dataloader excludes the current dataset index, not all
                # numerically identical signals, from the positive set.
                if sample_indices is not None:
                    anchor_index = int(sample_indices[i])
                    if 0 <= anchor_index < len(self._pool_y):
                        same = same[same != anchor_index]
                different = torch.nonzero(self._pool_y != yi, as_tuple=False).flatten()
                if same.numel() > 0 and different.numel() > 0:
                    # Indicator posterior supplies the similarity-aware
                    # sampling probabilities (with a small floor).
                    # Positives are sampled by 1-p(y_i) and negatives by
                    # p(y_i), followed by quantile pruning (paper Eqs. 9-11).
                    wp = 1.0 - self._pool_prob[same, yi]
                    wn = self._pool_prob[different, yi]
                    # Released ``clip_probability`` uses the 25/75% bounds
                    # (rate=.75), independently of the GCE q=.7.
                    wp = self._clip_probability(wp)
                    wn = self._clip_probability(wn)
                    pi = same[torch.multinomial(wp, 1)]
                    ni = different[torch.multinomial(wn, 1)]
                    pos_raw.append(self._pool_x[pi].squeeze(0))
                    neg_raw.append(self._pool_x[ni].squeeze(0))
                    anchors.append(z[i])
            else:
                same = torch.nonzero(y == y[i], as_tuple=False).flatten()
                same = same[same != i]
                different = torch.nonzero(y != y[i], as_tuple=False).flatten()
                if same.numel() and different.numel():
                    pos.append(z[same[torch.randint(len(same), (1,), device=z.device)]].squeeze(0))
                    neg.append(z[different[torch.randint(len(different), (1,), device=z.device)]].squeeze(0))
                    anchors.append(z[i])
        if not (pos_raw if pool_ready else pos):
            return z.new_zeros(())
        if pool_ready:
            # Encode sampled pairs in two batched calls rather than one call
            # per anchor; this is equivalent to the released DataLoader path.
            zp = self.encoder(torch.stack(pos_raw).to(z.device).unsqueeze(1))
            self.classifier(zp)
            zn = self.encoder(torch.stack(neg_raw).to(z.device).unsqueeze(1))
            self.classifier(zn)
        else:
            zp, zn = torch.stack(pos), torch.stack(neg)
        anchor = torch.stack(anchors)
        return F.triplet_margin_loss(anchor, zp, zn, margin=self.xi)

    def forward(self, x, context=None):
        z = self.encoder(x)
        logits = self.classifier(z)
        if context is None:
            return logits
        labels, sample_indices, *prepared_views = context
        # Released LoadDataset returns ``aug_x_data`` produced by Fourier
        # amplitude intervention.  The separately sampled ``x_data_aug`` in
        # that file is unused (its mixup line is commented out).
        x_aug = prepared_views[0] if prepared_views else self._intervene(x)
        z_aug = self.encoder(x_aug)
        aug_logits = self.classifier(z_aug)
        if prepared_views:
            # CIRtrainer executes the complete model for all four views.
            # Classification outputs for pos/neg are unused, but BN updates
            # in the classifier must still occur in the released order.
            zp = self.encoder(prepared_views[1]); self.classifier(zp)
            zn = self.encoder(prepared_views[2]); self.classifier(zn)
        raw_ce = F.cross_entropy(logits, labels)
        augmented_ce = F.cross_entropy(aug_logits, labels)
        lc = raw_ce + augmented_ce
        lf = self._factorization_loss(z, z_aug)
        lt = (F.triplet_margin_loss(z, zp, zn, margin=self.xi) if prepared_views
              else self._affinity_loss(z, labels, sample_indices))
        # Preserve the released trainer's graph construction and addition
        # order: all four forwards, (raw CE + augmented CE), factorization,
        # triplet, then classification + factorization + triplet. Regrouping
        # the sum changes floating-point gradient accumulation under Adam.
        self.last_total_loss = lc + self.alpha * lf + self.beta * lt
        self.last_classification_loss = lc.detach()
        self.last_loss_terms = {
            "raw_ce": raw_ce.detach(),
            "augmented_ce": augmented_ce.detach(),
            "factorization": lf.detach(),
            "affinity": lt.detach(),
        }
        # Retained only for opt-in gradient diagnostics in train.py.
        self._last_loss_tensors = {
            "raw_ce": raw_ce,
            "augmented_ce": augmented_ce,
            "factorization": lf,
            "affinity": lt,
        }
        # Compatibility return for callers adding raw CE. Production train.py
        # consumes last_total_loss directly to preserve the author's graph.
        return logits, augmented_ce + self.alpha * lf + self.beta * lt
