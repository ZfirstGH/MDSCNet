"""Domain Interference Suppression (DIS) training model.

This is a compact standalone translation of the paper's two-stage
teacher-student objective: a domain-supervised teacher, feature-level KD,
complementary domain supervision, class/domain adversarial branches and the
feature cosine redundancy regularizer.
"""
import torch
from torch import nn
import torch.nn.functional as F


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


def grl(x, weight=1.0):
    return _GRL.apply(x, weight)


class _Extractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 64), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 16), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveMaxPool1d(4),
            nn.Flatten(), nn.Linear(256, 256), nn.ReLU(), nn.Dropout())
    def forward(self, x):
        return self.net(x)


def _mlp(in_dim, hidden, out_dim, bn=True):
    # The paper's class/domain discriminators are three-FC heads.
    layers = [nn.Linear(in_dim, hidden)]
    if bn: layers.append(nn.BatchNorm1d(hidden))
    layers += [nn.ReLU(), nn.Linear(hidden, hidden)]
    if bn: layers.append(nn.BatchNorm1d(hidden))
    layers += [nn.ReLU(), nn.Linear(hidden, out_dim)]
    return nn.Sequential(*layers)


class DISNet(nn.Module):
    def __init__(self, n_classes=10, n_domains=2, input_length=1024,
                 lambda_kd=1.0, lambda_domain=1.0, lambda_d_adv=0.1,
                 lambda_cls_adv=0.1, lambda_reg=0.01, grl_weight=1.0):
        super().__init__()
        self.n_domains = max(int(n_domains), 1)
        self.lambda_kd = lambda_kd
        self.lambda_domain = lambda_domain
        self.lambda_d_adv = lambda_d_adv
        self.lambda_cls_adv = lambda_cls_adv
        self.lambda_reg = lambda_reg
        self.grl_weight = grl_weight
        self.student_extractor = _Extractor()
        # Author ``feat_bottleneck(type='bn')``: linear followed by BN.
        self.student_bottleneck = nn.Sequential(nn.Linear(256, 256), nn.BatchNorm1d(256))
        self.classifier = nn.Linear(128, n_classes)
        self.domain_classifier = nn.Linear(128, self.n_domains)
        self.domain_adversary = _mlp(128, 256, self.n_domains)
        self.class_adversary = _mlp(128, 256, n_classes)
        self.teacher_extractor = _Extractor()
        self.teacher_bottleneck = nn.Sequential(nn.Linear(256, 128), nn.BatchNorm1d(128))
        self.teacher_domain_classifier = nn.Linear(128, self.n_domains)

    def pretrain(self, loaders, device, *, lr=1e-2, momentum=0.9,
                 weight_decay=5e-4, validation_loaders=None):
        """Stage 1: train the condition-sensitive teacher, then put it in evaluation mode.

        The reference method does not jointly update the teacher with the
        student.  This hook is called by the local training script before the main
        optimizer is created, so teacher gradients cannot leak into stage 2.
        """
        params = list(self.teacher_extractor.parameters()) + list(self.teacher_bottleneck.parameters())
        opt = torch.optim.SGD(params + list(self.teacher_domain_classifier.parameters()),
                              lr=lr, momentum=momentum,
                              weight_decay=weight_decay, nesterov=True)
        epochs = max(1, int(getattr(self, "teacher_epochs", 100)))
        self.train(True)
        self.teacher_validation_history = []
        for epoch in range(epochs):
            for step, batches in enumerate(zip(*loaders)):
                x = torch.cat([batch[0] for batch in batches]).to(device).unsqueeze(1)
                d = torch.cat([batch[2] for batch in batches]).to(device)
                perm = torch.randperm(len(x), device=device)
                x, d = x[perm], d[perm]
                t = self.teacher_bottleneck(self.teacher_extractor(x))
                domain_loss = F.cross_entropy(
                    self.teacher_domain_classifier(t), d)
                prototype_loss = self._domain_proto_nce(
                    t, d, temperature=0.1)
                loss = 0.5 * domain_loss + prototype_loss
                for name, value in {
                        "teacher_domain": domain_loss,
                        "teacher_prototype": prototype_loss,
                        "teacher_total": loss}.items():
                    if not torch.isfinite(value).all():
                        raise FloatingPointError(
                            f"non-finite {name} during teacher pretraining "
                            f"at epoch {epoch + 1}, step {step + 1}: "
                            f"{value.detach().cpu().tolist()}")
                opt.zero_grad()
                loss.backward()
                bad = [name for name, parameter in self.named_parameters()
                       if parameter.grad is not None and
                       not torch.isfinite(parameter.grad).all()]
                if bad:
                    raise FloatingPointError(
                        "non-finite teacher gradients at epoch "
                        f"{epoch + 1}, step {step + 1}: "
                        f"{', '.join(bad[:8])}")
                opt.step()
            if validation_loaders is not None:
                self.teacher_extractor.eval(); self.teacher_bottleneck.eval()
                self.teacher_domain_classifier.eval()
                correct = total = 0; loss_sum = 0.0
                # Teacher validation is an added diagnostic; do not consume
                # training RNG through the finite DataLoader base seeds.
                cuda_devices = ([torch.device(device).index if torch.device(device).index is not None
                                 else torch.cuda.current_device()]
                                if torch.device(device).type == 'cuda' else [])
                with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
                    for loader in validation_loaders:
                        for xb, _, db in loader:
                            xb, db = xb.to(device).unsqueeze(1), db.to(device)
                            logits = self.teacher_domain_classifier(
                                self.teacher_bottleneck(self.teacher_extractor(xb)))
                            correct += (logits.argmax(1) == db).sum().item()
                            total += len(db)
                            loss_sum += F.cross_entropy(logits, db, reduction='sum').item()
                if total == 0 or not torch.isfinite(torch.tensor(loss_sum)):
                    raise FloatingPointError("invalid teacher validation result")
                self.teacher_validation_history.append({
                    'epoch': epoch + 1, 'label_space': 'source_domain',
                    'source_validation_accuracy': correct / total,
                    'source_validation_loss': loss_sum / total,
                    'learning_rate': opt.param_groups[0]['lr']})
                self.teacher_extractor.train(); self.teacher_bottleneck.train()
                self.teacher_domain_classifier.train()
        for module in (self.teacher_extractor, self.teacher_bottleneck,
                       self.teacher_domain_classifier):
            module.eval()

    @staticmethod
    def _domain_proto_nce(z, labels, temperature=0.1):
        z = F.normalize(z, dim=1)
        _, inverse = torch.unique(labels, return_inverse=True)
        k, c = int(inverse.max().item()) + 1, z.shape[1]
        proto = z.new_zeros((k, c))
        counts = z.new_zeros(k)
        # CUDA index_add_ otherwise varies the accumulation order when
        # several samples contribute to the same domain prototype.
        enable_for_reduction = z.is_cuda and not torch.are_deterministic_algorithms_enabled()
        if enable_for_reduction:
            warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
            torch.use_deterministic_algorithms(True)
        try:
            proto.index_add_(0, inverse, z)
            counts.index_add_(0, inverse, z.new_ones(len(z)))
        finally:
            if enable_for_reduction:
                torch.use_deterministic_algorithms(False, warn_only=warn_only)
        proto = F.normalize(proto / counts[:, None].clamp_min(1.), dim=1)
        return F.cross_entropy(z @ proto.T / temperature, inverse)

    @staticmethod
    def _contrastive(z, labels, temperature=0.07):
        z = F.normalize(z, dim=1)
        logits = z @ z.T / temperature
        n = len(z)
        keep = ~torch.eye(n, dtype=torch.bool, device=z.device)
        pos = labels[:, None].eq(labels[None, :]) & keep
        logits = logits - logits.max(1, keepdim=True).values.detach()
        log_prob = logits - torch.log((torch.exp(logits) * keep).sum(1, keepdim=True).clamp_min(1e-12))
        cnt = pos.sum(1)
        valid = cnt > 0
        if not valid.any(): return z.new_zeros(())
        return -(pos[valid] * log_prob[valid]).sum(1).div(cnt[valid]).mean()

    def forward(self, x, context=None):
        # The teacher is needed only for the training KD loss. Preserve the
        # original teacher-before-student order (including dropout RNG draws)
        # during training; prediction must execute the student alone.
        if context is not None:
            with torch.no_grad():
                t = self.teacher_bottleneck(self.teacher_extractor(x))
        s = self.student_bottleneck(self.student_extractor(x))
        inv, comp = s[:, :128], s[:, 128:]
        logits = self.classifier(inv)
        if context is None:
            return logits
        labels, domains = context
        dom_comp = self.domain_classifier(comp)
        cls_adv = self.class_adversary(grl(comp, self.grl_weight))
        dom_adv = self.domain_adversary(grl(inv, self.grl_weight))
        kd = F.mse_loss(comp, t.detach())
        domain_loss = F.cross_entropy(dom_comp, domains)
        cls_adv_loss = F.cross_entropy(cls_adv, labels)
        dom_adv_loss = F.cross_entropy(dom_adv, domains)
        cosine = F.cosine_similarity(inv, comp, dim=1).pow(2).mean()
        self.last_loss_terms = {
            "kd": kd, "domain": domain_loss,
            "class_adversarial": cls_adv_loss,
            "domain_adversarial": dom_adv_loss,
            "cosine": cosine,
        }
        # This is the author's Eq. objective: beta*dcls, 0.1*domain
        # adversary, 0.1*class adversary, and lam*cosine.
        aux = (self.lambda_kd * kd + self.lambda_domain * domain_loss +
               self.lambda_d_adv * dom_adv_loss +
               self.lambda_cls_adv * cls_adv_loss + self.lambda_reg * cosine)
        return logits, aux
