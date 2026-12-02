"""SCRL's missing indicator helpers reconstructed from public evidence.

CIR_data_entropy.py fixes Adam(.01), StepLR(100,.5), GCE(.7), 20 epochs
and LAST weights for posterior generation. The training loop follows the
same author's AIRNet/trainer.py::trainer, commit 0e7dfc2 (2025-02-03).
Raw/entropy loader details below are explicit reconstruction choices.
"""
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def raw_dataloader(pool_x, pool_y, batch_size=128):
    """Finite shuffled source-training batches; no affinity augmentation."""
    loader = DataLoader(TensorDataset(pool_x, pool_y), batch_size=batch_size,
                        shuffle=True, drop_last=True, num_workers=0)
    if not len(loader):
        raise ValueError("indicator pool is smaller than one full batch")
    return loader


def entropy_dataloader(pool_x, pool_y, batch_size=128):
    """Every source-training row exactly once, in order, including the tail."""
    return DataLoader(TensorDataset(pool_x, pool_y), batch_size=batch_size,
                      shuffle=False, drop_last=False, num_workers=0)


class GeneralizedCrossEntropyLoss(nn.Module):
    """Released SCRL CIR_losses.py formula, including the one-hot reduction."""
    def __init__(self, q=0.7):
        super().__init__()
        if not 0 < q <= 1:
            raise ValueError("GCE q must be in (0, 1]")
        self.q = q

    def forward(self, inputs, targets):
        probabilities = F.softmax(inputs, dim=1)
        one_hot = F.one_hot(targets, num_classes=probabilities.size(1)).float()
        pt = torch.sum(probabilities * one_hot, dim=1)
        return ((1.0 - pt ** self.q) / self.q).mean()


def train_indicator(encoder, classifier, pool_x, pool_y, device, *, epochs=20,
                    batch_size=128, lr=.01, q=.7, step_size=100, gamma=.5,
                    validation_loaders=None, evaluation_device='cpu'):
    """Train once, retain final weights, freeze, produce aligned posteriors.

Source-validation diagnostics do not select a different indicator: the
released entropy entry explicitly reloads LAST weights. Main SCRL checkpoint
selection remains source accuracy first, then source CE in train.py.
"""
    optimizer = torch.optim.Adam(list(encoder.parameters()) +
                                 list(classifier.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size, gamma)
    loss_fn = GeneralizedCrossEntropyLoss(q)
    evaluation_device = torch.device(evaluation_device)
    loader = raw_dataloader(pool_x, pool_y, batch_size)
    history = []
    for epoch in range(epochs):
        encoder.to(device); classifier.to(device)
        encoder.train(); classifier.train()
        lr_used = optimizer.param_groups[0]['lr']
        for xb, yb in loader:
            xb, yb = xb.float().to(device).unsqueeze(1), yb.long().to(device)
            optimizer.zero_grad()
            loss = loss_fn(classifier(encoder(xb)), yb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"SCRL indicator loss non-finite at epoch {epoch+1}")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all()
                   for p in list(encoder.parameters()) + list(classifier.parameters())):
                raise FloatingPointError(f"SCRL indicator gradient non-finite at epoch {epoch+1}")
            optimizer.step()
        scheduler.step()
        # CIR_data_entropy.py passes train_dl as BOTH train and evaluation
        # loaders to the missing trainer. Retain that finite shuffled pass:
        # its sampler consumes RNG before the next training epoch.
        # Use the selected evaluation device without changing which data
        # or how often the released training-loader evaluation is traversed.
        encoder.to(evaluation_device); classifier.to(evaluation_device)
        encoder.eval(); classifier.eval()
        with torch.no_grad():
            for xb, _ in loader:
                classifier(encoder(xb.float().to(evaluation_device).unsqueeze(1)))
        if validation_loaders is not None:
            encoder.eval(); classifier.eval()
            correct = total = 0; loss_sum = 0.0
            # Added source-validation diagnostics must not change the
            # published auxiliary stage's dropout/shuffle RNG trajectory.
            cuda_devices = ([torch.device(device).index if torch.device(device).index is not None
                             else torch.cuda.current_device()]
                            if torch.device(device).type == 'cuda' else [])
            with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
                for validation in validation_loaders:
                    for xb, yb, _ in validation:
                        xb = xb.float().to(evaluation_device).unsqueeze(1)
                        yb = yb.long().to(evaluation_device)
                        logits = classifier(encoder(xb))
                        correct += (logits.argmax(1) == yb).sum().item()
                        total += len(yb)
                        loss_sum += F.cross_entropy(logits, yb, reduction='sum').item()
            if total == 0 or not torch.isfinite(torch.tensor(loss_sum)):
                raise FloatingPointError("invalid indicator validation result")
            history.append({'epoch': epoch+1, 'source_validation_accuracy': correct/total,
                            'source_validation_loss': loss_sum/total,
                            'learning_rate_used': lr_used})
    encoder.eval(); classifier.eval()
    for parameter in list(encoder.parameters()) + list(classifier.parameters()):
        parameter.requires_grad_(False)
    probabilities = []
    with torch.no_grad():
        for xb, _ in entropy_dataloader(pool_x, pool_y, batch_size):
            logits = classifier(encoder(xb.float().to(evaluation_device).unsqueeze(1)))
            probabilities.append(logits.softmax(1).cpu())
    pool_probability = torch.cat(probabilities)
    if len(pool_probability) != len(pool_x) or not torch.isfinite(pool_probability).all():
        raise FloatingPointError("invalid or misaligned SCRL indicator probabilities")
    return pool_probability, history
