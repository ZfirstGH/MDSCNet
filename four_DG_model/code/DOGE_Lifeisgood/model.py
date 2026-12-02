"""Lifeisgood / in-label swapping, matching the authors' reference code."""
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


class LifeisgoodNet(nn.Module):
    def __init__(self, n_classes=10, n_domains=2, input_length=1024, feat_dim=84,
                 keeping=1.0, descending=False, swapping_loss_weight=1.0):
        super().__init__()
        self.n_classes = n_classes
        self.n_domains = max(int(n_domains), 1)
        self.keeping = float(keeping)
        self.descending = bool(descending)
        self.swapping_loss_weight = float(swapping_loss_weight)
        self.featurizer = LeNet1D(feat_dim)
        self.classifier = nn.Linear(feat_dim, n_classes)

    def _swap_batches(self, z, y):
        """Return the exact ``swp_z``/``org_z`` dictionaries of Lifeisgood.py."""
        swapped, originals = {}, {}
        for cls in torch.unique(y):
            label = int(cls)
            features = z[y == cls]
            n = features.size(0)
            if n < 2:
                swapped[label] = originals[label] = features
                continue
            idx1 = torch.randperm(n, device=z.device)
            idx2 = torch.randperm(n, device=z.device)
            z1, z2 = features[idx1], features[idx2]
            scores = F.cosine_similarity(z1, z2, dim=1)
            selected = scores.argsort(descending=self.descending)[:int(n * self.keeping)]
            z1, z2 = z1[selected], z2[selected]
            swapped[label] = torch.cat([z2, z1], dim=0)
            originals[label] = torch.cat([z1, z2], dim=0)
        return swapped, originals

    def forward(self, x, context=None):
        z = self.featurizer(x)
        logits = self.classifier(z)
        if context is None:
            return logits
        labels, _ = context
        swapped, originals = self._swap_batches(z, labels)
        if not originals:
            return logits, logits.new_zeros(())
        org_z = torch.cat(list(originals.values()), dim=0)
        org_y = torch.cat([torch.full((v.size(0),), k, device=z.device, dtype=torch.long)
                           for k, v in originals.items()])
        erm_selected = F.cross_entropy(self.classifier(org_z), org_y)
        pieces = []
        for label in originals:
            pieces.append((self.classifier.weight[label] *
                           (swapped[label] - originals[label])).abs())
        diff = torch.cat(pieces, dim=0).sum(dim=1) / max(len(org_y), 1)
        swap_loss = torch.linalg.vector_norm(diff, ord=2)
        objective = (erm_selected + self.swapping_loss_weight * swap_loss) / max(self.n_domains, 1)
        self.last_loss_terms = {
            "selected_erm": erm_selected.detach(),
            "swapping": swap_loss.detach(),
            "objective": objective.detach(),
            "pooled_erm": F.cross_entropy(logits, labels).detach(),
        }
        # The local training script supplies CE(classifier(z), y); cancel it so the
        # resulting gradient/objective is exactly the reference update above.
        return logits, objective - F.cross_entropy(logits, labels)
