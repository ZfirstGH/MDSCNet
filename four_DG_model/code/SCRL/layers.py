"""Residual layer restored from ifuturekk/AIRNet (2025-02-03).

Reference: commit 0e7dfc2a6858b045f8ef3bd8eb49062fc0f2e6bb,
models/layers.py::ResidualBlock1D. Only registration names left/shortcut
become body/skip, preserving existing local SCRL checkpoint keys.
"""
from torch import nn
import torch.nn.functional as F


class Residual1D(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
            nn.Conv1d(cout, cout, 3, stride=1, padding=dilation,
                      dilation=dilation, bias=False), nn.BatchNorm1d(cout))
        self.skip = nn.Sequential()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(
                nn.Conv1d(cin, cout, 1, stride=stride, bias=False),
                nn.BatchNorm1d(cout))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


ResidualBlock1D = Residual1D
