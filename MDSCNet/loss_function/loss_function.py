import torch
import torch.nn as nn
import torch.nn.functional as F

class CombinedCenterLoss_2(nn.Module):

    def __init__(self):
        super(CombinedCenterLoss_2, self).__init__()

       
    def forward(self, features, labels,centers):
        
        features = F.normalize(features, p=2, dim=-1)
        centers = F.normalize(centers, p=2, dim=-1)
        # ---------- . 类内聚合损失 (Center Loss) ----------
        # 取出每个样本对应的中心
        centers_batch = centers[labels]  # [N, d]
        diff = features - centers_batch  # [N, d]
        loss_intra = torch.mean(torch.sum(diff ** 2, dim=1))  # 标量

        
        return loss_intra 
