import torch
import torch.nn as nn
import torch.nn.functional as F
import math 
class SubBlockChannelAttention(nn.Module):
    """子块级通道注意力：保留空间划分信息"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channels, int(channels / reduction + 0.5), 1),
            nn.SiLU(),
            nn.Conv2d(int(channels / reduction +0.5), channels, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        #B, C, H, W = x.shape
        # 经过池化得到 (B, C, num_blocks, 1)
        # avg_out = self.avg_pool(x)   # (B, C, num_blocks, 1)
        # max_out = self.max_pool(x)

        avg_out = torch.mean(x, dim=-1, keepdim=True)
        max_out, _ = torch.max(x, dim=-1, keepdim=True)
        
        # # 压缩最后一维，得到 (B, C, num_blocks)

        # 用2D卷积沿通道维度处理，共享参数
        attn = self.fc(avg_out) + self.fc(max_out)   # (B, C, num_blocks)
        attn = self.sigmoid(attn)
        # 上采样回原空间尺寸：插值到 (H, W)
        #attn = F.interpolate(attn, size=(H, W), mode='nearest')
        return x*attn

class SpatialAttention(nn.Module):
    """空间注意力模块（与CBAM相同）"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return x*self.sigmoid(self.conv(concat))

class ChannelAttention(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        # 共享的MLP，使用1x1卷积实现，参数更少，效果等同于全连接
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.maxpool(x))
        avg_out = self.mlp(self.avgpool(x))
        output = self.sigmoid(max_out + avg_out)
        return x*output

class SpatialAttention_1d(nn.Module):
    """空间注意力模块（与CBAM相同）"""
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return x*self.sigmoid(self.conv(concat))

class ChannelAttention_1d(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.maxpool = nn.AdaptiveMaxPool1d(1)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        # 共享的MLP，使用1x1卷积实现，参数更少，效果等同于全连接
        self.mlp = nn.Sequential(
            nn.Conv1d(channel, channel // reduction, 1, bias=False),
            nn.SiLU(),
            nn.Conv1d(channel // reduction, channel, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.maxpool(x))
        avg_out = self.mlp(self.avgpool(x))
        output = self.sigmoid(max_out + avg_out)
        return x*output

class ECA_1d(nn.Module):
    def __init__(self, channel):
        super().__init__()
        # 共享的MLP，使用1x1卷积实现，参数更少，效果等同于全连接
        self.kernels=self.get_kernel_size(channels=channel,b=1,gamma=2)
        self.conv = nn.Sequential(
            nn.Conv1d(2, 1, self.kernels,padding=self.kernels//2, bias=False),
            nn.SiLU(),
            nn.Conv1d(1, 1, self.kernels, padding=self.kernels//2 , bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
    def get_kernel_size(self,channels,b=1,gamma=2):
        
        log_C=math.log2(channels)
        k_temp=(log_C + b)/gamma
        k=int(round(k_temp))
        if k%2 == 0:
            k+=1
        return k
        
    def forward(self, x):
        avg_out = torch.mean(x, dim=-1, keepdim=True).transpose(-2, -1)
        max_out = torch.max(x, dim=-1, keepdim=True).values.transpose(-2, -1)
        concat = torch.cat([avg_out, max_out], dim=1)
        return x*self.sigmoid(self.conv(concat).transpose(-2, -1))




class ECBAM_1d(nn.Module):
    def __init__(self, channel, spatial_kernel=7):
        super().__init__()
        self.channel_attention = ECA_1d(channel)
        self.spatial_attention = SpatialAttention_1d(spatial_kernel)

    def forward(self, x):
        # 先通道，后空间
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x





class CBAM(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channel, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        # 先通道，后空间
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x



class MCBAM(nn.Module):
    """MCBAM：通道注意力使用子块池化，空间注意力沿用CBAM"""
    def __init__(self, channels, reduction=16, num_blocks=4, spatial_kernel=7):
        super().__init__()
        self.channel_attention = SubBlockChannelAttention(channels, reduction, num_blocks)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        # 先通道后空间（串行），但通道注意力的权重是位置敏感的
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x