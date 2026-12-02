
import torch
import torch.nn as nn
from .DSConvolution import PointwiseConv1d,Mul_DepthwiseConv1d_2d
import torch.nn.functional as F

# 定义PyTorch模型
class MDSCNet(nn.Module):
    def __init__(self,classes):
        super(MDSCNet, self).__init__()
        # 第一个编码器分支
        self.Tec_layer1 = nn.Sequential(
            Mul_DepthwiseConv1d_2d(in_channels=1, out_channels=10, kernel_size=3, stride=2, dilation=1, padding=1),
            PointwiseConv1d(in_channels=10,out_channels=20),
            nn.MaxPool1d(kernel_size=2),
            #nn.AvgPool1d(kernel_size=2),


            Mul_DepthwiseConv1d_2d(in_channels=20, out_channels=20, kernel_size=3, stride=2, dilation=1, padding=1),
            PointwiseConv1d(in_channels=20, out_channels=40),
            nn.MaxPool1d(kernel_size=2),
            #nn.AvgPool1d(kernel_size=2),


            Mul_DepthwiseConv1d_2d(in_channels=40, out_channels=40, kernel_size=3, stride=1, dilation=1, padding=1),
            PointwiseConv1d(in_channels=40, out_channels=60),
            #nn.MaxPool1d(kernel_size=2),

    

        )

        # 第二个编码器分支
        self.Tec_layer2 = nn.Sequential(
            Mul_DepthwiseConv1d_2d(in_channels=1, out_channels=10, kernel_size=9, stride=2, dilation=1, padding=4),
            PointwiseConv1d(in_channels=10, out_channels=20),
            nn.MaxPool1d(kernel_size=2),
            #nn.AvgPool1d(kernel_size=2),


            Mul_DepthwiseConv1d_2d(in_channels=20, out_channels=20, kernel_size=9, stride=2, dilation=1, padding=4),
            PointwiseConv1d(in_channels=20, out_channels=40),
            nn.MaxPool1d(kernel_size=2),
            #nn.AvgPool1d(kernel_size=2),


            Mul_DepthwiseConv1d_2d(in_channels=40, out_channels=40, kernel_size=5, stride=1, dilation=1, padding=2),
            PointwiseConv1d(in_channels=40, out_channels=60),
            #nn.MaxPool1d(kernel_size=2),

        )



        #融合后
 
        self.end_pool=nn.AdaptiveAvgPool1d(1)

        self.bn_end=nn.BatchNorm1d(1)
        #self.bn_end=nn.LayerNorm(120)
        self.centers = nn.Parameter(torch.randn(classes, 120))
        nn.init.xavier_uniform_(self.centers)
    def forward(self, T):

        # 第一个编码器分支
        T1=self.Tec_layer1(T)
        # 第二个编码器分支
        T2 = self.Tec_layer2 (T)
        # 融合两个分支
        fuse = torch.cat([T1, T2], dim=1)
        # fuse = T1
        features = self.end_pool(fuse).transpose(1, 2)

        features=self.bn_end(features)
        
        # features_n = F.normalize(features, p=2, dim=-1)
        # centers_n = F.normalize(self.centers, p=2, dim=1)
        
        result = torch.matmul(features, self.centers.transpose(0, 1)).squeeze(1)
        #result = torch.matmul(features_n, centers_n.transpose(0, 1)).squeeze(1)
        
        # 不再使用softmax，因为交叉熵损失函数会处理
        return result, features.squeeze(1),self.centers
        
    def forward_run(self, T):
        # 第一个编码器分支
        T1=self.Tec_layer1(T)
        # 第二个编码器分支
        T2 = self.Tec_layer2 (T)
        # 融合两个分支
        fuse = torch.cat([T1, T2], dim=1)

        # fuse = T1

        features = self.end_pool(fuse).transpose(1, 2)
        
        features=self.bn_end(features)
        
        # features_n = F.normalize(features, p=2, dim=-1)
        # centers_n = F.normalize(self.centers, p=2, dim=1)
        
        result = torch.matmul(features, self.centers.transpose(0, 1)).squeeze(1)
        #result = torch.matmul(features_n, centers_n.transpose(0, 1)).squeeze(1)
        
        
        # 不再使用softmax，因为交叉熵损失函数会处理
        return result

# # 训练函数
# def train(model, dataloader, criterion, optimizer, device):
#     model.train()
#     running_loss = 0.0
#     correct = 0
#     total = 0

#     for inputs, labels in dataloader:
#         inputs, labels = inputs.to(device), labels.to(device)
#         inputs=inputs.unsqueeze(1)
#         optimizer.zero_grad()

#         classify,feature = model(inputs)
#         loss = criterion(classify,feature, labels)
#         #loss = criterion(classify,labels)
#         loss.backward()
#         optimizer.step()

#         running_loss += loss.item() * inputs.size(0)
#         _, predicted = torch.max(classify, 1)
#         total += labels.size(0)
#         correct += (predicted == labels).sum().item()

#     epoch_loss = running_loss / total
#     epoch_acc = correct / total
#     return epoch_loss, epoch_acc


# # 验证函数
# def validate(model, dataloader, criterion, device):
#     model.eval()
#     running_loss = 0.0
#     correct = 0
#     total = 0

#     with torch.no_grad():
#         for inputs, labels in dataloader:
#             inputs, labels = inputs.to(device), labels.to(device)
#             inputs = inputs.unsqueeze(1)
#             outputs , _ = model(inputs)
#             loss = criterion(outputs, labels)

#             running_loss += loss.item() * inputs.size(0)
#             _, predicted = torch.max(outputs, 1)
#             total += labels.size(0)
#             correct += (predicted == labels).sum().item()

#     epoch_loss = running_loss / total
#     epoch_acc = correct / total
#     return epoch_loss, epoch_acc

