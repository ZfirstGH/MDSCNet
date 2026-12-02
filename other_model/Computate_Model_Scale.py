# from torchsummary import summary
# from thop import profile, clever_format
import torch
from MCSwinT.model.MCSwinT import mcswint
from Liconvformer.model.Liconvformer import Liconvformer
from Convformer_NSE.model.Convformer_NSE import convoformer_v1_small
from CLFormer.model.CLFormer import CLFormer
from ptflops import get_model_complexity_info

#
#
# # 创建自定义模型实例
model = CLFormer(1, in_channel=1, out_channel=9)
#model = Liconvformer(1,in_channel=1, out_channel=9)
# 详细显示每层信息
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 1. 创建模型实例，并设为评估模式

model.eval()

# 2. 计算FLOPs和参数量
#    - (3, 224, 224): 输入尺寸 (C, H, W)
#    - as_strings=True: 以易读的字符串格式返回，如 "1.82 GMac"
#    - print_per_layer_stat=True: 打印每一层的统计信息
macs, params = get_model_complexity_info(model, (1,1024),
                                         as_strings=True,
                                         print_per_layer_stat=True,
                                         #backend='aten'
                                         )

print(f"模型总计算量 (MACs): {macs}")
print(f"模型参数量: {params}")