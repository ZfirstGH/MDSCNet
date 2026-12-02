import torch
import torch.nn as nn
from .attention import  SubBlockChannelAttention


class DepthwiseConv1d(nn.Module):
    """
       一维深度可分离卷积模块

       深度可分离卷积将标准卷积分解为两个步骤：
       1. 深度卷积 (Depthwise Convolution): 每个输入通道独立卷积
       2. 逐点卷积 (Pointwise Convolution): 1x1卷积进行通道组合

       优点：参数少，计算量小，适合移动端和嵌入式设备
       """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 padding: int = 0,
                 dilation: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros',
                 use_batchnorm: bool = True,
                 activation: str = 'swich'):
        """
        初始化一维深度可分离卷积

        参数:
        - in_channels: 输入通道数
        - out_channels: 输出通道数
        - kernel_size: 卷积核大小
        - stride: 步长
        - padding: 填充
        - dilation: 空洞率
        - bias: 是否使用偏置
        - padding_mode: 填充模式
        - use_batchnorm: 是否使用批归一化
        - activation: 激活函数类型 ('relu', 'leaky_relu', 'tanh', 'sigmoid', 'none')
        """
        super(DepthwiseConv1d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.use_batchnorm = use_batchnorm
        self.activation_type = activation

        #self.model_type='fan_out'
        self.model_type='fan_in'

        # 深度卷积: 每个输入通道独立卷积
        # groups=in_channels 表示每个输入通道有自己的卷积核
        if in_channels==1:
            self.depthwise1 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            
        else:
            self.depthwise1 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            
        # 批归一化
        if use_batchnorm:
            self.bn_depthwise = nn.BatchNorm1d(out_channels)
        else:
            self.bn_depthwise = nn.Identity()

        # # 激活函数
        # self.activation = self._get_activation(activation)

        # # 初始化权重
        # self._initialize_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == 'relu':
            return nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            return nn.LeakyReLU(0.01, inplace=False)
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        elif activation == 'none':
            return nn.Identity()
        elif activation == 'swich':
            return nn.SiLU()
        else:
            raise ValueError(f"不支持的激活函数: {activation}")

    def _initialize_weights(self):
        """初始化权重"""
        # 深度卷积初始化
        nn.init.kaiming_normal_(self.depthwise1.weight, mode=self.model_type, nonlinearity='relu')
       
        if self.depthwise1.bias is not None:
            nn.init.constant_(self.depthwise1.bias, 0)
       


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
        - x: 输入张量, shape [batch_size, in_channels, length]

        返回:
        - output: 输出张量, shape [batch_size, out_channels, length_out]
        """

        # 深度卷积
        x1 = self.depthwise1(x)
        # x = self.bn_depthwise(x1)
        # x = self.activation(x)
        return x



class Mul_DepthwiseConv1d_2d(nn.Module):
    """
       一维深度可分离卷积模块

       深度可分离卷积将标准卷积分解为两个步骤：
       1. 深度卷积 (Depthwise Convolution): 每个输入通道独立卷积
       2. 逐点卷积 (Pointwise Convolution): 1x1卷积进行通道组合

       优点：参数少，计算量小，适合移动端和嵌入式设备
       """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 padding: int = 0,
                 dilation: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros',
                 use_batchnorm: bool = False,
                 activation: str = 'swich'):
        """
        初始化一维深度可分离卷积

        参数:
        - in_channels: 输入通道数
        - out_channels: 输出通道数
        - kernel_size: 卷积核大小
        - stride: 步长
        - padding: 填充
        - dilation: 空洞率
        - bias: 是否使用偏置
        - padding_mode: 填充模式
        - use_batchnorm: 是否使用批归一化
        - activation: 激活函数类型 ('relu', 'leaky_relu', 'tanh', 'sigmoid', 'none')
        """
        super(Mul_DepthwiseConv1d_2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.use_batchnorm = use_batchnorm
        self.activation_type = activation
        #self.model_type='fan_out'
        self.model_type='fan_in'

        self.SBCA=SubBlockChannelAttention(channels=3, reduction=0.5)
        # 深度卷积: 每个输入通道独立卷积
        # groups=in_channels 表示每个输入通道有自己的卷积核
        if in_channels==1:
            self.depthwise1 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise2 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size + 2,
                stride=stride,
                padding=((kernel_size + 2) // 2) * dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise3 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size + 4,
                stride=stride,
                padding=((kernel_size + 4) // 2) * dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
        else:
            self.depthwise1 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise2 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size+2,
                stride=stride,
                padding=((kernel_size+2)//2)*dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise3 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size+4,
                stride=stride,
                padding=((kernel_size+4)//2)*dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
        if use_batchnorm:
            
            # self.bn_depthwise_1 = nn.BatchNorm1d(out_channels)
            # self.bn_depthwise_2 = nn.BatchNorm1d(out_channels)
            # self.bn_depthwise_3 = nn.BatchNorm1d(out_channels)
            self.bn_depthwise_end = nn.BatchNorm1d(out_channels)
            
        else:
            # self.bn_depthwise_1 = nn.Identity()
            # self.bn_depthwise_2 = nn.Identity()
            # self.bn_depthwise_3 = nn.Identity()
            self.bn_depthwise_end = nn.Identity()

        # 激活函数
        #self.activation = self._get_activation(activation)

        # 初始化权重
        #self._initialize_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == 'relu':
            return nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            return nn.LeakyReLU(0.01, inplace=False)
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        elif activation == 'none':
            return nn.Identity()
        elif activation == 'swich':
            return nn.SiLU()
        else:
            raise ValueError(f"不支持的激活函数: {activation}")

    def _initialize_weights(self):
        """初始化权重"""
        # 深度卷积初始化
        nn.init.kaiming_normal_(self.depthwise1.weight, mode=self.model_type, nonlinearity='relu')
        nn.init.kaiming_normal_(self.depthwise2.weight, mode=self.model_type, nonlinearity='relu')
        nn.init.kaiming_normal_(self.depthwise3.weight, mode=self.model_type, nonlinearity='relu')
        if self.depthwise1.bias is not None:
            nn.init.constant_(self.depthwise1.bias, 0)
        if self.depthwise2.bias is not None:
            nn.init.constant_(self.depthwise2.bias, 0)
        if self.depthwise2.bias is not None:
            nn.init.constant_(self.depthwise2.bias, 0)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
        - x: 输入张量, shape [batch_size, in_channels, length]

        返回:
        - output: 输出张量, shape [batch_size, out_channels, length_out]
        """

        # 深度卷积
        x1 = self.depthwise1(x)
        #x1 = self.bn_depthwise_1(x1)
        x2 = self.depthwise2(x)
        #x2 = self.bn_depthwise_2(x2)
        x3 = self.depthwise3(x)
        #x3 = self.bn_depthwise_3(x3)
        x_out=torch.stack([x1, x2, x3], dim=1)
        x_out=self.SBCA(x_out)
        x_out=torch.sum(x_out, dim=1, keepdim=True)
        x_out=x_out.squeeze(1)
        #x_out = self.bn_depthwise_end(x_out)
        #x_out = self.activation(x_out)
        return x_out


class Mul_DepthwiseConv1d_2d_nos(nn.Module):
    """
       一维深度可分离卷积模块

       深度可分离卷积将标准卷积分解为两个步骤：
       1. 深度卷积 (Depthwise Convolution): 每个输入通道独立卷积
       2. 逐点卷积 (Pointwise Convolution): 1x1卷积进行通道组合

       优点：参数少，计算量小，适合移动端和嵌入式设备
       """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 padding: int = 0,
                 dilation: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros',
                 use_batchnorm: bool = True,
                 activation: str = 'swich'):
        """
        初始化一维深度可分离卷积

        参数:
        - in_channels: 输入通道数
        - out_channels: 输出通道数
        - kernel_size: 卷积核大小
        - stride: 步长
        - padding: 填充
        - dilation: 空洞率
        - bias: 是否使用偏置
        - padding_mode: 填充模式
        - use_batchnorm: 是否使用批归一化
        - activation: 激活函数类型 ('relu', 'leaky_relu', 'tanh', 'sigmoid', 'none')
        """
        super(Mul_DepthwiseConv1d_2d_nos, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.use_batchnorm = use_batchnorm
        self.activation_type = activation
        
        #self.model_type='fan_out'
        self.model_type='fan_in'
        # 深度卷积: 每个输入通道独立卷积
        # groups=in_channels 表示每个输入通道有自己的卷积核
        if in_channels==1:
            self.depthwise1 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise2 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size + 2,
                stride=stride,
                padding=((kernel_size + 2) // 2) * dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise3 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=out_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size + 4,
                stride=stride,
                padding=((kernel_size + 4) // 2) * dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
        else:
            self.depthwise1 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise2 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size+2,
                stride=stride,
                padding=((kernel_size+2)//2)*dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )
            self.depthwise3 = nn.Conv1d(
                in_channels=in_channels,
                out_channels=in_channels,  # 输出通道数等于输入通道数
                kernel_size=kernel_size+4,
                stride=stride,
                padding=((kernel_size+4)//2)*dilation,
                dilation=dilation,
                groups=in_channels,  # 关键参数，实现深度卷积
                bias=bias,
                padding_mode=padding_mode
            )

        if use_batchnorm:
            #self.bn_depthwise_1 = nn.BatchNorm2d(3)
            # self.bn_depthwise_1 = nn.BatchNorm1d(out_channels)
            # self.bn_depthwise_2 = nn.BatchNorm1d(out_channels)
            # self.bn_depthwise_3 = nn.BatchNorm1d(out_channels)
            self.bn_depthwise_end = nn.BatchNorm1d(out_channels)
            
        else:
            # self.bn_depthwise_1 = nn.Identity()
            # self.bn_depthwise_2 = nn.Identity()
            # self.bn_depthwise_3 = nn.Identity()
            self.bn_depthwise_end = nn.Identity()

        # 激活函数
        self.activation = self._get_activation(activation)

        # 初始化权重
        #self._initialize_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == 'relu':
            return nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            return nn.LeakyReLU(0.01, inplace=False)
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        elif activation == 'none':
            return nn.Identity()
        elif activation == 'swich':
            return nn.SiLU()
        else:
            raise ValueError(f"不支持的激活函数: {activation}")

    def _initialize_weights(self):
        """初始化权重"""
        # 深度卷积初始化
        nn.init.kaiming_normal_(self.depthwise1.weight, mode=self.model_type, nonlinearity='relu')
        nn.init.kaiming_normal_(self.depthwise2.weight, mode=self.model_type, nonlinearity='relu')
        nn.init.kaiming_normal_(self.depthwise3.weight, mode=self.model_type, nonlinearity='relu')
        
        if self.depthwise1.bias is not None:
            nn.init.constant_(self.depthwise1.bias, 0)
        if self.depthwise2.bias is not None:
            nn.init.constant_(self.depthwise2.bias, 0)
        if self.depthwise2.bias is not None:
            nn.init.constant_(self.depthwise2.bias, 0)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
        - x: 输入张量, shape [batch_size, in_channels, length]

        返回:
        - output: 输出张量, shape [batch_size, out_channels, length_out]
        """

        # 深度卷积
        x1 = self.depthwise1(x)
        #x1 = self.bn_depthwise_1(x1)
        x2 = self.depthwise2(x)
        #x2 = self.bn_depthwise_2(x2)
        x3 = self.depthwise3(x)
        #x3 = self.bn_depthwise_3(x3)
        x_out=torch.stack([x1, x2, x3], dim=1)
        x_out=torch.sum(x_out, dim=1, keepdim=True)
        x_out=x_out.squeeze(1)
        #x_out = self.bn_depthwise_end(x_out)
        #x_out = self.activation(x_out)
        return x_out




class PointwiseConv1d(nn.Module):
    """
       一维深度可分离卷积模块

       深度可分离卷积将标准卷积分解为两个步骤：
       1. 深度卷积 (Depthwise Convolution): 每个输入通道独立卷积
       2. 逐点卷积 (Pointwise Convolution): 1x1卷积进行通道组合

       优点：参数少，计算量小，适合移动端和嵌入式设备
       """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 bias: bool = True,
                 use_batchnorm: bool = True,
                 activation: str = 'swich'):
        """
        初始化一维深度可分离卷积

        参数:
        - in_channels: 输入通道数
        - out_channels: 输出通道数
        - kernel_size: 卷积核大小
        - stride: 步长
        - padding: 填充
        - dilation: 空洞率
        - bias: 是否使用偏置
        - padding_mode: 填充模式
        - use_batchnorm: 是否使用批归一化
        - activation: 激活函数类型 ('relu', 'leaky_relu', 'tanh', 'sigmoid', 'none')
        """
        super(PointwiseConv1d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_batchnorm = use_batchnorm
        self.activation_type = activation
        #self.model_type = 'fan_out'
        self.model_type = 'fan_in'
        # 1X1卷积

        self.pointwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias
        )

        # 批归一化
        if use_batchnorm:
            self.bn_pointwise = nn.BatchNorm1d(out_channels)
        else:
            self.bn_pointwise = nn.Identity()

        # 激活函数
        self.activation = self._get_activation(activation)

        # 初始化权重
        #self._initialize_weights()

    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        if activation == 'relu':
            return nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            return nn.LeakyReLU(0.01, inplace=False)
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'tanh':
            return nn.Tanh()
        elif activation == 'sigmoid':
            return nn.Sigmoid()
        elif activation == 'none':
            return nn.Identity()
        elif activation == 'swich':
            return nn.SiLU()
        else:
            raise ValueError(f"不支持的激活函数: {activation}")

    def _initialize_weights(self):
        """初始化权重"""
        # 逐点卷积初始化
        nn.init.kaiming_normal_(self.pointwise.weight, mode=self.model_type, nonlinearity='relu')
        if self.pointwise.bias is not None:
            nn.init.constant_(self.pointwise.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
        - x: 输入张量, shape [batch_size, in_channels, length]

        返回:
        - output: 输出张量, shape [batch_size, out_channels, length_out]
        """
        # 逐点卷积
        x = self.pointwise(x)
        x = self.bn_pointwise(x)
        x = self.activation(x)

        return x