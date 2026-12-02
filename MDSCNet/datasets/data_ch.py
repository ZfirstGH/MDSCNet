import numpy as np
import torch


class AddGaussian(object):
    def __init__(self, sigma=0.01):
        self.sigma = sigma

    def __call__(self, batch):
        """
        处理批量数据，为整个批次添加高斯噪声
        输入形状: (batch_size, seq_len) 或 (batch_size, 1, seq_len)
        输出形状: 与输入相同
        """
        # 确保是numpy数组
        if isinstance(batch, torch.Tensor):
            batch_np = batch.numpy()
        else:
            batch_np = batch.copy()

        # 处理不同形状的输入
        if batch_np.ndim == 2:  # (batch_size, seq_len)
            noise = np.random.normal(loc=0, scale=self.sigma, size=batch_np.shape)
            result = batch_np + noise
        elif batch_np.ndim == 3:  # (batch_size, 1, seq_len)
            noise = np.random.normal(loc=0, scale=self.sigma, size=batch_np.shape)
            result = batch_np + noise
        else:
            raise ValueError(f"不支持的维度: {batch_np.ndim}")

        # 返回与输入相同类型的数据
        if isinstance(batch, torch.Tensor):
            return torch.from_numpy(result).to(batch.dtype)
        else:
            return result


class RandomAddGaussian(object):
    def __init__(self, sigma=0.01):
        self.sigma = sigma

    def __call__(self, batch):
        """
        对批次中的每个样本独立决定是否添加高斯噪声
        输入形状: (batch_size, seq_len) 或 (batch_size, 1, seq_len)
        """
        # 确保是numpy数组
        if isinstance(batch, torch.Tensor):
            batch_np = batch.numpy()
            return_tensor = True
        else:
            batch_np = batch.copy()
            return_tensor = False

        result = batch_np.copy()

        # 处理不同形状的输入
        if batch_np.ndim == 2:  # (batch_size, seq_len)
            batch_size, seq_len = batch_np.shape

            # 为每个样本生成随机决策
            decisions = np.random.randint(2, size=batch_size)  # 每个样本独立决定
            decisions=decisions.reshape(-1,1)
            # 为需要添加噪声的样本生成噪声
            noise = np.random.normal(loc=0, scale=self.sigma, size=(batch_size, seq_len))

            # 只对决定添加噪声的样本应用噪声
            noise=noise*decisions
            result = batch_np + noise

        elif batch_np.ndim == 3:  # (batch_size, 1, seq_len)
            batch_size, _, seq_len = batch_np.shape

            # 为每个样本生成随机决策
            decisions = np.random.randint(2, size=batch_size)  # 每个样本独立决定
            decisions = decisions.reshape(-1, 1,1)
            # 为需要添加噪声的样本生成噪声
            noise = np.random.normal(loc=0, scale=self.sigma, size=(batch_size, 1, seq_len))

            # 只对决定添加噪声的样本应用噪声
            noise = noise * decisions
            result = batch_np + noise
        else:
            raise ValueError(f"不支持的维度: {batch_np.ndim}")

        # 返回与输入相同类型的数据
        if return_tensor:
            return torch.from_numpy(result).to(batch.dtype)
        else:
            return result


class Scale(object):
    def __init__(self, sigma=0.01):
        self.sigma = sigma

    def __call__(self, batch):
        """
        对整个批次进行缩放
        输入形状: (batch_size, seq_len) 或 (batch_size, 1, seq_len)
        """
        # 确保是numpy数组
        if isinstance(batch, torch.Tensor):
            batch_np = batch.numpy()
        else:
            batch_np = batch.copy()

        # 处理不同形状的输入
        if batch_np.ndim == 2:  # (batch_size, seq_len)
            # 为每个样本生成一个缩放因子
            scale_factors = np.random.normal(loc=1, scale=self.sigma, size=(batch_np.shape[0], 1))
            result = batch_np * scale_factors
        elif batch_np.ndim == 3:  # (batch_size, 1, seq_len)
            # 为每个样本生成一个缩放因子
            scale_factors = np.random.normal(loc=1, scale=self.sigma, size=(batch_np.shape[0], 1, 1))
            result = batch_np * scale_factors
        else:
            raise ValueError(f"不支持的维度: {batch_np.ndim}")

        # 返回与输入相同类型的数据
        if isinstance(batch, torch.Tensor):
            return torch.from_numpy(result).to(batch.dtype)
        else:
            return result


class RandomScale(object):
    def __init__(self, sigma=0.01):
        self.sigma = sigma

    def __call__(self, batch):
        """
        对批次中的每个样本独立决定是否进行缩放
        输入形状: (batch_size, seq_len) 或 (batch_size, 1, seq_len)
        """
        # 确保是numpy数组
        if isinstance(batch, torch.Tensor):
            batch_np = batch.numpy()
            return_tensor = True
        else:
            batch_np = batch.copy()
            return_tensor = False

        #result = batch_np.copy()

        # 处理不同形状的输入
        if batch_np.ndim == 2:  # (batch_size, seq_len)
            batch_size, seq_len = batch_np.shape

            # 为每个样本生成随机决策
            decisions = np.random.randint(2, size=batch_size).reshape(-1,1)  # 每个样本独立决定
            mod=np.full(batch_size, 1).reshape(-1,1)
            # 为需要缩放的样本生成缩放因子
            scale_factors = np.random.normal(loc=1, scale=self.sigma, size=(batch_size, 1))

            # 只对决定缩放的样本应用缩放
            scale_factors=decisions*scale_factors
            scale_factors=scale_factors-decisions
            scale_factors=scale_factors+mod
            result=batch_np*scale_factors

        elif batch_np.ndim == 3:  # (batch_size, 1, seq_len)
            batch_size, _, seq_len = batch_np.shape

            # 为每个样本生成随机决策
            decisions = np.random.randint(2, size=batch_size)  # 每个样本独立决定
            decisions=decisions.reshape(-1,1,1)
            mod = np.full(batch_size, 1).reshape(-1, 1,1)
            # 为需要缩放的样本生成缩放因子
            scale_factors = np.random.normal(loc=1, scale=self.sigma, size=(batch_size, 1, 1))
            scale_factors = decisions * scale_factors
            scale_factors = scale_factors - decisions
            scale_factors = scale_factors + mod
            result = batch_np * scale_factors
            # 只对决定缩放的样本应用缩放
        else:
            raise ValueError(f"不支持的维度: {batch_np.ndim}")

        # 返回与输入相同类型的数据
        if return_tensor:
            return torch.from_numpy(result).to(batch.dtype)
        else:
            return result


class RandomCrop(object):
    def __init__(self, crop_len=20):
        self.crop_len = crop_len

    def __call__(self, batch):
        """
        随机对批次中的每个样本进行裁剪（置零）
        输入形状: (batch_size, seq_len) 或 (batch_size, 1, seq_len)
        """
        # 确保是numpy数组
        if isinstance(batch, torch.Tensor):
            batch_np = batch.numpy()
            return_tensor = True
        else:
            batch_np = batch.copy()
            return_tensor = False

        result = batch_np.copy()

        # 处理不同形状的输入
        if batch_np.ndim == 2:  # (batch_size, seq_len)
            batch_size, seq_len = batch_np.shape

            # 对批次中的每个样本随机决定是否裁剪
            decisions = np.random.randint(2, size=batch_size)  # 每个样本独立决定

            # 对决定裁剪的样本进行裁剪
            for i in range(batch_size):
                if decisions[i] and seq_len > self.crop_len:
                    max_index = seq_len - self.crop_len
                    random_index = np.random.randint(max_index)
                    result[i, random_index:random_index + self.crop_len] = 0

        elif batch_np.ndim == 3:  # (batch_size, 1, seq_len)
            batch_size, _, seq_len = batch_np.shape

            # 对批次中的每个样本随机决定是否裁剪
            decisions = np.random.randint(2, size=batch_size)  # 每个样本独立决定

            # 对决定裁剪的样本进行裁剪
            for i in range(batch_size):
                if decisions[i] and seq_len > self.crop_len:
                    max_index = seq_len - self.crop_len
                    random_index = np.random.randint(max_index)
                    result[i, :, random_index:random_index + self.crop_len] = 0
        else:
            raise ValueError(f"不支持的维度: {batch_np.ndim}")

        # 返回与输入相同类型的数据
        if return_tensor:
            return torch.from_numpy(result).to(batch.dtype)
        else:
            return result


class Normalize(object):
    def __init__(self, type="0-1"):  # "0-1","1-1","mean-std"
        self.type = type

    def __call__(self, batch):
        """
        对整个批次进行归一化
        输入形状: (batch_size, seq_len) 或 (batch_size, 1, seq_len)
        """
        # 确保是numpy数组
        if isinstance(batch, torch.Tensor):
            batch_np = batch.numpy()
            return_tensor = True
        else:
            batch_np = batch.copy()
            return_tensor = False

        result = batch_np.copy()
        eps = 1e-8  # 防止除零

        # 处理不同形状的输入
        if batch_np.ndim == 2:  # (batch_size, seq_len)
            if self.type == "0-1":
                # 对每个样本单独归一化到[0,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        result[i] = (batch_np[i] - min_val) / (max_val - min_val)
            elif self.type == "1-1":
                # 对每个样本单独归一化到[-1,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        result[i] = 2 * (batch_np[i] - min_val) / (max_val - min_val) - 1
                        #result[i] = np.abs(2 * (batch_np[i] - min_val) / (max_val - min_val) - 1)
            elif self.type == "mean-std":
                # 对每个样本单独进行均值方差归一化
                for i in range(batch_np.shape[0]):
                    mean_val = batch_np[i].mean()
                    std_val = batch_np[i].std()
                    if std_val > eps:
                        result[i] = (batch_np[i] - mean_val) / std_val
                        #result[i] = np.abs((batch_np[i] - mean_val) / std_val)
            else:
                raise NameError('This normalization is not included!')

        elif batch_np.ndim == 3:  # (batch_size, 1, seq_len)
            if self.type == "0-1":
                # 对每个样本单独归一化到[0,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        result[i] = (batch_np[i] - min_val) / (max_val - min_val)
            elif self.type == "1-1":
                # 对每个样本单独归一化到[-1,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        result[i] = 2 * (batch_np[i] - min_val) / (max_val - min_val) - 1
                        #result[i] = np.abs(2 * (batch_np[i] - min_val) / (max_val - min_val) - 1)
            elif self.type == "mean-std":
                # 对每个样本单独进行均值方差归一化
                for i in range(batch_np.shape[0]):
                    mean_val = batch_np[i].mean()
                    std_val = batch_np[i].std()
                    if std_val > eps:
                        result[i] = (batch_np[i] - mean_val) / std_val
                        #result[i] = np.abs((batch_np[i] - mean_val) / std_val)
            else:
                raise NameError('This normalization is not included!')
        else:
            raise ValueError(f"不支持的维度: {batch_np.ndim}")

        # 返回与输入相同类型的数据
        if return_tensor:
            return torch.from_numpy(result).to(batch.dtype)
        else:
            return result


class Abs_Normalize(object):
    def __init__(self, type="0-1"):  # "0-1","1-1","mean-std"
        self.type = type

    def __call__(self, batch):
        """
        对整个批次进行归一化
        输入形状: (batch_size, seq_len) 或 (batch_size, 1, seq_len)
        """
        # 确保是numpy数组
        if isinstance(batch, torch.Tensor):
            batch_np = batch.numpy()
            return_tensor = True
        else:
            batch_np = batch.copy()
            return_tensor = False

        result = batch_np.copy()
        eps = 1e-8  # 防止除零

        # 处理不同形状的输入
        if batch_np.ndim == 2:  # (batch_size, seq_len)
            if self.type == "0-1":
                # 对每个样本单独归一化到[0,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        result[i] = (batch_np[i] - min_val) / (max_val - min_val)
            elif self.type == "1-1":
                # 对每个样本单独归一化到[-1,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        #result[i] = 2 * (batch_np[i] - min_val) / (max_val - min_val) - 1
                        result[i] = np.abs(2 * (batch_np[i] - min_val) / (max_val - min_val) - 1)
            elif self.type == "mean-std":
                # 对每个样本单独进行均值方差归一化
                for i in range(batch_np.shape[0]):
                    mean_val = batch_np[i].mean()
                    std_val = batch_np[i].std()
                    if std_val > eps:
                        #result[i] = (batch_np[i] - mean_val) / std_val
                        result[i] = np.abs((batch_np[i] - mean_val) / std_val)
            else:
                raise NameError('This normalization is not included!')

        elif batch_np.ndim == 3:  # (batch_size, 1, seq_len)
            if self.type == "0-1":
                # 对每个样本单独归一化到[0,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        result[i] = (batch_np[i] - min_val) / (max_val - min_val)
            elif self.type == "1-1":
                # 对每个样本单独归一化到[-1,1]
                for i in range(batch_np.shape[0]):
                    min_val = batch_np[i].min()
                    max_val = batch_np[i].max()
                    if max_val - min_val > eps:
                        #result[i] = 2 * (batch_np[i] - min_val) / (max_val - min_val) - 1
                        result[i] = np.abs(2 * (batch_np[i] - min_val) / (max_val - min_val) - 1)
            elif self.type == "mean-std":
                # 对每个样本单独进行均值方差归一化
                for i in range(batch_np.shape[0]):
                    mean_val = batch_np[i].mean()
                    std_val = batch_np[i].std()
                    if std_val > eps:
                        #result[i] = (batch_np[i] - mean_val) / std_val
                        result[i] = np.abs((batch_np[i] - mean_val) / std_val)
            else:
                raise NameError('This normalization is not included!')
        else:
            raise ValueError(f"不支持的维度: {batch_np.ndim}")

        # 返回与输入相同类型的数据
        if return_tensor:
            return torch.from_numpy(result).to(batch.dtype)
        else:
            return result


# 组合变换类
class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, seq):
        for t in self.transforms:
            seq = t(seq)
        return seq


class Retype(object):
    def __call__(self, seq):
        # 确保返回numpy数组
        if isinstance(seq, torch.Tensor):
            return seq.numpy()
        else:
            return seq