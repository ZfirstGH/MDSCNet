import numpy as np


def add_awgn_noise(signal, snr_db):
    """
    向一维信号添加加性高斯白噪声（AWGN），给定信噪比（dB）。

    参数:
        signal : np.ndarray
            原始一维信号
        snr_db : float
            期望的信噪比，单位 dB

    返回:
        noisy_signal : np.ndarray
            添加噪声后的信号
        noise : np.ndarray
            生成的噪声序列（可用于验证）
    """
    # 确保信号是浮点型，避免整数截断
    signal = np.asarray(signal, dtype=np.float64)

    # 计算信号功率（均方值）
    signal_power = np.mean(signal ** 2)

    # 根据信噪比计算噪声功率
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear

    # 生成高斯白噪声（均值为0，方差 = noise_power）
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)

    # 叠加噪声
    noisy_signal = signal + noise

    return noisy_signal, noise