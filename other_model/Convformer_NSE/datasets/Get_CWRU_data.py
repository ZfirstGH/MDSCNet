#from .data_ch import *
import pandas as pd
import scipy.io as sio
import os
import numpy as np
import scipy.signal
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from torch.utils.data import DataLoader, TensorDataset
# from torchsummary import summary
import torch
from .add_noise import add_awgn_noise


class Data(object):
    def __init__(self, sample_num: int = 200, sample_len: int = 1280,
                 file_dir: str = 'data', source: list = [], target: list = [], split=0.3,
                 ch_map: dict = {}, SINR :int =None,seed:int =42,batch_size:int =45):  # raw_num :int  = 200,col_num :int = 1280
        self.target = target
        self.source = source
        self.sample_num = sample_num
        self.sample_len = sample_len
        self.file_dir = file_dir
        self.split = split
        self.ch_map = ch_map
        self.SINR=SINR
        self.seed=seed
        self.batch_size=batch_size

    def file_list(self, file_dir):
        return sorted(os.listdir(file_dir))

    # def data_prepare(self, normalize_type, sigma, train, val, test, Abs: bool = True):

    #     # the way of data preprocess
    #     if Abs:
    #         train_preprocess = Compose([Abs_Normalize(normalize_type)])
    #         # test_preprocess = Compose([RandomAddGaussian(sigma), RandomScale(sigma),
    #         #                            Abs_Normalize(normalize_type)])
    #         test_preprocess = Compose([Abs_Normalize(normalize_type)])
    #     else:
    #         train_preprocess = Compose([Normalize(normalize_type)])
    #         # test_preprocess = Compose([RandomAddGaussian(sigma), RandomScale(sigma),
    #         #                            Normalize(normalize_type)])
    #         test_preprocess = Compose([Normalize(normalize_type)])

    #     train_dataset = train_preprocess(train)
    #     val_dataset = test_preprocess(val)
    #     test_dataset = test_preprocess(test)
    #     return train_dataset, val_dataset, test_dataset

    def get_data(self):
        dir_list = self.source
        # print(dir_list)
        # 设置随机数种子保证结果可复现
        #np.random.seed(self.seed)

        # 初始化训练集和验证集列表
        train_data_list = []
        val_data_list = []
        train_label = np.array([])
        val_label = np.array([])
        class_num = 0
        for i in range(len(dir_list)):
            # 读取Excel文件
            file_path_format = '{}/{}'.format(self.file_dir, dir_list[i])
            file_List = self.file_list(file_path_format)
            class_num = len(file_List)
            for e in range(len(file_List)):
                fl=[]
                reshaped_data=[]
                file_path = '{}/{}'.format(file_path_format, file_List[e])
                mat_data = sio.loadmat(file_path)

                # 过滤出包含'DE_time'的变量名（排除内部元数据）
                de_time_keys = [key for key in mat_data.keys()
                                if not key.startswith('__') and 'DE_time' in key]
                # print("{}+{}".format(file_path, len(de_time_keys)))
                if len(de_time_keys)>1:
                    for key in de_time_keys:
                        if '099' in key:
                            fl= mat_data[key]
                            if fl.ndim == 2:
                                # 如果是 (L, 1) 的列向量，扁平化为一维
                                if fl.shape[1] == 1:
                                    fl = fl.flatten()
                                else:
                                    # 如果有多列，可能需要根据实际需求处理，这里假设每列是独立的
                                    # 可自行扩展，本例只处理一维数据
                                    raise ValueError(f"变量 {key} 是多维的，本示例仅处理一维数据。")
                else:
                    fl = mat_data[de_time_keys[0]]
                    if fl.ndim == 2:
                        # 如果是 (L, 1) 的列向量，扁平化为一维
                        if fl.shape[1] == 1:
                            fl = fl.flatten()
                        else:
                            # 如果有多列，可能需要根据实际需求处理，这里假设每列是独立的
                            # 可自行扩展，本例只处理一维数据
                            raise ValueError(f"变量 {de_time_keys[0]} 是多维的，本示例仅处理一维数据。")
                if len(fl) < (self.sample_num * (self.sample_len + 100)):
                    raise ValueError(f"原始数据不足以分割为{self.sample_num}个{self.sample_len}长度的样本")
                num_s = 0
                num_len = self.sample_num

                start, end = 0, self.sample_len
                while num_s < num_len:
                    x = fl[start:end]
                    sample = np.array(x)
                    if self.SINR is not None:
                        sample, _ = add_awgn_noise(sample, self.SINR)

                    # -----  0-1 归一化 -----
                    min_val = np.min(sample)
                    max_val = np.max(sample)
                    if max_val - min_val > 1e-8:  # 避免除零（防止所有值相同）
                        sample = (sample - min_val) / (max_val - min_val)
                    else:
                        sample = np.zeros_like(sample)  # 全相等时归一化为全 0，可根据需要调整
                    reshaped_data.append(sample)
                    start += (100 + self.sample_len)
                    end += (100 + self.sample_len)
                    num_s +=1
                # 计算分割点
                split_point = int((1 - self.split) * self.sample_num + 0.5)

                # 随机打乱索引
                indices = np.arange(self.sample_num)
                np.random.default_rng(seed=self.seed).shuffle(indices)

                # 分割数据
                train_indices = indices[:split_point]
                val_indices = indices[split_point:]

                # 将分割后的数据添加到对应列表
                reshaped_data=np.array(reshaped_data)
                train_data_list.append(reshaped_data[train_indices])
                val_data_list.append(reshaped_data[val_indices])
            train_l, val_l = self.get_label_C(file_List)
            val_label = np.append(val_label, val_l)
            train_label = np.append(train_label, train_l)
        # 将所有分割后的数据堆叠起来
        train_data = np.vstack(train_data_list)
        val_data = np.vstack(val_data_list)

        return train_data, val_data, train_label, val_label

    def get_label_C(self, file_list):
        title = np.array([i[:5] for i in file_list])
        new_title = np.array([self.ch_map.get(x, x) for x in title])
        # print(new_title)
        label = new_title[:, np.newaxis]
        test_label = label
        train_label = label
        label_copy = np.copy(label)
        # print (label_copy)

        for _ in range(max(int(self.sample_num * self.split + 0.5) - 1, 0)):  # self.raw_num*11 - 1
            test_label = np.hstack((test_label, label_copy))
        for _ in range(max(int(self.sample_num * (1 - self.split) + 0.5) - 1, 0)):  # self.raw_num*11 - 1
            train_label = np.hstack((train_label, label_copy))
        test_label = test_label.flatten()
        train_label = train_label.flatten()
        # print(train_label)
        # print(test_label)
        return train_label, test_label



    def get_label_test(self, file_list):
        title = np.array([i[:5] for i in file_list])
        new_title = np.array([self.ch_map.get(x, x) for x in title])
        # print(new_title)
        label = new_title[:, np.newaxis]
        test_label = label
        train_label = label
        label_copy = np.copy(label)
        # print (label_copy)

        for _ in range(self.sample_num - 1):  # self.raw_num*11 - 1
            test_label = np.hstack((test_label, label_copy))
        test_label = test_label.flatten()
        # print(train_label)
        # print(test_label)
        return test_label

    def get_data_test(self):
        dir_list = self.target

        # 初始化训练集和验证集列表
        test_data_list = []
        test_label = np.array([])

        for i in range(len(dir_list)):
            # 读取Excel文件
            file_path_format = '{}/{}'.format(self.file_dir, dir_list[i])
            file_List = self.file_list(file_path_format)
            for e in range(len(file_List)):
                fl = []
                reshaped_data = []
                file_path = '{}/{}'.format(file_path_format, file_List[e])
                mat_data = sio.loadmat(file_path)

                # 过滤出包含'DE_time'的变量名（排除内部元数据）
                de_time_keys = [key for key in mat_data.keys()
                                if not key.startswith('__') and 'DE_time' in key]
                # print("{}+{}".format(file_path, len(de_time_keys)))
                if len(de_time_keys) > 1:
                    for key in de_time_keys:
                        if '099' in key:
                            fl = mat_data[key]
                            if fl.ndim == 2:
                                # 如果是 (L, 1) 的列向量，扁平化为一维
                                if fl.shape[1] == 1:
                                    fl = fl.flatten()
                                else:
                                    # 如果有多列，可能需要根据实际需求处理，这里假设每列是独立的
                                    # 可自行扩展，本例只处理一维数据
                                    raise ValueError(f"变量 {key} 是多维的，本示例仅处理一维数据。")
                else:
                    fl = mat_data[de_time_keys[0]]
                    if fl.ndim == 2:
                        # 如果是 (L, 1) 的列向量，扁平化为一维
                        if fl.shape[1] == 1:
                            fl = fl.flatten()
                        else:
                            # 如果有多列，可能需要根据实际需求处理，这里假设每列是独立的
                            # 可自行扩展，本例只处理一维数据
                            raise ValueError(f"变量 {de_time_keys[0]} 是多维的，本示例仅处理一维数据。")

                if len(fl) < (self.sample_num * (self.sample_len + 100)):
                    raise ValueError(f"原始数据不足以分割为{self.sample_num}个{self.sample_len}长度的样本")

                num_s = 0
                num_len = self.sample_num

                start, end = 0, self.sample_len
                while num_s < num_len:
                    x = fl[start:end]
                    sample = np.array(x)
                    if self.SINR is not None:
                        sample, _ = add_awgn_noise(sample, self.SINR)

                    # -----  0-1 归一化 -----
                    min_val = np.min(sample)
                    max_val = np.max(sample)
                    if max_val - min_val > 1e-8:  # 避免除零（防止所有值相同）
                        sample = (sample - min_val) / (max_val - min_val)
                    else:
                        sample = np.zeros_like(sample)  # 全相等时归一化为全 0，可根据需要调整
                    reshaped_data.append(sample)
                    start += (100 + self.sample_len)
                    end += (100 + self.sample_len)
                    num_s +=1
                test_data_list.append(reshaped_data)
            test_l = self.get_label_test(file_List)
            test_label = np.append(test_label, test_l)
        # 将所有分割后的数据堆叠起来
        TEST_data = np.vstack(test_data_list)

        return TEST_data, test_label

    def get_loader(self):
        train_data, val_data, train_label_C, val_label_C= self.get_data()

        test_data, test_lable = self.get_data_test()
        lb = LabelBinarizer()
        train_label_C = lb.fit_transform(train_label_C)
        val_label_C = lb.fit_transform(val_label_C)

        test_label = lb.fit_transform(test_lable)
        if train_label_C.shape[1] == 1:
            # 假设 label 取值 0/1，扩展成 [1,0] 和 [0,1]
            train_label_C = np.hstack([1 - train_label_C, train_label_C])
        if val_label_C.shape[1] == 1:
            # 假设 label 取值 0/1，扩展成 [1,0] 和 [0,1]
            val_label_C = np.hstack([1 - val_label_C, val_label_C])

        if test_label.shape[1] == 1:
            # 假设 label 取值 0/1，扩展成 [1,0] 和 [0,1]
            test_label = np.hstack([1 - test_label, test_label])


        print('val_data.shape:', val_data.shape)
        print('train_data.shape:', train_data.shape)
        print('test_data.shape:', test_data.shape)

        print('val_label_C.shape:', val_label_C.shape)
        print('train_label_C.shape:', train_label_C.shape)

        print('test_label.shape:', test_label.shape)


        # train_data, val_data, test_data = self.data_prepare(normalize_type="0-1", sigma=0.0,
        #                                                     # "0-1","1-1","mean-std"
        #                                                     train=train_data,
        #                                                     val=val_data,
        #                                                     test=test_data,
        #                                                     Abs=True
        #                                                     )
        # 转换为PyTorch张量
        train_data_tensor = torch.tensor(train_data, dtype=torch.float32)
        # 将标签转换为类别索引（而不是one-hot编码）
        train_label_C_tensor = torch.tensor(np.argmax(train_label_C, axis=1), dtype=torch.long)


        val_data_tensor = torch.tensor(val_data, dtype=torch.float32)
        val_label_C_tensor = torch.tensor(np.argmax(val_label_C, axis=1), dtype=torch.long)

        test_data_tensor = torch.tensor(test_data, dtype=torch.float32)
        test_label_tensor = torch.tensor(np.argmax(test_label, axis=1), dtype=torch.long)


        
        train_dataset = TensorDataset(train_data_tensor, train_label_C_tensor)
        val_dataset = TensorDataset(val_data_tensor, val_label_C_tensor)
        test_dataset = TensorDataset(test_data_tensor, test_label_tensor)
        g = torch.Generator()
        g.manual_seed(self.seed)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size,
                                  shuffle=True, generator=g, drop_last=True)
        test_loader = DataLoader(test_dataset, batch_size=25)
        val_loader = DataLoader(val_dataset, batch_size=25)
        return train_loader, val_loader, test_loader


if __name__ == '__main__':
    data = Data



