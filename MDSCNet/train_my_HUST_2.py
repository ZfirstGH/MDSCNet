import numpy as np
import time
import itertools
from sklearn.metrics import confusion_matrix
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
# matplotlib.use('TkAgg')
from datetime import datetime
import torch.nn.functional as F
import os
from pathlib import Path
import random

if __package__:
    from .datasets.Get_HUST_data import Data
    from .loss_function.loss_function import CombinedCenterLoss_2
    from .model.MDSCNet import MDSCNet
else:
    from datasets.Get_HUST_data import Data
    from loss_function.loss_function import CombinedCenterLoss_2
    from model.MDSCNet import MDSCNet

# 训练函数
def train(model, dataloader, criterion_ccl, criterion_ce, optimizer, device,Ce=1.5, Cin=2.5):
    model.train()
    # running_loss = 0.0
    # correct = 0
    # total = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        inputs = inputs.unsqueeze(1)
        optimizer.zero_grad()

        classify, feature ,centers = model(inputs)
        loss_center = criterion_ccl(feature, labels,centers)  # feature.detach()
        loss_ce = criterion_ce(classify, labels)
        loss = Ce * loss_ce + Cin * loss_center 
        loss.backward()
        optimizer.step()

    #     running_loss += loss.item() * inputs.size(0)
    #     _, predicted = torch.max(classify, 1)
    #     total += labels.size(0)
    #     correct += (predicted == labels).sum().item()

    # epoch_loss = running_loss / total
    # epoch_acc = correct / total
    return 0#epoch_loss, epoch_acc


def validate(model, dataloader, criterion_ccl, criterion_ce, device,Ce=1.5, Cin=2.5):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.unsqueeze(1)
    
            classify, feature,centers = model(inputs)
            loss_center = criterion_ccl(feature, labels,centers)
            loss_ce = criterion_ce(classify, labels)
            loss = Ce * loss_ce + Cin * loss_center  
    
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(classify, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


# 验证函数
def test(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.unsqueeze(1)
            #outputs, _, _ = model(inputs)
            outputs= model(inputs)[0]
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc
def plot_confusion_matrix(cm, classes, title='Confusion matrix', cmap=plt.cm.Blues, normalize=False, save_path=None):
    """
    绘制混淆矩阵

    参数:
    cm: 混淆矩阵数组
    classes: 类别标签列表
    title: 图表标题
    cmap: 颜色映射
    normalize: 是否归一化
    save_path: 图片保存路径
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title += ' (Normalized)'
    else:
        fmt = 'd'

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # 设置坐标轴标签
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)

    # 在每个单元格中添加数值
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=10)

    plt.tight_layout()

    # 如果有保存路径，则保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"混淆矩阵已保存为: {save_path}")

def set_seed(seed=42):
    """设置所有随机种子以确保实验可重复"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 对多GPU也有效
    np.random.seed(seed)
    random.seed(seed)

    # 配置CUDA以实现确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_main(data_directory, file_dir, source, target, seeds:int =1,SINR = None,Ce: float = 1.5, Cin: float = 2.5):
    # 行数/列数
    num_segments = 150
    segment_length = 1024
    split = 0.3

    if seeds not in (1, 2, 3, 4, 5):
        raise ValueError("experiment seed must be one of 1, 2, 3, 4, 5")
    set_seed(seeds)
    seed = seeds
    batch_size = 32
    #SINR = SINR


    # source = [0, 2]
    # target = [1, 3]
    ch_map = {'H': '0', '0.5X_B': '1', '0.5X_C': '2', '0.5X_I': '3', '0.5X_O': '4', 'B': '5', 'C': '6', 'I': '7',
              'O': '8'}
    # 类别数
    classes = 9
    epochs = 100

    checkpoint = Path(file_dir) / "best_model.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # 初始化模型、损失函数和优化器
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MDSCNet(classes=classes).to(device)
    # 使用交叉熵损失函数
    criterion_ce = nn.CrossEntropyLoss().to(device)
    criterion_ccl = CombinedCenterLoss_2().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    # optimizer.add_param_group({'params': criterion_ccl.centers, 'lr': 0.0014})
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5,min_lr=1e-5)
    # 训练模型
    begin_time = time.time()
    best_loss = float("inf")
    best_acc = float("-inf")
    best_epoch = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    data = Data(sample_num=num_segments, sample_len=segment_length,
                file_dir=data_directory, source=source, target=target,
                split=split, ch_map=ch_map, seed=seed, SINR=SINR, batch_size=batch_size)

    train_loader, val_loader, test_loader = data.get_loader()
    if not len(train_loader):
        raise ValueError("source training set is smaller than one full batch")
    train_eval_loader = torch.utils.data.DataLoader(train_loader.dataset, batch_size=batch_size)
    end_time0 = time.time()
    print(f'Training time: {end_time0 - begin_time:.2f} seconds')

    for epoch in range(epochs):
        train(model=model, dataloader=train_loader, criterion_ccl=criterion_ccl,
                                      criterion_ce=criterion_ce, optimizer=optimizer, device=device, Ce = Ce,Cin=Cin)
        
        train_loss, train_acc = validate(model=model, dataloader=train_eval_loader, criterion_ccl=criterion_ccl,
                                     criterion_ce=criterion_ce, device=device, Ce = Ce,Cin=Cin)
        val_loss, val_acc = validate(model=model, dataloader=val_loader, criterion_ccl=criterion_ccl,
                                     criterion_ce=criterion_ce, device=device, Ce = Ce,Cin=Cin)
        # test_loss, test_acc = test(model=model, dataloader=test_loader, criterion=criterion_ce, device=device)

        scheduler.step(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        total_loss = train_loss + val_loss

        print(f'Epoch {epoch + 1}/{epochs}:')
        print(f'Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}')
        print(f'Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}')
        # print(f'Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}')
        print("学习率：{}".format(optimizer.param_groups[0]['lr']))
        # print("学习率1：{}".format(optimizer.param_groups[1]['lr']))

        # 保存最佳模型
        if (val_acc > best_acc or
                (abs(val_acc - best_acc) < 1e-6 and val_loss < best_loss)):
            best_epoch = epoch + 1
            best_loss = val_loss
            best_acc = val_acc
            pending_checkpoint = checkpoint.with_suffix(".tmp")
            with pending_checkpoint.open("wb") as stream:
                torch.save(model.state_dict(), stream)
            pending_checkpoint.replace(checkpoint)


    end_time = time.time()
    print(f'Training time: {end_time - begin_time:.2f} seconds')
    print(f'best epoch : {best_epoch}, val_acc : {best_acc}, val_loss : {best_loss}')

    # 加载最佳模型并评估
    if best_epoch == 0:
        raise RuntimeError("training produced no valid validation checkpoint")
    with checkpoint.open("rb") as stream:
        model.load_state_dict(torch.load(stream, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.unsqueeze(1)
            outputs = model.forward_run(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 绘制混淆矩阵
    # 绘制混淆矩阵
    confusion_mat = confusion_matrix(all_labels, all_preds)

    # 生成时间戳用于文件名
    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 创建图形
    plt.figure(figsize=(10, 8))

    # 绘制未归一化的混淆矩阵
    plot_confusion_matrix(confusion_mat, classes=range(classes),
                          title='Confusion Matrix',
                          save_path=f"{file_dir}/confusion_matrix.png")

    # # 显示图形
    # plt.show()
    plt.close()

    # 创建第二个图形 - 归一化的混淆矩阵
    plt.figure(figsize=(10, 8))
    plot_confusion_matrix(confusion_mat, classes=range(classes),
                          title='Confusion Matrix',
                          normalize=True,
                          save_path=f"{file_dir}/confusion_matrix_normalized.png")
    # plt.show()
    plt.close()

    # # 可选：保存为PDF格式
    # plt.figure(figsize=(10, 8))
    # plot_confusion_matrix(confusion_mat, classes=range(classes),
    #                       title='Confusion Matrix',
    #                       save_path=f"{file_dir}/confusion_matrix.pdf")
    # plt.show()

    # 打印混淆矩阵的统计信息
    print("\n=== 混淆矩阵统计 ===")
    print(f"总样本数: {np.sum(confusion_mat)}")
    print(f"准确预测数: {np.trace(confusion_mat)}")
    print(f"整体准确率: {np.trace(confusion_mat) / np.sum(confusion_mat):.4f}")


    # 保存统计信息到文件
    stats_filename = f"{file_dir}/confusion_matrix_stats.txt"
    with open(stats_filename, 'w') as f:
        f.write("混淆矩阵统计信息\n")
        f.write("================\n\n")
        f.write(f"总样本数: {np.sum(confusion_mat)}\n")
        f.write(f"准确预测数: {np.trace(confusion_mat)}\n")
        f.write(f"整体准确率: {np.trace(confusion_mat) / np.sum(confusion_mat):.4f}\n\n")

    print(f"统计信息已保存为: {stats_filename}")
    
    return np.trace(confusion_mat) / np.sum(confusion_mat)


def test_time(data_directory, file_dir, source, target, seeds:int =1,SINR = None):
    
    # 行数/列数
    num_segments = 150
    segment_length = 1024
    split = 0.3
    set_seed(seeds)
    seed = seeds
    batch_size = 32
    #SINR = SINR

    ch_map = {'H': '0', '0.5X_B': '1', '0.5X_C': '2', '0.5X_I': '3', '0.5X_O': '4', 'B': '5', 'C': '6', 'I': '7',
              'O': '8'}
    # 类别数
    classes = 9
    epochs = 100

    os.makedirs(file_dir,exist_ok=True)
    # 初始化模型、损失函数和优化器
    device = torch.device("cpu")
    model = MDSCNet(classes=classes).to(device)
    data = Data(sample_num=num_segments, sample_len=segment_length,
                file_dir=data_directory, source=source, target=target,
                split=split, ch_map=ch_map, seed=seed, SINR=SINR, batch_size=batch_size)

    train_loader, val_loader, test_loader = data.get_loader()
    # 加载最佳模型并评估
    with (Path(file_dir) / "best_model.pth").open("rb") as stream:
        model.load_state_dict(torch.load(stream, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    start_time=time.time()
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            inputs = inputs.unsqueeze(1)
            outputs = model.forward_run(inputs)
            _, preds = torch.max(outputs, 1)
    end_time = time.time()

    return end_time - start_time


if __name__ == '__main__':
    file_dir0 = 'my_crwu'
 
