from torchvision.datasets import FashionMNIST
import torchvision
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from model import GooLeNet
import torch
import torch.nn as nn
import copy
import time
import pandas as pd


# 加载数据集
def train_val_data(batch_size=64, num_workers=2):
    train_data = FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=torchvision.transforms.Compose(
            [torchvision.transforms.Resize(size=224), torchvision.transforms.ToTensor()]
        ),
    )

    # 划分训练集和验证集
    train_data, val_data = torch.utils.data.random_split(
        dataset=train_data, lengths=[round(len(train_data) * 0.8), len(train_data) - round(len(train_data) * 0.8)]
    )

    train_loader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers,pin_memory=True)
    val_loader = DataLoader(dataset=val_data, batch_size=batch_size, shuffle=True, num_workers=num_workers,pin_memory=True)

    return train_loader, val_loader


# 训练模型的函数
def train_model(model: nn.Module, train_loader, val_loader, num_epochs=10, learning_rate=0.001):
    """
    训练神经网络模型，并在每个epoch后使用验证集评估模型性能。
    
    参数:
        model (nn.Module): 待训练的神经网络模型。
        train_loader: 训练数据加载器，用于提供批量训练数据。
        val_loader: 验证数据加载器，用于提供批量验证数据。
        num_epochs (int): 训练的总轮数，默认为10。
        learning_rate (float): 学习率，默认为0.001。
        
    返回:
        train_process (pd.DataFrame): 包含每个epoch的训练和验证损失、准确率的数据框。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 定义优化器，使用Adam算法进行参数更新
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # 定义损失函数，使用交叉熵损失
    loss_fn = nn.CrossEntropyLoss()

    # 将模型移动到指定设备（GPU或CPU）
    model = model.to(device=device)

    # 保存最佳模型的参数
    best_model_weights = copy.deepcopy(model.state_dict())

    # 初始化记录变量
    best_acc = 0.0  # 最佳验证集准确率
    train_loss_list = []  # 每个epoch的训练损失列表
    val_loss_list = []  # 每个epoch的验证损失列表
    train_acc_list = []  # 每个epoch的训练准确率列表
    val_acc_list = []  # 每个epoch的验证准确率列表

    # 开始训练循环
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print("-" * 10)

        # 记录当前时间以计算耗时
        start_time = time.time()

        # 初始化当前epoch的统计变量
        train_loss = 0.0  # 当前epoch的训练损失
        train_acc = 0.0  # 当前epoch的训练准确率
        val_loss = 0.0  # 当前epoch的验证损失
        val_acc = 0.0  # 当前epoch的验证准确率
        train_num = 0  # 当前epoch的训练样本数
        val_num = 0  # 当前epoch的验证样本数

        # 在训练集上进行训练
        for step, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            # 设置模型为训练模式
            model.train()
            # 前向传播
            outputs = model(images)
            prediction_labels = torch.argmax(outputs, dim=1)
            # 计算损失
            loss = loss_fn(outputs, labels)

            # 清空梯度
            optimizer.zero_grad()
            # 反向传播
            loss.backward()
            # 更新参数
            optimizer.step()

            # 累计训练损失和准确率
            train_loss += loss.item() * images.size(0)
            train_acc += torch.sum(prediction_labels == labels.data)
            train_num += images.size(0)

        # 在验证集上进行评估
        for step, (images, labels) in enumerate(val_loader):
            images = images.to(device)
            labels = labels.to(device)

            # 设置模型为评估模式
            model.eval()
            # 前向传播
            outputs = model(images)
            prediction_labels = torch.argmax(outputs, dim=1)
            # 计算损失
            loss = loss_fn(outputs, labels)

            # 累计验证损失和准确率
            val_loss += loss.item() * images.size(0)
            val_acc += torch.sum(prediction_labels == labels.data)
            val_num += images.size(0)

        # 计算并记录当前epoch的平均损失和准确率
        train_loss_list.append(train_loss / train_num)
        train_acc_list.append(train_acc.item() / train_num)
        val_loss_list.append(val_loss / val_num)
        val_acc_list.append(val_acc.item() / val_num)

        # 打印当前epoch的结果
        print(f"epoch:{epoch+1} Train Loss: {train_loss_list[-1]:.4f} Train Acc: {train_acc_list[-1]:.4f}")
        print(f"epoch:{epoch+1} Val Loss: {val_loss_list[-1]:.4f} Val Acc: {val_acc_list[-1]:.4f}")

        # 如果当前验证准确率更高，则保存模型参数
        if val_acc_list[-1] > best_acc:
            best_acc = val_acc_list[-1]
            best_model_weights = copy.deepcopy(model.state_dict())

        # 打印当前epoch的耗时
        time_used = time.time() - start_time
        print(f"Time used: {time_used:.2f}s")
        print()

    # 保存最佳模型参数到文件
    torch.save(best_model_weights, "./best_model/best_model.pth")

    # 构建训练过程的DataFrame
    train_process = pd.DataFrame(
        data={
            "epoch": range(1, num_epochs + 1),
            "train_loss": train_loss_list,
            "train_acc": train_acc_list,
            "val_loss": val_loss_list,
            "val_acc": val_acc_list,
        }
    )

    return train_process


def plot_process(train_process):
    """
    绘制训练过程中的损失和准确率变化曲线。

    参数:
        train_process (dict): 包含训练过程中各个epoch的损失和准确率数据的字典。
                             字典应包含以下键:
                             - "epoch": epoch列表
                             - "train_loss": 训练集损失列表
                             - "val_loss": 验证集损失列表
                             - "train_acc": 训练集准确率列表
                             - "val_acc": 验证集准确率列表

    返回值:
        None: 该函数不返回任何值，仅用于绘图展示。
    """
    # 创建一个图形窗口，设置图形大小为12x4英寸
    plt.figure(figsize=(12, 4))

    # 绘制第一个子图：训练集和验证集的损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_process["epoch"], train_process["train_loss"], "ro-", label="train_loss")
    plt.plot(train_process["epoch"], train_process["val_loss"], "bs-", label="val_loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("loss")

    # 绘制第二个子图：训练集和验证集的准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(train_process["epoch"], train_process["train_acc"], "ro-", label="train_acc")
    plt.plot(train_process["epoch"], train_process["val_acc"], "bs-", label="val_acc")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("acc")
    
    # 显示绘制的图形
    plt.show()


if __name__ == "__main__":
    # 实例化模型
    model = GooLeNet()

    # 数据处理
    train_loader, val_loader = train_val_data(batch_size=64, num_workers=0)
    print("data is ok")

    # 训练
    train_process = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader, num_epochs=20, learning_rate=0.001
    )

    # 绘图
    plot_process(train_process)
