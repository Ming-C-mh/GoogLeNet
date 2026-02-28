import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.datasets import FashionMNIST
from model import GooLeNet
import torch.nn as nn


# 加载数据集
def test_data():
    """
    加载FashionMNIST测试数据集并返回数据加载器和类别标签。

    说明:
        该函数无需传入参数，内部已固定配置相关参数。
        默认使用batch_size=1和num_workers=2进行数据加载。

    返回:
        test_loader (DataLoader): 配置好的测试数据加载器，用于批量加载测试数据。
        class_labels (list): 数据集中各类别的标签列表。
    """
    # 创建FashionMNIST测试数据集实例
    test_data = FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=torchvision.transforms.Compose(
            [torchvision.transforms.Resize(size=224), torchvision.transforms.ToTensor()]
        ),
    )

    # 使用DataLoader包装数据集，支持批量加载和多线程处理
    test_loader = DataLoader(dataset=test_data, batch_size=1, shuffle=True, num_workers=4)
    class_labels = test_data.classes

    return test_loader, class_labels


def test_model(model: nn.Module, test_loader, class_labels, show="labels"):
    """
    在测试集上评估模型的准确度。

    参数:
        model (nn.Module): 要测试的神经网络模型。
        test_loader (DataLoader): 包含测试数据的数据加载器。
        class_labels (list): 类别标签列表，用于将预测结果映射为可读的标签。
        show (str): 控制输出格式，可选值为 "labels"（显示标签）或 "num"（显示数字）。

    返回:
        无返回值。函数会打印测试集上的准确度以及每条样本的预测与真实标签对比。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # 初始化测试准确度和样本数量
    test_acc = 0.0
    test_num = 0

    # 测试过程，不涉及反向传播
    with torch.no_grad():
        for step, (images, labels) in enumerate(test_loader, 0):
            images = images.to(device)
            labels = labels.to(device)

            model.eval()
            outputs = model(images)
            prediciton_label = torch.argmax(outputs, dim=1)

            # 根据指定格式显示预测结果
            if show == "labels":
                print(
                    f"predition_label:{class_labels[prediciton_label.item()]}".ljust(30)
                    + "------   "
                    + f"real_labels:{class_labels[labels.item()]}"
                )
            elif show == "num":
                print(f"predition_label:{prediciton_label.item()} ------ real_label:{labels.item()}")

            # 累计正确预测的数量
            test_acc += torch.sum(prediciton_label == labels.data)

            # 累计测试样本总数
            test_num += images.size(0)

    # 打印测试集准确度
    print(f"测试集准确度: {test_acc/test_num*100:.2f}%")


if __name__ == "__main__":
    model = GooLeNet()
    model.load_state_dict(torch.load("./best_model/best_model.pth"))

    test_loader, class_labels = test_data()
    test_model(model, test_loader, class_labels=class_labels, show="labels")
