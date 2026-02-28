import torch
import torch.nn as nn
from torchsummary import summary


class Inception(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels_conv1x1,
        temp_out_channels_3x3,
        out_channels_conv3x3,
        temp_out_channels_5x5,
        out_channels_conv5x5,
        out_channels_pool_conv1x1,
    ):
        """
        初始化一个包含多条并行路径的神经网络模块，每条路径使用不同的卷积操作提取特征。

        参数:
            in_channels (int): 输入特征图的通道数。
            out_channels_conv1x1 (int): 第一条路径中1x1卷积层的输出通道数。
            temp_out_channels_3x3 (int): 第二条路径中第一个1x1卷积层的输出通道数（用于降维）。
            out_channels_conv3x3 (int): 第二条路径中3x3卷积层的输出通道数。
            temp_out_channels_5x5 (int): 第三条路径中第一个1x1卷积层的输出通道数（用于降维）。
            out_channels_conv5x5 (int): 第三条路径中5x5卷积层的输出通道数。
            out_channels_pool_conv1x1 (int): 第四条路径中1x1卷积层的输出通道数。
        """
        super().__init__()

        # 路线一：使用1x1卷积进行特征变换
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels_conv1x1, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
        )

        # 路线二：先通过1x1卷积降维，再使用3x3卷积提取局部特征
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=temp_out_channels_3x3, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=temp_out_channels_3x3, out_channels=out_channels_conv3x3, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(),
        )

        # 路线三：先通过1x1卷积降维，再使用5x5卷积提取更大范围的局部特征
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=temp_out_channels_5x5, kernel_size=1, stride=1, padding=0),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=temp_out_channels_5x5, out_channels=out_channels_conv5x5, kernel_size=5, stride=1, padding=2
            ),
            nn.ReLU(),
        )

        # 路线四：先进行3x3最大池化保留主要特征，再通过1x1卷积调整通道数
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(
                in_channels=in_channels, out_channels=out_channels_pool_conv1x1, kernel_size=1, stride=1, padding=0
            ),
            nn.ReLU(),
        )

    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        outputs = torch.cat([branch1, branch2, branch3, branch4], dim=1)
        return outputs


class GooLeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(in_channels=64, out_channels=192, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.block2 = nn.Sequential(
            Inception(
                in_channels=192,
                out_channels_conv1x1=64,
                temp_out_channels_3x3=96,
                out_channels_conv3x3=128,
                temp_out_channels_5x5=16,
                out_channels_conv5x5=32,
                out_channels_pool_conv1x1=32,
            ),
            Inception(
                in_channels=256,
                out_channels_conv1x1=128,
                temp_out_channels_3x3=128,
                out_channels_conv3x3=192,
                temp_out_channels_5x5=32,
                out_channels_conv5x5=96,
                out_channels_pool_conv1x1=64,
            ),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.block3 = nn.Sequential(
            Inception(
                in_channels=480,
                out_channels_conv1x1=192,
                temp_out_channels_3x3=96,
                out_channels_conv3x3=208,
                temp_out_channels_5x5=16,
                out_channels_conv5x5=48,
                out_channels_pool_conv1x1=64,
            ),
            Inception(
                in_channels=512,
                out_channels_conv1x1=160,
                temp_out_channels_3x3=112,
                out_channels_conv3x3=224,
                temp_out_channels_5x5=24,
                out_channels_conv5x5=64,
                out_channels_pool_conv1x1=64,
            ),
            Inception(
                in_channels=512,
                out_channels_conv1x1=128,
                temp_out_channels_3x3=128,
                out_channels_conv3x3=256,
                temp_out_channels_5x5=24,
                out_channels_conv5x5=64,
                out_channels_pool_conv1x1=64,
            ),
            Inception(
                in_channels=512,
                out_channels_conv1x1=112,
                temp_out_channels_3x3=144,
                out_channels_conv3x3=288,
                temp_out_channels_5x5=32,
                out_channels_conv5x5=64,
                out_channels_pool_conv1x1=64,
            ),
            Inception(
                in_channels=528,
                out_channels_conv1x1=256,
                temp_out_channels_3x3=160,
                out_channels_conv3x3=320,
                temp_out_channels_5x5=32,
                out_channels_conv5x5=128,
                out_channels_pool_conv1x1=128,
            ),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.block4 = nn.Sequential(
            Inception(
                in_channels=832,
                out_channels_conv1x1=256,
                temp_out_channels_3x3=160,
                out_channels_conv3x3=320,
                temp_out_channels_5x5=32,
                out_channels_conv5x5=128,
                out_channels_pool_conv1x1=128,
            ),
            Inception(
                in_channels=832,
                out_channels_conv1x1=384,
                temp_out_channels_3x3=192,
                out_channels_conv3x3=384,
                temp_out_channels_5x5=48,
                out_channels_conv5x5=128,
                out_channels_pool_conv1x1=128,
            ),
            nn.AvgPool2d(kernel_size=7, stride=1, padding=0),
            nn.Flatten(),
            nn.Linear(in_features=1024, out_features=10),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return x


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GooLeNet().to(device)
    print(model)
    print("-" * 100)
    print(summary(model, (1, 224, 224)))
