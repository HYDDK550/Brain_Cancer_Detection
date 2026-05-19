import torch.nn as nn
import torch

# 定义 BasicBlock 类，继承自 nn.Module，是最基础的残差结构
class BasicBlock(nn.Module):
    # 扩展因子，对于 BasicBlock 是 1，Bottleneck是 4（ResNet50 及以上使用）
    expansion = 1

    def __init__(self, in_channel, out_channel, stride=1, downsample=None, **kwargs):
        """
        in_channel: 输入通道数
        out_channel: 输出通道数
        stride: 步长，控制下采样（比如从 56x56 -> 28x28）
        downsample: 是否对输入做下采样（用于匹配维度）
        """
        super(BasicBlock, self).__init__()

        # 第一个卷积层，3x3卷积，可能带有步长（用于下采样）
        self.conv1 = nn.Conv2d(
            in_channels=in_channel, 
            out_channels=out_channel, 
            kernel_size=3, 
            stride=stride, 
            padding=1,   # 保证输出大小不变（除非stride改变）
            bias=False   # 不使用偏置，后面有BN层
        )
        # 批归一化
        self.bn1 = nn.BatchNorm2d(out_channel)
        # 激活函数
        self.relu = nn.ReLU()

        # 第二个卷积层，固定 stride=1
        self.conv2 = nn.Conv2d(
            in_channels=out_channel, 
            out_channels=out_channel, 
            kernel_size=3, 
            stride=1, 
            padding=1, 
            bias=False
        )
        # 第二个BN层
        self.bn2 = nn.BatchNorm2d(out_channel)

        # 如果输入输出维度不同，或者需要下采样，则使用 downsample 层调整维度
        self.downsample = downsample

    def forward(self, x):
        """
        前向传播过程
        """
        identity = x  # 保存输入 x，后面用于残差连接

        # 如果定义了 downsample，说明输入维度和输出不一致，需要先变换一下
        if self.downsample is not None:
            identity = self.downsample(x)

        # 卷积 -> BN -> ReLU
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # 第二个卷积 -> BN（没有激活）
        out = self.conv2(out)
        out = self.bn2(out)

        # 残差连接（将变换后的输入与卷积结果相加）
        out += identity
        # 再通过 ReLU 激活
        out = self.relu(out)

        return out



class Bottleneck(nn.Module):
    """
    Bottleneck 是 ResNet-50、ResNet-101、ResNet-152 等深层网络使用的残差结构。

    官方说明：
    - 原论文（ResNet v1）中，在下采样时使用的是：第一个1x1卷积stride=2，3x3卷积stride=1；
    - 但 PyTorch 中使用了修改版（ResNet v1.5）：1x1卷积stride=1，3x3卷积stride=2；
      -> 这样可以带来约0.5%的top-1准确率提升。

    原因：3x3卷积处理更丰富的空间信息，更适合做下采样。
    """
    # Bottleneck 的扩展因子为 4，表示输出通道数是中间通道数的4倍
    expansion = 4

    def __init__(self, in_channel, out_channel, stride=1, downsample=None,
                 groups=1, width_per_group=64):
        """
        in_channel: 输入特征图通道数
        out_channel: block 中间的“基础通道数”，最终输出通道是它的 4 倍
        stride: 步长，用于是否下采样（由 conv2 决定）
        downsample: 是否下采样输入（identity 分支用）
        groups: 分组卷积的组数，ResNeXt 用
        width_per_group: 每组的宽度，控制中间通道数
        """
        super(Bottleneck, self).__init__()

        # 计算 bottleneck 中间层的实际通道数（对 ResNeXt 有意义）
        width = int(out_channel * (width_per_group / 64.)) * groups

        # 1x1卷积：用于降维（squeeze），减少计算量
        self.conv1 = nn.Conv2d(
            in_channels=in_channel,
            out_channels=width,
            kernel_size=1,
            stride=1,        # 不做下采样
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(width)

        # 3x3卷积：主要的特征提取层，stride 控制是否下采样
        self.conv2 = nn.Conv2d(
            in_channels=width,
            out_channels=width,
            kernel_size=3,
            stride=stride,   # 下采样发生在这里
            padding=1,
            groups=groups,   # 普通 ResNet 为 1，ResNeXt 可设为 32
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(width)

        # 1x1卷积：升维（unsqueeze），恢复为 out_channel × 4
        self.conv3 = nn.Conv2d(
            in_channels=width,
            out_channels=out_channel * self.expansion,
            kernel_size=1,
            stride=1,
            bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channel * self.expansion)

        # 激活函数，inplace 节省内存
        self.relu = nn.ReLU(inplace=True)

        # 下采样模块（用于匹配 shortcut 分支的尺寸/通道）
        self.downsample = downsample

    def forward(self, x):
        """
        前向传播
        """
        identity = x  # 保存输入，用于残差连接

        # 如果维度不一致（如通道或空间尺寸），就用 downsample 处理 identity
        if self.downsample is not None:
            identity = self.downsample(x)

        # 主分支第1层：1x1降维
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # 主分支第2层：3x3卷积提取特征（可能下采样）
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # 主分支第3层：1x1升维
        out = self.conv3(out)
        out = self.bn3(out)

        # 残差连接：主分支 + identity 分支
        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """
    ResNet 主网络结构类，支持 ResNet-18/34/50/101/152 等不同深度的配置。
    构造方式：
    - 输入为图像张量 [B, 3, H, W]
    - 先通过 stem（卷积+池化）
    - 接着依次进入4个残差层 layer1~layer4
    - 最后做分类（如果 include_top=True）
    """

    def __init__(self,
                 block,                # 残差块类型（BasicBlock 或 Bottleneck）
                 blocks_num,           # 每个 layer 的残差块数量（如 [3, 4, 6, 3]）
                 num_classes=1000,     # 分类类别数
                 include_top=True,     # 是否包含全连接分类头
                 groups=1,             # 分组卷积数量（ResNeXt 可设置为 32）
                 width_per_group=64):  # 每组的通道数
        super(ResNet, self).__init__()

        self.include_top = include_top          # 是否保留全连接分类头
        self.in_channel = 64                    # 初始输入通道数

        self.groups = groups                    # 分组数量
        self.width_per_group = width_per_group  # 每组宽度

        # stem：初始卷积层（kernel=7, stride=2），输出 [B, 64, H/2, W/2]
        self.conv1 = nn.Conv2d(3, self.in_channel,
                               kernel_size=7, stride=2, padding=3, bias=False)

        # 批归一化 + ReLU 激活
        self.bn1 = nn.BatchNorm2d(self.in_channel)
        self.relu = nn.ReLU(inplace=True)

        # 最大池化层，继续下采样，输出 [B, 64, H/4, W/4]
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 构建残差层（包含多个block）
        self.layer1 = self._make_layer(block, 64, blocks_num[0])           # 不下采样
        self.layer2 = self._make_layer(block, 128, blocks_num[1], stride=2)  # 下采样，1/8
        self.layer3 = self._make_layer(block, 256, blocks_num[2], stride=2)  # 下采样，1/16
        self.layer4 = self._make_layer(block, 512, blocks_num[3], stride=2)  # 下采样，1/32

        # 如果包含顶层分类器，则加入池化和全连接层
        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # 全局池化成 [B, C, 1, 1]
            self.fc = nn.Linear(512 * block.expansion, num_classes)  # 全连接分类层

        # 对卷积层做 Kaiming 正态初始化（适用于 ReLU）
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, channel, block_num, stride=1):
        """
        构建一个残差层：
        - block: 残差块类型（BasicBlock 或 Bottleneck）
        - channel: 中间的基础通道数（注意输出为 channel * expansion）
        - block_num: 残差块个数
        - stride: 第一个块是否下采样
        """
        downsample = None

        # 如果输入通道与输出通道不一致，或步长不为1，则需要做 downsample 对齐尺寸
        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel,
                          channel * block.expansion,
                          kernel_size=1,
                          stride=stride,
                          bias=False),
                nn.BatchNorm2d(channel * block.expansion)
            )

        layers = []

        # 添加第一个残差块，可能包含下采样
        layers.append(block(self.in_channel,
                            channel,
                            downsample=downsample,
                            stride=stride,
                            groups=self.groups,
                            width_per_group=self.width_per_group))

        # 更新输入通道数，便于后续 block 使用
        self.in_channel = channel * block.expansion

        # 添加剩下的 block_num - 1 个残差块，通道数不变
        for _ in range(1, block_num):
            layers.append(block(self.in_channel,
                                channel,
                                groups=self.groups,
                                width_per_group=self.width_per_group))

        return nn.Sequential(*layers)  # 使用 nn.Sequential 封装返回
    
    def forward(self, x):
        # （卷积 → BN → ReLU → 池化）
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # 四个残差层（逐步下采样）
        x = self.layer1(x)  # 输出通道 64 * expansion
        x = self.layer2(x)  # 输出通道 128 * expansion
        x = self.layer3(x)  # 输出通道 256 * expansion
        x = self.layer4(x)  # 输出通道 512 * expansion

        # 如果包含分类层（用于图像分类任务）
        if self.include_top:
            x = self.avgpool(x)         # 全局池化 → [B, C, 1, 1]
            x = torch.flatten(x, 1)     # 展平成 [B, C]
            x = self.fc(x)              # 全连接分类 → [B, num_classes]

        return x


def resnet18(num_classes=1000, include_top=True, pretrained=False):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, include_top=include_top)
    # https://download.pytorch.org/models/resnet18-5c106cde.pth

def resnet34(num_classes=1000, include_top=True, pretrained=False):
    # https://download.pytorch.org/models/resnet34-333f7ec4.pth
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet50(num_classes=1000, include_top=True, pretrained=False):
    # https://download.pytorch.org/models/resnet50-19c8e357.pth
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet101(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet101-5d3b4d8f.pth
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, include_top=include_top)


def resnext50_32x4d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth
    groups = 32
    width_per_group = 4
    return ResNet(Bottleneck, [3, 4, 6, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)


def resnext101_32x8d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth
    groups = 32
    width_per_group = 8
    return ResNet(Bottleneck, [3, 4, 23, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)