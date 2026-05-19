import math
from typing import List, Sequence

import torch
from torch import nn

__all__ = ["MobileNeXt", "mobilenext"]


def _make_divisible(v: float, divisor: int, min_value: int = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def _build_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "relu6":
        return nn.ReLU6(inplace=True)
    if name in {"silu", "swish"}:
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported activation: {name}")


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        norm_layer=None,
        activation: str = "ReLU6",
    ) -> None:
        padding = (kernel_size - 1) // 2
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        super().__init__(
            nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size,
                stride,
                padding,
                groups=groups,
                bias=False,
            ),
            norm_layer(out_planes),
            _build_activation(activation),
        )


class SandGlass(nn.Module):
    def __init__(
        self,
        inp: int,
        oup: int,
        stride: int,
        expand_ratio: int,
        norm_layer=None,
        activation: str = "ReLU6",
        keep_3x3: bool = False,
    ) -> None:
        super().__init__()
        assert stride in [1, 2]

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        hidden_dim = inp // expand_ratio
        if hidden_dim < oup / 6.0:
            hidden_dim = math.ceil(oup / 6.0)
            hidden_dim = _make_divisible(hidden_dim, 16)

        self.use_res_connect = stride == 1 and inp == oup

        layers: List[nn.Module] = []
        if expand_ratio == 2 or inp == oup or keep_3x3:
            layers.append(
                ConvBNAct(
                    inp,
                    inp,
                    kernel_size=3,
                    stride=1,
                    groups=inp,
                    norm_layer=norm_layer,
                    activation=activation,
                )
            )
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(inp, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                    norm_layer(hidden_dim),
                ]
            )
        layers.append(
            ConvBNAct(
                hidden_dim,
                oup,
                kernel_size=1,
                stride=1,
                groups=1,
                norm_layer=norm_layer,
                activation=activation,
            )
        )
        if expand_ratio == 2 or inp == oup or keep_3x3 or stride == 2:
            layers.extend(
                [
                    nn.Conv2d(
                        oup,
                        oup,
                        kernel_size=3,
                        stride=stride,
                        groups=oup,
                        padding=1,
                        bias=False,
                    ),
                    norm_layer(oup),
                ]
            )
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.use_res_connect:
            out = x + out
        return out


class MobileNeXt(nn.Module):
    def __init__(
        self,
        num_classes: int = 1000,
        width_mult: float = 1.0,
        sand_glass_setting: Sequence[Sequence[float]] = None,
        round_nearest: int = 8,
        block=None,
        norm_layer=None,
        activation: str = "ReLU6",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.block = SandGlass if block is None else block
        self.norm_layer = nn.BatchNorm2d if norm_layer is None else norm_layer

        if sand_glass_setting is None:
            sand_glass_setting = [
                [2, 96, 1, 2],
                [6, 144, 1, 1],
                [6, 192, 3, 2],
                [6, 288, 3, 2],
                [6, 384, 4, 1],
                [6, 576, 4, 2],
                [6, 960, 2, 1],
                [6, 1280, 1, 1],
            ]

        if len(sand_glass_setting) == 0 or len(sand_glass_setting[0]) != 4:
            raise ValueError("sand_glass_setting should be a non-empty list of [t, c, n, s]")

        input_channel = _make_divisible(32 * width_mult, round_nearest)
        self.stem = ConvBNAct(
            3,
            input_channel,
            stride=2,
            norm_layer=self.norm_layer,
            activation=activation,
        )

        stages: List[nn.Module] = []
        for t, c, b, s in sand_glass_setting:
            output_channel = _make_divisible(c * width_mult, round_nearest)
            blocks: List[nn.Module] = []
            for i in range(int(b)):
                stride = s if i == 0 else 1
                blocks.append(
                    self.block(
                        input_channel,
                        output_channel,
                        stride,
                        expand_ratio=t,
                        norm_layer=self.norm_layer,
                        activation=activation,
                        keep_3x3=(b == 1 and s == 1 and i == 0),
                    )
                )
                input_channel = output_channel
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)

        last_channel = _make_divisible(1280 * max(1.0, width_mult), round_nearest)
        self.head = ConvBNAct(
            input_channel,
            last_channel,
            kernel_size=1,
            stride=1,
            norm_layer=self.norm_layer,
            activation=activation,
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(last_channel, num_classes),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)


def mobilenext(num_classes=1000, pretrained=False):
    return MobileNeXt(num_classes=num_classes)
