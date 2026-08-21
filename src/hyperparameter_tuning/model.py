import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, cin, cout, kernel_size, use_residual) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            cin, cout, kernel_size, stride=1, padding=kernel_size // 2
        )
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(
            cout, cout, kernel_size, stride=1, padding=kernel_size // 2
        )
        self.bn2 = nn.BatchNorm2d(cout)
        self.maxpool = nn.MaxPool2d(2)
        self.use_residual = use_residual
        if self.use_residual:
            self.skip = nn.Conv2d(cin, cout, 1) if (cin != cout) else nn.Identity()

    def forward(self, x):
        Y = self.bn1(self.conv1(x))
        Y = F.relu(Y)
        Y = self.bn2(self.conv2(Y))
        if self.use_residual:
            Y = Y + self.skip(x)
        Y = F.relu(Y)
        Y = self.maxpool(Y)
        return Y


class CNN(nn.Module):
    def __init__(
        self, channels, num_blocks, kernel_size, dropout, use_residual, num_classes=10
    ) -> None:
        super().__init__()
        chans = [1] + [channels * 2**i for i in range(num_blocks)]
        blocks = [
            Block(chans[i], chans[i + 1], kernel_size, use_residual)
            for i in range(num_blocks)
        ]
        self.net = nn.Sequential(
            *blocks,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.LazyLinear(num_classes),
        )

    def forward(self, x):
        return self.net(x)
