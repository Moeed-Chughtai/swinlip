import torch
import torch.nn as nn


class Conv3dBNPReLU(nn.Module):
    """
    3D Spatio-Temporal Embedding Module frontend.
    
    - Conv3D: Kernel 3×5×5, Stride 1×1×1, Output Channels: 24
    - Normalization: BN (Batch Normalization)
    - Activation: PReLU (Parametric ReLU)
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 24,
                 kernel: tuple = (3, 5, 5), stride: tuple = (1, 1, 1)) -> None:
        super().__init__()
        kt, kh, kw = kernel
        pt = (kt - 1) // 2
        ph = (kh - 1) // 2
        pw = (kw - 1) // 2
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel,
            stride=stride,
            padding=(pt, ph, pw),
            bias=False,
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.act = nn.PReLU(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


def window_partition_2d(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition 2D feature maps into non-overlapping windows.
    
    Args:
        x: Input tensor of shape [B, H, W, C]
        window_size: Size of each window (M)
    
    Returns:
        windows: Tensor of shape [num_windows*B, M, M, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(
        -1, window_size, window_size, C
    )
    return windows


def window_reverse_2d(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """Reverse window partition to restore spatial maps.
    
    Args:
        windows: Windowed tensor of shape [num_windows*B, M, M, C]
        window_size: Size of each window (M)
        H, W: Target height and width
    
    Returns:
        x: Restored tensor of shape [B, H, W, C]
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class LayerNormChannelLast(nn.LayerNorm):
    """LayerNorm on channel-last tensors [*, C]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return super().forward(x)


class MLP(nn.Module):
    """Multi-Layer Perceptron with GELU activation and dropout."""
    
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
