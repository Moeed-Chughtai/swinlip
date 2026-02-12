from typing import Tuple

import torch
import torch.nn as nn

from .modules import Conv3dBNPReLU, MLP, LayerNormChannelLast, window_partition_2d, window_reverse_2d


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention with relative position bias."""
    
    def __init__(self, dim: int, window_size: int, num_heads: int) -> None:
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) * (2 * window_size - 1), num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N, N, -1)
        bias = bias.permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        out = self.proj(out)
        return out


class SwinBlock(nn.Module):
    """Swin Transformer block with window attention and shifted window attention."""
    
    def __init__(self, dim: int, input_resolution: Tuple[int, int], num_heads: int, window_size: int,
                 shift_size: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = LayerNormChannelLast(dim)
        self.attn = WindowAttention(dim, window_size, num_heads)
        self.norm2 = LayerNormChannelLast(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, h, w, C = x.shape
        assert h == H and w == W
        shortcut = x
        x = self.norm1(x)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        x_windows = window_partition_2d(x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)

        x = window_reverse_2d(attn_windows, self.window_size, H, W)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class PatchMerging(nn.Module):
    """Patch merging layer that reduces spatial resolution and doubles channels."""
    
    def __init__(self, input_resolution: Tuple[int, int], dim: int) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = LayerNormChannelLast(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = self.input_resolution
        B, Hx, Wx, C = x.shape
        assert (Hx, Wx) == (H, W)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = self.norm(x)
        x = self.reduction(x)
        return x


class SwinStage(nn.Module):
    """Swin Transformer stage containing multiple SwinBlocks and optional downsampling."""
    
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int,
                 input_resolution: Tuple[int, int], downsample: bool) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(depth):
            shift = 0 if i % 2 == 0 else window_size // 2
            self.blocks.append(
                SwinBlock(dim, input_resolution, num_heads, window_size, shift)
            )
        self.downsample = PatchMerging(input_resolution, dim) if downsample else None
        self.next_resolution = (input_resolution[0] // 2, input_resolution[1] // 2) if downsample else input_resolution

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class ConformerConvModule(nn.Module):
    """
    1D Convolutional Module for Conformer architecture.
    
    According to the paper, for streaming mode:
    - Remove Batch Normalization (BN) from the Convolutional Module
    - This is because BN can cause issues with smaller batch sizes or varying sequence lengths
    """
    
    def __init__(self, dim: int, kernel_size: int = 15, use_bn: bool = False) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(dim)
        self.pointwise_conv1 = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, 
                                       padding=kernel_size // 2, groups=dim)
        self.use_bn = use_bn
        self.bn = nn.BatchNorm1d(dim) if use_bn else nn.Identity()
        self.swish = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.layer_norm(x)
        y = y.transpose(1, 2)
        y = self.pointwise_conv1(y)
        y = self.glu(y)
        y = self.depthwise_conv(y)
        y = self.bn(y)
        y = self.swish(y)
        y = self.pointwise_conv2(y)
        y = y.transpose(1, 2)
        return y


class MHSA1D(nn.Module):
    """1D Multi-Head Self-Attention for temporal sequences."""
    
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.attn(x, x, x, need_weights=False)
        return y


class Conformer1DBlock(nn.Module):
    """
    1D Convolutional Attention Block based on Conformer architecture.
    
    According to Equations 6-9 in the paper:
    - y' = g_z + 1/2 FFN(g_z)
    - y'' = y' + MHSA(y')
    - y''' = y'' + CNN(y'')
    - y = LN(y''' + 1/2 FFN(y'''))
    
    For streaming mode, MHSA is removed.
    """
    
    def __init__(self, dim: int, num_heads: int, use_mhsa: bool = True, use_bn: bool = False) -> None:
        super().__init__()
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(dim), 
            nn.Linear(dim, 4 * dim), 
            nn.GELU(), 
            nn.Dropout(0.0), 
            nn.Linear(4 * dim, dim)
        )
        self.use_mhsa = use_mhsa
        self.mhsa = MHSA1D(dim, num_heads) if use_mhsa else nn.Identity()
        self.conv = ConformerConvModule(dim, use_bn=use_bn)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(dim), 
            nn.Linear(dim, 4 * dim), 
            nn.GELU(), 
            nn.Dropout(0.0), 
            nn.Linear(4 * dim, dim)
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        
        if self.use_mhsa:
            x = x + self.mhsa(x)
        
        x = x + self.conv(x)
        x = self.final_norm(x + 0.5 * self.ffn2(x))
        return x


class Conformer1DModule(nn.Module):
    """Stack of Conformer1DBlocks for temporal modeling."""
    
    def __init__(self, dim: int, depth: int, num_heads: int, use_mhsa: bool = True, use_bn: bool = False) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            Conformer1DBlock(dim, num_heads, use_mhsa=use_mhsa, use_bn=use_bn) for _ in range(depth)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class SwinLip(nn.Module):
    """
    SwinLip: An Efficient Visual Speech Encoder for Lip Reading Using Swin Transformer
    
    The default configuration follows Table 1 in the paper, but the depth and width
    of the network can be customized through constructor arguments to trade accuracy
    for speed. This is especially useful for LRW where faster iterations are desired.
    """
    
    def __init__(
        self,
        img_size: int = 88,
        patch_size: int = 11,
        streaming: bool = False,
        base_dim: int = 64,
        depths: Tuple[int, ...] = (2, 2, 6),
        window_sizes: Tuple[int, ...] = (4, 4, 2),
        heads: Tuple[int, ...] = (2, 4, 8),
        temporal_dim: int = 512,
        temporal_depth: int = 2,
        temporal_heads: int = 16,
    ) -> None:
        super().__init__()
        
        if not (len(depths) == len(window_sizes) == len(heads)):
            raise ValueError(
                "depths, window_sizes, and heads must have the same length "
                f"(got {len(depths)}, {len(window_sizes)}, {len(heads)})"
            )
        
        self.frontend = Conv3dBNPReLU(in_channels=1, out_channels=24)
        self.img_size = img_size
        self.patch_size = patch_size
        self.temporal_dim = temporal_dim

        self.patch_embed = nn.Conv2d(24, base_dim, kernel_size=patch_size, stride=patch_size)

        H = W = img_size // patch_size

        self.stages = nn.ModuleList()
        current_dim = base_dim
        current_resolution = (H, W)

        for idx, depth in enumerate(depths):
            window = window_sizes[idx]
            head = heads[idx]
            downsample = idx < len(depths) - 1
            stage = SwinStage(
                current_dim,
                depth,
                head,
                window,
                current_resolution,
                downsample=downsample,
            )
            self.stages.append(stage)
            current_resolution = stage.next_resolution
            if downsample:
                current_dim *= 2

        self.final_dim = current_dim
        self.spatial_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.to_temporal = nn.Linear(self.final_dim, temporal_dim)

        self.temporal = Conformer1DModule(
            temporal_dim,
            temporal_depth,
            temporal_heads,
            use_mhsa=(not streaming),
            use_bn=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H, W = x.shape
        x = x.unsqueeze(1)
        
        x = self.frontend(x)
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # [B, T, C, H, W]
        B, T, C, Hf, Wf = x.shape
        x = x.view(B * T, C, Hf, Wf)

        x = self.patch_embed(x)
        x = x.permute(0, 2, 3, 1).contiguous()

        for stage in self.stages:
            x = stage(x)

        x = x.permute(0, 3, 1, 2)
        x = self.spatial_pool(x).squeeze(-1).squeeze(-1)
        x = x.view(B, T, -1)

        z = self.to_temporal(x)
        z = self.temporal(z)
        
        return z
