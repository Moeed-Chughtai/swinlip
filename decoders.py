import torch
import torch.nn as nn


class DCTCNDecoder(nn.Module):
    """
    DC-TCN backend for word-level recognition (LRW / LRW-1000).

    This follows the DC-TCN style used in Ma et al. [21, 38]:
    a stack of temporal convolutions with increasing dilation,
    followed by global pooling and a linear classifier.
    """

    def __init__(self, in_dim: int = 512, num_classes: int = 500, channels: int = 512):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(in_dim, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv1d(channels, channels, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv1d(channels, channels, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(channels, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        y = x.transpose(1, 2)
        y = self.temporal(y)
        y = self.pool(y).squeeze(-1)
        return self.classifier(y)


# Backwards-compatible alias
DCTCN = DCTCNDecoder


class BiGRUDecoder(nn.Module):
    """
    Bi-GRU backend for word-level recognition (LRW-1000).

    This matches the Bi-GRU temporal modeling used in Feng et al. [22].
    """

    def __init__(self, in_dim: int = 512, num_classes: int = 1000, hidden_size: int = 512, num_layers: int = 2):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Linear(2 * hidden_size, num_classes)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        y, _ = self.rnn(x)
        # Use final time-step representation (as in word-level Bi-GRU backends)
        y_last = y[:, -1]
        return self.classifier(y_last)


class ConformerFeedForward(nn.Module):
    """Position-wise feed-forward module used in Conformer blocks."""

    def __init__(self, dim: int, ff_multiplier: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        inner_dim = dim * ff_multiplier
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, inner_dim),
            nn.Swish(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConformerMHSA(nn.Module):
    """Multi-head self-attention module used in Conformer blocks."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ln(x)
        y, _ = self.attn(y, y, y, need_weights=False)
        return y


class ConformerConvModuleBackend(nn.Module):
    """
    Convolutional module in the Conformer encoder (backend version).

    This follows Gulati et al. [49] with:
      - LayerNorm
      - pointwise conv + GLU
      - depthwise conv + BatchNorm
      - Swish
      - pointwise conv
    """

    def __init__(self, dim: int, kernel_size: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.pointwise_conv1 = nn.Conv1d(dim, 2 * dim, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=dim,
        )
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        y = self.ln(x)
        y = y.transpose(1, 2)
        y = self.pointwise_conv1(y)
        y = self.glu(y)
        y = self.depthwise_conv(y)
        y = self.bn(y)
        y = self.act(y)
        y = self.pointwise_conv2(y)
        y = y.transpose(1, 2)
        return self.dropout(y)


class ConformerEncoderLayer(nn.Module):
    """
    Single Conformer encoder layer as in Gulati et al. [49].

    Order:
      1) 0.5 * FFN + residual
      2) MHSA + residual
      3) Conv module + residual
      4) 0.5 * FFN + residual
      5) LayerNorm
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ff_multiplier: int = 4,
        dropout: float = 0.1,
        conv_kernel_size: int = 15,
    ) -> None:
        super().__init__()
        self.ffn1 = ConformerFeedForward(dim, ff_multiplier, dropout)
        self.mhsa = ConformerMHSA(dim, num_heads, dropout)
        self.conv = ConformerConvModuleBackend(dim, conv_kernel_size, dropout)
        self.ffn2 = ConformerFeedForward(dim, ff_multiplier, dropout)
        self.final_ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.mhsa(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_ln(x)


class ConformerCTCDecoder(nn.Module):
    """
    Conformer encoder + CTC head for sentence-level recognition (LRS2 / LRS3).

    This follows the Conformer encoder design in Gulati et al. [49] and
    Burchi & Timofte [23], applied on top of SwinLip features.
    """

    def __init__(
        self,
        in_dim: int = 512,
        vocab_size: int = 40,
        num_layers: int = 4,
        heads: int = 8,
        ff_multiplier: int = 4,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ConformerEncoderLayer(
                    dim=in_dim,
                    num_heads=heads,
                    ff_multiplier=ff_multiplier,
                    dropout=dropout,
                    conv_kernel_size=conv_kernel_size,
                )
                for _ in range(num_layers)
            ]
        )
        self.ctc_head = nn.Linear(in_dim, vocab_size)
        nn.init.trunc_normal_(self.ctc_head.weight, std=0.02)
        nn.init.zeros_(self.ctc_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C]
        for layer in self.layers:
            x = layer(x)
        return self.ctc_head(x)


# Backwards-compatible alias
ConformerCTC = ConformerCTCDecoder


class SwinLipDecoder(nn.Module):
    """
    End-to-end SwinLip model with a temporal backend.

    Supported decoder types:
      - "dctcn": DC-TCN backend for LRW / LRW-1000 (Ma et al. [21, 38])
      - "bigru": Bi-GRU backend for LRW-1000 (Feng et al. [22])
      - "conformer": Conformer encoder + CTC for LRS2 / LRS3 (Burchi & Timofte [23])
    """

    def __init__(self, encoder: nn.Module, decoder_type: str = "dctcn", **decoder_kwargs):
        super().__init__()
        self.encoder = encoder
        decoder_type = decoder_type.lower()
        self.decoder_type = decoder_type

        if decoder_type == "dctcn":
            self.decoder = DCTCNDecoder(**decoder_kwargs)
        elif decoder_type == "bigru":
            self.decoder = BiGRUDecoder(**decoder_kwargs)
        elif decoder_type == "conformer":
            self.decoder = ConformerCTCDecoder(**decoder_kwargs)
        else:
            raise ValueError("Unknown decoder_type %r (expected 'dctcn', 'bigru', or 'conformer')" % decoder_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        return self.decoder(features)
