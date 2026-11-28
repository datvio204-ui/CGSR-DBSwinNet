import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import CustomSwinEncoder

# Cell này phục vụ cho CLFE


def valid_num_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def window_partition(x: torch.Tensor, window_size: int):
    """
    x: [B, C, H, W]
    return windows: [B*nW, window_size*window_size, C]
    """
    B, C, H, W = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size

    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h))

    Hp, Wp = x.shape[-2:]
    x = x.view(B, C, Hp // window_size, window_size, Wp // window_size, window_size)
    x = x.permute(0, 2, 4, 3, 5, 1).contiguous()
    windows = x.view(-1, window_size * window_size, C)

    meta = {
        "B": B, "C": C, "H": H, "W": W,
        "Hp": Hp, "Wp": Wp,
        "pad_h": pad_h, "pad_w": pad_w
    }
    return windows, meta


def window_reverse(windows: torch.Tensor, window_size: int, meta: dict):
    """
    windows: [B*nW, window_size*window_size, C]
    return x: [B, C, H, W]
    """
    B = meta["B"]
    C = meta["C"]
    H = meta["H"]
    W = meta["W"]
    Hp = meta["Hp"]
    Wp = meta["Wp"]

    x = windows.view(B, Hp // window_size, Wp // window_size,
                     window_size, window_size, C)
    x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
    x = x.view(B, C, Hp, Wp)
    x = x[:, :, :H, :W]
    return x


class SCSEConcat(nn.Module):
    """
    ST-Unet-style practical SCSE:
    - scSE recalibration
    - concatenate original fused feature with recalibrated feature
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)

        self.cse = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.sse = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_c = x * self.cse(x)
        x_s = x * self.sse(x)
        x_scse = x_c + x_s
        # paper figure suggests concatenating enhanced feature with original fused feature
        return torch.cat([x, x_scse], dim=1)


class CLFESkip2D(nn.Module):
    """
    Practical CLFE block adapted from ST-Unet for 2D segmentation.

    Inputs
    ------
    enc_low  : [B, C_l, H, W]
    enc_high : [B, C_h, H/2, W/2]   # or any smaller resolution
    dec_up   : [B, C_d, H, W]

    Output
    ------
    out      : [B, C_out, H, W]
    """
    def __init__(
        self,
        enc_low_ch: int,
        enc_high_ch: int,
        dec_ch: int,
        out_ch: int = None,
        embed_dim: int = None,
        num_heads: int = 4,
        window_size: int = 7,
        scse_reduction: int = 16,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim or enc_low_ch
        self.out_ch = out_ch or enc_low_ch
        self.window_size = window_size

        d = self.embed_dim
        assert d % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.low_proj = (
            nn.Identity() if enc_low_ch == d
            else nn.Conv2d(enc_low_ch, d, kernel_size=1, bias=False)
        )
        self.high_proj = nn.Conv2d(enc_high_ch, d, kernel_size=1, bias=False)
        self.dec_proj = (
            nn.Identity() if dec_ch == d
            else nn.Conv2d(dec_ch, d, kernel_size=1, bias=False)
        )

        self.high_norm = nn.LayerNorm(d)
        self.low_norm = nn.LayerNorm(d)

        self.attn_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.attn_token, std=0.02)

        self.high_attn = nn.MultiheadAttention(
            d, num_heads=num_heads, dropout=attn_drop, batch_first=True
        )
        self.low_attn = nn.MultiheadAttention(
            d, num_heads=num_heads, dropout=attn_drop, batch_first=True
        )

        self.drop = nn.Dropout(proj_drop)

        self.scse = SCSEConcat(d, reduction=scse_reduction)

        gn_groups = valid_num_groups(self.out_ch, max_groups=8)
        self.out_proj = nn.Sequential(
            nn.Conv2d(2 * d, self.out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(gn_groups, self.out_ch),
            nn.GELU(),
        )

    def _extract_context_token(self, high_feat: torch.Tensor) -> torch.Tensor:
        """
        high_feat: [B, d, Hh, Wh] -> context token [B, 1, d]
        """
        B, d, Hh, Wh = high_feat.shape
        z_high = high_feat.flatten(2).transpose(1, 2)  # [B, Nh, d]

        token = self.attn_token.expand(B, -1, -1)      # [B, 1, d]
        seq = torch.cat([token, z_high], dim=1)        # [B, Nh+1, d]
        seq_ln = self.high_norm(seq)
        attn_out, _ = self.high_attn(seq_ln, seq_ln, seq_ln, need_weights=False)
        seq = seq + self.drop(attn_out)

        context = seq[:, :1, :]  # only updated token
        return context

    def _inject_context_windowed(self, low_feat: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        low_feat: [B, d, H, W]
        context : [B, 1, d]
        return  : [B, d, H, W]
        """
        windows, meta = window_partition(low_feat, self.window_size)  # [B*nW, K, d]
        B = meta["B"]
        BnW, K, d = windows.shape
        nW = BnW // B

        # repeat one global context token for each      local window
        ctx = context.unsqueeze(1).repeat(1, nW, 1, 1).reshape(BnW, 1, d)
        seq = torch.cat([ctx, windows], dim=1)         # [B*nW, K+1, d]

        seq_ln = self.low_norm(seq)
        attn_out, _ = self.low_attn(seq_ln, seq_ln, seq_ln, need_weights=False)
        seq = seq + self.drop(attn_out)

        enhanced_windows = seq[:, 1:, :]               # drop context token
        enhanced = window_reverse(enhanced_windows, self.window_size, meta)
        return enhanced

    def forward(self, enc_low: torch.Tensor, enc_high: torch.Tensor, dec_up: torch.Tensor) -> torch.Tensor:
        low = self.low_proj(enc_low)       # [B, d, H, W]
        high = self.high_proj(enc_high)    # [B, d, Hh, Wh]
        dec = self.dec_proj(dec_up)        # [B, d, H, W]

        context = self._extract_context_token(high)         # [B, 1, d]
        low_enh = self._inject_context_windowed(low, context)  # [B, d, H, W]

        fused = dec + low_enh
        fused = self.scse(fused)           # [B, 2d, H, W]
        out = self.out_proj(fused)         # [B, out_ch, H, W]
        return out

# -------------------------------
# Define Pyramid Pooling Module (with GroupNorm)
# -------------------------------
class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels, pool_sizes=[1, 2, 3, 6]):
        super().__init__()
        self.pool_layers = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(pool_size),
                nn.Conv2d(in_channels, in_channels // 4, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=8, num_channels=in_channels // 4),
                nn.ReLU(inplace=True)
            ) for pool_size in pool_sizes
        ])
        total_channels = in_channels + len(pool_sizes) * (in_channels // 4)
        self.conv = nn.Conv2d(total_channels, in_channels, kernel_size=1, bias=False)

    def forward(self, x):
        pooled_features = [x]
        for layer in self.pool_layers:
            pooled = layer(x)
            pooled = F.interpolate(pooled, size=x.shape[2:], mode="bilinear", align_corners=False)
            pooled_features.append(pooled)
        x = torch.cat(pooled_features, dim=1)
        x = self.conv(x)
        return x
# -------------------------------
# Define ASPP Skip Block for UPerNet Decoder         
class ASPPWithMultiScaleAttention(nn.Module):
    def __init__(self, in_channels, out_channels=None, rates=(1, 2, 4, 6)):
        super().__init__()

        out_channels = out_channels or in_channels
        branch_channels = in_channels // 4

        self.branches = nn.ModuleList()

        for r in rates:
            if r == 1:
                self.branches.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, branch_channels, kernel_size=1, bias=False),
                        nn.GroupNorm(valid_num_groups(branch_channels), branch_channels),
                        nn.GELU()
                    )
                )
            else:
                self.branches.append(
                    nn.Sequential(
                        nn.Conv2d(
                            in_channels,
                            branch_channels,
                            kernel_size=3,
                            padding=r,
                            dilation=r,
                            bias=False
                        ),
                        nn.GroupNorm(valid_num_groups(branch_channels), branch_channels),
                        nn.GELU()
                    )
                )

        merged_channels = branch_channels * len(rates)

        self.ms_attn = MultiScaleAttention2D(
            channels=merged_channels,
            reduction=16
        )

        self.project = nn.Sequential(
            nn.Conv2d(merged_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(valid_num_groups(out_channels), out_channels),
            nn.GELU()
        )

    def forward(self, x):
        feats = [branch(x) for branch in self.branches]

        x = torch.cat(feats, dim=1)

        # Multi-scale attention before projection
        x = self.ms_attn(x)

        x = self.project(x)
        return x
#------------------------------
class MultiScaleAttention2D(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 4)

        # Channel attention
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        # Spatial attention
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel refinement
        x = x * self.channel_attn(x)

        # Spatial refinement
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_map, max_map], dim=1)

        x = x * self.spatial_attn(spatial_input)
        return x

# -------------------------------
# Define UPerNet-Style Decoder with CLFE + Dropout for UQ
# -------------------------------
class UPerNetDecoderWithCLFE(nn.Module):
    def __init__(
        self,
        encoder_channels=[96, 192, 384, 768],
        num_classes=1,
        dropout_rate=0.1,
        window_size=7,
        use_dropout_after_skip=True,
        clfe_embed_dims=None,
    ):
        """
        UPerNet-style decoder using CLFE skip blocks.

        Parameters
        ----------
        encoder_channels : list[int]
            Channel list from Swin encoder, usually [96, 192, 384, 768].
        num_classes : int
            Number of output segmentation classes.
        dropout_rate : float
            Dropout probability used inside CLFE attention/dropout and after each skip.
        window_size : int
            Window size for CLFE low-level windowed attention.
        use_dropout_after_skip : bool
            If True, apply Dropout2d after each CLFE skip output.
        clfe_embed_dims : list[int] or None
            Embed dims for skip0, skip1, skip2 respectively.
            None means use [C0, C1, C2], closest to the original full CLFE design.
            For lower VRAM, try [64, 96, 192].
        """
        super().__init__()

        #self.ppm = PyramidPoolingModule(encoder_channels[-1])
        self.ppm = ASPPWithMultiScaleAttention(
        in_channels=encoder_channels[-1],
        out_channels=encoder_channels[-1],
        rates=(1, 2, 4, 6)
)
        self.use_dropout_after_skip = use_dropout_after_skip

        if clfe_embed_dims is None:
            # skip0, skip1, skip2
            clfe_embed_dims = [
                encoder_channels[0],
                encoder_channels[1],
                encoder_channels[2],
            ]

        # skip2: f3 -> f2
        self.skip2 = CLFESkip2D(
            enc_low_ch=encoder_channels[2],   # f2
            enc_high_ch=encoder_channels[3],  # f3
            dec_ch=encoder_channels[3],       # x3_up
            out_ch=encoder_channels[2],       # output fuse2
            embed_dim=clfe_embed_dims[2],
            num_heads=8 if clfe_embed_dims[2] % 8 == 0 else 4,
            window_size=window_size,
            attn_drop=dropout_rate,
            proj_drop=dropout_rate,
        )

        # skip1: f2 -> f1
        self.skip1 = CLFESkip2D(
            enc_low_ch=encoder_channels[1],   # f1
            enc_high_ch=encoder_channels[2],  # f2
            dec_ch=encoder_channels[2],       # fuse2_up
            out_ch=encoder_channels[1],
            embed_dim=clfe_embed_dims[1],
            num_heads=4,
            window_size=window_size,
            attn_drop=dropout_rate,
            proj_drop=dropout_rate,
        )
        self.use_clfe_skip0 = True  # Set to False to disable skip0 and save VRAM
        # skip0: f1 -> f0
        self.skip0 = CLFESkip2D(
            enc_low_ch=encoder_channels[0],   # f0
            enc_high_ch=encoder_channels[1],  # f1
            dec_ch=encoder_channels[1],       # fuse1_up
            out_ch=encoder_channels[0],
            embed_dim=clfe_embed_dims[0],
            num_heads=4 if clfe_embed_dims[0] % 4 == 0 else 2,
            window_size=window_size,
            attn_drop=dropout_rate,
            proj_drop=dropout_rate,
        )
        self.lateral_conv0 = nn.Conv2d(
            encoder_channels[0],
            encoder_channels[1],
            kernel_size=1
        )

        self.conv1 = nn.Sequential(
            nn.Conv2d(encoder_channels[1], encoder_channels[0], kernel_size=1),
            nn.Dropout2d(p=dropout_rate)
        )

        self.drop2 = nn.Dropout2d(p=dropout_rate)
        self.drop1 = nn.Dropout2d(p=dropout_rate)
        self.drop0 = nn.Dropout2d(p=dropout_rate)

        self.segmentation_head = nn.Conv2d(encoder_channels[0], num_classes, kernel_size=1)

    def forward(self, features):
        f0, f1, f2, f3 = features

        x3 = self.ppm(f3)

        x3_up = F.interpolate(x3, size=f2.shape[2:], mode="bilinear", align_corners=False)
        fuse2 = self.skip2(enc_low=f2, enc_high=f3, dec_up=x3_up)
        if self.use_dropout_after_skip:
            fuse2 = self.drop2(fuse2)

        fuse2_up = F.interpolate(fuse2, size=f1.shape[2:], mode="bilinear", align_corners=False)
        fuse1 = self.skip1(enc_low=f1, enc_high=f2, dec_up=fuse2_up)
        if self.use_dropout_after_skip:
            fuse1 = self.drop1(fuse1)
        # đoạn này là bật skip 0
        # fuse1_up = F.interpolate(fuse1, size=f0.shape[2:], mode="bilinear", align_corners=False)
        # fuse0 = self.skip0(enc_low=f0, enc_high=f1, dec_up=fuse1_up)
        # if self.use_dropout_after_skip:
        #     fuse0 = self.drop0(fuse0)

        # đoạn này là tắt skip   0
        fuse1_up = F.interpolate(fuse1, size=f0.shape[2:], mode="bilinear", align_corners=False)

        if self.use_clfe_skip0:
            fuse0 = self.skip0(enc_low=f0, enc_high=f1, dec_up=fuse1_up)
        else:
            f0_lat = self.lateral_conv0(f0)
            fuse0 = fuse1_up + f0_lat
            fuse0 = self.conv1(fuse0)

        if self.use_dropout_after_skip:
            fuse0 = self.drop0(fuse0)

        # For Swin-Tiny 224 input, f0 is usually 56x56, so scale_factor=4 -> 224x224.
        x_out = F.interpolate(fuse0, scale_factor=4, mode="bilinear", align_corners=False)
        out = self.segmentation_head(x_out)
        return out


# -------------------------------
# Define Swin-Tiny UPerNet Model
# -------------------------------
class SwinTinyUPerNet(nn.Module):
    def __init__(
        self,
        num_classes=1,
        dropout_rate=0.1,
        clfe_window_size=7,
        clfe_embed_dims=None,
        pretrained_path=None,
        use_cnn_branch=True, #quyết định xem có dùng CNN không
        cnn_fuse_stages=4   #quyết định xem CNN sẽ fuse ở stage nào, 
    ):
        super().__init__()

        # Encoder tự build: Swin only hoặc Swin + CNN branch
        self.encoder = CustomSwinEncoder(
            pretrained_path= pretrained_path,
            use_cnn_branch=use_cnn_branch,
            cnn_fuse_stages=cnn_fuse_stages
        )

        # Output encoder vẫn giữ nguyên channel:
        # f0 = 96, f1 = 192, f2 = 384, f3 = 768
        encoder_channels = [96, 192, 384, 768]

        self.decoder = UPerNetDecoderWithCLFE(
            encoder_channels=encoder_channels,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            window_size=clfe_window_size,
            clfe_embed_dims=clfe_embed_dims,
        )
    def enable_mc_dropout(self):
        """
        Enable dropout during evaluation for Monte Carlo Dropout inference.
        This keeps the model in eval mode overall, but activates dropout layers
        and MultiheadAttention dropout used inside CLFE.
        """
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.MultiheadAttention)):
                m.train()

    def forward(self, x, mc_dropout=False, return_features=False):
        if mc_dropout:
            self.enable_mc_dropout()

        # CustomSwinEncoder trả về list:
        # f0: [B, 96,  H/4,  W/4]
        # f1: [B, 192, H/8,  W/8]
        # f2: [B, 384, H/16, W/16]
        # f3: [B, 768, H/32, W/32]
        features = self.encoder(x)

        output = self.decoder(features)

        # Đảm bảo output cùng kích thước input
        output = F.interpolate(
            output,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        if return_features or mc_dropout:
            return output, features

        return output


