import torch
import torch.nn as nn


def make_group_norm(channels, num_groups=8):
    g = min(num_groups, channels)
    while channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, channels)


class GatedResidualBlock(nn.Module):
    def __init__(self, channels, dilation, kernel_size=3, dropout=0.1):
        super().__init__()
        self.dilation = dilation
        padding = (kernel_size - 1) * dilation // 2

        self.norm = make_group_norm(channels)
        self.conv_filter = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv_gate = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv_out = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        xn = self.norm(x)
        f = torch.tanh(self.conv_filter(xn))
        g = torch.sigmoid(self.conv_gate(xn))
        h = self.dropout(f * g)
        h = self.conv_out(h)
        return x + h, h


class AudioFunscriptTCN(nn.Module):
    """
    Phase-invariant multi-task TCN for audio-to-funscript analysis.
    Uses GroupNorm (length/batch-size invariant) and 7-layer stacks
    (dilations 1..64 repeated, ~10.3s receptive field at 50 Hz).

    Predicts:
      - hit_logits:  [B, T] all stroke turnaround probabilities (pre-sigmoid)
      - kick_logits: [B, T] kick-synced impact turnaround probabilities (pre-sigmoid)
      - depth:       [B, T] local stroke travel amplitude in [0, 1]
      - speed:       [B, T] local stroke kinetic energy |vel| in [0, 1]
    """

    def __init__(self, in_channels=87, hidden_channels=96,
                 num_layers_per_stack=6, num_stacks=2, dropout=0.25):
        super().__init__()
        self.in_channels = in_channels
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=5, padding=2),
            make_group_norm(hidden_channels),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList()
        dilations = [2 ** i for i in range(num_layers_per_stack)] * num_stacks
        for d in dilations:
            self.blocks.append(GatedResidualBlock(hidden_channels, dilation=d, dropout=dropout))

        self.head_common = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            make_group_norm(hidden_channels),
            nn.GELU(),
        )

        # Head 1: All turnaround / beat hits (logits)
        self.hit_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )

        # Head 2: Kick-synced impact hits (logits)
        self.kick_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
        )

        # Head 3: Phase-invariant stroke travel depth [0, 1]
        self.depth_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # Head 4: Phase-invariant stroke speed |vel| [0, 1]
        self.speed_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        h = self.in_proj(x)
        skip_connections = []
        for block in self.blocks:
            h, skip = block(h)
            skip_connections.append(skip)

        skip_total = torch.stack(skip_connections, dim=0).sum(dim=0)
        common = self.head_common(skip_total)

        return {
            "hit_logits": self.hit_head(common).squeeze(1),
            "kick_logits": self.kick_head(common).squeeze(1),
            "depth": self.depth_head(common).squeeze(1),
            "speed": self.speed_head(common).squeeze(1),
        }


if __name__ == "__main__":
    model = AudioFunscriptTCN()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {params:,}")
    dummy_x = torch.randn(2, 87, 750)
    out = model(dummy_x)
    print("Output shapes:", {k: v.shape for k, v in out.items()})
