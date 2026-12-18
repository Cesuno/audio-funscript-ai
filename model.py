import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedResidualBlock(nn.Module):
    def __init__(self, channels, dilation, kernel_size=3, dropout=0.1):
        super().__init__()
        self.dilation = dilation
        padding = (kernel_size - 1) * dilation // 2
        
        self.conv_filter = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv_gate = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.conv_out = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        f = torch.tanh(self.conv_filter(x))
        g = torch.sigmoid(self.conv_gate(x))
        h = f * g
        h = self.dropout(h)
        h = self.conv_out(h)
        return x + h, h # residual and skip

class AudioFunscriptTCN(nn.Module):
    def __init__(self, in_channels=81, hidden_channels=128, num_layers_per_stack=6, num_stacks=2, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU()
        )
        
        self.blocks = nn.ModuleList()
        dilations = [2**i for i in range(num_layers_per_stack)] * num_stacks
        for d in dilations:
            self.blocks.append(GatedResidualBlock(hidden_channels, dilation=d, dropout=dropout))
            
        # Multi-task heads
        self.head_common = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU()
        )
        
        # Head 1: Position Trajectory (0.0 to 1.0)
        self.pos_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Head 2: Velocity Trajectory (-1.0 to 1.0)
        self.vel_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Tanh()
        )
        
        # Head 3: Inflection / Beat Hit Target (0.0 to 1.0)
        self.hit_head = nn.Sequential(
            nn.Conv1d(hidden_channels, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        x: [B, 81, T]
        returns:
          pos: [B, T]
          vel: [B, T]
          hit: [B, T]
        """
        h = self.in_proj(x)
        skip_connections = []
        for block in self.blocks:
            h, skip = block(h)
            skip_connections.append(skip)
            
        # Sum skip connections
        skip_total = torch.stack(skip_connections, dim=0).sum(dim=0)
        common = self.head_common(skip_total)
        
        pos = self.pos_head(common).squeeze(1) # [B, T]
        vel = self.vel_head(common).squeeze(1) # [B, T]
        hit = self.hit_head(common).squeeze(1) # [B, T]
        
        return {
            "position": pos,
            "velocity": vel,
            "hit": hit
        }

if __name__ == '__main__':
    model = AudioFunscriptTCN()
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {params:,}")
    dummy_x = torch.randn(2, 81, 750)
    out = model(dummy_x)
    print("Output shapes:", {k: v.shape for k, v in out.items()})
