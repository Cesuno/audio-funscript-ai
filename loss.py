import torch
import torch.nn as nn
import torch.nn.functional as F

class KinematicFunscriptLoss(nn.Module):
    def __init__(self, w_pos=1.0, w_vel=0.8, w_cons=0.5, w_hit=0.5, w_jerk=0.1, max_accel=0.25):
        super().__init__()
        self.w_pos = w_pos
        self.w_vel = w_vel
        self.w_cons = w_cons
        self.w_hit = w_hit
        self.w_jerk = w_jerk
        self.max_accel = max_accel
        
    def forward(self, pred, target):
        """
        pred: dict with "position", "velocity", "hit" (all [B, T])
        target: dict with "position", "velocity", "hit" (all [B, T])
        """
        p_hat = pred["position"]
        v_hat = pred["velocity"]
        h_hat = pred["hit"]
        
        p = target["position"]
        v = target["velocity"]
        h = target["hit"]
        
        # 1. Position reconstruction
        loss_pos = F.smooth_l1_loss(p_hat, p)
        
        # 2. Velocity reconstruction
        loss_vel = F.smooth_l1_loss(v_hat, v)
        
        # 3. Internal kinematic consistency: diff(p_hat) ~ v_hat
        dp_hat = torch.zeros_like(p_hat)
        dp_hat[:, :-1] = (p_hat[:, 1:] - p_hat[:, :-1]) * 5.0
        dp_hat[:, -1] = dp_hat[:, -2]
        loss_cons = F.smooth_l1_loss(dp_hat, v_hat)
        
        # 4. Hit target loss (BCE)
        loss_hit = F.binary_cross_entropy(h_hat, h)
        
        # 5. Jerk / Excessive acceleration penalty
        d2p_hat = torch.abs(p_hat[:, 2:] - 2 * p_hat[:, 1:-1] + p_hat[:, :-2])
        excess_accel = F.relu(d2p_hat - self.max_accel)
        loss_jerk = torch.mean(excess_accel ** 2)
        
        total_loss = (
            self.w_pos * loss_pos +
            self.w_vel * loss_vel +
            self.w_cons * loss_cons +
            self.w_hit * loss_hit +
            self.w_jerk * loss_jerk
        )
        
        return {
            "loss": total_loss,
            "loss_pos": loss_pos.detach(),
            "loss_vel": loss_vel.detach(),
            "loss_cons": loss_cons.detach(),
            "loss_hit": loss_hit.detach(),
            "loss_jerk": loss_jerk.detach()
        }
