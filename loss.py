import torch
import torch.nn as nn
import torch.nn.functional as F


def focal_bce_with_logits(logits, targets, alpha=0.75, gamma=2.0):
    """Per-sample binary focal loss on soft targets [0, 1]; returns [B]."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    focal_weight = alpha_t * ((1.0 - pt).clamp(min=1e-4) ** gamma)
    return (focal_weight * bce).mean(dim=1)


def soft_dice_loss(logits, targets, eps=1e-4):
    """Per-sample soft Dice loss to keep sparse hit/kick peaks sharp; returns [B]."""
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=1)
    union = (probs * probs).sum(dim=1) + (targets * targets).sum(dim=1)
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice


class KinematicFunscriptLoss(nn.Module):
    """
    Phase-invariant multi-task loss with sync-score sample weighting:
      - Hit & Kick Hit: Focal BCE + Soft Dice (combats sparse-peak class imbalance)
      - Depth & Speed:  Smooth L1 regression
      - Consistency:    Prevents speed > depth coupling errors and envelope chatter
    """

    def __init__(self, w_hit=1.0, w_kick=1.2, w_depth=3.0, w_speed=2.0, w_cons=0.5):
        super().__init__()
        self.w_hit = w_hit
        self.w_kick = w_kick
        self.w_depth = w_depth
        self.w_speed = w_speed
        self.w_cons = w_cons

    def forward(self, pred, target, sample_weights=None):
        hit_logits = pred["hit_logits"]
        kick_logits = pred["kick_logits"]
        d_hat = pred["depth"]
        s_hat = pred["speed"]

        h = target["hit"]
        k = target["kick_hit"]
        d = target["depth"]
        s = target["speed"]

        # 1. Turnaround hit loss (Focal + Dice)
        l_hit_vec = 0.65 * focal_bce_with_logits(hit_logits, h) + 0.35 * soft_dice_loss(hit_logits, h)

        # 2. Kick-impact hit loss (Focal + Dice)
        l_kick_vec = 0.65 * focal_bce_with_logits(kick_logits, k) + 0.35 * soft_dice_loss(kick_logits, k)

        # 3. Phase-invariant depth and speed regression
        l_depth_vec = F.smooth_l1_loss(d_hat, d, reduction="none").mean(dim=1)
        l_speed_vec = F.smooth_l1_loss(s_hat, s, reduction="none").mean(dim=1)

        # 4. Envelope smoothness + kinematic coupling (silent depth ~0 => speed ~0)
        depth_smooth = torch.abs(d_hat[:, 1:] - d_hat[:, :-1]).mean(dim=1)
        speed_excess = F.relu(s_hat - d_hat * 1.4 - 0.05).mean(dim=1)
        l_cons_vec = depth_smooth + speed_excess

        if sample_weights is not None:
            w = sample_weights / (sample_weights.mean().clamp(min=1e-4))
            loss_hit = (l_hit_vec * w).mean()
            loss_kick = (l_kick_vec * w).mean()
            loss_depth = (l_depth_vec * w).mean()
            loss_speed = (l_speed_vec * w).mean()
            loss_cons = (l_cons_vec * w).mean()
        else:
            loss_hit = l_hit_vec.mean()
            loss_kick = l_kick_vec.mean()
            loss_depth = l_depth_vec.mean()
            loss_speed = l_speed_vec.mean()
            loss_cons = l_cons_vec.mean()

        total = (
            self.w_hit * loss_hit
            + self.w_kick * loss_kick
            + self.w_depth * loss_depth
            + self.w_speed * loss_speed
            + self.w_cons * loss_cons
        )

        return {
            "loss": total,
            "loss_hit": loss_hit.detach(),
            "loss_kick": loss_kick.detach(),
            "loss_depth": loss_depth.detach(),
            "loss_speed": loss_speed.detach(),
            "loss_cons": loss_cons.detach(),
        }
