"""Dice + BCE + soft-clDice (Shit et al., CVPR 2021) for thin curvilinear structures."""
import torch
import torch.nn.functional as F


def soft_erode(x):
    p1 = -F.max_pool2d(-x, (3, 1), 1, (1, 0))
    p2 = -F.max_pool2d(-x, (1, 3), 1, (0, 1))
    return torch.min(p1, p2)


def soft_dilate(x):
    return F.max_pool2d(x, 3, 1, 1)


def soft_open(x):
    return soft_dilate(soft_erode(x))


def soft_skel(x, iters: int = 10):
    skel = F.relu(x - soft_open(x))
    for _ in range(iters):
        x = soft_erode(x)
        delta = F.relu(x - soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_dice_loss(prob, target, eps=1.0):
    inter = (prob * target).sum((2, 3))
    den = prob.sum((2, 3)) + target.sum((2, 3))
    return 1 - ((2 * inter + eps) / (den + eps)).mean()


def soft_cldice_loss(prob, target, iters=10, eps=1.0):
    sp, st = soft_skel(prob, iters), soft_skel(target, iters)
    tprec = ((sp * target).sum((2, 3)) + eps) / (sp.sum((2, 3)) + eps)
    tsens = ((st * prob).sum((2, 3)) + eps) / (st.sum((2, 3)) + eps)
    return 1 - (2 * tprec * tsens / (tprec + tsens)).mean()


class DiceBCEclDice(torch.nn.Module):
    """loss = (1 - alpha) * (Dice + BCE) + alpha * clDice. Set alpha=0 for warm-up epochs."""

    def __init__(self, alpha: float = 0.3, iters: int = 10, pos_weight: float = 3.0):
        super().__init__()
        self.alpha, self.iters = alpha, iters
        self.register_buffer("pw", torch.tensor([pos_weight]))

    def forward(self, logits, target, alpha=None):
        a = self.alpha if alpha is None else alpha
        prob = torch.sigmoid(logits)
        base = soft_dice_loss(prob, target) + F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pw)
        if a <= 0:
            return base
        return (1 - a) * base + a * soft_cldice_loss(prob, target, self.iters)
