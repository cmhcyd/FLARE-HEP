from ..focalloss import FocalLoss as _FocalLoss


class FocalLoss(_FocalLoss):
    """Preserve the original alpha-first positional arguments."""

    def __init__(self, alpha=0.5, gamma=2.0, signal_class=0, clamp=1e-6, *, reduction='mean'):
        super().__init__(signal_class, alpha, gamma, reduction, clamp=clamp)
