from torch.nn import CrossEntropyLoss


class CE(CrossEntropyLoss):
    def __init__(self, reduction='mean'):
        super().__init__(reduction=reduction)
