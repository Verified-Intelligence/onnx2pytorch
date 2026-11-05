from torch import nn


class SuffixSoftmax(nn.Module):
    """Normalize each flattened suffix from ``dim`` and restore the input shape.

    Parameters
    ----------
    dim: int
        First dimension in each normalization group.
    softmax: nn.Module, optional
        Last-axis normalization backend.
    """

    def __init__(self, dim=1, softmax=None):
        super().__init__()
        self.dim = int(dim)
        self.softmax = nn.Softmax(dim=-1) if softmax is None else softmax

    def forward(self, x):
        shape = x.shape
        return self.softmax(x.flatten(start_dim=self.dim)).reshape(shape)
