import torch
from torch import nn


class Gather(nn.Module):
    def __init__(self, dim=0):
        self.dim = dim
        self.selection = [slice(None) for _ in range(dim)]
        super().__init__()

    def forward(self, data: torch.Tensor, indices: torch.Tensor):
        if indices.dtype not in (torch.int32, torch.int64):
            raise TypeError("Gather indices must be INT32 or INT64")
        # Index with a tensor on every path so tracers retain a runtime scalar.
        scalar = indices.ndim == 0
        if scalar:
            indices = indices.reshape(1)
        # Tensor indexing replaces the selected data axis with the index shape.
        if self.dim < 0:
            trailing = (slice(None),) * (-self.dim - 1)
            result = data[(Ellipsis, indices, *trailing)]
        else:
            result = data[(*self.selection, indices)]
        return result.select(self.dim, 0) if scalar else result
