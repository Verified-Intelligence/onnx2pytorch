from operator import index

import torch
from torch import nn


def _scan(data, axis, exclusive, reverse):
    dtype = data.dtype
    # PyTorch supplies scan and flip kernels for signed integers. Casting the
    # result back selects the low bits of the ONNX unsigned result.
    if not data.is_floating_point() and dtype not in (torch.int32, torch.int64):
        data = data.to(torch.int64)
    if reverse:
        data = data.flip((axis,))
    if exclusive and data.size(axis):
        first = torch.zeros_like(data.narrow(axis, 0, 1))
        data = torch.cat((first, data.narrow(axis, 0, data.size(axis) - 1)), dim=axis)
    result = data.cumsum(axis, dtype=data.dtype)
    if reverse:
        result = result.flip((axis,))
    return result.to(dtype)


class _CumSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, data, axis, exclusive, reverse):
        ctx.axis = index(axis)
        ctx.exclusive = exclusive
        ctx.reverse = reverse
        return _scan(data, ctx.axis, exclusive, reverse)

    @staticmethod
    def backward(ctx, grad_output):
        # The transpose of each scan sums in the opposite direction.
        return _scan(grad_output, ctx.axis, ctx.exclusive, not ctx.reverse), None, None, None

    @staticmethod
    def symbolic(g, data, axis, exclusive, reverse):
        return g.op("CumSum", data, axis, exclusive_i=int(exclusive), reverse_i=int(reverse))


class CumSum(nn.Module):
    def __init__(self, exclusive=False, reverse=False):
        super().__init__()
        self.exclusive = exclusive
        self.reverse = reverse

    def forward(self, data, axis):
        return _CumSum.apply(data, axis, self.exclusive, self.reverse)
