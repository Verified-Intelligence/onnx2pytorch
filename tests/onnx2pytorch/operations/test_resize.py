import torch
import pytest

from onnx2pytorch.operations import Resize, Upsample


@pytest.fixture
def inp():
    return torch.tensor([[[[1., 2., 3.], [4., 5., 6.]]]], dtype=torch.float64, device="cpu")


@pytest.mark.parametrize("parameter_form", ["sizes", "scales", "upsample"])
@pytest.mark.parametrize("tensor_parameters", [False, True])
@pytest.mark.parametrize("spatial_scales,expected", [
    ((2., 2.), [[1., 1., 2., 2., 3., 3.], [1., 1., 2., 2., 3., 3.],
               [4., 4., 5., 5., 6., 6.], [4., 4., 5., 5., 6., 6.]]),
    ((1., 3.), [[1., 1., 1., 2., 2., 2., 3., 3., 3.],
               [4., 4., 4., 5., 5., 5., 6., 6., 6.]]),
    ((.5, 1.), [[1., 2., 3.]]),
])
def test_spatial_resize_values(inp, parameter_form, tensor_parameters, spatial_scales, expected):
    """Fixed sizes and scales select the same nearest pixels across repeated calls."""
    expected = inp.new_tensor(expected).unsqueeze(0).unsqueeze(0)
    sizes, scales = list(expected.shape), [1., 1., *spatial_scales]
    if tensor_parameters:
        sizes = torch.tensor(sizes, dtype=torch.int64, device="cpu")
        scales = torch.tensor(scales, dtype=torch.float32, device="cpu")
    sizes_before, scales_before = torch.as_tensor(sizes).clone(), torch.as_tensor(scales).clone()
    op = Upsample() if parameter_form == "upsample" else Resize()
    for offset in (0., 10.):
        if parameter_form == "upsample":
            actual = op(inp + offset, scales)
        else:
            parameters = {parameter_form: sizes if parameter_form == "sizes" else scales}
            actual = op(inp + offset, **parameters)
        torch.testing.assert_close(actual, expected + offset)
    # Parameter tensors keep their integral target sizes and original values.
    torch.testing.assert_close(torch.as_tensor(sizes), sizes_before)
    torch.testing.assert_close(torch.as_tensor(scales), scales_before)


def test_resize_raise_error(inp):
    op = Resize()

    # cannot scale batch and channel dimension
    with pytest.raises(NotImplementedError):
        op(inp, scales=[2, 2, 1, 1])
    with pytest.raises(NotImplementedError):
        op(inp, sizes=[2, 6, 10, 10])

    # need to define scales or sizes
    with pytest.raises(ValueError):
        op(inp)

    # need to define only scales or sizes
    with pytest.raises(ValueError):
        op(inp, scales=[1, 1, 2, 2], sizes=[1, 3, 20, 20])
