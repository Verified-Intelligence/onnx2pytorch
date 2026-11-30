import inspect
from io import BytesIO

import numpy as np
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper

from onnx2pytorch import ConvertModel
from onnx2pytorch.operations import CumSum


MODES = [
    ({}, [1, 3, 6], [7, 6, 4]),
    ({"exclusive": 1}, [0, 1, 3], [6, 4, 0]),
    ({"reverse": 1}, [6, 5, 3], [1, 3, 7]),
    ({"exclusive": 1, "reverse": 1}, [5, 3, 0], [0, 1, 3]),
]


def make_model(data_type, axis_type, attributes):
    graph = helper.make_graph(
        [helper.make_node("CumSum", ["x", "axis"], ["y"], **attributes)],
        "scan",
        [helper.make_tensor_value_info("x", data_type, [1, 3]),
         helper.make_tensor_value_info("axis", axis_type, [])],
        [helper.make_tensor_value_info("y", data_type, [1, 3])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8)


@pytest.mark.parametrize("attributes,expected,gradient", MODES)
@pytest.mark.parametrize("axis_type,axis", [(TensorProto.INT32, -1), (TensorProto.INT64, 1)])
def test_converted_modes_and_gradients(attributes, expected, gradient, axis_type, axis):
    model = ConvertModel(make_model(TensorProto.DOUBLE, axis_type, attributes))
    x = torch.tensor([[1., 2., 3.]], dtype=torch.float64, requires_grad=True)
    axis_dtype = torch.int32 if axis_type == TensorProto.INT32 else torch.int64
    y = model(x, torch.tensor(axis, dtype=axis_dtype))
    torch.testing.assert_close(y, x.new_tensor([expected]))
    y.backward(x.new_tensor([[1, 2, 4]]))
    torch.testing.assert_close(x.grad, x.new_tensor([gradient]))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float16, torch.bfloat16,
                                   torch.float32, torch.float64] + [
    getattr(torch, name) for name in ("uint32", "uint64") if hasattr(torch, name)
])
@pytest.mark.parametrize("attributes,expected,_", MODES)
def test_result_dtype_and_axis_lengths(dtype, attributes, expected, _):
    op = CumSum(**attributes)
    x = torch.tensor([[1, 2, 3]], dtype=dtype)
    axis = torch.tensor(-1)
    y = op(x, axis)
    assert y.dtype == dtype
    assert torch.equal(y, x.new_tensor([expected]))
    assert torch.equal(op(x[:, :0], axis), x[:, :0])
    singleton = x[:, :1]
    assert torch.equal(op(singleton, axis), torch.zeros_like(singleton) if attributes.get("exclusive") else singleton)


def test_reexport_preserves_axis_input_and_modes():
    model = ConvertModel(make_model(TensorProto.INT32, TensorProto.INT32,
                                    {"exclusive": 1, "reverse": 1}))
    x = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    stream = BytesIO()
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model, (x, torch.tensor(1, dtype=torch.int32)), stream, opset_version=14,
                      input_names=["x", "axis"], **options)
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session = ort.InferenceSession(stream.getvalue(), session_options, providers=["CPUExecutionProvider"])
    for axis, expected in [(0, [[0, 0, 0]]), (1, [[5, 3, 0]])]:
        actual, = session.run(None, {"x": x.numpy(), "axis": np.array(axis, dtype=np.int32)})
        assert actual.dtype == np.int32
        np.testing.assert_array_equal(actual, expected)


def test_scan_axis_is_an_integer_and_local_to_each_gradient():
    x = torch.tensor([[1., 2., 3.]], requires_grad=True)
    op = CumSum(exclusive=True, reverse=True)
    with pytest.raises(TypeError):
        op(x, torch.tensor(1.5))
    axis = torch.tensor(1)
    horizontal = op(x, axis)
    axis.fill_(0)
    vertical = op(x, axis)
    dx, = torch.autograd.grad(horizontal.sum() + vertical.sum(), x)
    torch.testing.assert_close(dx, x.new_tensor([[0., 1., 2.]]))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64] + [
    getattr(torch, name) for name in ("uint32", "uint64") if hasattr(torch, name)
])
def test_integer_scan_retains_low_bits_across_overflow(dtype):
    limits = torch.iinfo(dtype)
    x = torch.tensor([[limits.max, 1, 2]], dtype=dtype)
    result = CumSum()(x, torch.tensor(1))
    assert result.dtype == dtype
    assert torch.equal(result, x.new_tensor([[limits.max, limits.min, limits.min + 2]]))
