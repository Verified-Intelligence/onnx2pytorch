import inspect
import io

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from onnx2pytorch import ConvertModel
from onnx2pytorch.operations.gather import Gather


def test_gather_0():
    op = Gather(dim=0)
    data = torch.randn(5, 4, 3, 2, dtype=torch.float32)
    indices = torch.tensor([0, 1, 3], dtype=torch.int64)
    output_np = np.take(data.detach().numpy(), indices.detach().numpy(), axis=0)
    exp_output = torch.from_numpy(output_np).to(dtype=torch.float32)
    assert torch.equal(op(data, indices), exp_output)


def test_gather_1():
    op = Gather(dim=1)
    data = torch.randn(5, 4, 3, 2, dtype=torch.float32)
    indices = torch.tensor([0, 1, 3], dtype=torch.int64)
    output_np = np.take(data.detach().numpy(), indices.detach().numpy(), axis=1)
    exp_output = torch.from_numpy(output_np).to(dtype=torch.float32)
    assert torch.equal(op(data, indices), exp_output)


def test_gather_2d_indices():
    op = Gather(dim=1)
    data = torch.randn(3, 3, dtype=torch.float32)
    indices = torch.tensor([[0, 2]])
    output_np = np.take(data.detach().numpy(), indices.detach().numpy(), axis=1)
    exp_output = torch.from_numpy(output_np).to(dtype=torch.float32)
    assert torch.equal(op(data, indices), exp_output)


@pytest.mark.parametrize("axis,initial,changed,dtype", [
    (1, -1, 0, torch.int64),
    (-1, [-1], [0, -2, 0], torch.int32),
    (-2, [[-1, 0], [1, -2]], [[1, -1]], torch.int64),
])
def test_gather_retains_index_shape_and_runtime_values(axis, initial, changed, dtype):
    initial = torch.tensor(initial, dtype=dtype)
    changed = torch.tensor(changed, dtype=dtype)
    data = torch.arange(24., dtype=torch.float32).reshape(2, 3, 4)
    helper, types = onnx.helper, onnx.TensorProto
    graph = helper.make_graph(
        [helper.make_node("Gather", ["data", "index"], ["y"], axis=axis)], "gather",
        [helper.make_tensor_value_info("data", types.FLOAT, [None] * data.ndim),
         helper.make_tensor_value_info("index", types.INT32 if dtype == torch.int32 else types.INT64,
                                       [None] * initial.ndim)],
        [helper.make_tensor_value_info("y", types.FLOAT, [None] * (data.ndim - 1 + initial.ndim))])
    source = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 13)])
    model = ConvertModel(source, experimental=True)
    traced = torch.jit.trace(model, (data, initial), check_trace=False)
    stream = io.BytesIO()
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    axes = {"data": {i: f"d{i}" for i in range(data.ndim)},
            "index": {i: f"i{i}" for i in range(initial.ndim)}}
    torch.onnx.export(model, (data, initial), stream, input_names=["data", "index"],
                      dynamic_axes=axes, opset_version=13, **options)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = settings.inter_op_num_threads = 1
    exported = ort.InferenceSession(stream.getvalue(), settings, providers=["CPUExecutionProvider"])
    for values, index in [(data, initial), (torch.arange(120.).reshape(4, 5, 6), changed)]:
        expected = np.take(values.numpy(), index.numpy(), axis=axis)
        np.testing.assert_array_equal(model(values, index).detach().numpy(), expected)
        np.testing.assert_array_equal(traced(values, index).detach().numpy(), expected)
        feeds = {"data": values.numpy(), "index": index.numpy()}
        np.testing.assert_array_equal(exported.run(None, feeds)[0], expected)
