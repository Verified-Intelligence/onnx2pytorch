import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from onnx2pytorch.operations import Reshape


@pytest.fixture
def inp():
    return torch.rand(35, 1, 200)


@pytest.fixture
def pruned_inp():
    return torch.rand(35, 1, 160)


@pytest.mark.parametrize("enable_pruning", [True, False])
def test_reshape(inp, pruned_inp, enable_pruning):
    """Pass shape in forward."""
    op = Reshape(enable_pruning=True)
    shape = torch.Size((35, 2, 100))
    out = op(inp, shape)
    assert out.shape == shape

    # with the same input, the output shape should not change
    out = op(inp, shape)
    assert out.shape == shape

    # if input changes due to pruning, reshape should work
    # and output shape should change accordingly
    expected_shape = torch.Size((35, 2, 80))
    out = op(pruned_inp, shape)
    assert out.shape == expected_shape


@pytest.mark.parametrize("enable_pruning", [True, False])
def test_reshape_2(inp, pruned_inp, enable_pruning):
    """Pass shape in init."""
    shape = torch.Size((35, 2, 100))
    op = Reshape(enable_pruning=True, shape=shape)
    out = op(inp)
    assert out.shape == shape

    # input changes due to pruning, reshape should work
    expected_shape = torch.Size((35, 2, 80))
    out = op(pruned_inp)
    assert out.shape == expected_shape


@pytest.mark.parametrize("stored", [False, True])
def test_batch_quirk_recomputes_inferred_feature_size(stored):
    shape = np.array([1, -1], dtype=np.int64) if stored else torch.tensor([1, -1])
    default = shape if stored else torch.Size([1, 1])
    op = Reshape(False, shape=default, quirks={"fix_batch_size": True})
    for batch, features in [(1, 2), (3, 4), (2, 3), (1, 2)]:
        x = torch.arange(batch * features).reshape(batch, 1, features)
        out = op(x) if stored else op(x, shape)
        assert torch.equal(out, x.reshape(batch, features))
        np.testing.assert_array_equal(shape, [1, -1])


@pytest.mark.parametrize("cast_first", [False, True])
@pytest.mark.parametrize("initializer", [False, True])
@pytest.mark.parametrize("source_shape", [[1, 2], [1, -1], [-1, 2], [0, 2]])
def test_shared_reshape_shape_matches_onnx_across_calls(cast_first, initializer, source_shape):
    from onnx import TensorProto, helper
    from onnx2pytorch import ConvertModel

    shape_value = np.array(source_shape, dtype=np.int64)
    inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2])]
    if initializer:
        constants = [helper.make_tensor("S", TensorProto.INT64, [2], source_shape)]
    else:
        constants = []
        inputs.append(helper.make_tensor_value_info("S", TensorProto.INT64, [2]))
    reshape = helper.make_node("Reshape", ["X", "S"], ["R"])
    cast = helper.make_node("Cast", ["S"], ["offset"], to=TensorProto.FLOAT)
    nodes = [cast, reshape] if cast_first else [reshape, cast]
    nodes.append(helper.make_node("Add", ["R", "offset"], ["Y"]))
    outputs = [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])]
    graph = helper.make_graph(nodes, "shared_shape", inputs, outputs, constants)
    model = helper.make_model(graph, ir_version=7, opset_imports=[helper.make_opsetid("", 13)])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    converted = ConvertModel(model, quirks={"Reshape": {"fix_batch_size": True}})
    shape = torch.tensor(source_shape)
    for values in [[2., 3.], [4., 6.], [2., 3.]]:
        x = torch.tensor([values], dtype=torch.float32)
        feed = {"X": x.numpy()} if initializer else {"X": x.numpy(), "S": shape_value}
        expected, = session.run(None, feed)
        actual = converted(x) if initializer else converted(x, shape)
        assert actual.dtype == torch.float32
        assert torch.equal(actual, torch.from_numpy(expected))
        observed_shape = next(converted.buffers()) if initializer else shape
        np.testing.assert_array_equal(observed_shape.numpy(), shape_value)
