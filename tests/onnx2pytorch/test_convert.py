import pytest
import torch
import onnx
import numpy as np
from onnx import numpy_helper
from onnx.backend.test.case.node.gemm import gemm_reference_implementation
from torch import nn

from onnx2pytorch import ConvertModel
from onnx2pytorch.convert import convert_linear_layer
from onnx2pytorch.helpers import to_converted


@pytest.fixture
def embedding():
    # inp (35, 1)
    return nn.Embedding(28785, 200)


@pytest.fixture
def encoder():
    # inp (35, 1, 200)
    encoder_layers = nn.TransformerEncoderLayer(200, 2, 100, 0.2)
    model = nn.TransformerEncoder(encoder_layers, 2)
    model.eval()
    return model


@pytest.mark.skip("Not passing tox test")
def test_convert(encoder):
    inp = torch.rand(35, 1, 200).to(torch.float32)
    mask = torch.ones(35, 35).to(torch.float32)
    with torch.no_grad():
        out_true = encoder(inp, mask)

    converted_model = to_converted(encoder, ((35, 1, 200), (35, 35)))
    converted_model.batch_dim = 1

    out = converted_model(inp, mask)
    assert torch.allclose(out_true, out, atol=1e-6)


def test_convert_linear_layer_trasB1():
    node = onnx.helper.make_node(
        "Gemm", inputs=["a", "b", "c"], outputs=["y"], transB=1
    )
    a = np.random.ranf([3, 6]).astype(np.float32)
    b = np.random.ranf([4, 6]).astype(np.float32)
    c = np.zeros([1, 4]).astype(np.float32)
    y = gemm_reference_implementation(a, b, c, transB=1)

    params = [numpy_helper.from_array(b), numpy_helper.from_array(c)]
    op = convert_linear_layer(node, params)
    op.eval()
    out = op(torch.from_numpy(a))
    torch.allclose(torch.from_numpy(y), out)


def test_convert_linear_layer_default():
    node = onnx.helper.make_node("Gemm", inputs=["a", "b", "c"], outputs=["y"])
    a = np.random.ranf([3, 6]).astype(np.float32)
    b = np.random.ranf([6, 4]).astype(np.float32)
    c = np.random.ranf([3, 4]).astype(np.float32)
    y = gemm_reference_implementation(a, b, c)

    params = [numpy_helper.from_array(b), numpy_helper.from_array(c)]
    op = convert_linear_layer(node, params)
    op.eval()
    out = op(torch.from_numpy(a))
    torch.allclose(torch.from_numpy(y), out)


def test_convert_linear_layer_transB0():
    node = onnx.helper.make_node(
        "Gemm", inputs=["a", "b", "c"], outputs=["y"], transB=0
    )
    a = np.random.ranf([3, 6]).astype(np.float32)
    b = np.random.ranf([6, 4]).astype(np.float32)
    c = np.random.ranf([3, 4]).astype(np.float32)
    y = gemm_reference_implementation(a, b, c, transB=0)

    params = [numpy_helper.from_array(b), numpy_helper.from_array(c)]
    op = convert_linear_layer(node, params)
    op.eval()
    out = op(torch.from_numpy(a))
    torch.allclose(torch.from_numpy(y), out)


def test_convert_linear_layer_alpha():
    node = onnx.helper.make_node(
        "Gemm", inputs=["a", "b", "c"], outputs=["y"], alpha=0.5
    )
    a = np.random.ranf([3, 5]).astype(np.float32)
    b = np.random.ranf([5, 4]).astype(np.float32)
    c = np.zeros([1, 4]).astype(np.float32)
    y = gemm_reference_implementation(a, b, c, alpha=0.5)

    params = [numpy_helper.from_array(b), numpy_helper.from_array(c)]
    op = convert_linear_layer(node, params)
    op.eval()
    out = op(torch.from_numpy(a))
    torch.allclose(torch.from_numpy(y), out)


def test_convert_linear_layer_all():
    node = onnx.helper.make_node(
        "Gemm",
        inputs=["a", "b", "c"],
        outputs=["y"],
        alpha=0.25,
        beta=0.35,
        transA=0,
        transB=1,
    )
    a = np.random.ranf([4, 3]).astype(np.float32).transpose()
    b = np.random.ranf([5, 4]).astype(np.float32)
    c = np.random.ranf([1, 5]).astype(np.float32)
    y = gemm_reference_implementation(
        a, b, c, transA=0, transB=1, alpha=0.25, beta=0.35
    )

    params = [numpy_helper.from_array(b), numpy_helper.from_array(c)]
    op = convert_linear_layer(node, params)
    op.eval()
    out = op(torch.from_numpy(a))
    torch.allclose(torch.from_numpy(y), out)


@pytest.mark.parametrize("trans_b", [False, True])
def test_convert_gemm_preserves_scaled_parameter_values(trans_b):
    """Gemm scales owned parameters while preserving shared source tensors."""
    # The rectangular matrix also pins Linear's input/output feature counts.
    weight = np.array([[1., 2., 0.], [0., 1., 3.]], dtype=np.float32)
    if trans_b:
        weight = weight.T.copy()
    bias = np.array([1., -2., 3.], dtype=np.float32)
    params = [numpy_helper.from_array(weight), numpy_helper.from_array(bias)]
    source_values = [numpy_helper.to_array(item).copy() for item in params]
    node = onnx.helper.make_node(
        "Gemm", ["X", "W", "B"], ["Y"], transB=int(trans_b), alpha=2., beta=3.)
    layer = convert_linear_layer(node, params).eval()
    assert (layer.in_features, layer.out_features) == (2, 3)
    torch.testing.assert_close(layer(torch.tensor([[2., 4.]])),
                               torch.tensor([[7., 10., 33.]]))
    for parameter, expected in zip(params, source_values):
        np.testing.assert_array_equal(numpy_helper.to_array(parameter), expected)


def test_batchnorm_wrapper_uses_supplied_affine_and_statistics():
    """Runtime scale, bias, mean, and variance retain their distinct roles."""
    from onnx2pytorch.operations import BatchNormWrapper

    layer = BatchNormWrapper([
        torch.ones(1), torch.zeros(1), torch.zeros(1), torch.ones(1)], eps=.25).eval()
    values = torch.tensor([[3.], [5.]])
    torch.testing.assert_close(
        layer(values, torch.tensor([2.]), torch.tensor([3.]),
              torch.tensor([1.]), torch.tensor([3.75])),
        torch.tensor([[5.], [7.]]))


@pytest.mark.parametrize("quantized", [False, True])
@pytest.mark.parametrize("opset,axis,expected", [
    (11, None, [[[1 / 15, 2 / 15], [4 / 15, 8 / 15]]]),
    (11, 1, [[[1 / 15, 2 / 15], [4 / 15, 8 / 15]]]),
    (11, -2, [[[1 / 15, 2 / 15], [4 / 15, 8 / 15]]]),
    (13, None, [[[1 / 3, 2 / 3], [1 / 3, 2 / 3]]]),
    (13, 1, [[[.2, .2], [.8, .8]]]),
    (13, -2, [[[.2, .2], [.8, .8]]]),
])
def test_convert_softmax_source_groups(opset, axis, expected, quantized):
    """Source versions define suffix groups or single-axis groups and their defaults."""
    helper = onnx.helper
    x = helper.make_tensor_value_info("X", onnx.TensorProto.DOUBLE, [1, 2, 2])
    y = helper.make_tensor_value_info("Y", onnx.TensorProto.DOUBLE, [1, 2, 2])
    attributes = {} if axis is None else {"axis": axis}
    model = helper.make_model(helper.make_graph([
        helper.make_node("Softmax", ["X"], ["Y"], **attributes)], "softmax", [x], [y]),
        opset_imports=[helper.make_opsetid("", opset)], ir_version=8)
    converted = ConvertModel(model, experimental=True, quirks={"Quantized": quantized}).eval()
    # Logits with exponential weights 1,2,4,8 distinguish all three groupings.
    inputs = torch.tensor([[[1., 2.], [4., 8.]]], dtype=torch.float64).log()
    torch.testing.assert_close(converted(inputs), torch.tensor(expected, dtype=torch.float64))


@pytest.mark.parametrize("opset,extra_domain,extra_version", [
    (13, "ai.onnx.ml", 1), (11, "test.unused", 99),
])
def test_convert_main_opset_with_other_domain_import(opset, extra_domain, extra_version):
    """An unused domain's version leaves main-domain reduction groups unchanged."""
    helper = onnx.helper
    x = helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 2, 2])
    y = helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 2, 2])
    inputs = ["X", "axes"] if opset >= 13 else ["X"]
    attributes = {} if opset >= 13 else {"axes": [1]}
    axes = [numpy_helper.from_array(np.array([1], np.int64), name="axes")] if opset >= 13 else []
    model = helper.make_model(helper.make_graph([
        helper.make_node("ReduceSum", inputs, ["reduced"], keepdims=1, **attributes),
        helper.make_node("Add", ["X", "reduced"], ["Y"]),
    ], "domain_versions", [x], [y], axes), opset_imports=[
        helper.make_opsetid(extra_domain, extra_version), helper.make_opsetid("", opset)],
        ir_version=8)
    converted = ConvertModel(model, experimental=True).eval()
    values = torch.tensor([[[1., 2.], [4., 8.]]])
    torch.testing.assert_close(converted(values), torch.tensor([[[6., 12.], [9., 18.]]]))


def test_convert_extension_only_graph():
    """A supported extension-only graph uses its declared extension domain."""
    helper = onnx.helper
    x = helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, 2])
    y = helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, 2])
    bias = numpy_helper.from_array(np.array([.5, .5], np.float32), name="bias")
    model = helper.make_model(helper.make_graph([
        helper.make_node("BiasGelu", ["X", "bias"], ["Y"], domain="com.microsoft")],
        "extension_only", [x], [y], [bias]),
        opset_imports=[helper.make_opsetid("com.microsoft", 1)], ir_version=8)
    converted = ConvertModel(model, experimental=True, quirks={"Quantized": True}).eval()
    # The shifted inputs are 0 and 1, whose GELU values are 0 and Phi(1).
    torch.testing.assert_close(converted(torch.tensor([[-.5, .5]])),
                               torch.tensor([[0., .8413447460685429]]))


@pytest.mark.parametrize("opset", [10, 11, 13])
@pytest.mark.parametrize("constant_node", [False, True])
def test_convert_resize_source_defaults(opset, constant_node):
    """Source-version layouts and fixed scales preserve integer nearest enlargement."""
    helper = onnx.helper
    x = helper.make_tensor_value_info("X", onnx.TensorProto.DOUBLE, ["batch", 1, 1, 2])
    y = helper.make_tensor_value_info("Y", onnx.TensorProto.DOUBLE, ["batch", 1, 1, 4])
    scales = numpy_helper.from_array(np.array([1., 1., 1., 2.], np.float32), name="scales")
    nodes, initializers = [], []
    if constant_node:
        nodes.append(helper.make_node("Constant", [], ["scales"], value=scales))
    else:
        initializers.append(scales)
    inputs = ["X", "scales"]
    if opset >= 11:
        initializers.append(numpy_helper.from_array(np.empty(0, np.float32), name="roi"))
        inputs.insert(1, "roi")
    nodes.append(helper.make_node("Resize", inputs, ["Y"]))
    model = helper.make_model(helper.make_graph(nodes, "resize", [x], [y], initializers),
                              opset_imports=[helper.make_opsetid("", opset)], ir_version=8)
    converted = ConvertModel(model, experimental=True).eval()
    values = torch.tensor([[[[2., 7.]]], [[[5., -1.]]]], dtype=torch.float64, device="cpu")
    expected = values.new_tensor([[[[2., 2., 7., 7.]]], [[[5., 5., -1., -1.]]]])
    torch.testing.assert_close(converted(values), expected)
