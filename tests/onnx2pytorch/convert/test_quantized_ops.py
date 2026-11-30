import importlib.util
import inspect
import io

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from onnx2pytorch import ConvertModel
from onnx2pytorch.convert.operations import convert_operations
from onnx2pytorch.operations.add import Add


def _single_node_graph(node):
    return onnx.helper.make_graph(
        [node],
        "single_node",
        [
            onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1]),
            onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1]),
        ],
        [
            onnx.helper.make_tensor_value_info("z", onnx.TensorProto.FLOAT, [1]),
        ],
    )


def _converted_op(node, quirks=None):
    converted = list(convert_operations(
        _single_node_graph(node),
        opset_version=13,
        quirks=quirks or {},
    ))
    assert len(converted) == 1
    return converted[0][2]


def test_quantized_ops_are_disabled_by_default():
    node = onnx.helper.make_node("Add", inputs=["x", "y"], outputs=["z"])

    op = _converted_op(node)

    assert isinstance(op, Add)


def test_quantized_ops_are_enabled_by_explicit_quirk():
    from onnx2pytorch.operations.quantized_ops import BroadcastAdd

    node = onnx.helper.make_node("Add", inputs=["x", "y"], outputs=["z"])

    op = _converted_op(node, {"Quantized": {"enabled": True}})

    assert isinstance(op, BroadcastAdd)


def test_qlinearconv_policy_comes_from_explicit_quirks():
    from onnx2pytorch.operations.quantized_ops import QLinearConv

    node = onnx.helper.make_node(
        "QLinearConv",
        inputs=[
            "x", "x_scale", "x_zero", "w", "w_scale", "w_zero",
            "y_scale", "y_zero",
        ],
        outputs=["/encoder/conv1/output"],
    )

    op = _converted_op(
        node,
        {
            "Quantized": {
                "enabled": True,
                "qlinearconv_grad_mode": "auto",
                "qlinearconv_surrogate_patterns": ["QLinearConv_"],
                "qlinearconv_exact_patterns": ["/encoder/conv1/"],
            }
        },
    )

    assert isinstance(op, QLinearConv)
    assert op.grad_mode == "auto"
    assert op.force_exact_in_pgd is True


def test_qlinearconv_uses_default_safe_node_policy():
    from onnx2pytorch.operations.quantized_ops import QLinearConv

    risky_node = onnx.helper.make_node(
        "QLinearConv",
        inputs=[
            "x", "x_scale", "x_zero", "w", "w_scale", "w_zero",
            "y_scale", "y_zero",
        ],
        outputs=["/encoder/conv1/output"],
    )
    safe_node = onnx.helper.make_node(
        "QLinearConv",
        inputs=[
            "x", "x_scale", "x_zero", "w", "w_scale", "w_zero",
            "y_scale", "y_zero",
        ],
        outputs=["/layer4/layer4.0/conv1/output"],
    )

    risky_op = _converted_op(risky_node, {"Quantized": {"enabled": True}})
    safe_op = _converted_op(safe_node, {"Quantized": {"enabled": True}})

    assert isinstance(risky_op, QLinearConv)
    assert risky_op.grad_mode == "auto"
    assert risky_op.force_exact_in_pgd is True
    assert isinstance(safe_op, QLinearConv)
    assert safe_op.grad_mode == "auto"
    assert safe_op.force_exact_in_pgd is False


def test_qlinearmatmul_policy_comes_from_explicit_quirks():
    from onnx2pytorch.operations.quantized_ops import QLinearMatMul

    node = onnx.helper.make_node(
        "QLinearMatMul",
        inputs=[
            "a", "a_scale", "a_zero", "b", "b_scale", "b_zero",
            "y_scale", "y_zero",
        ],
        outputs=["/encoder/layers.0/self_attn/MatMul_output_0"],
    )

    op = _converted_op(
        node,
        {
            "Quantized": {
                "enabled": True,
                "qlinearmatmul_mode": "auto",
                "qlinearmatmul_torch_patterns": [
                    "self_attn/MatMul_output_0",
                ],
            }
        },
    )

    assert isinstance(op, QLinearMatMul)
    assert op.mode == "auto"
    assert op.force_torch_in_pgd is True


def test_qlinearmatmul_uses_default_safe_node_policy():
    from onnx2pytorch.operations.quantized_ops import QLinearMatMul

    inputs = [
        "a", "a_scale", "a_zero", "b", "b_scale", "b_zero",
        "y_scale", "y_zero",
    ]
    safe_outputs = [
        f"/encoder/layers.{layer}/self_attn/MatMul_output_0"
        for layer in range(4)
    ] + [
        f"/encoder/layers.{layer}/self_attn/MatMul_1_output_0"
        for layer in range(4)
    ]
    torch_ops = [
        _converted_op(
            onnx.helper.make_node(
                "QLinearMatMul", inputs=inputs, outputs=[output]),
            {"Quantized": {"enabled": True}},
        )
        for output in safe_outputs
    ]
    exact_node = onnx.helper.make_node(
        "QLinearMatMul", inputs=inputs,
        outputs=["/encoder/layers.0/linear1/MatMul_output_0"],
    )
    unsafe_self_attn_node = onnx.helper.make_node(
        "QLinearMatMul", inputs=inputs,
        outputs=["/encoder/layers.4/self_attn/MatMul_output_0"],
    )

    exact_op = _converted_op(exact_node, {"Quantized": {"enabled": True}})
    unsafe_self_attn_op = _converted_op(
        unsafe_self_attn_node, {"Quantized": {"enabled": True}})

    for torch_op in torch_ops:
        assert isinstance(torch_op, QLinearMatMul)
        assert torch_op.mode == "auto"
        assert torch_op.force_torch_in_pgd is True
    assert isinstance(exact_op, QLinearMatMul)
    assert exact_op.mode == "auto"
    assert exact_op.force_torch_in_pgd is False
    assert isinstance(unsafe_self_attn_op, QLinearMatMul)
    assert unsafe_self_attn_op.mode == "auto"
    assert unsafe_self_attn_op.force_torch_in_pgd is False


def test_qlinearmatmul_torch_mode_uses_torch_forward_with_gradients():
    from onnx2pytorch.operations.quantized_ops import QLinearMatMul

    op = QLinearMatMul(mode="torch")
    a = torch.tensor([[1.0, 2.0]], requires_grad=True)
    b = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    out = op(
        a,
        torch.tensor(0.5),
        torch.tensor(1, dtype=torch.uint8),
        b,
        torch.tensor(0.25),
        torch.tensor(2, dtype=torch.int8),
        torch.tensor(0.125),
        torch.tensor(0, dtype=torch.uint8),
    )

    assert torch.equal(out, torch.tensor([[3.0, 4.0]]))
    out.sum().backward()
    assert a.grad is not None
    assert torch.isfinite(a.grad).all()
    assert a.grad.abs().sum() > 0


def test_qlinearadd_always_uses_torch_without_mode_selection():
    from onnx2pytorch.operations.quantized_ops import QLinearAdd

    node = onnx.helper.make_node(
        "QLinearAdd",
        inputs=[
            "a", "a_scale", "a_zero", "b", "b_scale", "b_zero",
            "y_scale", "y_zero",
        ],
        outputs=["z"],
    )

    op = _converted_op(
        node,
        {
            "Quantized": {
                "enabled": True,
                "qlinearadd_exact_mode": "ort",
            }
        },
    )

    assert isinstance(op, QLinearAdd)
    assert not hasattr(op, "exact_mode")


def test_quantized_ops_do_not_include_runtime_profile_hooks():
    import onnx2pytorch.operations.quantized_ops as quantized_ops

    assert not hasattr(quantized_ops, "_profile_call")
    assert not hasattr(quantized_ops, "_PROFILE_STATS")


def test_quantized_uses_clear_module_names():
    assert importlib.util.find_spec(
        "onnx2pytorch.operations.quantized_ops") is not None
    assert importlib.util.find_spec(
        "onnx2pytorch.operations.quantized_ort_helpers") is not None
    assert importlib.util.find_spec(
        "onnx2pytorch.operations.quantized_ort_ops") is None
    assert importlib.util.find_spec(
        "onnx2pytorch.operations.quantized_ort_quantized") is None


def test_quantized_ops_file_only_exposes_wrappers_and_factory_helpers():
    import onnx2pytorch.operations.quantized_ops as quantized_ops

    forbidden = [
        "_ORTErfOp",
        "_ORTTanhOp",
        "_ORTSoftmaxOp",
        "_ORTReduceOp",
        "_ORTGlobalAveragePoolOp",
        "_ORTLayerNormOp",
        "_ort_erf_session",
        "_ort_tanh_session",
        "_ort_softmax_session",
        "_ort_reduce_session",
        "_ort_global_average_pool_session",
        "_ort_layer_norm_session",
        "_qlinear_add_exact_torch",
        "_qlinear_add_surrogate_torch",
        "_torch_quantize_ste",
        "_torch_dequantize",
    ]

    for name in forbidden:
        assert not hasattr(quantized_ops, name)


def _reduction_model(op, opset, axes, noop, keepdims):
    tensor = onnx.TensorProto
    helper = onnx.helper
    inputs = [helper.make_tensor_value_info("x", tensor.FLOAT, [1, 2, 2])]
    names = ["x"]
    initializers = []
    attrs = {"keepdims": int(keepdims)}
    if noop is not None:
        attrs["noop_with_empty_axes"] = noop
    if axes == "runtime":
        inputs.append(helper.make_tensor_value_info("axes", tensor.INT64, ["axis_count"]))
        names.append("axes")
    elif axes == "placeholder":
        names.append("")
    elif axes in ("empty", "last") and not (op == "ReduceMean" and opset < 18):
        values = [] if axes == "empty" else [-1]
        initializers.append(helper.make_tensor("axes", tensor.INT64, [len(values)], values))
        names.append("axes")
    node = helper.make_node(op, names, ["out"], **attrs)
    if op == "ReduceMean" and opset < 18 and axes in ("empty", "last"):
        node.attribute.append(helper.make_attribute(
            "axes", [] if axes == "empty" else [-1], attr_type=onnx.AttributeProto.INTS))
    rank = 3
    if not keepdims and (not noop or axes == "last"):
        rank = 2 if axes == "last" else 0
    out = helper.make_tensor_value_info("out", tensor.FLOAT, [None] * rank)
    model = helper.make_model(helper.make_graph([node], "reduce", inputs, [out], initializers),
                              opset_imports=[helper.make_opsetid("", opset)], ir_version=9)
    onnx.checker.check_model(model)
    return model


@pytest.mark.parametrize("op,opset,axes,noop,keepdims", [
    ("ReduceMean", 13, "empty", None, False),
    ("ReduceMean", 13, "last", None, True),
    ("ReduceMean", 18, "omitted", 1, False),
    ("ReduceMean", 18, "placeholder", 1, True),
    ("ReduceMean", 18, "empty", 1, False),
    ("ReduceMean", 18, "empty", None, True),
    ("ReduceMean", 18, "omitted", 0, False),
    ("ReduceMean", 18, "last", 1, True),
    ("ReduceSum", 13, "empty", 1, True),
    ("ReduceSum", 13, "empty", 0, False),
])
def test_quantized_reduction_preserves_empty_and_nonempty_axes(op, opset, axes, noop, keepdims):
    source = _reduction_model(op, opset, axes, noop, keepdims)
    model = ConvertModel(source, quirks={"Quantized": {"enabled": True}})
    data = torch.tensor([[[1., 3.], [2., 8.]]], requires_grad=True)
    if axes == "last":
        expected = torch.tensor([[[2.], [5.]]])
        divisor = 2
    elif noop:
        expected = data.detach()
        divisor = 1
    else:
        expected = torch.tensor(3.5 if op == "ReduceMean" else 14.)
        if keepdims:
            expected = expected.reshape(1, 1, 1)
        divisor = 4 if op == "ReduceMean" else 1
    for converted in (model, torch.jit.trace(model, data)):
        result = converted(data)
        torch.testing.assert_close(result, expected)
        gradient, = torch.autograd.grad(result.sum(), data)
        torch.testing.assert_close(gradient, torch.full_like(data, 1 / divisor))


def _cpu_session(serialized):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(serialized, options, providers=["CPUExecutionProvider"])


def _export_reduction(model, args, opset, names, dynamic_axes=None):
    output = io.BytesIO()
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model, args, output, input_names=names, opset_version=opset,
                      dynamic_axes=dynamic_axes, **options)
    return _cpu_session(output.getvalue())


@pytest.mark.parametrize("noop", [0, 1])
def test_quantized_mean_keeps_runtime_axes_on_reexport(noop):
    source = _reduction_model("ReduceMean", 18, "runtime", noop, True)
    if noop:
        # The axes remain runtime data after an upstream operator.
        source.graph.node[0].input[1] = "indices"
        source.graph.node.insert(0, onnx.helper.make_node("Identity", ["axes"], ["indices"]))
    model = ConvertModel(source, quirks={"Quantized": {"enabled": True}})
    data = torch.tensor([[[1., 3.], [2., 8.]]])
    args = (data, torch.tensor([2]))
    traced = torch.jit.trace(model, args)
    original = _cpu_session(source.SerializeToString())
    exported = _export_reduction(model, args, 18, ["x", "axes"], {"axes": {0: "axis_count"}})
    for indices in ([2], [1], [], [-1], [0, 2], [-1, 2]):
        axes = torch.tensor(indices, dtype=torch.int64)
        feeds = {"x": data.numpy(), "axes": axes.numpy()}
        expected = original.run(None, feeds)[0]
        np.testing.assert_array_equal(model(data, axes).numpy(), expected)
        np.testing.assert_array_equal(traced(data, axes).numpy(), expected)
        np.testing.assert_array_equal(exported.run(None, feeds)[0], expected)


def test_quantized_mean_exports_fixed_axis_computation_to_opset_13():
    source = _reduction_model("ReduceMean", 18, "last", 1, True)
    source.graph.initializer[0].CopyFrom(
        onnx.helper.make_tensor("indices", onnx.TensorProto.INT32, [1], [-1]))
    source.graph.node.insert(0, onnx.helper.make_node(
        "Cast", ["indices"], ["axes"], to=onnx.TensorProto.INT64))
    onnx.checker.check_model(source)
    model = ConvertModel(source, quirks={"Quantized": {"enabled": True}})
    data = torch.tensor([[[1., 3.], [2., 8.]]])
    session = _export_reduction(model, (data,), 13, ["x"])
    actual, = session.run(None, {"x": data.numpy()})
    np.testing.assert_array_equal(actual, [[[2.], [5.]]])


def test_serialized_quantized_reduction_requires_source_axes_semantics():
    source = _reduction_model("ReduceMean", 18, "omitted", 1, False)
    model = ConvertModel(source, quirks={"Quantized": {"enabled": True}})
    data = torch.tensor([[[1., 3.], [2., 8.]]])
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}

    def reload():
        stream = io.BytesIO()
        torch.save(model, stream)
        stream.seek(0)
        return torch.load(stream, **options)

    torch.testing.assert_close(reload()(data), data)
    # The original cache format stored only the axes attribute and keepdims.
    reduction = getattr(model, model.mapping["out"])
    del reduction.noop_with_empty_axes
    del reduction.axes_input
    with pytest.raises(RuntimeError, match="source ONNX"):
        reload()
