import importlib.util
import inspect
import io
import pickle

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


def test_qlinearsoftmax_uses_source_groups_for_values_and_gradients():
    zero = torch.tensor(0, dtype=torch.uint8)
    in_scale, out_scale = torch.tensor(1.), torch.tensor(.25)
    # Uniform logits give one code per group of four or two codes per group
    # of two. Only logits in the selected output's group receive a gradient.
    for version, axis, code, derivatives in (
        (11, 1, 1, [.75, -.25, -.25, -.25]),
        (13, 1, 2, [1., 0., -1., 0.]),
        (11, 1, 1, [.75, -.25, -.25, -.25]),
        (12, -2, 1, [.75, -.25, -.25, -.25]),
        (11, None, 2, [1., -1., 0., 0.]),
        (13, None, 2, [1., -1., 0., 0.]),
    ):
        attrs = {"opset": version}
        if axis is not None:
            attrs["axis"] = axis
        node = onnx.helper.make_node(
            "QLinearSoftmax", ["x", "xs", "xz", "ys", "yz"], ["y"],
            domain="com.microsoft", **attrs)
        op = _converted_op(node, {"Quantized": {"enabled": True}})
        x = torch.zeros(1, 2, 2, requires_grad=True)
        y = op(x, in_scale, zero, out_scale, zero)
        torch.testing.assert_close(y, torch.full_like(x, code))
        gradient, = torch.autograd.grad(y[0, 0, 0], x)
        torch.testing.assert_close(gradient, x.new_tensor(derivatives).view_as(x))


@pytest.mark.parametrize("version,expected", [(11, 1.), (13, 2.)])
def test_qlinearsoftmax_replays_changed_inputs_after_export(version, expected):
    helper, tensor = onnx.helper, onnx.TensorProto
    names = ["x", "xs", "xz", "ys", "yz"]
    inputs = [helper.make_tensor_value_info("x", tensor.INT8, [1, 2, 2])]
    inputs += [helper.make_tensor_value_info(name, dtype, []) for name, dtype in
               zip(names[1:], [tensor.FLOAT, tensor.INT8, tensor.FLOAT, tensor.INT8])]
    nodes = [helper.make_node("QLinearSoftmax", names, ["codes"], domain="com.microsoft",
                              axis=1, opset=version),
             helper.make_node("Cast", ["codes"], ["y"], to=tensor.FLOAT)]
    out = helper.make_tensor_value_info("y", tensor.FLOAT, [1, 2, 2])
    source = helper.make_model(helper.make_graph(nodes, "qsoftmax", inputs, [out]),
                               opset_imports=[helper.make_opsetid("", 13),
                                              helper.make_opsetid("com.microsoft", 1)],
                               ir_version=9)
    converted = ConvertModel(source, quirks={"Quantized": {"enabled": True}})
    zero = torch.tensor(0, dtype=torch.int8)
    x = torch.zeros(1, 2, 2, dtype=torch.int8)
    args = (x, torch.tensor(1.), zero, torch.tensor(.25), zero)
    torch.testing.assert_close(converted(*args), torch.full_like(x, expected, dtype=torch.float))
    traced = torch.jit.trace(converted, args)
    stream = io.BytesIO()
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(converted, args, stream, input_names=names, opset_version=13, **options)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    original = ort.InferenceSession(source.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    exported = ort.InferenceSession(stream.getvalue(), opts, providers=["CPUExecutionProvider"])
    changed = (torch.tensor([[[6, -2], [-2, -2]]], dtype=torch.int8),
               torch.tensor(.5), zero, torch.tensor(.125), torch.tensor(-4, dtype=torch.int8))
    for values in (args, changed):
        feeds = {name: value.numpy() for name, value in zip(names, values)}
        reference = torch.from_numpy(original.run(None, feeds)[0])
        torch.testing.assert_close(traced(*values), reference)
        torch.testing.assert_close(torch.from_numpy(exported.run(None, feeds)[0]), reference)


def test_qlinearsoftmax_cache_requires_a_source_opset():
    from onnx2pytorch.operations.quantized_ops import QLinearSoftmax

    op = QLinearSoftmax(axis=1, opset=11)
    x = torch.zeros(1, 2, 2)
    zero = torch.tensor(0, dtype=torch.uint8)
    restored = pickle.loads(pickle.dumps(op))
    torch.testing.assert_close(restored(x, torch.tensor(1.), zero, torch.tensor(.25), zero),
                               torch.ones_like(x))
    # Earlier whole-model caches stored only the axis on this wrapper.
    del op.opset
    with pytest.raises(ValueError, match="source ONNX"):
        pickle.loads(pickle.dumps(op))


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


def _qgemm_model(bias, output_scale, output_zero, transpose=False):
    a = np.array([[128, 133, 131], [140, 109, 125]], dtype=np.uint8)
    b = np.array([[4, 17], [14, 3], [-17, -3]], dtype=np.int8)
    fields = [
        ("a", a.T.copy() if transpose else a),
        ("a_scale", np.array(.5, dtype=np.float32)),
        ("a_zero", np.array(128, dtype=np.uint8)),
        ("b", b.T.copy() if transpose else b),
        ("b_scale", np.array([.25, .125], dtype=np.float32)),
        ("b_zero", np.array([-2, 4], dtype=np.int8)),
        ("bias", np.array([20, -11], dtype=np.int32) if bias else None),
        ("y_scale", np.array(.5, dtype=np.float32) if output_scale else None),
        ("y_zero", np.array(112, dtype=np.uint8) if output_zero else None),
    ]
    names = [name if value is not None else "" for name, value in fields]
    node = onnx.helper.make_node("QGemm", names, ["y"], domain="com.microsoft",
                                 alpha=-.5, transA=int(transpose), transB=int(transpose))
    arrays = {name: value for name, value in fields if value is not None}
    tensors = {name: onnx.numpy_helper.from_array(value, name) for name, value in arrays.items()}
    # Both graph feeds and initializers can occupy each optional slot.
    feeds = {name: value for name, value in arrays.items() if name in ("a", "bias", "y_scale", "y_zero")}
    graph = onnx.helper.make_graph(
        [node], "qgemm",
        [onnx.helper.make_tensor_value_info(k, tensors[k].data_type, list(value.shape))
         for k, value in feeds.items()],
        [onnx.helper.make_tensor_value_info(
            "y", onnx.TensorProto.UINT8 if output_zero else onnx.TensorProto.FLOAT, [2, 2])],
        [tensor for name, tensor in tensors.items() if name not in feeds])
    source = onnx.helper.make_model(graph, ir_version=9, opset_imports=[
        onnx.helper.make_opsetid("", 14), onnx.helper.make_opsetid("com.microsoft", 1)])
    return source, feeds


def _qgemm_session(data):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("bias,output_scale,output_zero", [
    (False, False, False), (False, True, False), (False, False, True), (False, True, True),
    (True, False, False), (True, True, False), (True, False, True), (True, True, True),
])
def test_qgemm_preserves_source_operands_and_runtime_values(bias, output_scale, output_zero):
    source, feeds = _qgemm_model(bias, output_scale, output_zero, transpose=bias)
    saved = source.SerializeToString()
    model = ConvertModel(source, experimental=True, quirks={"Quantized": {"enabled": True}})
    assert source.SerializeToString() == saved
    original = _qgemm_session(saved)
    values = dict(feeds)
    values.update({t.name: onnx.numpy_helper.to_array(t).copy() for t in source.graph.initializer})
    compact = tuple(torch.from_numpy(values[key]) for key in source.graph.node[0].input if key)
    operator = getattr(model, model.mapping["y"])
    np.testing.assert_array_equal(operator(*compact).numpy(), original.run(None, feeds)[0])
    args = tuple(torch.from_numpy(v) for v in feeds.values())
    traced = torch.jit.trace(model, args, check_trace=False)
    stream = io.BytesIO()
    options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model, args, stream, input_names=list(feeds), opset_version=14, **options)
    exported = _qgemm_session(stream.getvalue())
    for delta in (0, 1):
        values = {k: np.asarray(v + np.array(delta, dtype=v.dtype)) for k, v in feeds.items()}
        args = tuple(torch.from_numpy(v) for v in values.values())
        expected, = original.run(None, values)
        np.testing.assert_array_equal(model(*args).detach().numpy(), expected)
        np.testing.assert_array_equal(traced(*args).detach().numpy(), expected)
        np.testing.assert_array_equal(exported.run(None, values)[0], expected)


def test_qgemm_accumulates_integer_codes_before_scaling():
    from onnx2pytorch.operations.quantized_ops import QGemm

    # The exact dot plus bias wraps at the signed 32-bit accumulator boundary.
    k = 131073
    a = torch.full((1, k), 255, dtype=torch.uint8)
    b = torch.full((k, 1), 127, dtype=torch.int8)
    result = QGemm(alpha=2.0)(
        a, torch.tensor(.5), torch.tensor(0, dtype=a.dtype),
        b, torch.tensor(.25), torch.tensor(0, dtype=b.dtype), torch.tensor([11], dtype=torch.int32))
    accumulator = 255 * 127 * k + 11 - 2**32
    expected = torch.tensor([[accumulator]], dtype=torch.float32) * .25
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_qgemm_direct_quantized_calls_retain_activation_gradients():
    from onnx2pytorch.operations.quantized_ops import QGemm

    a = torch.tensor([[3., 5.]], requires_grad=True)
    common = (a, torch.tensor(.5), torch.tensor(1, dtype=torch.uint8),
              torch.tensor([[5, 1], [7, 2]], dtype=torch.int8),
              torch.tensor([.5, .25]), torch.tensor([1, 0], dtype=torch.int8))
    scale, zero = torch.tensor(.5), torch.tensor(6, dtype=torch.uint8)
    for has_bias, tail, expected in (
        (False, (scale, zero), [38., 11.]),
        (True, (torch.empty(0), scale, zero), [38., 11.]),
        (True, (torch.tensor([2, 4], dtype=torch.int32), scale, zero), [40., 13.]),
    ):
        output = QGemm(alpha=2., has_bias=has_bias)(*common, *tail)
        torch.testing.assert_close(output, torch.tensor([expected]))
        grad, = torch.autograd.grad(output.sum(), a)
        torch.testing.assert_close(grad, torch.tensor([[4.5, 7.]]))


def test_qgemm_direct_float_inputs_and_empty_quantized_bias():
    from onnx2pytorch.operations.quantized_ops import QGemm
    from onnx2pytorch.operations.quantized_ort_helpers import ort_qgemm_forward

    scale = torch.tensor(1.)
    zero = torch.tensor(0, dtype=torch.uint8)
    a = torch.tensor([[.5]], requires_grad=True)
    for b in (torch.tensor([[200]], dtype=torch.uint8), torch.tensor([[200.]])):
        result = QGemm()(a, scale, zero, b, scale, zero)
        torch.testing.assert_close(result, torch.tensor([[100.]]))
        grad, = torch.autograd.grad(result.sum(), a)
        torch.testing.assert_close(grad, torch.tensor([[200.]]))

    codes = torch.tensor([[1]], dtype=torch.uint8)
    result = ort_qgemm_forward(codes, scale, zero, codes, scale, zero, torch.empty(0),
                               scale, zero, 0, 255, 1., 0, 0)
    torch.testing.assert_close(result, torch.tensor([[1.]]))


def test_qgemm_cache_requires_original_optional_slots():
    source, feeds = _qgemm_model(False, True, False)
    model = ConvertModel(source, experimental=True, quirks={"Quantized": {"enabled": True}})
    args = tuple(torch.from_numpy(v) for v in feeds.values())
    options = {"weights_only": False} if "weights_only" in inspect.signature(torch.load).parameters else {}

    def reload():
        stream = io.BytesIO()
        torch.save(model, stream)
        stream.seek(0)
        return torch.load(stream, **options)

    torch.testing.assert_close(reload()(*args), model(*args))
    # Legacy conversion compacted optional slots before serializing the graph.
    del getattr(model, model.mapping["y"]).optional_inputs
    with pytest.raises(RuntimeError, match="source ONNX"):
        reload()
