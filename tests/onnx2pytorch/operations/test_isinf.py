import inspect
import io
import pickle

import numpy as np
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper

from onnx2pytorch import ConvertModel


@pytest.mark.parametrize(
    "attributes,negative,positive",
    [
        ({}, True, True),
        ({"detect_negative": 0}, False, True),
        ({"detect_positive": 0}, True, False),
        ({"detect_negative": 0, "detect_positive": 0}, False, False),
        ({"detect_negative": 1, "detect_positive": 0}, True, False),
        ({"detect_negative": 0, "detect_positive": 1}, False, True),
        ({"detect_negative": 1, "detect_positive": 1}, True, True),
    ],
)
@pytest.mark.parametrize("initializer", [False, True])
@pytest.mark.parametrize("precision", [np.float32, np.float64])
@pytest.mark.parametrize("source_opset", [10, 13])
def test_isinf_detects_requested_signs(
    attributes, negative, positive, initializer, precision, source_opset
):
    tensor_type = TensorProto.FLOAT if precision == np.float32 else TensorProto.DOUBLE
    largest = np.finfo(precision).max
    values = np.array([[-np.inf, -largest, -0., np.nan, largest, np.inf]], dtype=precision)
    mask = np.array([[negative, False, False, False, False, positive]], dtype=bool)
    operand = "A" if initializer else "X"
    constants = []
    if initializer:
        constants.append(helper.make_tensor("A", tensor_type, values.shape, values.ravel()))
    node = helper.make_node("IsInf", [operand], ["mask"], **attributes)
    shape = list(values.shape) if initializer else ["batch", values.shape[1]]
    inputs = [helper.make_tensor_value_info("X", tensor_type, shape)]
    outputs = [helper.make_tensor_value_info("mask", TensorProto.BOOL, shape)]
    graph = helper.make_graph([node], "infinity_signs", inputs, outputs, constants)
    model = helper.make_model(
        graph, ir_version=7, opset_imports=[helper.make_opsetid("", source_opset)]
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    converted = ConvertModel(model, experimental=not initializer).eval()
    stream = io.BytesIO()
    # The verifier imports TorchScript ONNX graphs. This is the default on older Torch.
    export_options = {}
    if not initializer:
        export_options["dynamic_axes"] = {"X": {0: "batch"}, "mask": {0: "batch"}}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_options["dynamo"] = False
    torch.onnx.export(
        converted, torch.from_numpy(values), stream, opset_version=13,
        input_names=["X"], output_names=["mask"], **export_options
    )
    exported = ort.InferenceSession(
        stream.getvalue(), options, providers=["CPUExecutionProvider"]
    )
    # Serialized models retain the callable chosen for this node's sign flags.
    restored = pickle.loads(pickle.dumps(converted))
    changed = values[:, ::-1].copy()
    cases = [(values, mask), (changed, mask if initializer else mask[:, ::-1])]
    if not initializer:
        cases.append((np.vstack([values, changed]), np.vstack([mask, mask[:, ::-1]])))
    for x, expected in cases:
        native, = session.run(None, {"X": x})
        np.testing.assert_array_equal(native, expected)
        # An input-independent mask can be serialized as a constant.
        feed = {"X": x} if exported.get_inputs() else {}
        roundtrip, = exported.run(None, feed)
        assert roundtrip.dtype == np.bool_
        np.testing.assert_array_equal(roundtrip, expected)
        for executable in (converted, restored):
            result = executable(torch.from_numpy(x))
            assert result.dtype == torch.bool
            np.testing.assert_array_equal(result.numpy(), expected)
