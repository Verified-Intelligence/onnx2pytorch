from collections import Counter
from functools import partial
import re

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F
from onnx import numpy_helper
from torch.nn.modules.linear import Identity

from onnx2pytorch.convert.attribute import extract_attributes
from onnx2pytorch.convert.layer import (
    _batch_norm_inference,
    _gemm,
    convert_layer,
    convert_linear_layer,
    convert_batch_norm_layer,
    convert_instance_norm_layer,
    convert_lstm_layer,
)
from onnx2pytorch.operations import *
from onnx2pytorch.operations.base import OperatorWrapper
from onnx2pytorch.operations import Resize, Upsample
from onnx2pytorch.utils import (
    get_inputs_names,
    get_outputs_names,
    value_wrapper,
)


def get_buffer_name(param_name):
    """
    Convert name of initializer to valid name for nn.Module attribute.
    """
    return "_initializer_{}".format(param_name.replace(".", "_"))


def get_init_parameter(modules, item, default):
    """
    Look in modules for the item, and if not found return default.

    Parameters
    ----------
    modules: list of nn.Modules
        Modules whose attributes to search.
    item: str
        Name of initializer in ONNX model.
    default: torch.Tensor
        Tensor to return if item not found.
    """
    item_name = get_buffer_name(item)
    for mod in modules:
        if hasattr(mod, item_name):
            return getattr(mod, item_name)
    return default


def _quantized_ops_enabled(quirks):
    quantized = quirks.get("Quantized", {})
    if isinstance(quantized, dict):
        return bool(quantized.get("enabled", False))
    return bool(quantized)


def _convert_resize(node, graph, opset_version):
    """Convert source Resize rules equivalent to native spatial interpolation.

    Nearest half-pixel enlargement matches repetition at integer scales for
    either tie preference. Fixed source operands establish that equivalence;
    asymmetric/floor and native linear coordinates need no integer-scale proof.
    """
    attrs = extract_attributes(node)
    mode = attrs.pop("mode", "nearest")
    coordinate = attrs.pop("coordinate_transformation_mode",
                           "half_pixel" if opset_version >= 11 else "asymmetric")
    nearest = attrs.pop("nearest_mode", "round_prefer_floor" if opset_version >= 11 else "floor")
    # These attributes affect interpolation outside the admitted native rules.
    if (attrs.pop("antialias", 0) or attrs.pop("exclude_outside", 0)
            or attrs.pop("keep_aspect_ratio_policy", "stretch") != "stretch"):
        raise NotImplementedError("Resize requires unfiltered stretch interpolation")
    attrs.pop("extrapolation_value", None)  # Used by crop-and-resize coordinates.
    attrs.pop("cubic_coeff_a", None)  # Used by cubic interpolation.
    if attrs:
        raise NotImplementedError(f"Unsupported Resize attributes: {sorted(attrs)}")
    if mode == "linear":
        if coordinate not in ("half_pixel", "align_corners"):
            raise NotImplementedError(f"Linear Resize coordinates {coordinate} are unsupported")
        return Resize(mode=mode, align_corners=coordinate == "align_corners")
    if mode != "nearest":
        raise NotImplementedError(f"Resize interpolation {mode} is unsupported")
    if opset_version >= 11 and coordinate == "asymmetric" and nearest == "floor":
        return Resize()
    half_pixel = (coordinate in ("half_pixel", "pytorch_half_pixel")
                  and nearest in ("round_prefer_floor", "round_prefer_ceil"))
    if opset_version >= 11 and not half_pixel:
        raise NotImplementedError(f"Nearest Resize {coordinate}/{nearest} is unsupported")

    # Resolve only the fixed operands used in this proof, keeping large weights untouched.
    names = set(node.input[1:])
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer
                 if item.name in names}
    for producer in graph.node:
        if producer.op_type == "Constant" and producer.output[0] in names:
            constants[producer.output[0]] = np.asarray(extract_attributes(producer)["constant"])
    # Graph inputs remain runtime operands even when they have initializer defaults.
    for item in graph.input:
        constants.pop(item.name, None)
    scales = constants.get(node.input[2] if opset_version >= 11 else node.input[1])
    if (scales is None or scales.size == 0) and opset_version >= 11:
        sizes = constants.get(node.input[3]) if len(node.input) > 3 else None
        info = next((item for item in (*graph.input, *graph.value_info, *graph.output)
                     if item.name == node.input[0]), None)
        if sizes is not None and info is not None:
            shape = [dim.dim_value for dim in info.type.tensor_type.shape.dim]
            if len(shape) == len(sizes) and len(shape) >= 3 and all(
                    size > 0 and target >= size and target % size == 0
                    for size, target in zip(shape[2:], sizes[2:])):
                return Resize()
    if (scales is None or scales.ndim != 1 or len(scales) < 3
            or not np.isfinite(scales).all() or (scales < 1).any()
            or not np.equal(scales[:2], 1).all()
            or (half_pixel and not np.equal(scales, np.floor(scales)).all())):
        raise NotImplementedError("Resize coordinates require fixed equivalent enlargement scales")
    return Resize() if opset_version >= 11 else Upsample()


def convert_operations(onnx_graph, opset_version, batch_dim=0, enable_pruning=True, quirks=None):
    """
    Convert onnx model operations. Yields onnx's operator_id, operator_name and
    converted pytorch operator.

    Parameters
    ----------
    onnx_graph: onnx.GraphProto
        Loaded onnx model's GraphProto.
    opset_version: int
        ONNX model's opset version.
    batch_dim: int
        Usually 0 for computer vision models and 1 for NLP models.
    enable_pruning: bool
        Track kept/pruned indices between different calls to forward pass.

    Returns
    -------
    iterator: (op_id, op_name, op)
    """
    quirks = quirks if isinstance(quirks, dict) else {}
    weights = {tensor.name: tensor for tensor in onnx_graph.initializer}
    # Source edge counts and published values establish private ownership for bias fusion.
    source_uses = Counter(name for node in onnx_graph.node for name in node.input if name)
    published_outputs = {output.name for output in onnx_graph.output}
    quantized_make_op = None
    if _quantized_ops_enabled(quirks):
        from onnx2pytorch.operations.quantized_ops import (
            make_quantized_op as quantized_make_op,
        )

    for i, node in enumerate(onnx_graph.node):
        if node.domain == "" and opset_version is None:
            raise ValueError("Standard ONNX operators require a main-domain opset import")
        quantized_op = (
            quantized_make_op(node, quirks.get("Quantized", {}), opset_version=opset_version)
            if quantized_make_op is not None else None)
        if quantized_op is not None:
            op = quantized_op
        elif node.op_type == "Add":
            op = Add(feature_dim=batch_dim + 1)  # 0 for CV models and 1 for NLP
        elif node.op_type == "And":
            op = OperatorWrapper(torch.logical_and)
        elif node.op_type == "AveragePool":
            op = convert_layer(node, "AvgPool")
        elif node.op_type == "BatchNormalization":
            if len(node.output) != 1:
                raise NotImplementedError("BatchNormalization conversion supports inference output only")
            if node.input[0] not in weights and all(name in weights for name in node.input[1:]):
                op = convert_batch_norm_layer(node, params=[weights[name] for name in node.input[1:]])
            else:
                attrs = extract_attributes(node)
                if not attrs.get("spatial", True):
                    raise NotImplementedError("Non-spatial BatchNormalization is unsupported")
                # Functional evaluation consumes every supplied scale, bias, and statistic.
                op = partial(_batch_norm_inference, eps=attrs.get("eps", 1e-5))
        elif node.op_type == "Cast":
            op = Cast(**extract_attributes(node))
        elif node.op_type == "Ceil":
            op = OperatorWrapper(torch.ceil)
        elif node.op_type == "Clip":
            op = Clip(**extract_attributes(node))
        elif node.op_type == "Concat":
            op = partial(torch.cat, **extract_attributes(node))
        elif node.op_type == "Constant":
            op = Constant(**extract_attributes(node))
        elif node.op_type == "ConstantOfShape":
            op = ConstantOfShape(**extract_attributes(node))
        elif node.op_type in ("Conv", "ConvTranspose"):
            if (node.input[0] in weights
                    or any(name not in weights for name in node.input[1:] if name)):
                raise NotImplementedError(
                    f"{node.op_type} requires data at input 0 and initializer weights/bias at inputs 1/2")
            op = convert_layer(node, node.op_type, [weights[name] for name in node.input[1:] if name])
        elif node.op_type == "Div":
            op = Div()
        elif node.op_type == "Elu":
            op = nn.ELU(**extract_attributes(node), inplace=True)
        elif node.op_type == "Equal":
            op = OperatorWrapper(torch.eq)
        elif node.op_type == "Erf":
            op = OperatorWrapper(torch.erf)
        elif node.op_type == "Exp":
            op = OperatorWrapper(torch.exp)
        elif node.op_type == "Expand":
            op = Expand()
        elif node.op_type == "Flatten":
            op = Flatten(**extract_attributes(node))
            op.feature_dim = batch_dim + 1  # Necessary for transformers
        elif node.op_type == "Floor":
            op = OperatorWrapper(torch.floor)
        elif node.op_type == "Gather":
            op = Gather(**extract_attributes(node))
        elif node.op_type == "GatherND":
            op = GatherND(**extract_attributes(node))
        elif node.op_type == "Gemm":
            attrs = extract_attributes(node)
            if attrs.get("transpose_activation", False):
                raise NotImplementedError("Gemm transA is unsupported")
            if (node.input[0] not in weights and node.input[1] in weights
                    and all(name in weights for name in node.input[2:] if name)):
                op = convert_linear_layer(node, [weights[name] for name in node.input[1:] if name])
            else:
                if any(not name for name in node.input):
                    raise NotImplementedError("Functional Gemm requires two inputs or a named bias")
                op = partial(_gemm, alpha=attrs.get("weight_multiplier", 1),
                             beta=attrs.get("bias_multiplier", 1),
                             trans_b=not attrs.get("transpose_weight", True))
        elif node.op_type == "GlobalAveragePool":
            op = GlobalAveragePool()
        elif node.op_type == "Greater":
            op = OperatorWrapper(torch.greater)
        elif node.op_type == "Identity":
            op = nn.Identity()
        elif node.op_type == "InstanceNormalization":
            op = convert_instance_norm_layer(
                node, params=[weights[name] for name in node.input if name in weights])
        elif node.op_type == "LeakyRelu":
            op = nn.LeakyReLU(**extract_attributes(node), inplace=True)
        elif node.op_type == "Less":
            op = OperatorWrapper(torch.less)
        elif node.op_type == "Log":
            op = OperatorWrapper(torch.log)
        elif node.op_type == "Loop":
            op = Loop(
                opset_version=opset_version,
                batch_dim=batch_dim,
                **extract_attributes(node),
            )
        elif node.op_type == "LSTM":
            op = convert_lstm_layer(node, weights)
        elif node.op_type == "MatMul":
            op = MatMul()
            if node.input[0] not in weights and node.input[1] in weights:
                weight = torch.from_numpy(numpy_helper.to_array(weights[node.input[1]]))
                if weight.ndim == 2:
                    op = nn.Linear(weight.shape[0], weight.shape[1], bias=False)
                    op.weight.data = weight.t()
                # check if next node Add to add bias
                if (isinstance(op, nn.Linear) and i + 1 < len(onnx_graph.node)
                        and source_uses[node.output[0]] == 1
                        and node.output[0] not in published_outputs):
                    next_node = onnx_graph.node[i + 1]
                    if next_node.op_type == "Add" and len(node.output) == 1:
                        bias = None
                        if (next_node.input[0] == node.output[0]
                                and next_node.input[1] in weights):
                            bias = torch.from_numpy(numpy_helper.to_array(weights[next_node.input[1]]))
                        elif (next_node.input[1] == node.output[0]
                                and next_node.input[0] in weights):
                            bias = torch.from_numpy(numpy_helper.to_array(weights[next_node.input[0]]))
                        if bias is not None:
                            op.bias = nn.Parameter(bias)
                            node.output.pop()
                            node.output.extend(next_node.output)
                            onnx_graph.node.pop(i + 1)  # remove next node
        elif node.op_type == "Max":
            op = OperatorWrapper(torch.max)
        elif node.op_type == "MaxPool":
            op = convert_layer(node, "MaxPool")
        elif node.op_type == "Min":
            op = OperatorWrapper(torch.min)
        elif node.op_type == "Mul":
            op = OperatorWrapper(torch.mul)
        elif node.op_type == "NonMaxSuppression":
            op = NonMaxSuppression(**extract_attributes(node))
        elif node.op_type == "Not":
            op = OperatorWrapper(torch.logical_not)
        elif node.op_type == "OneHot":
            op = OneHot(**extract_attributes(node))
        elif node.op_type == "Or":
            op = OperatorWrapper(torch.logical_or)
        elif node.op_type == "Pad":
            op = Pad(**extract_attributes(node))
        elif node.op_type == "Pow":
            op = OperatorWrapper(torch.pow)
        elif node.op_type == "PRelu":
            op = PRelu()
        elif node.op_type == "Range":
            op = Range()
        elif node.op_type == "Reciprocal":
            op = OperatorWrapper(torch.reciprocal)
        elif node.op_type == "ReduceMax":
            kwargs = dict(keepdim=True)
            kwargs.update(extract_attributes(node))
            op = partial(torch.max, **kwargs)
        elif node.op_type == "ReduceMean":
            kwargs = dict(keepdim=True)
            kwargs.update(extract_attributes(node))
            op = partial(torch.mean, **kwargs)
        elif node.op_type == "ReduceMin":
            kwargs = dict(keepdim=True)
            kwargs.update(extract_attributes(node))
            op = partial(torch.min, **kwargs)
        elif node.op_type == "ReduceProd":
            kwargs = dict(keepdim=True)
            kwargs.update(extract_attributes(node))
            op = partial(torch.prod, **kwargs)
        elif node.op_type == "ReduceSum":
            op = ReduceSum(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Relu":
            op = nn.ReLU()
        elif node.op_type == "Reshape":
            shape = list(filter(lambda x: x.name == node.input[1], onnx_graph.initializer))
            shape = np.copy(numpy_helper.to_array(shape[0])) if shape else None
            op = Reshape(enable_pruning, shape, quirks=quirks.get("Reshape"))
        elif node.op_type == "Resize":
            op = _convert_resize(node, onnx_graph, opset_version)
        elif node.op_type == "Scatter":
            op = Scatter(**extract_attributes(node))
        elif node.op_type == "ScatterElements":
            op = ScatterElements(**extract_attributes(node))
        elif node.op_type == "ScatterND":
            op = ScatterND()
        elif node.op_type == "Shape":
            op = Shape()
        elif node.op_type == "Sigmoid":
            op = nn.Sigmoid()
        elif node.op_type == "Slice":
            op = Slice(**extract_attributes(node))
        elif node.op_type == "Softmax":
            kwargs = dict(dim=1 if opset_version < 13 else -1)
            kwargs.update(extract_attributes(node))
            op = SuffixSoftmax(**kwargs) if opset_version < 13 else nn.Softmax(**kwargs)
        elif node.op_type == "Softplus":
            op = nn.Softplus(beta=1)
        elif node.op_type == "Softsign":
            op = nn.Softsign()
        elif node.op_type == "Split":
            kwargs = extract_attributes(node)
            # if the split_size_or_sections is not in node attributes,
            # the number_of_splits becomes the number of node outputs
            if "split_size_or_sections" not in kwargs:
                kwargs["number_of_splits"] = len(node.output)
            op = Split(enable_pruning, **kwargs)
        elif node.op_type == "Sqrt":
            op = OperatorWrapper(torch.sqrt)
        elif node.op_type == "Squeeze":
            op = Squeeze(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Sub":
            op = OperatorWrapper(torch.sub)
        elif node.op_type == "Tanh":
            op = OperatorWrapper(torch.tanh)
        elif node.op_type == "ThresholdedRelu":
            op = ThresholdedRelu(**extract_attributes(node))
        elif node.op_type == "Tile":
            op = Tile()
        elif node.op_type == "TopK":
            op = TopK()
        elif node.op_type == "Transpose":
            op = Transpose(**{**extract_attributes(node), **{"quirks": quirks.get("Transpose", {})}})
        elif node.op_type == "Unsqueeze":
            op = Unsqueeze(opset_version=opset_version, **extract_attributes(node))
        elif node.op_type == "Upsample":
            op = Upsample(**extract_attributes(node))
        elif node.op_type == "Where":
            op = Where()
        elif node.op_type == "Dropout":
            op = nn.Identity()
        elif node.op_type == "ArgMax":
            op = Argmax(node.attribute[0].i)
        else:
            op = getattr(torch, node.op_type.lower(), None)
            if op is None:
                raise NotImplementedError("Conversion not implemented for op_type={}.".format(node.op_type))
            else:
                print("Automatic inference of operator: {}".format(node.op_type.lower()))


        op_name = "{}_{}".format(node.op_type, node.output[0])
        op_name = re.sub(r'[^A-Za-z0-9_]', '_', op_name)
        op_id = node.output[0]
        yield op_id, op_name, op
