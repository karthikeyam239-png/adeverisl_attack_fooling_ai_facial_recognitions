import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.nn.functional as F


class NativeSFacePyTorch(nn.Module):
    def __init__(self, onnx_path: str):
        super().__init__()
        model = onnx.load(onnx_path)
        self.graph = model.graph

        for init in self.graph.initializer:
            arr = numpy_helper.to_array(init).copy()
            tensor = torch.from_numpy(arr).float()
            safe_name = f"buf_{init.name.replace('.', '_')}"
            self.register_buffer(safe_name, tensor)

    def _get(self, env: dict, name: str) -> torch.Tensor:
        if name in env:
            return env[name]
        safe_name = f"buf_{name.replace('.', '_')}"
        return getattr(self, safe_name)

    def forward(self, bgr_0_255: torch.Tensor) -> torch.Tensor:
        input_name = next(iter(self.graph.input)).name
        env = {input_name: bgr_0_255}

        for node in self.graph.node:
            op = node.op_type
            inputs = [self._get(env, inp) for inp in node.input if inp != ""]
            attrs = {a.name: a for a in node.attribute}

            if op == "Sub":
                a, b = inputs
                out = a - b
            elif op == "Mul":
                a, b = inputs
                out = a * b
            elif op == "Add":
                a, b = inputs
                out = a + b
            elif op == "Conv":
                x, w = inputs[0], inputs[1]
                b = inputs[2] if len(inputs) > 2 else None
                strides = tuple(attrs["strides"].ints) if "strides" in attrs else (1, 1)
                pads = tuple(attrs["pads"].ints) if "pads" in attrs else (0, 0, 0, 0)
                group = int(attrs["group"].i) if "group" in attrs else 1
                p_top, p_left, p_bot, p_right = pads
                if p_top != p_bot or p_left != p_right:
                    x = F.pad(x, (p_left, p_right, p_top, p_bot))
                    pad_arg = 0
                else:
                    pad_arg = (p_top, p_left)
                out = F.conv2d(x, w, bias=b, stride=strides, padding=pad_arg, groups=group)
            elif op == "BatchNormalization":
                x, scale, bias, mean, var = inputs[:5]
                eps = float(attrs["epsilon"].f) if "epsilon" in attrs else 1e-5
                out = F.batch_norm(x, mean, var, weight=scale, bias=bias, training=False, eps=eps)
            elif op == "PRelu":
                x, slope = inputs
                if slope.ndim == 3 and slope.shape[1] == 1 and slope.shape[2] == 1:
                    slope = slope.view(-1)
                out = F.prelu(x, slope)
            elif op == "Relu":
                (x,) = inputs
                out = F.relu(x)
            elif op == "GlobalAveragePool":
                (x,) = inputs
                out = F.adaptive_avg_pool2d(x, (1, 1))
            elif op == "Flatten":
                (x,) = inputs
                out = torch.flatten(x, start_dim=1)
            elif op == "Gemm":
                x, w = inputs[0], inputs[1]
                b = inputs[2] if len(inputs) > 2 else None
                transB = int(attrs["transB"].i) if "transB" in attrs else 0
                if transB == 0:
                    w = w.t()
                out = F.linear(x, w, bias=b)
            elif op == "Dropout":
                out = inputs[0]
            else:
                raise NotImplementedError(f"Unsupported ONNX op: {op}")

            out_name = next(iter(node.output))
            env[out_name] = out

        output_name = next(iter(self.graph.output)).name
        return env[output_name]
