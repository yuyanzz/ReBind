"""Native Jittor operations shared by both encoders and the query decoder."""

import math

import jittor as jt
from jittor import nn


class Weights(jt.Module):
    """Preserve the hierarchy of the release state dict, including numbered blocks."""

    def __init__(self, state):
        children = {}
        for key, value in state.items():
            name, dot, tail = key.partition(".")
            if dot:
                children.setdefault(name, {})[tail] = value
            else:
                setattr(self, name, value if isinstance(value, jt.Var) else jt.array(value))
        for name, child in children.items():
            setattr(self, name, Weights(child))

    def __getitem__(self, i):
        return getattr(self, str(i))

    def linear(self, x):
        return nn.linear(x, self.weight, getattr(self, "bias", None))

    def conv(self, x, stride=1, padding=0):
        return nn.conv2d(x, self.weight, getattr(self, "bias", None), stride, padding)

    def ln(self, x):
        return nn.layer_norm(x, (x.shape[-1],), self.weight, self.bias)

    def gn(self, x):
        return nn.group_norm(x, 32, self.weight, self.bias)


def heads(x, n):
    b, tokens, d = x.shape
    return x.reshape(b, tokens, n, d // n).permute(0, 2, 1, 3)


def attention(q, k, v, bias=None):
    b, n, length, d = q.shape
    scores = jt.matmul(q * (1 / math.sqrt(d)), k.transpose(-1, -2))
    if bias is not None:
        scores = scores + bias
    x = jt.matmul(nn.softmax(scores, dim=-1), v)
    return x.permute(0, 2, 1, 3).reshape(b, length, n * d)


def mha(w, q, k, v, n, bias=None):
    """Multi-head attention with a packed QKV projection."""
    d = q.shape[-1]

    def project(x, i):
        span = slice(i * d, (i + 1) * d)
        return heads(nn.linear(x, w.in_proj_weight[span], w.in_proj_bias[span]), n)

    return w.out_proj.linear(attention(project(q, 0), project(k, 1), project(v, 2), bias))


def resize(x, size):
    return nn.interpolate(x, size=size, mode="bilinear", align_corners=False)
