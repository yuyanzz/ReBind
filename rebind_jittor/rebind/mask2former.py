"""Mask2Former pixel decoder and masked query decoder."""

import jittor as jt
import numpy as np
from jittor import nn

from .layers import attention, heads, mha, resize


def geometry(size):
    coords = np.indices((size, size), dtype=np.float32).reshape(2, -1).T
    centers = (coords[:, ::-1] + 0.5) / size
    freq = 10000 ** (np.arange(64, dtype=np.float32) / 64)
    phase = ((coords + 1) / (size + 1e-6) * (2 * np.pi))[..., None] / freq
    pos = np.stack([np.sin(phase), np.cos(phase)], axis=-1).reshape(1, -1, 256)
    return jt.array(pos).stop_grad(), jt.array(centers.copy()).stop_grad()


def deformable(w, x, pos, refs, sizes):
    b, length, _ = x.shape
    q = x + pos
    v = w.value_proj.linear(x).reshape(b, length, 8, 32)
    offsets = w.sampling_offsets.linear(q).reshape(b, length, 8, 3, 4, 2)
    weights = nn.softmax(w.attention_weights.linear(q).reshape(b, length, 8, 12), dim=-1)
    weights = weights.reshape(b, length, 8, 3, 4)
    result = 0
    start = 0
    for level, size in enumerate(sizes):
        end = start + size * size
        value = v[:, start:end].permute(0, 2, 3, 1).reshape(b * 8, 32, size, size)
        grid = 2 * (refs + offsets[:, :, :, level] / size) - 1
        grid = grid.permute(0, 2, 1, 3, 4).reshape(b * 8, length, 4, 2)
        samples = nn.grid_sample(
            value, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        alpha = weights[:, :, :, level].permute(0, 2, 1, 3).reshape(b * 8, 1, length, 4)
        result = result + (samples * alpha).sum(-1)
        start = end
    result = result.reshape(b, 8, 32, length).permute(0, 3, 1, 2).reshape(b, length, 256)
    return w.output_proj.linear(result)


def feed_forward(w, x):
    return w.final_layer_norm.ln(x + w.fc2.linear(nn.relu(w.fc1.linear(x))))


def pixels(w, features):
    b = features[0].shape[0]
    sizes, inputs, positions, centers = [], [], [], []
    for i, feat in enumerate(features[:0:-1]):
        proj = w.input_projections[i]
        x = proj[1].gn(proj[0].conv(feat))
        sizes.append(x.shape[-1])
        pos, ref = geometry(sizes[-1])
        positions.append(pos)
        centers.append(ref)
        inputs.append(x.reshape(b, 256, -1).transpose(1, 2))
    x = jt.concat(inputs, 1)
    pos = jt.concat([p + w.level_embed[i] for i, p in enumerate(positions)], 1)
    refs = jt.concat(centers, 0).reshape(1, -1, 1, 1, 2)
    for i in range(6):
        layer = w.encoder.layers[i]
        delta = deformable(layer.self_attn, x, pos, refs, sizes)
        x = feed_forward(layer, layer.self_attn_layer_norm.ln(x + delta))
    levels = []
    start = 0
    for size in sizes:
        levels.append(x[:, start : start + size * size])
        start += size * size
    low = levels[-1].transpose(1, 2).reshape(b, 256, sizes[-1], sizes[-1])
    lateral = w.adapter_1[1].gn(w.adapter_1[0].conv(features[0]))
    high = lateral + resize(low, tuple(lateral.shape[-2:]))
    high = nn.relu(w.layer_1[1].gn(w.layer_1[0].conv(high, padding=1)))
    return w.mask_projection.conv(high), levels, positions, sizes


def queries(w, pixel, levels, positions, sizes):
    b, _, h, width = pixel.shape
    pos = w.queries_embedder.weight.unsqueeze(0)
    x = w.queries_features.weight.unsqueeze(0).expand(b, 100, 256)
    memory = [feat + w.level_embed.weight[i] for i, feat in enumerate(levels)]
    embed = w.decoder.mask_predictor.mask_embedder
    for i in range(10):
        # The mask head reads normalized states. ReBind classifies the raw states.
        y = w.decoder.layernorm.ln(x)
        for j in range(2):
            y = nn.relu(embed[j][0].linear(y))
        y = embed[2][0].linear(y)
        masks = jt.matmul(y, pixel.reshape(b, 256, -1)).reshape(b, 100, h, width)
        if i == 9:
            return x, masks
        level = i % 3
        size = sizes[level]
        blocked = (resize(masks, (size, size)).reshape(b, 1, 100, -1) < 0).float32()
        # Empty masks attend to the entire level.
        bias = blocked * (blocked.sum(-1, keepdims=True) < size * size).float32() * -1e9
        layer = w.decoder.layers[i]
        v = memory[level]
        y = mha(layer.cross_attn, x + pos, v + positions[level], v, 8, bias)
        x = layer.cross_attn_layer_norm.ln(x + y)
        a = layer.self_attn
        q, k = heads(a.q_proj.linear(x + pos), 8), heads(a.k_proj.linear(x + pos), 8)
        y = a.out_proj.linear(attention(q, k, heads(a.v_proj.linear(x), 8)))
        x = feed_forward(layer, layer.self_attn_layer_norm.ln(x + y))
