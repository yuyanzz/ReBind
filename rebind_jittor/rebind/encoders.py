"""DINOv3 ViT-S/16 and Swin-S for the 512-pixel ReBind release."""

import jittor as jt
import numpy as np
from jittor import nn

from .layers import attention, heads


def rotary_grid(size):
    axis = 2 * (np.arange(size, dtype=np.float32) + 0.5) / size - 1
    pos = np.stack(np.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)
    freq = 1 / (100 ** (np.arange(16, dtype=np.float32) / 16))
    angles = (2 * np.pi * pos[..., None] * freq).reshape(size * size, 32)
    angles = np.tile(angles, (1, 2))
    return jt.array(np.cos(angles)).stop_grad(), jt.array(np.sin(angles)).stop_grad()


def dinov3(w, images):
    b = images.shape[0]
    net = w.model
    emb = net.embeddings
    x = emb.patch_embeddings.conv((images - w.mean) / w.std, stride=16)
    size = x.shape[-1]
    x = x.reshape(b, 384, -1).transpose(1, 2)
    special = jt.concat([emb.cls_token, emb.register_tokens], 1).expand(b, 5, 384)
    x = jt.concat([special, x], 1)
    cos, sin = rotary_grid(size)

    def rotate(t):
        patches = t[:, :, 5:]
        rotated = jt.concat([-patches[..., 32:], patches[..., :32]], -1)
        return jt.concat([t[:, :, :5], patches * cos + rotated * sin], 2)

    features = {}
    for i in range(12):
        block = net.model.layer[i]
        a = block.attention
        y = block.norm1.ln(x)
        q = rotate(heads(a.q_proj.linear(y), 6))
        k = rotate(heads(a.k_proj.linear(y), 6))
        v = heads(a.v_proj.linear(y), 6)
        x = x + block.layer_scale1.lambda1 * a.o_proj.linear(attention(q, k, v))
        y = block.mlp.up_proj.linear(block.norm2.ln(x))
        x = x + block.layer_scale2.lambda1 * block.mlp.down_proj.linear(nn.gelu(y))
        if (i + 1) % 4 == 0:
            features[i + 1] = x[:, 5:].transpose(1, 2).reshape(b, 384, size, size)
    return features


def windows(x):
    b, h, w, c = x.shape
    return x.reshape(b, h // 7, 7, w // 7, 7, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, 49, c)


def shift_mask(size):
    axis = np.arange(size)
    labels = (axis >= size - 7).astype(int) + (axis >= size - 3)
    regions = labels[:, None] * 3 + labels[None, :]
    rows = regions.reshape(size // 7, 7, size // 7, 7).transpose(0, 2, 1, 3).reshape(-1, 49)
    return jt.array(
        (rows[:, None, :, None] != rows[:, None, None, :]).astype("float32") * -100
    ).stop_grad()


def swin(w, images):
    b = images.shape[0]
    emb = w.swin.embeddings
    x = emb.norm.ln(emb.patch_embeddings.projection.conv(images, stride=4).permute(0, 2, 3, 1))
    coords = np.indices((7, 7)).reshape(2, -1)
    dy, dx = coords[:, :, None] - coords[:, None, :] + 6
    index = jt.array((dy * 13 + dx).astype("int32").reshape(-1)).stop_grad()
    levels = []
    for i, depth in enumerate((2, 2, 18, 2)):
        stage = w.swin.encoder.layers[i]
        _, h, _, c = x.shape
        p = (-h) % 7
        size = h + p
        n = c // 32
        mask = shift_mask(size)
        if b > 1:
            mask = mask.repeat(b, 1, 1, 1)
        for j in range(depth):
            block = stage.blocks[j]
            a = block.attention
            y = block.layernorm_before.ln(x)
            y = nn.pad(y, (0, 0, 0, p, 0, p))
            if j % 2:
                y = jt.roll(y, (-3, -3), (1, 2))
            y = windows(y)
            bias = a.relative_position_bias.relative_position_bias_table[index]
            bias = bias.reshape(49, 49, n).permute(2, 0, 1)
            if j % 2:
                bias = bias + mask
            q, k, v = [heads(proj.linear(y), n) for proj in (a.q_proj, a.k_proj, a.v_proj)]
            y = a.o_proj.linear(attention(q, k, v, bias))
            y = y.reshape(b, size // 7, size // 7, 7, 7, c).permute(0, 1, 3, 2, 4, 5)
            y = y.reshape(b, size, size, c)
            if j % 2:
                y = jt.roll(y, (3, 3), (1, 2))
            x = x + y[:, :h, :h]
            y = block.mlp.fc1.linear(block.layernorm_after.ln(x))
            x = x + block.mlp.fc2.linear(nn.gelu(y))
        y = getattr(w.hidden_states_norms, f"stage{i + 1}").ln(x)
        levels.append(y.permute(0, 3, 1, 2))
        if i < 3:
            down = stage.downsample
            x = jt.concat([x[:, r::2, s::2] for s in range(2) for r in range(2)], -1)
            x = down.reduction.linear(down.norm.ln(x))
    return levels
