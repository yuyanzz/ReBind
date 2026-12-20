"""Mask-conditioned evidence and scene-query alignment."""

import jittor as jt
from jittor import nn

from .layers import mha, resize


def center(x):
    return x - x.mean(-1, keepdims=True)


def log_sigmoid(x):
    return -nn.softplus(-x)


def mask_evidence(w, prior, masks, features, training):
    roi = resize(masks.detach().sigmoid(), tuple(features[4].shape[-2:]))
    log_mask = jt.maximum(roi.flatten(2), 1e-6).log()
    logits = []
    for i in (4, 8, 12):
        pool = w.pooling[i]
        project = w.projectors[i].net
        tokens = pool.proj.linear(features[i].flatten(2).transpose(1, 2))
        scores = pool.score.linear(tokens).transpose(1, 2)
        weights = nn.softmax(scores + nn.softplus(pool.gamma_raw) * log_mask, dim=-1)
        pooled = pool.norm.ln(jt.matmul(weights, tokens))
        hidden = nn.gelu(project[0].linear(pooled))
        if training:
            hidden = nn.dropout(hidden, p=0.1, is_train=True)
        logits.append(project[3].linear(hidden))
    logits = jt.stack(logits, 0)
    mix = nn.softmax(w.mixer.mixing_logits, dim=0)
    combined = ((logits - prior) * mix[:, None, None, :]).sum(0)
    return center(combined) * w.class_gain, logits, mix


def scene_alignment(w, prior, queries, features):
    def project(layer, x):
        return layer[1].ln(layer[0].linear(x.detach()))

    scene = project(w.scene_projection, features.flatten(2).transpose(1, 2))
    q = project(w.query_projection, queries)
    token = w.class_tokens.unsqueeze(0).expand(q.shape[0], 7, 256)
    token = w.scene_norm.ln(token + mha(w.scene_attention, token, scene, scene, 4))
    token = w.query_norm.ln(token + mha(w.query_attention, token, q, q, 4))
    y = w.refinement[0].linear(w.refinement_norm.ln(token))
    token = token + w.refinement[2].linear(nn.gelu(y))
    cl = w.scene_classifier
    score = cl[3].linear(nn.gelu(cl[1].linear(cl[0].ln(token)))).squeeze(-1)
    align = (
        jt.matmul(w.query_alignment.linear(q), w.class_alignment.linear(token).transpose(1, 2)) / 16
    )
    residual = center((log_sigmoid(score) - log_sigmoid(prior)).unsqueeze(1) + center(align))
    return residual, score, align + score.unsqueeze(1)


def fuse(w, base, masks, queries, features, training=False):
    mea, evidence, mix = mask_evidence(w.mask_adapter, w.class_prior, masks, features, training)
    sqa, scene, scores = scene_alignment(w.aligner, w.class_prior, queries, features[12])
    final = jt.concat([base[..., :7] + mea + sqa, base[..., 7:]], -1)
    return {
        "class_queries_logits": final,
        "masks_queries_logits": masks,
        "base_class_queries_logits": base,
        "decoder_queries": queries,
        "mask_evidence": mea,
        "alignment_residual": sqa,
        "scene_scores": scene,
        "query_scores": scores,
        "layer_logits": evidence,
        "mixing_weights": mix,
    }
