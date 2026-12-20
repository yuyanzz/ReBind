"""Adapter fine-tuning on fixed Mask2Former proposals."""

import jittor as jt
import numpy as np
from jittor import nn
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, softmax


def constant(x):
    return jt.array(np.asarray(x, np.float32)).stop_grad()


def match(base, masks, label, rng):
    """Shared random points for mask BCE + Dice and base classification cost."""
    labels = np.unique(label)
    labels = labels[(labels >= 1) & (labels <= 7)]
    if not len(labels):
        return np.empty(0, int), np.empty(0, int)
    grid = constant(rng.uniform(-1, 1, size=(1, 1, 12544, 2)))

    def sample(x):
        return nn.grid_sample(x, grid, align_corners=False).numpy()[0, :, 0]

    pred = sample(masks)
    truth = sample(constant((label == labels[:, None, None])[None]))
    prob = expit(pred)
    bce = np.logaddexp(0, pred).mean(1, keepdims=True) - pred @ truth.T / pred.shape[1]
    dice = 1 - (2 * (prob @ truth.T) + 1) / (prob.sum(1, keepdims=True) + truth.sum(1) + 1)
    cls = softmax(base.numpy()[0], axis=-1)[:, labels - 1]
    rows, cols = linear_sum_assignment(5 * (bce + dice) - 0.2 * cls)
    return rows, labels[cols].astype(int) - 1


def ce(logits, targets):
    return -(nn.log_softmax(logits, dim=-1) * targets).sum(-1)


def agc(base, mea, sqa, targets, teacher=None):
    """Attribute destructive conflicts, then supervise only the weaker branch."""
    with jt.no_grad():
        a, b = (mea, sqa) if teacher is None else teacher

        def score(delta):
            return ce(jt.concat([base[:, :7] + delta, base[:, 7:]], 1), targets)

        left, right, joint = score(a), score(b), score(a + b)
        best = jt.minimum(left, right)
        eps = 1.1920929e-7
        w = (
            (left - right).abs()
            / (left + right + eps)
            * jt.maximum(joint - best, 0.0)
            / (joint + best + eps)
        )
        weights = targets[:, :7] * w[:, None]
        total = weights.sum(0)
        active = (total > 0).float32().sum()
    fg = base[:, :7].detach()
    corrected = jt.where(
        (left <= right)[:, None], (fg + mea).detach() + sqa, (fg + sqa).detach() + mea
    )
    loss = ce(jt.concat([corrected, base[:, 7:].detach()], 1), targets)
    return ((loss[:, None] * weights).sum(0) / jt.maximum(total, 1e-6)).sum() / jt.maximum(
        active, 1.0
    )


def asymmetric(logits, pos, neg, balance):
    p = logits.sigmoid()
    positive = -jt.maximum(p, 1e-6).log()
    negative = -jt.maximum(1 - p, 1e-6).log() * p**4

    def weighted(x, weights):
        return (x * constant(weights)).sum(0) / constant(np.maximum(weights.sum(0), 1e-6))

    count = (pos.sum(0) > 0).astype(float) + (neg.sum(0) > 0)
    terms = 3 * balance * weighted(positive, pos) + weighted(negative, neg) / balance
    return (terms / constant(np.maximum(count, 1))).sum() / max(1, np.count_nonzero(count))


def adapter_loss(out, rows, labels, counts, rng, epoch, teacher=None):
    """One image. Mask and base decoder losses are constant for frozen proposals."""
    base = out["base_class_queries_logits"][0]
    logits = out["class_queries_logits"][0]
    q = out["query_scores"][0]
    weights = 1 / (1 - 0.999 ** np.maximum(counts, 1))
    weights = weights / weights.mean()
    bal = constant(weights.clip(0.5, 5))
    matched = np.zeros(100, bool)
    matched[rows] = True
    pos, neg = np.zeros((2, 100, 7), np.float32)
    pos[rows, labels] = 1
    hard = (q.detach().numpy() - pos * 1e4).argmax(1)
    neg[rows, hard[rows]] = 1
    if epoch >= 5:
        mass = 1 - softmax(base.numpy(), axis=-1)[:, 7]
        confidence = expit(out["masks_queries_logits"][0].numpy().max((1, 2)))
        ids = np.flatnonzero(~matched & ((mass > 0.2) | (confidence > 0.5)))
        ids = ids[np.argsort(-np.maximum(mass, confidence)[ids])[:20]]
        ids = ids[q.detach().numpy()[ids, hard[ids]] > 0.2]
        neg[ids, hard[ids]] = 0.25
    presence = pos.max(0, keepdims=True)
    loss = 0.25 * (
        asymmetric(q, pos, neg, bal) + asymmetric(out["scene_scores"], presence, 1 - presence, bal)
    )
    loss = (
        loss
        - nn.log_softmax(logits, dim=-1)[
            jt.array(np.flatnonzero(~matched).astype("int32")), 7
        ].mean()
    )
    if not len(rows):
        return loss
    idx = jt.array(rows.astype("int32"))
    target = constant(np.eye(8)[labels])
    fg = target[:, :7]
    weight = (fg * bal).sum(-1)
    rank = nn.softplus(0.5 + (q[idx] * (constant(np.eye(7)[hard[rows]]) - fg)).sum(-1))
    loss = loss + 0.25 * 0.75 * (rank * weight).sum() / weight.sum()

    def focal(x, y):
        values = ce(x, y)
        return (values * (1 - (-values).exp()) ** 2 * (fg * constant(weights)).sum(-1)).mean()

    mea, sqa = out["mask_evidence"][0, idx], out["alignment_residual"][0, idx]
    loss = loss + 0.5 * focal(base[idx, :7] + mea, fg)
    loss = loss + 0.05 * np.clip((epoch - 1) / 5, 0.0, 1.0).item() * focal(logits[idx], target)
    active = pos[rows].copy()
    evidence_weights = weights.clip(0.5, 3)
    for i, label in enumerate(labels):
        prob = np.sqrt(evidence_weights)
        prob[label] = 0
        active[i, rng.choice(7, 3, replace=False, p=prob / prob.sum())] = 1
    z = out["layer_logits"][:, 0, idx, :]
    bce = nn.softplus(z) - fg * z
    sampled = constant(active)
    ew = constant(evidence_weights)
    loss = loss + 0.5 * (
        sampled * ew * (fg * ew).sum(-1, keepdims=True) * bce * (1 - (-bce).exp()) ** 2
    ).sum() / (12 * len(rows))
    ref = nn.softmax(-bce.detach(), dim=0)
    kl = ref * (
        jt.maximum(ref, 1e-8).log() - jt.maximum(out["mixing_weights"], 1e-8).log()[:, None, :]
    )
    loss = loss + 0.1 * np.clip((epoch - 2) / 8, 0.0, 1.0).item() * (kl * sampled).sum() / (
        4 * len(rows)
    )
    if epoch > 8:
        attribution = (
            None
            if teacher is None
            else (teacher["mask_evidence"][0, idx], teacher["alignment_residual"][0, idx])
        )
        loss = loss + 0.1 * min(1.0, (epoch - 8) / 7) * agc(
            base[idx], mea, sqa, target, attribution
        )
    return loss
