"""CLEAR-MOT (MOTA, ID switches) and identity metrics (IDF1/IDP/IDR), from their standard definitions.

Bernardin & Stiefelhagen 2008 (CLEAR MOT) and Ristani et al. 2016 (IDF1). Boxes are xyxy; a GT/pred pair can
match when IoU >= thr. Inputs: dict frame -> (ids[N], xyxy[N,4]).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def clear_mot(gt: dict, pred: dict, thr: float = 0.5) -> dict:
    frames = sorted(set(gt) | set(pred))
    last_match: dict = {}  # gt id -> pred id of its most recent match
    n_gt = fp = fn = idsw = tp = 0
    iou_sum = 0.0
    for f in frames:
        gi, gb = gt.get(f, ([], np.zeros((0, 4))))
        pi, pb = pred.get(f, ([], np.zeros((0, 4))))
        gi, pi = list(gi), list(pi)
        n_gt += len(gi)
        iou = iou_matrix(gb, pb)
        matched = {}
        # keep previous correspondences when still valid (CLEAR-MOT), then Hungarian on the rest
        for g_k, g in enumerate(gi):
            p = last_match.get(g)
            if p in pi:
                p_k = pi.index(p)
                if iou[g_k, p_k] >= thr and p_k not in matched.values():
                    matched[g_k] = p_k
        rest_g = [k for k in range(len(gi)) if k not in matched]
        rest_p = [k for k in range(len(pi)) if k not in matched.values()]
        if rest_g and rest_p:
            sub = iou[np.ix_(rest_g, rest_p)]
            r, c = linear_sum_assignment(-sub)
            for a, b in zip(r, c):
                if sub[a, b] >= thr:
                    matched[rest_g[a]] = rest_p[b]
        for g_k, p_k in matched.items():
            g, p = gi[g_k], pi[p_k]
            if g in last_match and last_match[g] != p:
                idsw += 1
            last_match[g] = p
            iou_sum += iou[g_k, p_k]
        tp += len(matched)
        fn += len(gi) - len(matched)
        fp += len(pi) - len(matched)
    return {"MOTA": 1 - (fn + fp + idsw) / max(n_gt, 1), "MOTP_iou": iou_sum / max(tp, 1), "IDSW": idsw,
            "FP": fp, "FN": fn, "TP": tp, "GT": n_gt}


def identity(gt: dict, pred: dict, thr: float = 0.5) -> dict:
    """Global one-to-one GT-track <-> pred-track assignment maximising matched detections (IDTP)."""
    frames = sorted(set(gt) | set(pred))
    g_len, p_len, overlap = defaultdict(int), defaultdict(int), defaultdict(int)
    for f in frames:
        gi, gb = gt.get(f, ([], np.zeros((0, 4))))
        pi, pb = pred.get(f, ([], np.zeros((0, 4))))
        for g in gi:
            g_len[g] += 1
        for p in pi:
            p_len[p] += 1
        iou = iou_matrix(gb, pb)
        for a, b in zip(*np.nonzero(iou >= thr)):
            overlap[(list(gi)[a], list(pi)[b])] += 1
    G, P = sorted(g_len), sorted(p_len)
    if not G or not P:
        return {"IDF1": 0.0, "IDP": 0.0, "IDR": 0.0, "IDTP": 0}
    M = np.zeros((len(G), len(P)))
    gidx, pidx = {g: k for k, g in enumerate(G)}, {p: k for k, p in enumerate(P)}
    for (g, p), n in overlap.items():
        M[gidx[g], pidx[p]] = n
    r, c = linear_sum_assignment(-M)
    idtp = float(M[r, c].sum())
    tot_g, tot_p = sum(g_len.values()), sum(p_len.values())
    idp, idr = idtp / max(tot_p, 1), idtp / max(tot_g, 1)
    return {"IDF1": 2 * idtp / max(tot_g + tot_p, 1), "IDP": idp, "IDR": idr, "IDTP": int(idtp)}
