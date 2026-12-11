import numpy as np

from cricketcv.tracking.metrics import clear_mot, identity


def box(x):
    return [x, 0, x + 10, 20]


def seq(ids_by_frame):
    return {f: (ids, np.array([box(20 * k) for k in range(len(ids))], float)) for f, ids in ids_by_frame.items()}


def test_perfect_tracking():
    gt = seq({f: [1, 2] for f in range(10)})
    pr = seq({f: [7, 8] for f in range(10)})
    m, i = clear_mot(gt, pr), identity(gt, pr)
    assert m["MOTA"] == 1.0 and m["IDSW"] == 0
    assert i["IDF1"] == 1.0


def test_id_switch_counted_once_and_idf1_drops():
    gt = seq({f: [1] for f in range(10)})
    pr = seq({f: [5 if f < 5 else 6] for f in range(10)})
    m, i = clear_mot(gt, pr), identity(gt, pr)
    assert m["IDSW"] == 1 and abs(m["MOTA"] - 0.9) < 1e-9
    assert abs(i["IDF1"] - 0.5) < 1e-9


def test_misses_and_false_positives():
    gt = seq({f: [1] for f in range(4)})
    pr = {0: ([3], np.array([box(0)], float)), 1: ([3], np.array([box(500)], float))}
    m = clear_mot(gt, pr)
    assert m["TP"] == 1 and m["FN"] == 3 and m["FP"] == 1
