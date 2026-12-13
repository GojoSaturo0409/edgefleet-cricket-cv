"""Side experiment, not part of the pipeline: can the outcome be read from written ball-by-ball commentary?

Data: AmitBhowmick01/Cricket-Ball-By-Ball-Commentary-Datasets (Apache-2.0), one table per match. Five folds, split by match. TF-IDF + logistic
regression on (a) the commentary as written, (b) the same without words that name the outcome. No video of these matches is in the project.

python commentary_text.py <all matches.csv>
"""
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline

C = ["normal", "wide", "leg_bye", "boundary_four", "boundary_six"]
NAMES = re.compile(r"(?i)\b(leg[\s-]*byes?|byes?|lbs?|extras?|wides?|wided|fours?|six(es)?|sixer|boundar(y|ies)|maximum|runs?|singles?|twos?|ropes?|fence|"
                   r"cushions?|stands?|crowd|signals?|signalled|umpires?)\b|\d+")
d = pd.read_csv(sys.argv[1], dtype=str, low_memory=False).drop_duplicates(["matchID", "inningID", "over", "shortText", "commentary"])
d = d[d.commentary.fillna("nan").str.lower().ne("nan") & (d.commentary.fillna("").str.len() > 5)]
t = lambda c: d[c].str.lower().isin(["true", "1", "1.0"])  # noqa: E731
runs = pd.to_numeric(d.batsmanRuns, errors="coerce").fillna(0)
y = np.select([t("isWide"), t("isLegBye"), runs == 4, runs == 6], [1, 2, 3, 4], 0)
keep = ~(t("isWicket") | t("isNoBall")).to_numpy()
d, y = d[keep], y[keep]
g, full = d.matchID.to_numpy(), d.commentary.to_numpy()
masked = np.array([NAMES.sub(" ", x) for x in full])
print(len(d), "balls,", len(set(g)), "matches,", dict(zip(C, np.bincount(y).tolist())))
for name, X in (("as written", full), ("outcome words removed", masked)):
    P = np.zeros((len(y), 5))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True), LogisticRegression(C=4, max_iter=120))
        P[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])
    q = P.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, q, labels=range(5), zero_division=0)
    print(f"{name}: macro-F1 {f1_score(y, q, average='macro'):.3f}", dict(zip(C, f.round(3).tolist())),
          f"leg bye precision {p[2]:.2f} recall {r[2]:.2f} AP {average_precision_score(y == 2, P[:, 2]):.3f} (chance {np.mean(y == 2):.3f})")
print("leg-bye texts that say 'leg bye':", round(float(np.mean([bool(re.search(r'(?i)leg[ -]*bye', x)) for x in full[y == 2]])), 3))
