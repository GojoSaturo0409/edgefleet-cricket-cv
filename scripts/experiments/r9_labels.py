"""Training list of round r9: the r7 list plus the r6_* matches (all leg byes and wides, up to 150 fours and 80 sixes, the 250 normals a finished
r7 model finds most like a leg bye and 100 others). Train matches only; val and test rows stay as they are.

python r9_labels.py <r7 model> <r7 labels.csv> <packed clips> <out.csv> <r6x.csv> [...]
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import VideoMAEForVideoClassification

from cricketcv.activity.video_model import to_tensor

run, base, packed, out, *new = map(Path, sys.argv[1:])
B = list(csv.DictReader(open(base)))
N = [r for p in new for r in csv.DictReader(open(p)) if r["match_id"].startswith("r6_")]


def clip(r) -> Path:
    return packed / f"{r['match_id']}_{int(r['delivery_id']):04d}_m0.jpg"


N = [r for r in N if clip(r).exists()]
normals = [r for r in N if r["label"] == "normal"]


class Clips(Dataset):
    def __len__(self):
        return len(normals)

    def __getitem__(self, i):
        return to_tensor(cv2.imread(str(clip(normals[i])))[:, :, ::-1].reshape(-1, 224, 224, 3).copy())


k = json.loads((run / "meta.json").read_text())["labels"].index("leg_bye")
model, P = VideoMAEForVideoClassification.from_pretrained(run).cuda().eval().half(), []
with torch.no_grad():
    for x in DataLoader(Clips(), 24, num_workers=5):
        P += torch.softmax(model(pixel_values=x.cuda().half()).logits.float(), -1)[:, k].tolist()
random.seed(0)
order = np.argsort(-np.array(P))
keep = [normals[i] for i in order[:250]] + random.sample([normals[i] for i in order[250:]], min(100, max(0, len(order) - 250)))
for label, cap in (("leg_bye", 999), ("wide", 999), ("boundary_four", 150), ("boundary_six", 80)):
    v = [r for r in N if r["label"] == label]
    random.shuffle(v)
    keep += v[:cap]
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, list(B[0]), extrasaction="ignore")
    w.writeheader()
    w.writerows(B + keep)
print("added", Counter(r["label"] for r in keep), "train", Counter(r["label"] for r in B + keep if r["split"] == "train"))
