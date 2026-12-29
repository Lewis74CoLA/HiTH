"""Check paper schedules, axes and the CPU demo after saving and reloading."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hith.training import CONFIG
from hith.workflow import fit, infer
from hith.normalization import role_masks
from hith.comparison import METRICS
from analysis.benchmark import aggregate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("demo", type=Path)
a = parser.parse_args()
cfg = json.loads(Path("configs/paper_reproduction.json").read_text())
assert cfg["training"] == CONFIG and cfg["selection_start"] == 1 and cfg["seed"] == 23
roles = role_masks(np.arange(5))
assert roles["FULL_T"].all()
for k, v in {"OOF_A": [0, 2], "OOF_B": [0, 1], "META_FIT": [1, 2]}.items():
    np.testing.assert_array_equal(np.flatnonzero(roles[k]), v)
bundle = torch.load(a.demo/"model.pt", weights_only=False, map_location="cpu")
source = dict(np.load(a.demo/"source.npz"))
query = dict(np.load(a.demo/"query.npz"))
pred = infer(bundle, query)
assert np.isfinite(pred["pred"]).all()
with np.load(a.demo/"pred.npz") as prev:
    for name in pred:
        np.testing.assert_array_equal(pred[name], prev[name])
for operation, message in [
    (lambda: fit(dict(source, roles=np.repeat("test", len(source["keys"])))), "validation"),
    (lambda: infer(bundle, dict(query, y=source["y"])), "unlabeled"),
    (lambda: infer(bundle, dict(query, keys=source["keys"][:len(query["keys"])])), "overlaps"),
]:
    try:
        operation()
    except ValueError as exc:
        assert message in str(exc)
    else:
        raise AssertionError(message)
tasks = pd.read_table("manifests/tasks.tsv")
images = pd.read_table("manifests/image_tasks.tsv")
assert len(tasks) == 1036 and len(pd.read_table("manifests/sections.tsv")) == 63
assert len(images) == 541 and images.eval_datasets.nunique() == 4
assert images.eval_sections.str.split("|").explode().nunique() == 41
scores = pd.concat([pd.read_table("examples/"+n, float_precision="round_trip")
                    for n in ("matched_tasks.tsv", "component_tasks.tsv.gz")])
summary = aggregate(scores, tasks, images)
ref = pd.read_table("examples/panels.tsv").query("weight == 'task'")
paired = ref.merge(summary[summary.scope == "all"], on=["panel", "model"], validate="1:1")
assert len(paired) == len(ref)
for metric in METRICS:
    np.testing.assert_allclose(paired[metric+"_x"], paired[metric+"_y"], rtol=1e-9)
print("Schedule, overlap, reload, task grids and matched means passed")
