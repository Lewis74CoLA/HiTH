"""Run with examples/paired.py output as the sole argument."""
from pathlib import Path
import numpy as np
from hith.workflow import fit, infer
from hith.fusion import GRID
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory")
args = parser.parse_args()
root=Path(args.directory)
with np.load(root/"source.npz") as t, np.load(root/"query.npz") as e:
    for arm in GRID+["RNA_ONLY","HISTOLOGY_ONLY","MLP_ONLY","SK_ONLY"]:
        bundle=fit(t,arm)
        p=infer(bundle,e)["pred"]
        assert p.shape==(48,3) and np.isfinite(p).all()
        print(arm,"pass",flush=True)
