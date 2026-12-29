"""Generate a paired training section and an unlabeled section in reverse gene order."""
from pathlib import Path
import numpy as np

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory")
args = parser.parse_args()
folder = Path(args.directory)
folder.mkdir(exist_ok=True,parents=True)
rng = np.random.default_rng(23)
for s,n in (("source",360),("query",48)):
    info = dict(section=np.repeat(s,n), domain=np.tile(["study","platform"],(n,1)),
                keys=np.array([f"{s}-{i}" for i in range(n)]), coordinates=rng.normal(size=(n,2)),
                counts=rng.poisson(3,(n,160)), genes=np.array([f"g{i}" for i in range(160)]),
                ctranspath=rng.normal(size=(n,144)).astype("f4"), optimus=rng.normal(size=(n,192)).astype("f4"))
    y = rng.lognormal(size=(n,3)).astype("f4")
    y[::7,2] = np.nan
    target = dict(y=y,mask=np.isfinite(y),proteins=np.array(["A","B","C"]))
    if s=="source":
        info.update(target)
    else:
        info.update(counts=info["counts"][:,::-1],genes=info["genes"][::-1])
        np.savez(folder/"truth.npz",keys=info["keys"],section=info["section"],**target)
    np.savez(folder/(s+".npz"),**info)
