"""Prepare a small image benchmark for an execution check with simulated targets."""
from pathlib import Path
import numpy as np
import pandas as pd

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("image")
parser.add_argument("points")
parser.add_argument("mpp")
parser.add_argument("output")
args = parser.parse_args()
image, points, mpp, output = args.image, args.points, args.mpp, args.output
rows = pd.read_table(points, dtype={"id":str}).sample(n=24, random_state=23)
np.savez(output, keys=rows.id.to_numpy(str), coordinates=rows[["x","y"]].to_numpy(float),
         paths=np.repeat(str(Path(image).resolve()),24), mpp=np.repeat(float(mpp),24),
         section=np.repeat("sample",24), domain=np.tile(["study","assay"],(24,1)),
         y=np.random.default_rng(23).random((24,2)).astype("f4"),mask=np.ones((24,2),bool),
         proteins=np.array(["p1","p2"]),roles=np.repeat(["train","validation","test"],[20,2,2]))
