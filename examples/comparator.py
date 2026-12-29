"""Generate a synthetic comparator input with explicit outer roles."""
import numpy as np
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output")
args = parser.parse_args()
rng = np.random.default_rng(23)
n, g, p = 224, 520, 6
np.savez(args.output, counts=rng.poisson(rng.uniform(.1,5,g), (n,g)), genes=np.arange(g).astype(str),
         y=rng.random((n,p)).astype("f4"), mask=np.ones((n,p),bool), proteins=np.arange(p).astype(str),
         coordinates=rng.random((n,2)), keys=np.arange(n).astype(str), section=np.repeat("tissue",n),
         domain=np.tile(["study","assay"],(n,1)), roles=np.repeat(["train","validation","test"],[160,32,32]))
