"""Score only after checking both axes against an independent evaluation file."""
import numpy as np
from hith.evaluation import score
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("truth")
parser.add_argument("predictions")
args = parser.parse_args()
with np.load(args.truth) as truth, np.load(args.predictions) as pred:
    for key in ["keys","proteins"]:
        np.testing.assert_array_equal(truth[key],pred[key])
    shape = (len(truth["keys"]), len(truth["proteins"]))
    if truth["mask"].dtype != bool or any(a.shape != shape for a in (truth["y"], truth["mask"], pred["pred"])):
        parser.error("Expected aligned matrices and a Boolean measurement mask")
    print("protein n PCC Spearman RMSE MAE")
    for name,y,x,m in zip(truth["proteins"],truth["y"].T,pred["pred"].T,truth["mask"].T,strict=True):
        use = m & np.isfinite(y) & np.isfinite(x)
        print(name,int(use.sum()),*score(y[use].astype(float),x[use].astype(float)))
