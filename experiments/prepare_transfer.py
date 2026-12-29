"""Build disjoint transfer inputs using only the target training projection."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse

from hith import require
from hith.features import projected_held
from hith.normalization import convert, fit_compact
from hith.preprocessing import fit_features, normalize
from hith.workflow import inputs
from .routes import load, validate


def aligned(counts, genes, selected):
    def alias(name):
        return "".join(c for c in name.upper() if c.isalnum())

    index = {alias(g): j for j, g in enumerate(selected)}
    require(len(index) == len(selected) and "" not in index, "Ambiguous target HVGs")
    mapped = [(i, index[alias(g)]) for i, g in enumerate(genes) if alias(g) in index]
    n = len({j for i, j in mapped})
    require(n >= max(min(256, len(index)), .8 * len(index)), "Insufficient HVG overlap")
    a = sparse.csr_matrix((np.ones(len(mapped), "f4"), tuple(zip(*mapped))),
                          shape=(len(genes), len(index)))
    return normalize(counts, slice(None), aggregation=a).toarray()


def prepare(source, target, query):
    require(not {"y", "mask", "proteins"}.intersection(query), "Expected unlabeled query")
    for z in [source, target]:
        require("roles" not in z or np.all(z["roles"] == "train"), "Only training rows allowed")
    _, genes, sec, _, counts, images = inputs(target)
    r, h, state = fit_features(normalize(counts, slice(None)), *images, sec, target["coordinates"])
    selected = genes[state["RNA_HVG"]]
    digest = hashlib.sha256(selected.tobytes())
    for name, block in sorted(state.items()):
        digest.update(name.encode())
        digest.update(block.tobytes())
    converted = []
    for z in [source, target, query]:
        keys, axis, section, domains, raw, views = inputs(z)
        a, b = (r, h) if z is target else projected_held(aligned(raw, axis, selected), views, state)
        out = dict(keys=keys, section=section, domain=z["domain"], rna=a, image=b,
                   projection=np.asarray(digest.hexdigest()))
        if z is not query:
            out.update({k: z[k] for k in ("proteins", "y", "mask", "coordinates")})
        if z is source:
            scale = fit_compact(z["y"], z["mask"], np.ones(len(keys), bool), z["domain"],
                                keys, z["proteins"], "SOURCE_T_ONLY")
            y = convert(z["y"], section, domains, z["proteins"], scale, strict=False)
            out["mask"] = z["mask"] & np.isfinite(y)
            out["y"] = np.where(out["mask"], y, 0).astype("f4")
        converted.append(out)
    validate(*converted, "F111")
    return converted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "query", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    result = prepare(*map(load, (args.source, args.target, args.query)))
    args.output.mkdir(parents=True)
    for name, data in zip(["source", "target", "query"], result):
        np.savez_compressed(args.output / (name + ".npz"), **data)


if __name__ == "__main__":
    main()
