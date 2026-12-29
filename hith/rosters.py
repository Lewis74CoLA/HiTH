"""Read public assay identifiers and verify paper membership without expression data."""
import argparse
import gzip
from pathlib import Path

import h5py
import pandas as pd

from . import require
from .normalization import axis_hash
from .splits import reconstruct


def source_ids(path, fmt):
    if fmt=="h5":
        with h5py.File(path) as f:
            return list(f["matrix/barcodes"].asstr()[:])
    if fmt=="cells":
        return pd.read_csv(path,usecols=["cell_id"],dtype=str).cell_id.tolist()
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as stream:
        if fmt=="dbit":
            next(stream)
        return [line.rstrip("\r\n").split("\t",1)[0] for line in stream]


def collect(root, manifests, locations=None):
    records=[]
    for r in pd.read_table(manifests/"sources.tsv").itertuples():
        file = (Path(locations[r.section]) if locations else root/r.section.replace("::","/")/r.file)
        if not file.exists() and file.suffix==".gz":
            file=file.with_suffix("")
        if not file.exists() and file.suffix in (".tsv",".csv"):
            file=Path(str(file)+".gz")
        ids=source_ids(file,r.format)
        require(len(set(ids))==len(ids)==r.rows and axis_hash(sorted(ids))==r.source_axis_sha256,
                f"Unexpected input IDs for {r.section}")
        records.extend((r.section,i) for i in ids)
    return pd.DataFrame(records,columns=["section","id"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--locations",type=Path)
    p.add_argument("--manifests",type=Path,default=Path("manifests"))
    a=p.parse_args()
    loc=pd.read_table(a.locations).set_index("section").path.to_dict() if a.locations else None
    rows=collect(a.root,a.manifests,loc)
    rows.to_csv(a.output,sep="\t",index=False)
    print(len(rows),"raw observations across",rows.section.nunique(),"sections")
