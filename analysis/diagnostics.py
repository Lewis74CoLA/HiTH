"""Format the aggregate diagnostic table inputs. Check joint support separately."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("inputs", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = args.inputs
tables={k:pd.read_table(root/f"diagnostic_{k}.tsv",dtype=str,keep_default_na=False) for k in [1,2,3,"4_key",4]}
fig=pd.read_table(root/"panels.tsv").query('panel=="2c" and weight=="task"').set_index("model")
check=tables[1].query('Model=="HiTH" and Tasks=="541"').iloc[0]
for metric in ("PCC","Spearman","MAE","RMSE"):
    np.testing.assert_allclose(float(check[metric]),fig.at["F111",metric],rtol=0,atol=5e-7)
with open(args.output,"x") as f:
    for k,df in tables.items():
        f.write(f"## Diagnostic {str(k).replace('_key',' comparison key')}\n\n")
        for i,row in enumerate([df.columns.tolist(),["---"]*len(df.columns),*df.values.tolist()]):
            f.write("| "+" | ".join(row)+" |\n")
        f.write("\n")
