"""Aggregate aligned native-scale scores without pooling folds or donors."""
import argparse
from hith.comparison import summarize
import numpy as np
import pandas as pd

METRICS=['PCC','Spearman','RMSE','MAE']

def aggregate(data, models, weight='unit', common=True):
    keys=['unit','section','protein'] + (['dataset'] if 'dataset' in data else [])
    x=data[data.model.isin(models)].copy()
    if x.duplicated(keys+['model']).any() or x[keys+['support_hash']].isna().any().any():
        raise ValueError('Missing or ambiguous support')
    x['finite']=np.isfinite(x[METRICS]).all(axis=1)
    block=x.groupby(keys)
    keep=(block.model.transform('size')==len(set(models))) & (block.support_hash.transform('nunique')==1)
    keep &= block.cells.transform('nunique').eq(1) & x.cells.gt(0)
    if common:
        keep &= block.finite.transform('all')
    x=x[keep]
    if x.empty:
        raise ValueError('No common support')
    result = summarize(x, weight)
    return result[METRICS], result.drop(columns=METRICS)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('table')
    parser.add_argument('models',nargs='+')
    parser.add_argument('--weight',choices=['unit','section','donor'],default='unit')
    parser.add_argument('--per-metric',action='store_true')
    a=parser.parse_args()
    for result in aggregate(pd.read_table(a.table),a.models,a.weight,not a.per_metric):
        print(result.to_csv(sep='\t'))
