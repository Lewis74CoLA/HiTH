"""Train one spatial domain. Fit each target transform on its own roster."""
import numpy as np
from . import require
from .features import split
from .normalization import fit_compact, convert, role_masks
from .training import fit_mlp, fit_sk, fit_head, experts, heads


def train(rna, image, y, mask, section, coordinates, proteins, keys, domains, seed: int = 23, audit=None, *, arm: str = "F111", mlp_fitter=None) -> dict:
    """Fit a single training domain. The default is the published HiTH head."""
    from .fusion import GRID
    require(arm in GRID + ["RNA_ONLY","HISTOLOGY_ONLY","MLP_ONLY","SK_ONLY"], "Unknown head")
    require(y.shape == mask.shape == (len(keys), len(proteins)), "Invalid target axes")
    require(len(rna)==len(image)==len(section)==len(keys) and coordinates.shape==(len(keys),2), "Invalid training axes")
    require(len(set(proteins))==len(proteins) and np.isfinite(rna).all() and np.isfinite(image).all(), "Duplicate panel or nonfinite features")
    require(len(set(keys)) == len(y) and mask.dtype == bool and np.isfinite(y[mask]).all(), 'Invalid roster or targets')
    role, _ = split(section, coordinates)
    groups = np.array([domains[s] for s in section], str)
    rosters = role_masks(role)
    states = {k: fit_compact(y, mask, use, groups, keys, proteins, k) for k, use in rosters.items()}
    q = np.flatnonzero(role >= 1)
    sec, z = section[q], role[q]
    raw = {}
    for name in ('OOF_A', 'OOF_B', 'FULL_T'):
        fit = rosters[name]
        m = mask & fit[:, None]
        target = convert(y, section, domains, proteins, states[name], strict=False)
        require(np.isfinite(target[m]).all(), 'Unsupported measured target')
        target = np.where(m, target, 0).astype('f4')
        weights, outputs = {}, []
        for x, label in ((rna, 'RNA'), (image, 'Histology')):
            pair = []
            for method, prefix in ((fit_mlp, 'MLP_'), (fit_sk, 'SK_')):
                if method is fit_mlp and mlp_fitter is not None:
                    pred, weights[prefix+label] = mlp_fitter(label, x, target, m, fit, seed)[:2]
                else:
                    pred, weights[prefix+label] = method(x, target, m, fit, seed)[:2]
                pair.append(pred)
            outputs.append(np.stack(pair, axis=-1))
        if name != 'FULL_T':
            use = z != (2 if name == 'OOF_A' else 1)
            raw[name] = np.zeros((len(q), len(proteins), 2, 2), 'f4')
            raw[name][use] = convert(np.stack(outputs, axis=-1)[q[use]], sec[use], domains,
                                      proteins, states[name], reverse=True)
    native = (raw['OOF_A'].astype('f8') + raw['OOF_B']) * .5
    for i, name in enumerate(['OOF_A', 'OOF_B'], 1):
        native[z == i] = raw[name][z == i]
    meta = states['META_FIT']
    x = convert(native, sec, domains, proteins, meta)
    if audit:
        audit(states, x, q)
    target = convert(y[q], sec, domains, proteins, meta, strict=False)
    m = mask[q] & (z != 4)[:, None]
    require(np.isfinite(target[m]).all(), 'Invalid fusion targets')
    roles = np.where(z <= 2, 1, np.where(z == 3, 2, 3))
    inputs = (arm, np.where(m, target, 0).astype('f4'), m, rna[q], image[q], x,
              roles, sec, coordinates[q], proteins, seed)
    if arm in GRID:
        _, head, trace, diag, _ = fit_head(*inputs)
    else:
        from .reduced import train as reduced_train
        head, trace, diag = reduced_train(*inputs)
    head["arm"] = arm
    return dict(panel=proteins, weights=weights, head=head, meta=meta, full=states['FULL_T'],
                diagnostics=diag, trace=trace)


def predict(model, rna, image, section, domain):
    """Predict one section on the original scale using features and metadata only."""
    from .fusion import GRID
    arm = model['head'].get('arm', 'F111')
    require(len(rna)==len(image) and len(domain)==2, "Invalid query axes")
    panel = model['panel']
    sec = np.repeat(section, len(rna))
    args = (sec, {section: domain}, panel)
    values = experts(rna, image, model['weights'], len(panel))
    native = convert(values, *args, model['full'], reverse=True, strict=False)
    x = convert(native, *args, model['meta'], strict=False)
    ok = np.isfinite(x).all(axis=(1, 2, 3))
    result = np.full((len(sec), len(panel)), np.nan, 'f4')
    if ok.any():
        if arm in GRID:
            fused = heads(rna[ok], image[ok], x[ok], model['head'], section, panel)
        else:
            from .reduced import infer
            fused, _ = infer(arm, rna[ok], image[ok], x[ok], section, panel, model['head'])
        result[ok] = convert(fused, sec[ok], args[1], panel, model['meta'], reverse=True, strict=False)
    return result
