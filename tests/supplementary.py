"""Cross-check transfer contrasts and the annotation-free summary pipeline."""
import json
from pathlib import Path

import numpy as np

from analysis.supplementary_tables import channels, tables
from analysis.tissue import summarize
from experiments.mouse_transfer import budget, split


def main():
    cfg = json.loads(Path("configs/supplementary_tables.json").read_text())
    joint, rna, image, spatial, transfer, tonsil, tasks = tables(cfg)
    assert tasks.iloc[-1].Total == joint.iloc[0].groups
    assert joint.eval("RNA_selections + image_selections == groups").iloc[0]
    assert rna.sections.eq(joint.iloc[1].groups).all()
    assert image.tasks.max() <= tasks.iloc[-1].Total
    assert set(spatial.model) == set(rna.model)
    stats = channels(cfg)
    for row in stats.itertuples():
        channel = tonsil[row.support_type + "_" + row.branch]
        assert (channel > 0).sum() == row.improved and len(channel) == row.channels
        if row.support_type == "three_arm":
            route = transfer[(transfer.route == row.route) & (transfer.branch == row.branch)].iloc[0]
            np.testing.assert_allclose(channel.mean(), route.delta_fine_milli, rtol=0, atol=1e-9)
            assert row.records_per_channel == route.tasks * route.seeds
    scores = summarize(Path(cfg["inputs"]))
    assert (scores.improved <= scores.records).all()
    keys = np.array([f"row-{i}" for i in range(51)])
    fit = np.arange(len(keys)) < 50
    obs = np.ones((len(keys), 2), bool)
    tr, val = split(keys, fit, obs)
    assert np.array_equal(tr | val, fit) and not (tr & val).any()
    assert np.array_equal(split(keys[::-1], fit[::-1], obs[::-1])[1][::-1], val)
    assert budget(80, 20, 40, "UEM")["M1_source_rows"] == 10
    print("Supplementary checks passed")


if __name__ == "__main__":
    main()
