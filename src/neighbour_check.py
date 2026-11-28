"""How close is each evaluation note to its nearest training note? (draft feedback)

If several images of one forged specimen sit in consecutive rows, a random draw can put
a near-copy ("sibling") of an evaluation note into the training set, and 1-NN would
win by memorising it. For the same draws as the learning curves (random and grouped),
this script records, for every evaluation note, the Euclidean distance (in features
standardised on the training notes) to its nearest training note, whether that
neighbour is a sibling (same 8-row run of class 1), and the 1-NN error.

It also measures, on all development notes, how close class-1 siblings are to each
other compared with the nearest note outside their run.

Development data only. Run:  .venv/bin/python src/neighbour_check.py
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from common import FEATURES, RESULTS, TARGET, load_dev, pseudo_specimen_groups
from learning_curves import N_DRAWS, grouped_split, random_split

SIZES = [20, 50, 100, 200, 400, 800]


def one(X, y, groups, kind, n, draw):
    if kind == "random":
        tr, ev, _ = random_split(y, n, draw)
    else:
        tr, ev, _ = grouped_split(y, groups, n, draw)
    sc = StandardScaler().fit(X[tr])
    nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(X[tr]))
    d, j = nn.kneighbors(sc.transform(X[ev]))
    d, nb = d[:, 0], tr[j[:, 0]]
    c1 = y[ev] == 1
    return {"kind": kind, "n_train": n, "draw": draw,
            "median_dist_forged": float(np.median(d[c1])),
            "median_dist_genuine": float(np.median(d[~c1])),
            "share_forged_nn_is_sibling": float((groups[nb][c1] == groups[ev][c1]).mean()),
            "knn1_error": float((y[nb] != y[ev]).mean())}


def sibling_reference(X, y, groups):
    """On all development notes: for each forged note, distance to the nearest other
    note in its own run vs. the nearest forged note outside its run."""
    Z = StandardScaler().fit_transform(X)
    idx = np.flatnonzero(y == 1)
    D = np.linalg.norm(Z[idx, None, :] - Z[None, idx, :], axis=2)
    np.fill_diagonal(D, np.inf)
    same = groups[idx][:, None] == groups[idx][None, :]
    inside = np.where(same, D, np.inf).min(axis=1)
    outside = np.where(~same, D, np.inf).min(axis=1)
    return {"median_nearest_sibling": float(np.median(inside[np.isfinite(inside)])),
            "median_nearest_non_sibling_forged": float(np.median(outside)),
            "share_nearest_forged_is_sibling": float((inside < outside).mean())}


def main():
    dev = load_dev()
    X, y = dev[FEATURES].values, dev[TARGET].values
    groups = pseudo_specimen_groups(dev, block=8)
    jobs = [(k, n, d) for k in ("random", "grouped") for n in SIZES for d in range(N_DRAWS)]
    rows = Parallel(n_jobs=-1)(delayed(one)(X, y, groups, *job) for job in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "neighbour_check_draws.csv", index=False)
    g = df.groupby(["kind", "n_train"])
    s = g.mean(numeric_only=True).drop(columns="draw")
    s = s.join(g.std(numeric_only=True).drop(columns="draw").div(np.sqrt(N_DRAWS)), rsuffix="_se")
    s.reset_index().to_csv(RESULTS / "neighbour_check_summary.csv", index=False)
    ref = sibling_reference(X, y, groups)
    (RESULTS / "sibling_reference.json").write_text(json.dumps(ref, indent=2))
    with pd.option_context("display.width", 200):
        print(s.round(4).to_string())
    print(json.dumps(ref, indent=2))


if __name__ == "__main__":
    main()
