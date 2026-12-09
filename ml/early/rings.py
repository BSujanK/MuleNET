"""Early rings from alerted transfers, matched to known patterns, and a PageRank watchlist per ring."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

MIN_ACCOUNTS = 3
WATCHLIST = 10
RESTART = 0.15
ITERATIONS = 30
BATCH = 64


def _index(accounts: pd.Series) -> tuple[pd.Index, dict]:
    index = pd.Index(pd.unique(accounts))
    return index, {a: i for i, a in enumerate(index)}


def build_rings(alerts: pd.DataFrame, hubs: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Connected groups of alerted transfers with at least three non-hub accounts.

    alerts: edge_id, ts, u, v, usd, prob. Returns (rings, ring_edges); ring ids follow first alert time.
    """
    edges = alerts[~alerts["u"].isin(hubs) & ~alerts["v"].isin(hubs)].reset_index(drop=True)
    index, pos = _index(pd.concat([edges["u"], edges["v"]]))
    rows, cols = edges["u"].map(pos).to_numpy(), edges["v"].map(pos).to_numpy()
    graph = sparse.coo_matrix((np.ones(len(edges)), (rows, cols)), shape=(len(index), len(index)))
    _, label = connected_components(graph, directed=False)
    edges["component"] = label[rows]
    size = pd.Series(label).value_counts()
    edges = edges[edges["component"].map(size) >= MIN_ACCOUNTS]
    agg = edges.groupby("component").agg(first_alert_ts=("ts", "min"), last_ts=("ts", "max"),
                                         n_edges=("edge_id", "size"), usd_total=("usd", "sum"),
                                         max_prob=("prob", "max"))
    agg["n_accounts"] = agg.index.map(size)
    agg = agg.sort_values(["first_alert_ts", "last_ts"]).reset_index()
    agg["ring_id"] = np.arange(1, len(agg) + 1, dtype=np.int32)
    ring_edges = edges.merge(agg[["component", "ring_id"]], on="component")[["ring_id", "edge_id"]]
    return agg.drop(columns="component"), ring_edges.sort_values(["ring_id", "edge_id"]).reset_index(drop=True)


def match_patterns(rings: pd.DataFrame, ring_edges: pd.DataFrame, patterns: pd.DataFrame) -> pd.DataFrame:
    """Best pattern per ring by edge Jaccard overlap, as the existing ring builder does."""
    shared = ring_edges.merge(patterns[["pattern_id", "edge_id"]], on="edge_id")
    shared = shared.groupby(["ring_id", "pattern_id"]).size().rename("shared").reset_index()
    sizes = patterns.groupby("pattern_id").agg(p_edges=("edge_id", "size"), type=("type", "first"))
    shared = shared.join(sizes, on="pattern_id").merge(rings[["ring_id", "n_edges"]], on="ring_id")
    shared["overlap"] = shared["shared"] / (shared["n_edges"] + shared["p_edges"] - shared["shared"])
    best = shared.sort_values(["ring_id", "overlap", "pattern_id"], ascending=[True, False, True])
    best = best.drop_duplicates("ring_id")[["ring_id", "pattern_id", "type", "overlap"]]
    out = rings.merge(best, on="ring_id", how="left").rename(
        columns={"pattern_id": "matched_pattern_id", "type": "matched_type"})
    return out


def watchlist(rings: pd.DataFrame, ring_edges: pd.DataFrame, alerts: pd.DataFrame, transfers: pd.DataFrame,
              hubs: set[str], pattern_accounts: set[str]) -> tuple[pd.DataFrame, float, float]:
    """Accounts not yet alerted that degree-normalised personalized PageRank from each ring ranks highest.

    Dividing by degree removes plain PageRank's pull toward busy accounts.

    transfers: u, v of every transfer up to the end of the window. Returns the watchlist, its share of
    pattern accounts, and the same share among the rings' direct neighbours that are not alerted.
    """
    keep = ~transfers["u"].isin(hubs) & ~transfers["v"].isin(hubs)
    t = transfers.loc[keep, ["u", "v"]]
    index, pos = _index(pd.concat([t["u"], t["v"]]))
    r, c = t["u"].map(pos).to_numpy(), t["v"].map(pos).to_numpy()
    n = len(index)
    adj = sparse.coo_matrix((np.ones(len(t)), (r, c)), shape=(n, n)).tocsr()
    adj = (adj + adj.T).tocsr()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    walk = sparse.diags(1 / np.maximum(degree, 1)) @ adj
    walk_t = walk.T.tocsr()

    ring_accounts = ring_edges.merge(alerts[["edge_id", "u", "v"]], on="edge_id")
    members = {rid: sorted({pos[a] for a in pd.concat([g["u"], g["v"]]) if a in pos})
               for rid, g in ring_accounts.groupby("ring_id")}
    alerted = {pos[a] for a in pd.concat([alerts["u"], alerts["v"]]) if a in pos}
    blocked = np.zeros(n, dtype=bool)
    blocked[list(alerted)] = True

    out, neighbour_hits, neighbour_total = [], 0, 0
    ring_ids = rings["ring_id"].tolist()
    for start in range(0, len(ring_ids), BATCH):
        batch = ring_ids[start:start + BATCH]
        restart = np.zeros((n, len(batch)))
        for j, rid in enumerate(batch):
            restart[members[rid], j] = 1 / len(members[rid])
        x = restart.copy()
        for _ in range(ITERATIONS):
            x = RESTART * restart + (1 - RESTART) * (walk_t @ x)
        for j, rid in enumerate(batch):
            score = np.where(blocked, -1.0, x[:, j] / np.maximum(degree, 1))
            top = np.argsort(-score)[:WATCHLIST]
            top = top[score[top] > 0]
            ring_set = members[rid]
            sub = adj[top][:, ring_set]
            links = np.asarray(sub.sum(axis=1)).ravel().astype(np.int32)
            for rank, (k, link) in enumerate(zip(top, links), start=1):
                out.append((rid, rank, index[k], float(score[k]), int(link), int(index[k] in pattern_accounts)))
            near = np.unique(adj[ring_set].indices)
            near = near[~blocked[near]]
            neighbour_total += near.size
            neighbour_hits += sum(index[k] in pattern_accounts for k in near)
    frame = pd.DataFrame(out, columns=["ring_id", "rank", "acct_key", "score", "links", "in_pattern"])
    precision = float(frame["in_pattern"].mean()) if len(frame) else 0.0
    base = neighbour_hits / neighbour_total if neighbour_total else 0.0
    return frame, precision, float(base)
