"""Serve frozen i2i lists and learn from explicitly rated examples only."""
from itertools import islice

import numpy as np
import pandas as pd

from .data import stable_key
from .i2i import ATTR_FEATURES, booster


USER_FEATURES = ["max_rel", "mean_rel", "max_attr", "mean_attr", "votes",
                 "retrieval_sum", "retrieval_max", "rate", "log_shown", "profile_rate"]


class Lists:
    def __init__(self, pairs, catalog_size):
        self.pairs = pairs
        self.n = catalog_size
        self.item = pairs.item.to_numpy()
        self.keep = pairs.keep.to_numpy()
        self.rel = pairs.rel.to_numpy()
        self.retrieval = pairs.retrieval.to_numpy()
        self.attr = None
        self.by_anchor = [np.empty(0, dtype="i") for _ in range(catalog_size)]
        for anchor, indices in pairs.groupby("anchor", sort=False).indices.items():
            self.by_anchor[anchor] = indices.astype("i")
        self.filtered = []
        for rows in self.by_anchor:
            kept = rows[self.keep[rows]]
            self.filtered.append(kept[np.lexsort((self.item[kept], -self.rel[kept]))])

    def anchors(self, uid, history, limit, seed):
        liked = sorted(i for i, y in history.items() if y == 1)
        if len(liked) <= limit:
            return liked
        rng = np.random.default_rng(stable_key(seed, "anchors", uid))
        return rng.choice(liked, limit, replace=False).tolist()

    def rated_groups(self, history, held, users, anchor_limit, seed):
        for uid in users:
            ratings = np.full(self.n, -1, dtype="int8")
            for i, y in held[uid].items():
                if i not in history[uid]:
                    ratings[i] = y
            for anchor in self.anchors(uid, history[uid], anchor_limit, seed):
                rows = self.filtered[anchor]
                labels = ratings[self.item[rows]]
                rated = labels >= 0
                yield uid, anchor, rows[rated], labels[rated]

    def fit_attractiveness(self, history, held, anchor_limit, seed):
        counts = np.zeros((2, len(self.item)), dtype=np.int32)
        for _, _, rows, y in self.rated_groups(history, held, history.keys(), anchor_limit, seed):
            # Within one list each candidate appears once.
            counts[y, rows] += 1
        target, rows = np.nonzero(counts)
        weights = counts[target, rows]
        model = booster(seed).fit(self.pairs.iloc[rows][ATTR_FEATURES], target, sample_weight=weights)
        self.attr = model.predict_proba(self.pairs[ATTR_FEATURES])[:, 1].astype("f")
        self.pairs["attr"] = self.attr
        for anchor, rows in enumerate(self.filtered):
            self.filtered[anchor] = rows[np.lexsort((self.item[rows], -self.attr[rows]))]
        return pd.Series(counts.sum(axis=1), index=["оценка 0", "оценка 1"], name="примеры A")

    def pool_evidence(self, anchors, known, m, filtered=True):
        lists = self.filtered if filtered else self.by_anchor
        rows = np.concatenate([lists[a] for a in anchors]) if anchors else np.empty(0, dtype="i")
        seen = np.zeros(self.n, dtype=bool)
        seen[list(known)] = True
        rows = rows[~seen[self.item[rows]]]
        items, inverse, votes = np.unique(self.item[rows], return_inverse=True, return_counts=True)

        retrieval_sum = np.bincount(inverse, weights=self.retrieval[rows], minlength=len(items))
        order = np.lexsort((items, -retrieval_sum))[:m]
        return items, order, rows, inverse, votes, retrieval_sum

    def candidate_snapshot(self, history, users, m, anchor_limit, seed):
        result = {}
        for uid in users:
            known = history[uid]
            anchors = self.anchors(uid, known, anchor_limit, seed)
            pools = {"anchors": len(anchors)}
            for key, filtered in [("raw", False), ("filtered", True)]:
                items, order, *_ = self.pool_evidence(anchors, known, m, filtered)
                pools[key] = items[order]
            result[uid] = pools
        return result

    def user_pool(self, anchors, known, prior, m, filtered=True):
        items, order, rows, inverse, votes, retrieval_sum = self.pool_evidence(anchors, known, m, filtered)

        def maxima(field):
            result = np.zeros(len(items), dtype="f")
            np.maximum.at(result, inverse, field[rows])
            return result

        features = np.column_stack([
            maxima(self.rel), np.bincount(inverse, weights=self.rel[rows], minlength=len(items)) / votes,
            maxima(self.attr), np.bincount(inverse, weights=self.attr[rows], minlength=len(items)) / votes,
            votes, retrieval_sum, maxima(self.retrieval), prior["rate"][items], prior["log_shown"][items],
            np.full(len(items), sum(known.values()) / max(1, len(known)))
        ]).astype("f")
        return items[order], features[order]


def priors(frame):
    return {"rate": frame.rate.to_numpy(), "log_shown": np.log1p(frame.shown.to_numpy()),
            "popular": np.lexsort((np.arange(len(frame)), -frame.likes.to_numpy()))}


def ordered(items, scores):
    return items[np.lexsort((items, -scores))]


def fit_final(lists, prior, history, held, users, m, anchors, seed):
    xs, ys = [], []
    for uid in users:
        known = history[uid]
        anchors_u = lists.anchors(uid, known, anchors, seed)
        items, features = lists.user_pool(anchors_u, known, prior, m)
        labels = np.array([held[uid].get(i, -1) for i in items], dtype="int8")
        rated = labels >= 0
        if rated.any():
            xs.append(features[rated])
            ys.append(labels[rated])
    x, y = np.concatenate(xs), np.concatenate(ys)
    return booster(seed).fit(x, y), np.bincount(y, minlength=2)


def serve(lists, prior, history, users, ranker, m, anchor_limit, seed, k=10):
    """All methods use the same known-item mask and popularity backfill."""
    results = {}
    for uid in users:
        known = history[uid]
        anchors = lists.anchors(uid, known, anchor_limit, seed)
        raw, raw_x = lists.user_pool(anchors, known, prior, m, filtered=False)
        items, x = lists.user_pool(anchors, known, prior, m)
        popularity = list(islice((int(i) for i in prior["popular"] if i not in known), k))
        rankings = {
            "Популярность": popularity,
            "i2i · релевантность без фильтра": ordered(raw, raw_x[:, 0]),
            "i2i · релевантность": ordered(items, x[:, 0]),
            "i2i · аттрактивность": ordered(items, x[:, 2]),
            "i2i · финальный бустинг": ordered(items, ranker.predict_proba(x)[:, 1]) if len(items) else []
        }
        recs = {}
        for name, ranking in rankings.items():
            top = list(map(int, ranking[:k]))
            if len(top) < k:
                top += [i for i in popularity if i not in top][:k-len(top)]
            assert len(top) == len(set(top)) == k and not known.keys() & set(top)
            recs[name] = top
        results[uid] = {"rankings": recs, "raw": raw, "filtered": items, "anchors": len(anchors)}
    return results
