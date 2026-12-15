"""Coverage-aware user metrics and conditional anchor diagnostics."""
from collections import Counter
import numpy as np
import pandas as pd

from .ranking import ordered


def scores(ranking, target, k):
    hits = np.fromiter((int(i in target) for i in ranking[:k]), dtype=float)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    return float(hits @ discounts[:len(hits)] / discounts[:min(k, len(target))].sum()), float(hits.sum() / len(target))


def targets(users, held, known_full, ids, served):
    index = {i: j for j, i in enumerate(ids)}
    counts, selected = Counter(), {}
    for uid in users:
        positives = {i for i, y in held[uid].items() if y == 1}
        counts["Все пользователи"] += 1
        counts["Все цели с оценкой 1"] += len(positives)
        novel = positives - known_full[uid].keys()
        counts["Цели: уже известны"] += len(positives) - len(novel)
        allowed = {index[i] for i in novel if i in index}
        counts["Цели: вне каталога среди новых"] += len(novel) - len(allowed)
        if not served[uid]["anchors"]:
            counts["Пользователи: без опоры"] += 1
            counts["Цели: у пользователей без опоры"] += len(allowed)
        elif not allowed:
            counts["Пользователи: с опорой, без допустимых целей"] += 1
        else:
            selected[uid] = allowed
    keys = ["Все пользователи", "Пользователи: без опоры", "Пользователи: с опорой, без допустимых целей",
            "Пользователи для оценки", "Все цели с оценкой 1", "Цели: уже известны",
            "Цели: вне каталога среди новых", "Цели: у пользователей без опоры", "Цели для оценки"]
    counts["Пользователи для оценки"] = len(selected)
    counts["Цели для оценки"] = sum(map(len, selected.values()))
    assert counts[keys[0]] == sum(counts[k] for k in keys[1:4])
    assert counts[keys[4]] == sum(counts[k] for k in keys[5:])
    return selected, pd.Series([counts[k] for k in keys], index=keys)


def user_metrics(served, relevant, k=10):
    rows = []
    for name in next(iter(served.values()))["rankings"]:
        values = [scores(served[u]["rankings"][name], targets_u, k) for u, targets_u in relevant.items()]
        ndcg, recall = np.mean(values, axis=0)
        rows.append((name, len(values), ndcg, recall))
    return pd.DataFrame(rows, columns=["метод", "пользователи", f"NDCG@{k}", f"Recall@{k}"]).set_index("метод")


def filter_metrics(served, relevant, pairs, audit, cat_size, m):
    independent = audit.valid & (audit.fold == 2)
    rows = []
    for stage, mask in [("До фильтра", np.ones(len(pairs), dtype=bool)), ("После фильтра", pairs.keep)]:
        key = "raw" if stage == "До фильтра" else "filtered"
        tested = independent & mask
        recall = [len(set(served[u][key]) & t) / len(t) for u, t in relevant.items()]
        rows.append((stage, int(tested.sum()), audit.label[tested].mean(), mask.sum()/cat_size,
                     np.mean([len(served[u][key]) for u in relevant]), np.mean(recall)))
    return pd.DataFrame(rows, columns=["списки", "проверочные пары", "доля связанных", "средняя длина i2i",
                                      "средний пул пользователя", f"Recall@{m}"]).set_index("списки")


def group_metrics(lists, history, held, users, anchor_limit, seed, k=10):
    stats, rows = Counter(), []
    for _, _, ix, y in lists.rated_groups(history, held, users, anchor_limit, seed):
        stats["все группы"] += 1
        if not len(ix):
            continue
        stats["есть оценки"] += 1
        if not y.any():
            continue
        items = lists.item[ix]
        truth = set(items[y == 1])
        r = scores(ordered(items, lists.rel[ix]), truth, k)[0]
        a = scores(ordered(items, lists.attr[ix]), truth, k)[0]
        rows.append((r, a, bool((y == 0).any()), len(ix)))
    groups = pd.DataFrame(rows, columns=["релевантность", "аттрактивность", "mixed", "rated"])
    res = []
    for name, frame in [("Есть положительная оценка", groups), ("Есть обе оценки", groups[groups.mixed])]:
        res.append((name, len(frame), frame.rated.mean(), frame["релевантность"].mean(), frame["аттрактивность"].mean()))
    return (pd.DataFrame(res, columns=["группы", "количество", "оценённых пар на группу",
                                       "NDCG@10 рел.", "NDCG@10 аттр."]).set_index("группы"), dict(stats))
