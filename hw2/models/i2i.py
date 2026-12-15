"""Item retrieval from a graph and titles, then body-only weak supervision."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import normalize


def positive_matrix(history, n):
    rows, cols = [], []
    for user_no, events in enumerate(history.values()):
        liked = [i for i, y in events.items() if y == 1]
        rows.extend([user_no] * len(liked))
        cols.extend(liked)
    return sparse.csr_matrix((np.ones(len(rows), dtype='f'), (rows, cols)), shape=(len(history), n))


def top_positive(row, k):
    # Stable ties follow catalog order (exposure count, then original item ID).
    nz = np.flatnonzero(row > 0)
    return nz[np.argsort(-row[nz], kind="stable")[:k]]


def graph_transition(x, degree):
    # Downweight very active readers, then cosine-normalize item columns.
    basket = normalize(x, norm="l2", axis=1)
    item_vectors = normalize(basket.T.tocsr())
    indices, weights, indptr = [], [], [0]
    for start in range(0, x.shape[1], 128):
        block = (item_vectors[start:start + 128] @ item_vectors.T).toarray()
        for offset, row in enumerate(block):
            row[start + offset] = 0
            idx = top_positive(row, degree)
            indices.extend(idx)
            weights.extend(row[idx])
            indptr.append(len(indices))
    graph = sparse.csr_matrix((weights, indices, indptr), shape=(x.shape[1], x.shape[1]), dtype='f')
    return normalize(graph, norm="l1", axis=1)


def tfidf(texts, **kwargs):
    return TfidfVectorizer(dtype=np.float32, sublinear_tf=True, **kwargs).fit_transform(texts)


def build_pairs(history, meta, graph_k, title_k, degree, restart):
    n = len(meta)
    likes = positive_matrix(history, n)
    positive = np.asarray(likes.sum(axis=0)).ravel()
    shown = np.bincount([i for events in history.values() for i in events], minlength=n)
    rate = (positive + 20 * positive.sum() / shown.sum()) / (shown + 20)
    prior = pd.DataFrame({"likes": positive, "shown": shown, "rate": rate})
    graph = graph_transition(likes, degree)
    chars = tfidf(meta.title, analyzer="char_wb", ngram_range=(3, 4), min_df=2, max_features=45000)
    words = tfidf(meta.title, ngram_range=(1, 2), min_df=1, max_features=40000)
    frames = []
    for start in range(0, n, 96):
        end = min(n, start + 96)
        walk1 = graph[start:end]
        walk2 = walk1 @ graph
        walk3 = walk2 @ graph
        # Terms through length 3 of personalized PageRank. Drop length 0 (self).
        ppr = (restart * (1-restart) * (walk1 + (1-restart)*walk2 + (1-restart)**2*walk3)).toarray()
        direct = walk1.toarray()
        title = (chars[start:end] @ chars.T).toarray()
        lex = (words[start:end] @ words.T).toarray()
        for local, anchor in enumerate(range(start, end)):
            ppr[local, anchor] = title[local, anchor] = 0
            g = top_positive(ppr[local], graph_k)
            t = top_positive(title[local], title_k)
            cand = np.union1d(g, t)
            fusion = np.zeros(n, dtype="f")
            for idx in (g, t):
                fusion[idx] += 1 / (20 + np.arange(1, len(idx)+1))
            frames.append(pd.DataFrame({
                "anchor": np.full(len(cand), anchor, dtype="i"), "item": cand.astype("i"),
                "ppr": ppr[local, cand], "direct": direct[local, cand],
                "title_char": title[local, cand], "title_word": lex[local, cand],
                "retrieval": fusion[cand], "log_shown": np.log1p(shown[cand]).astype("f"),
                "rate": rate[cand].astype("f"), "anchor_rate": np.float32(rate[anchor])
            }))
    return pd.concat(frames, ignore_index=True), prior


def body_teacher(pairs, meta, seed, components):
    body = tfidf(meta.body, min_df=2, max_df=0.9, max_features=50000)
    emb = normalize(TruncatedSVD(n_components=components, random_state=seed).fit_transform(body))
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    gold = np.empty(len(a), dtype="f")
    for start in range(0, len(a), 4096):
        sl = slice(start, start + 4096)
        lexical = np.asarray(body[a[sl]].multiply(body[b[sl]]).sum(axis=1)).ravel()
        latent = np.einsum("ij,ij->i", emb[a[sl]], emb[b[sl]])
        gold[sl] = 0.5 * (lexical + np.maximum(latent, 0))
    has_text = np.asarray(body.getnnz(axis=1)) > 0
    return gold, has_text[a] & has_text[b]


REL_FEATURES = ["ppr", "direct", "title_char", "title_word", "retrieval"]
ATTR_FEATURES = REL_FEATURES + ["log_shown", "rate", "anchor_rate", "rel"]


def booster(seed, iterations=90):
    return HistGradientBoostingClassifier(max_iter=iterations, learning_rate=0.085, max_leaf_nodes=15,
                                          l2_regularization=2, early_stopping=False, random_state=seed)


def fit_relevance(pairs, meta, seed, components, quantile, min_recall):
    teacher, valid = body_teacher(pairs, meta, seed, components)
    a, b = pairs.anchor.to_numpy(), pairs.item.to_numpy()
    # An edge and its reverse must land in the same fold.
    pair_key = np.minimum(a, b).astype("int64") * len(meta) + np.maximum(a, b)
    unique, inverse = np.unique(pair_key, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(unique))
    folds = np.full(len(unique), 2, dtype="int8")
    folds[order[:int(.70 * len(unique))]] = 0
    folds[order[int(.70 * len(unique)):int(.85 * len(unique))]] = 1
    fold = folds[inverse]
    train, cal = valid & (fold == 0), valid & (fold == 1)
    label_cut = np.quantile(teacher[train], quantile)
    label = teacher >= label_cut
    model = booster(seed).fit(pairs.loc[train, REL_FEATURES], label[train])
    pairs["rel"] = model.predict_proba(pairs[REL_FEATURES])[:, 1].astype("f")
    _, recall, thresholds = precision_recall_curve(label[cal], pairs.rel[cal])
    cut = float(thresholds[recall[:-1] >= min_recall].max())
    pairs["keep"] = pairs.rel >= cut
    audit = pd.DataFrame({"teacher": teacher, "label": label, "valid": valid, "fold": fold})
    return audit, float(label_cut), cut
