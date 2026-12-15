"""Read the two Zen CSVs, sample by train only and seal test until evaluation."""
import csv
import gzip
import hashlib
import heapq
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def stable_key(seed, namespace, key):
    value = f"{seed}/{namespace}/{key}".encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "big")


def records(directory, stem):
    directory = Path(directory)
    path = next((directory / name for name in (stem + ".gz", stem)
                 if (directory / name).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"{directory}: нужны {stem}.gz или {stem}")
    csv.field_size_limit(100_000_000)
    with path.open("rb") as raw:
        compressed = raw.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def ratings(value):
    # The CSV contains Python dicts with quoted numeric keys and integer values.
    result = json.loads(value.replace("'", '"'))
    if not set(result.values()) <= {0, 1}:
        raise ValueError("Найдена оценка вне {0, 1}")
    return result


@dataclass
class Sample:
    train: dict
    all_train_items: set
    audit: pd.DataFrame


def load_sample(directory, n_users, seed, min_history):
    heap, users, all_items, counts = [], set(), set(), Counter()
    eligible = 0
    for row in records(directory, "user_ratings"):
        uid = int(row["userId"])
        if uid in users:
            raise ValueError(f"Повторный userId {uid}")
        users.add(uid)
        train = ratings(row["trainRatings"])
        all_items.update(train)
        counts.update(train.values())
        if len(train) < min_history or 1 not in train.values():
            continue
        eligible += 1
        entry = (-stable_key(seed, "sample", uid), uid, row["trainRatings"])
        if len(heap) < n_users:
            heapq.heappush(heap, entry)
        elif entry[:2] > heap[0][:2]:
            heapq.heapreplace(heap, entry)
    selected = {uid: {int(k): v for k, v in ratings(raw).items()}
                for _, uid, raw in sorted(heap, key=lambda x: x[1])}
    selected_items = {i for train in selected.values() for i in train}
    selected_counts = Counter(y for train in selected.values() for y in train.values())
    audit = pd.DataFrame([
        ("Исходный train", len(users), len(all_items), counts[0], counts[1]),
        ("Подвыборка train", len(selected), len(selected_items), selected_counts[0], selected_counts[1])
    ], columns=["часть", "пользователи", "объекты", "оценка 0", "оценка 1"]).set_index("часть")
    audit["взаимодействия"] = audit["оценка 0"] + audit["оценка 1"]
    audit.attrs["eligible"] = eligible
    return Sample(selected, all_items, audit)


def split_train(train, seed):
    parts = ({}, {}, {})
    for uid, entries in train.items():
        items = np.array(sorted(entries), dtype=np.int64)
        rng = np.random.default_rng(stable_key(seed, "split", uid))
        rng.shuffle(items)
        for dest, chunk in zip(parts, np.split(items, [3 * len(items) // 5, 4 * len(items) // 5])):
            dest[uid] = {int(i): entries[i] for i in chunk}
    return parts


def item_catalog(history, limit):
    exposures = Counter(i for events in history.values() for i in events)
    return [i for i, _ in sorted(exposures.items(), key=lambda x: (-x[1], x[0]))[:limit]]


def read_texts(directory, ids):
    wanted = set(ids)
    texts = {}
    for row in records(directory, "item_meta"):
        i = int(row["itemId"])
        if i in wanted:
            texts[i] = (row["title"].strip(), row["content"].strip()[:4000])
    return pd.DataFrame([texts.get(i, ("", "")) for i in ids], index=ids, columns=["title", "body"])


def encode_parts(parts, ids):
    index = {i: j for j, i in enumerate(ids)}
    return tuple({u: {index[i]: y for i, y in rated.items() if i in index}
                  for u, rated in part.items()} for part in parts)


def join_known(*parts):
    return {u: {i: y for part in parts for i, y in part[u].items()} for u in parts[0]}


def open_test(directory, sample):
    """Called only after the final recommendations are frozen."""
    original_items = sample.all_train_items.copy()
    chosen_items = {i for events in sample.train.values() for i in events}
    test, n_test, chosen_n = {}, 0, 0
    for row in records(directory, "user_ratings"):
        uid = int(row["userId"])
        held = ratings(row["testRatings"])
        n_test += len(held)
        original_items.update(held)
        if uid in sample.train:
            test[uid] = {int(i): y for i, y in held.items()}
            chosen_items.update(test[uid])
            chosen_n += len(held)
    assert test.keys() == sample.train.keys()
    sizes = sample.audit[["пользователи", "взаимодействия"]].copy()
    sizes.index = ["До отбора", "После отбора"]
    sizes["объекты (train ∪ test)"] = [len(original_items), len(chosen_items)]
    sizes = sizes.rename(columns={"взаимодействия": "train"})
    sizes["test"] = [n_test, chosen_n]
    sizes["всего оценок"] = sizes["train"] + sizes["test"]
    return test, sizes
