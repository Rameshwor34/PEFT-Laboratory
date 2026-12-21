"""Deterministic category-stratified, group-aware routing splits."""
import hashlib
import random
from collections import defaultdict

def normalize(text):
    return " ".join(str(text).split()).casefold()

def split_rows(rows, seed=42, limit_per_label=None):
    """Keep identical normalized queries together; reject conflicting labels."""
    if limit_per_label is not None and (isinstance(limit_per_label, bool) or not isinstance(limit_per_label, int) or limit_per_label < 1):
        raise ValueError('limit_per_label must be a positive integer or null')
    groups = {}
    for row in rows:
        if row["instruction"] is None or row["category"] is None:
            raise ValueError("Null query or category")
        text = str(row["instruction"]).strip()
        label = str(row["category"]).strip().upper()
        key = normalize(text)
        if not key or not label:
            raise ValueError("Empty query or category")
        if key in groups and groups[key][0] != label:
            raise ValueError("Conflicting categories for identical query")
        groups.setdefault(key, (label, []))[1].append({"text": text, "label": label})
    if not groups:
        raise ValueError("Dataset is empty")
    by_label = defaultdict(list)
    for key, (label, examples) in groups.items():
        by_label[label].append((key, examples))
    result = {"train": [], "validation": [], "test": []}
    manifest = {}
    for label in sorted(by_label):
        items = sorted(by_label[label], key=lambda item: item[0])
        if len(items) < 3:
            raise ValueError("Each category needs at least three unique queries: " + label)
        random.Random(str(seed) + ":" + label).shuffle(items)
        n_test = max(1, round(len(items) * 0.1))
        n_val = max(1, round(len(items) * 0.1))
        if n_test + n_val >= len(items):
            raise ValueError("Too few groups for train/validation/test")
        partitions = {"test": items[:n_test], "validation": items[n_test:n_test+n_val], "train": items[n_test+n_val:]}
        for split, entries in partitions.items():
            if limit_per_label is not None:
                entries = entries[:limit_per_label]
            for key, examples in entries:
                result[split].extend(examples)
                manifest[hashlib.sha256(key.encode("utf-8")).hexdigest()] = split
    return result, manifest

def fingerprint(manifest):
    payload = "|".join(k + ":" + manifest[k] for k in sorted(manifest))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
