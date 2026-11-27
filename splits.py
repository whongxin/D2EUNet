from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from data import ISIC2018Dataset, list_ids


SEED = 41
RATIOS = (0.7, 0.15, 0.15)

SPLIT_PROTOCOL = {"ddti": "random", "gcps": "random", "isic2018": "official"}

def split_ids(
    ids: Sequence[str],
    seed: int = SEED,
    ratios: Tuple[float, float, float] = RATIOS,
) -> Tuple[List[str], List[str], List[str]]:
    ids = sorted(ids)
    rng = np.random.RandomState(seed)
    rng.shuffle(ids)
    n_total = len(ids)
    n_train = int(n_total * ratios[0])
    n_val = int(n_total * ratios[1])
    return (
        list(ids[:n_train]),
        list(ids[n_train:n_train + n_val]),
        list(ids[n_train + n_val:]),
    )

def _read_txt(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as handle:
        return [os.path.splitext(line.strip())[0] for line in handle if line.strip()]

def _isic_official(data_root: str) -> Optional[Dict[str, List[str]]]:
    list_names = {
        "train": "ISIC2018_Task1-2_Training_Input.txt",
        "val": "ISIC2018_Task1-2_Validation_Input.txt",
        "test": "ISIC2018_Task1-2_Test_Input.txt",
    }
    for lists_dir in (data_root, os.path.join(data_root, "lists")):
        paths = {k: os.path.join(lists_dir, v) for k, v in list_names.items()}
        if all(os.path.exists(p) for p in paths.values()):
            return {k: _read_txt(p) for k, p in paths.items()}

    resolved = {}
    for split in ISIC2018Dataset.OFFICIAL:
        directory = ISIC2018Dataset.dirs(data_root, split)[0]
        if not os.path.isdir(directory):
            return None
        resolved[split] = sorted(
            os.path.splitext(name)[0] for name in os.listdir(directory)
            if os.path.splitext(name)[1] in ISIC2018Dataset.IMAGE_SUFFIXES
        )
    return resolved

def save_splits(splits: Dict[str, Sequence[str]], path: str) -> None:
    payload = {k: sorted(v) for k, v in splits.items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

def load_splits(path: str) -> Dict[str, List[str]]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"split file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    missing = {"train", "val", "test"} - set(payload)
    if missing:
        raise ValueError(f"split file {path} is missing keys: {sorted(missing)}")
    return {k: list(payload[k]) for k in ("train", "val", "test")}

def _validate(splits: Dict[str, List[str]], dataset: str) -> None:
    for key in ("train", "val", "test"):
        if not splits[key]:
            raise ValueError(f"{dataset}: split '{key}' is empty")
    as_sets = {k: set(v) for k, v in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = as_sets[a] & as_sets[b]
        if overlap:
            raise ValueError(
                f"{dataset}: {a} and {b} overlap on {len(overlap)} ids, e.g. {sorted(overlap)[:3]}"
            )

def resolve_split(
    dataset: str,
    data_root: str,
    seed: int = SEED,
    split_file: Optional[str] = None,
    cache_dir: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, List[str]]:
    if dataset not in SPLIT_PROTOCOL:
        raise ValueError(f"unknown dataset '{dataset}', expected one of {sorted(SPLIT_PROTOCOL)}")

    cache_dir = cache_dir or os.path.join(os.getcwd(), "splits")
    cache_path = os.path.join(cache_dir, f"{dataset}_seed{seed}.json")
    protocol = SPLIT_PROTOCOL[dataset]

    source: str
    splits: Optional[Dict[str, List[str]]] = None
    if split_file:
        splits = load_splits(split_file)
        source = f"file:{split_file}"
    elif protocol == "official":
        official = _isic_official(data_root)
        if official is None:
            raise FileNotFoundError(
                "ISIC-2018: the official split was not found. Provide the challenge "
                "'ISIC2018_Task1-2_*_Input.txt' lists (in data_root or data_root/lists), "
                "the three official folders, or pass --split-file. See README.md."
            )
        splits = official
        source = "official"
    else:
        if os.path.exists(cache_path):
            cached = load_splits(cache_path)
            available = set(list_ids(dataset, data_root))
            cached_ids = set().union(*(set(v) for v in cached.values()))
            if cached_ids <= available:
                splits = cached
                source = f"cache:{cache_path}"
            else:
                print(f"[splits] cache {cache_path} does not match {data_root} "
                      f"({len(cached_ids - available)} ids missing); regenerating")
        if splits is None:
            ids = list_ids(dataset, data_root)
            if not ids:
                raise FileNotFoundError(
                    f"no images found for '{dataset}' under {data_root}; see README.md"
                )
            train, val, test = split_ids(ids, seed=seed)
            splits = {"train": train, "val": val, "test": test}
            save_splits(splits, cache_path)
            source = f"generated(seed={seed}), saved to {cache_path}"

    _validate(splits, dataset)

    if verbose:
        counts = tuple(len(splits[k]) for k in ("train", "val", "test"))
        print(f"[splits] {dataset}: train/val/test = {counts[0]}/{counts[1]}/{counts[2]} "
              f"(source: {source})")
    return splits

def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the D2EUNet dataset splits.")
    parser.add_argument("--dataset", choices=sorted(SPLIT_PROTOCOL), required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--split-file", default=None, help="use an explicit JSON split")
    parser.add_argument("--out", default=None, help="write the resolved split JSON here")
    args = parser.parse_args()

    splits = resolve_split(
        args.dataset,
        data_root=args.data_root,
        seed=args.seed,
        split_file=args.split_file,
    )
    if args.out:
        save_splits(splits, args.out)
        print(f"written to {args.out}")

if __name__ == "__main__":
    main()
