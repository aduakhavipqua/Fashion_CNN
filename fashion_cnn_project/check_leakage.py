import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Subset

from data_loader import get_dataloaders


def unwrap_dataset(dataset):
    if isinstance(dataset, Subset):
        return dataset.dataset, list(dataset.indices)
    return dataset, list(range(len(dataset)))


def to_array_and_pil(img) -> tuple[np.ndarray, Image.Image]:
    if isinstance(img, Image.Image):
        return np.asarray(img), img
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().numpy()
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr.squeeze(-1)
    else:
        arr = np.asarray(img)

    if arr.dtype != np.uint8:
        scale = 255.0 if arr.size > 0 and float(arr.max()) <= 1.0 else 1.0
        arr_u8 = np.clip(arr * scale, 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr
    return arr, Image.fromarray(arr_u8)


def compute_md5(arr: np.ndarray) -> str:
    header = f"{arr.shape}:{arr.dtype}:".encode()
    return hashlib.md5(header + arr.tobytes()).hexdigest()


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> str:
    resized = pil_img.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    arr = np.asarray(resized, dtype=np.int16)
    diff = (arr[:, 1:] > arr[:, :-1]).ravel()
    return np.packbits(diff.astype(np.uint8)).tobytes().hex()


def scan_hashes(base_ds, indices: list[int]):
    records = []
    has_transform = hasattr(base_ds, "transform")
    orig_tf = base_ds.transform if has_transform else None
    has_target_tf = hasattr(base_ds, "target_transform")
    orig_target_tf = base_ds.target_transform if has_target_tf else None

    try:
        if has_transform:
            base_ds.transform = None
        if has_target_tf:
            base_ds.target_transform = None

        for idx in indices:
            img, label = base_ds[idx]
            arr, pil_img = to_array_and_pil(img)
            records.append((idx, int(label), compute_md5(arr), compute_dhash(pil_img)))
    finally:
        if has_transform:
            base_ds.transform = orig_tf
        if has_target_tf:
            base_ds.target_transform = orig_target_tf

    md5_map = defaultdict(list)
    dhash_map = defaultdict(list)
    for idx, label, md5_hex, dhash_hex in records:
        md5_map[md5_hex].append((idx, label))
        dhash_map[dhash_hex].append((idx, label))

    return records, {"md5": md5_map, "dhash": dhash_map}


def is_same_source(train_ds, val_ds, base_train, base_val) -> bool:
    if not (isinstance(train_ds, Subset) and isinstance(val_ds, Subset)):
        return False
    if base_train is base_val:
        return True
    if hasattr(base_train, "samples") and hasattr(base_val, "samples"):
        return base_train.samples == base_val.samples
    if hasattr(base_train, "root") and hasattr(base_val, "root"):
        same_root = Path(base_train.root).resolve() == Path(base_val.root).resolve()
        same_split = getattr(base_train, "train", None) == getattr(base_val, "train", None)
        return same_root and same_split
    return False


def main() -> None:
    train_loader, val_loader, _ = get_dataloaders()
    train_ds, val_ds = train_loader.dataset, val_loader.dataset
    base_train, train_idx = unwrap_dataset(train_ds)
    base_val, val_idx = unwrap_dataset(val_ds)

    print(f"So mau -> Train: {len(train_idx)} | Val: {len(val_idx)}")

    # 1. Trung chi so (chi co y nghia khi split tu cung 1 dataset goc)
    if is_same_source(train_ds, val_ds, base_train, base_val):
        idx_overlap = set(train_idx) & set(val_idx)
        print(f"[1] Trung chi so (index): {len(idx_overlap)}")
    else:
        print("[1] Trung chi so (index): Bo qua (train va val doc tu 2 nguon rieng)")

    # 2. Trung duong dan file (neu dung ImageFolder)
    if hasattr(base_train, "samples") and hasattr(base_val, "samples"):
        train_paths = {str(Path(base_train.samples[i][0]).resolve()) for i in train_idx}
        val_paths = {str(Path(base_val.samples[i][0]).resolve()) for i in val_idx}
        path_overlap = train_paths & val_paths
        print(f"[2] Trung duong dan file: {len(path_overlap)}")
        for p in list(path_overlap)[:3]:
            print(f"    -> File trung: {p}")
    else:
        print("[2] Trung duong dan file: Bo qua (khong phai ImageFolder)")

    # 3. Trung noi dung anh goc (MD5 & dHash)
    print("Dang quet noi dung anh goc...")
    _, train_maps = scan_hashes(base_train, train_idx)
    val_records, _ = scan_hashes(base_val, val_idx)

    exact_matches, near_matches = [], []
    for v_idx, v_label, v_md5, v_dhash in val_records:
        if v_md5 in train_maps["md5"]:
            t_idx, t_label = train_maps["md5"][v_md5][0]
            exact_matches.append((v_idx, v_label, t_idx, t_label))
        elif v_dhash in train_maps["dhash"]:
            t_idx, t_label = train_maps["dhash"][v_dhash][0]
            near_matches.append((v_idx, v_label, t_idx, t_label))

    n_val = len(val_records)
    pct_md5 = (len(exact_matches) / n_val * 100) if n_val else 0.0
    pct_dhash = (len(near_matches) / n_val * 100) if n_val else 0.0
    print(f"[3] Trung tuyet doi (MD5): {len(exact_matches)} / {n_val} mau val ({pct_md5:.2f}%)")
    print(f"[4] Gan giong (khac MD5, trung dHash): {len(near_matches)} / {n_val} mau val ({pct_dhash:.2f}%)")

    for title, pairs in [("MD5", exact_matches), ("dHash", near_matches)]:
        if pairs:
            print(f"\nVi du toi da 5 cap trung {title}:")
            for v_idx, v_label, t_idx, t_label in pairs[:5]:
                print(f"    Val #{v_idx} (lop {v_label}) <-> Train #{t_idx} (lop {t_label})")

    if hasattr(base_val, "samples") and (exact_matches or near_matches):
        print("\nDuong dan 3 cap trung dau tien:")
        for v_idx, _, t_idx, _ in (exact_matches + near_matches)[:3]:
            print(f"    Val: {base_val.samples[v_idx][0]}")
            print(f"    Trn: {base_train.samples[t_idx][0]}")


if __name__ == "__main__":
    main()
