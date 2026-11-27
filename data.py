import os

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


DATASETS = ("ddti", "isic2018", "gcps")


def _find(directory, stem, suffixes):
    for suffix in suffixes:
        path = os.path.join(directory, stem + suffix)
        if os.path.exists(path):
            return path
    return None


def _list(directory, suffixes):
    if not os.path.isdir(directory):
        return []
    return sorted(
        os.path.splitext(name)[0] for name in os.listdir(directory)
        if os.path.splitext(name)[1] in suffixes
    )


def _read(image_path, mask_path, transform, image_id):
    image = np.array(Image.open(image_path).convert("RGB"))
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"could not read mask: {mask_path}")
    mask = (mask > 127).astype(np.float32)
    if transform is not None:
        augmented = transform(image=image, mask=mask)
        image = augmented["image"]
        mask = augmented["mask"]
    image = image.transpose(2, 0, 1) if image.ndim == 3 else np.expand_dims(image, 0)
    mask = np.expand_dims(mask, 0)
    return {
        "image": torch.from_numpy(np.ascontiguousarray(image)).float(),
        "label": torch.from_numpy(np.ascontiguousarray(mask)).float(),
        "patient": image_id,
    }


class SegDataset(Dataset):
    def __init__(self, image_dir, mask_dir, ids, transform=None,
                 image_suffixes=(".PNG", ".png"), mask_suffixes=(".PNG", ".png"),
                 mask_tag=""):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.image_suffixes = image_suffixes
        self.mask_suffixes = mask_suffixes
        self.mask_tag = mask_tag
        self.ids = [
            key for key in ids
            if _find(image_dir, key, image_suffixes)
            and _find(mask_dir, key + mask_tag, mask_suffixes)
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        key = self.ids[index]
        return _read(
            _find(self.image_dir, key, self.image_suffixes),
            _find(self.mask_dir, key + self.mask_tag, self.mask_suffixes),
            self.transform,
            key,
        )


class DDTIDataset(SegDataset):
    def __init__(self, root, ids, transform=None):
        super().__init__(
            os.path.join(root, "p_image"),
            os.path.join(root, "p_mask"),
            ids, transform,
            image_suffixes=(".PNG", ".png"),
            mask_suffixes=(".PNG", ".png"),
        )


class GCPSDataset(SegDataset):
    def __init__(self, root, ids, transform=None):
        super().__init__(
            os.path.join(root, "images"),
            os.path.join(root, "masks"),
            ids, transform,
            image_suffixes=(".png",),
            mask_suffixes=(".png",),
        )


class ISIC2018Dataset(SegDataset):
    OFFICIAL = {
        "train": ("ISIC2018_Task1-2_Training_Input", "ISIC2018_Task1_Training_GroundTruth"),
        "val": ("ISIC2018_Task1-2_Validation_Input", "ISIC2018_Task1_Validation_GroundTruth"),
        "test": ("ISIC2018_Task1-2_Test_Input", "ISIC2018_Task1_Test_GroundTruth"),
    }
    MASK_ALIASES = (("ISIC2018_Task1_", "ISIC2018_Task1-2_"),)
    IMAGE_SUFFIXES = (".jpg", ".JPG", ".png", ".PNG")

    def __init__(self, root, split, ids, transform=None):
        image_dir, mask_dir = self.dirs(root, split)
        super().__init__(
            image_dir, mask_dir, ids, transform,
            image_suffixes=self.IMAGE_SUFFIXES,
            mask_suffixes=(".png", ".PNG"),
            mask_tag="_segmentation",
        )

    @classmethod
    def dirs(cls, root, split):
        image_rel, mask_rel = cls.OFFICIAL[split]
        image_dir = os.path.join(root, image_rel)
        mask_dir = os.path.join(root, mask_rel)
        if not os.path.isdir(mask_dir):
            for old, new in cls.MASK_ALIASES:
                alt = os.path.join(root, mask_rel.replace(old, new))
                if os.path.isdir(alt):
                    mask_dir = alt
                    break
        if not os.path.isdir(image_dir):
            image_dir = os.path.join(root, "images", split)
        if not os.path.isdir(mask_dir):
            mask_dir = os.path.join(root, "masks", split)
        return image_dir, mask_dir


def list_ids(dataset, root):
    if dataset == "ddti":
        return _list(os.path.join(root, "p_image"), (".PNG", ".png"))
    if dataset == "gcps":
        return _list(os.path.join(root, "images"), (".png",))
    if dataset == "isic2018":
        found = set()
        for split in ISIC2018Dataset.OFFICIAL:
            found.update(_list(ISIC2018Dataset.dirs(root, split)[0], ISIC2018Dataset.IMAGE_SUFFIXES))
        return sorted(found)
    raise ValueError(f"unknown dataset '{dataset}', expected one of {DATASETS}")


def make_transform(img_size, train):
    import albumentations as A
    from albumentations import Compose

    ops = []
    if train:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Rotate(limit=15, p=0.5),
        ]
    ops += [
        A.Resize(img_size, img_size),
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255),
    ]
    return Compose(ops)


def build_dataset(dataset, root, split, img_size=256, seed=41, split_file=None,
                  cache_dir=None, strict=False):
    from splits import resolve_split

    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset '{dataset}', expected one of {DATASETS}")

    splits = resolve_split(dataset, root, seed=seed, split_file=split_file,
                           cache_dir=cache_dir, verbose=False)
    ids = splits[split]
    transform = make_transform(img_size, train=(split == "train"))

    if dataset == "ddti":
        built = DDTIDataset(root, ids, transform)
    elif dataset == "gcps":
        built = GCPSDataset(root, ids, transform)
    else:
        built = ISIC2018Dataset(root, split, ids, transform)

    if strict and len(built.ids) != len(ids):
        raise FileNotFoundError(
            f"{len(ids) - len(built.ids)} samples of split '{split}' are missing "
            f"an image or a mask under {root}"
        )
    return built
