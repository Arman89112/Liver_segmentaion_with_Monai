
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
from glob import glob
import torch
from monai.data import DataLoader, Dataset
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstD,
    Spacingd,
    Orientationd,
    ScaleIntensityRanged,
    CropForegroundd,
    Resized,
    ToTensord,
)

DEFAULT_OUT_DIR = "/kaggle/working/preprocessed_lits"

# extract file to set the index for each val and seg
def extract_id(path):
    match = re.search(r"(\d+)", os.path.basename(path))
    return int(match.group(1)) if match else None


def run_preprocessing(out_dir=DEFAULT_OUT_DIR):
    """
    Step 1: One-Time Preprocessing Script (Run on CPU)
    Saves lightweight .pt tensors (float16 vol, uint8 seg) to disk.
    """
    possible_part1 = [
        "/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation",
        "/kaggle/input/liver-tumor-segmentation",
        "./liver-tumor-segmentation",
    ]
    possible_part2 = [
        "/kaggle/input/datasets/andrewmvd/liver-tumor-segmentation-part-2",
        "/kaggle/input/liver-tumor-segmentation-part-2",
        "./liver-tumor-segmentation-part-2",
    ]

    part1 = next((p for p in possible_part1 if os.path.exists(p)), possible_part1[0])
    part2 = next((p for p in possible_part2 if os.path.exists(p)), possible_part2[0])

    os.makedirs(out_dir, exist_ok=True)

    vols = {}
    for p in glob(os.path.join(part1, "volume_pt*", "*.nii*")) + glob(
        os.path.join(part2, "volume_pt*", "*.nii*")
    ):
        cid = extract_id(p)
        if cid is not None:
            vols[cid] = p

    segs = {}
    for p in glob(os.path.join(part1, "segmentations", "*.nii*")) + glob(
        os.path.join(part2, "segmentations", "*.nii*")
    ):
        cid = extract_id(p)
        if cid is not None:
            segs[cid] = p

    common_ids = sorted(set(vols) & set(segs))
    if not common_ids:
        print(
            "WARNING: No matching volumes and segmentations found!\n"
            f"Part 1: {part1}\nPart 2: {part2}"
        )
        return

    transforms = Compose(
        [
            LoadImaged(keys=["vol", "seg"]),
            EnsureChannelFirstD(keys=["vol", "seg"]),
            Spacingd(keys=["vol", "seg"], pixdim=(1.5, 1.5, 1.0), mode=("bilinear", "nearest")),
            Orientationd(keys=["vol", "seg"], axcodes="RAS"),
            ScaleIntensityRanged(
                keys=["vol"], a_min=-200, a_max=200, b_min=0.0, b_max=1.0, clip=True
            ),
            CropForegroundd(keys=["vol", "seg"], source_key="vol"),
            Resized(
                keys=["vol", "seg"],
                spatial_size=[128, 128, 64],
                mode=("trilinear", "nearest"),
            ),
            ToTensord(keys=["vol", "seg"]),
        ]
    )

    for i, cid in enumerate(common_ids, start=1):
        out_path = os.path.join(out_dir, f"case_{cid:03d}.pt")
        if not os.path.exists(out_path):
            try:
                item = transforms({"vol": vols[cid], "seg": segs[cid]})
                torch.save(
                    {
                        "vol": item["vol"].to(torch.float16),
                        "seg": item["seg"].to(torch.uint8),
                    },
                    out_path,
                )
            except Exception as e:
                print(f"Error processing case {cid}: {e}")
        if i % 10 == 0 or i == len(common_ids):
            print(f"Preprocessed {i}/{len(common_ids)} cases", flush=True)

    print(f"Saved {len(common_ids)} preprocessed cases to {out_dir}")


class PreprocessedLiTSDataset(Dataset):
    def __init__(self, file_paths):
        self.items = []
        for p in file_paths:
            try:
                self.items.append(torch.load(p, map_location="cpu", weights_only=False))
            except Exception as e:
                print(f"Error loading {p}: {e}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        sample = self.items[idx]
        return {
            "vol": sample["vol"].float(),
            "seg": sample["seg"].float(),
        }


def _find_pts(in_dir):
    candidates = [
        in_dir,
        DEFAULT_OUT_DIR,
        "./preprocessed_lits",
        "/kaggle/input",
    ]
    for folder in candidates:
        if folder and os.path.isdir(folder):
            pts = sorted(glob(os.path.join(folder, "**", "case_*.pt"), recursive=True))
            if pts:
                return pts
    return []


def prepare(in_dir=None, cache=True):
    """
    Step 2: Instant prepare() for Your GPU Notebook
    Loads preprocessed .pt files directly into RAM.
    """
    all_pts = _find_pts(in_dir)
    if not all_pts:
        print(
            f"WARNING: No preprocessed .pt files found; preprocessing into {DEFAULT_OUT_DIR}..."
        )
        run_preprocessing(DEFAULT_OUT_DIR)
        all_pts = sorted(glob(os.path.join(DEFAULT_OUT_DIR, "case_*.pt")))

    if not all_pts:
        raise RuntimeError(f"No preprocessed .pt files available in {DEFAULT_OUT_DIR}")

    split_idx = int(len(all_pts) * 0.8)
    train_ds = PreprocessedLiTSDataset(all_pts[:split_idx])
    test_ds = PreprocessedLiTSDataset(all_pts[split_idx:])

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    return train_loader, test_loader


if __name__ == "__main__":
    run_preprocessing()
