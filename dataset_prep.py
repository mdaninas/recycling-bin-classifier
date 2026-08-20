"""Prepare the Kaggle garbage classification dataset for recycling classification."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split

CLASS_MAP = {
    "paper": "kertas",
    "cardboard": "kertas",
    "green-glass": "kaca",
    "brown-glass": "kaca",
    "white-glass": "kaca",
    "metal": "logam",
    "battery": "logam",
    "plastic": "plastik",
    "biological": "organik",
    "trash": "residu",
    "clothes": "residu",
    "shoes": "residu",
}

CLASS_NAMES = ["kaca", "kertas", "logam", "organik", "plastik", "residu"]

KAGGLE_DATASET = "mostafaabla/garbage-classification"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _as_path(path: str | Path) -> Path:
    return path if isinstance(path, Path) else Path(path)


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def _iter_images(root_dir: str | Path):
    root = _as_path(root_dir)
    for path in root.rglob("*"):
        if _is_image(path):
            yield path


def find_twelve_class_root(search_dir: str | Path) -> Path:
    """Locate a directory that directly contains the 12 Kaggle class folders."""
    search = _as_path(search_dir)
    expected = set(CLASS_MAP.keys())

    best_match: Path | None = None
    best_score = -1

    for candidate in [search, *search.rglob("*")]:
        if not candidate.is_dir():
            continue
        child_names = {child.name.lower() for child in candidate.iterdir() if child.is_dir()}
        score = len(expected & child_names)
        if score > best_score:
            best_score = score
            best_match = candidate
        if score == len(expected):
            return candidate

    if best_match is None or best_score == 0:
        raise FileNotFoundError(
            f"Could not find 12-class root under {search}. "
            f"Expected folders like: {', '.join(sorted(expected))}"
        )

    return best_match


def _find_complete_twelve_class_root(search_dir: str | Path) -> Path | None:
    """Return a directory containing all 12 Kaggle class folders, or None."""
    search = _as_path(search_dir)
    if not search.is_dir():
        return None

    expected = set(CLASS_MAP.keys())
    for candidate in [search, *search.rglob("*")]:
        if not candidate.is_dir():
            continue
        child_names = {child.name.lower() for child in candidate.iterdir() if child.is_dir()}
        if expected <= child_names:
            return candidate
    return None


def _locate_existing_twelve_class(*search_dirs: str | Path) -> Path | None:
    for search_dir in search_dirs:
        found = _find_complete_twelve_class_root(search_dir)
        if found is not None:
            return found
    return None


def _count_class_images(root_dir: Path, class_names: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for class_name in class_names:
        class_dir = root_dir / class_name
        if not class_dir.is_dir():
            counts[class_name] = 0
            continue
        counts[class_name] = sum(1 for path in class_dir.iterdir() if _is_image(path))
    return counts


def _six_class_ready(dest_dir: Path) -> bool:
    counts = _count_class_images(dest_dir, CLASS_NAMES)
    return all(counts[class_name] > 0 for class_name in CLASS_NAMES)


def _splits_ready(out_dir: Path) -> bool:
    for split_name in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            class_dir = out_dir / split_name / class_name
            if not class_dir.is_dir():
                return False
            if not any(_is_image(path) for path in class_dir.iterdir()):
                return False
    return True


def _count_splits(out_dir: Path) -> dict[str, dict[str, int]]:
    split_counts: dict[str, dict[str, int]] = {
        "train": {name: 0 for name in CLASS_NAMES},
        "val": {name: 0 for name in CLASS_NAMES},
        "test": {name: 0 for name in CLASS_NAMES},
    }
    for split_name in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            class_dir = out_dir / split_name / class_name
            if class_dir.is_dir():
                split_counts[split_name][class_name] = sum(
                    1 for path in class_dir.iterdir() if _is_image(path)
                )
    return split_counts


def download_dataset(dest_dir: str | Path) -> Path:
    """Download and unzip via Kaggle CLI into dest_dir. Return path containing the 12 class folders."""
    dest = _as_path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    existing = _locate_existing_twelve_class(dest, dest / "raw")
    if existing is not None:
        print(f"Skipping Kaggle download: 12-class root already exists at {existing}")
        return existing

    print(f"Downloading Kaggle dataset '{KAGGLE_DATASET}' into {dest} ...")
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        detail = stderr or stdout or f"exit code {result.returncode}"
        raise RuntimeError(f"Kaggle download failed: {detail}")

    class_root = find_twelve_class_root(dest)
    print(f"Download complete. 12-class root: {class_root}")
    return class_root


def _unique_dest_path(dest_dir: Path, source_class: str, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    prefixed = dest_dir / f"{source_class}_{stem}{suffix}"
    if not prefixed.exists():
        return prefixed

    index = 1
    while True:
        numbered = dest_dir / f"{source_class}_{stem}_{index}{suffix}"
        if not numbered.exists():
            return numbered
        index += 1


def remap_to_six_classes(src_dir: str | Path, dest_dir: str | Path) -> dict:
    """Copy/link images into dest_dir/<class>/. Return counts per 6-class. Do NOT resize images."""
    dest_root = _as_path(dest_dir)
    dest_root.mkdir(parents=True, exist_ok=True)

    if _six_class_ready(dest_root):
        counts = _count_class_images(dest_root, CLASS_NAMES)
        print(f"Skipping remap: six_class folders already populated at {dest_root}")
        print("Remap complete:", counts)
        return counts

    src_root = find_twelve_class_root(src_dir)

    for class_name in CLASS_NAMES:
        (dest_root / class_name).mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {name: 0 for name in CLASS_NAMES}

    for source_class, target_class in CLASS_MAP.items():
        source_dir = None
        for child in src_root.iterdir():
            if child.is_dir() and child.name.lower() == source_class.lower():
                source_dir = child
                break
        if source_dir is None:
            print(f"Warning: missing source folder '{source_class}' under {src_root}")
            continue

        target_dir = dest_root / target_class
        copied = 0
        for image_path in sorted(source_dir.iterdir()):
            if not _is_image(image_path):
                continue
            dest_path = _unique_dest_path(target_dir, source_class, image_path.name)
            shutil.copy2(image_path, dest_path)
            copied += 1
            counts[target_class] += 1

        print(f"  {source_class} -> {target_class}: {copied} images")

    print("Remap complete:", counts)
    return counts


def audit_resolutions(root_dir: str | Path, max_files: int | None = None) -> dict:
    """Walk images with Pillow. Return resolution statistics for native image sizes."""
    root = _as_path(root_dir)
    size_counts: Counter[tuple[int, int]] = Counter()
    total = 0

    for image_path in _iter_images(root):
        if max_files is not None and total >= max_files:
            break
        with Image.open(image_path) as img:
            size = img.size
        size_counts[size] += 1
        total += 1

    unique_sizes = sorted(size_counts.keys())
    result = {
        "total": total,
        "unique_sizes": unique_sizes,
        "size_counts": dict(size_counts),
    }
    print(f"Resolution audit: {total} images, {len(unique_sizes)} unique sizes")
    return result


def stratified_split(
    root_dir: str | Path,
    out_dir: str | Path,
    ratios=(0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict:
    """Create out_dir/{train,val,test}/<class>/ using sklearn train_test_split stratified."""
    root = _as_path(root_dir)
    out = _as_path(out_dir)

    if len(ratios) != 3:
        raise ValueError("ratios must contain exactly three values: train, val, test")
    train_ratio, val_ratio, test_ratio = ratios
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1.0, got {ratio_sum}")

    if _splits_ready(out):
        split_counts = _count_splits(out)
        print(f"Skipping stratified split: splits already exist at {out}")
        print("Split complete:", split_counts)
        return split_counts

    for split_name in ("train", "val", "test"):
        for class_name in CLASS_NAMES:
            (out / split_name / class_name).mkdir(parents=True, exist_ok=True)

    split_counts: dict[str, dict[str, int]] = {
        "train": {name: 0 for name in CLASS_NAMES},
        "val": {name: 0 for name in CLASS_NAMES},
        "test": {name: 0 for name in CLASS_NAMES},
    }

    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        if not class_dir.is_dir():
            print(f"Warning: missing class directory {class_dir}")
            continue

        images = sorted(path for path in class_dir.iterdir() if _is_image(path))
        if not images:
            print(f"Warning: no images found for class '{class_name}'")
            continue

        labels = [class_name] * len(images)
        train_files, temp_files, train_labels, temp_labels = train_test_split(
            images,
            labels,
            test_size=(1.0 - train_ratio),
            random_state=seed,
            stratify=labels,
        )

        relative_val = val_ratio / (val_ratio + test_ratio)
        val_files, test_files = train_test_split(
            temp_files,
            test_size=(1.0 - relative_val),
            random_state=seed,
            stratify=temp_labels,
        )

        for split_name, file_list in (
            ("train", train_files),
            ("val", val_files),
            ("test", test_files),
        ):
            target_dir = out / split_name / class_name
            for image_path in file_list:
                dest_path = _unique_dest_path(target_dir, class_name, image_path.name)
                shutil.copy2(image_path, dest_path)
                split_counts[split_name][class_name] += 1

        print(
            f"  {class_name}: train={len(train_files)}, "
            f"val={len(val_files)}, test={len(test_files)}"
        )

    print("Split complete:", split_counts)
    return split_counts


def prepare_all(work_dir: str | Path) -> dict:
    """Orchestrate download -> remap -> audit -> split."""
    work = _as_path(work_dir)
    raw_dir = work / "raw"
    six_class_dir = work / "six_class"
    splits_dir = work / "splits"

    print(f"Preparing dataset under {work}")
    class_root = _locate_existing_twelve_class(raw_dir, work)
    if class_root is None:
        class_root = download_dataset(raw_dir)
    else:
        print(f"Skipping Kaggle download: 12-class root already exists at {class_root}")
    remap_counts = remap_to_six_classes(class_root, six_class_dir)
    resolution_audit = audit_resolutions(six_class_dir)
    split_counts = stratified_split(six_class_dir, splits_dir)

    summary = {
        "raw_root": str(class_root),
        "six_class_dir": str(six_class_dir),
        "splits_dir": str(splits_dir),
        "remap_counts": remap_counts,
        "resolution_audit": resolution_audit,
        "split_counts": split_counts,
    }
    print("All preparation steps finished.")
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Kaggle garbage dataset.")
    parser.add_argument(
        "--work-dir",
        default="./data",
        help="Working directory for raw, six_class, and splits folders (default: ./data)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        prepare_all(args.work_dir)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
