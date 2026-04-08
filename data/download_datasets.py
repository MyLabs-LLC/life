#!/usr/bin/env python3
"""
CLADE Dataset Downloader
Downloads astronomical image datasets for CNN training.

Usage:
    python download_datasets.py --dataset galaxy10       # 2.5 GB - quick start
    python download_datasets.py --dataset galaxy-zoo     # 4 GB - requires Kaggle API key
    python download_datasets.py --dataset galaxiesml     # 116 GB - full scale
    python download_datasets.py --dataset all            # Download all datasets
"""

import argparse
import hashlib
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).parent / "raw"


def progress_hook(block_num, block_size, total_size):
    """Display download progress."""
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100, downloaded * 100 / total_size)
        mb_downloaded = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  {percent:5.1f}% [{mb_downloaded:.1f} / {mb_total:.1f} MB]")
    else:
        mb_downloaded = downloaded / (1024 * 1024)
        sys.stdout.write(f"\r  {mb_downloaded:.1f} MB downloaded")
    sys.stdout.flush()


def download_with_retry(url, dest, max_retries=4):
    """Download a file with exponential backoff retry."""
    for attempt in range(max_retries + 1):
        try:
            print(f"  Downloading: {url}")
            print(f"  Destination: {dest}")
            urllib.request.urlretrieve(url, dest, reporthook=progress_hook)
            print()  # newline after progress bar
            return True
        except Exception as e:
            if attempt < max_retries:
                wait = 2 ** (attempt + 1)
                print(f"\n  Retry {attempt + 1}/{max_retries} after {wait}s: {e}")
                time.sleep(wait)
            else:
                print(f"\n  Failed after {max_retries} retries: {e}")
                return False


def download_galaxy10():
    """
    Galaxy10 DECaLS - 17,736 galaxy images in 10 morphology classes.
    Single HDF5 file, ~2.54 GB.
    Source: DESI Legacy Imaging Surveys + Galaxy Zoo labels.

    Load with:
        import h5py
        with h5py.File('Galaxy10_DECals.h5', 'r') as f:
            images = f['images'][:]   # (17736, 256, 256, 3) uint8
            labels = f['ans'][:]      # (17736,) int
    """
    print("\n" + "=" * 60)
    print("GALAXY10 DECaLS")
    print("  17,736 images | 256x256 px | 3 bands (g/r/z) | ~2.54 GB")
    print("  10 galaxy morphology classes")
    print("=" * 60)

    dest_dir = RAW_DIR / "galaxy10"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / "Galaxy10_DECals.h5"

    if dest_file.exists():
        size_gb = dest_file.stat().st_size / (1024 ** 3)
        print(f"  Already exists: {dest_file} ({size_gb:.2f} GB)")
        return True

    url = "https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5"
    success = download_with_retry(url, str(dest_file))

    if success:
        size_gb = dest_file.stat().st_size / (1024 ** 3)
        print(f"  Downloaded: {size_gb:.2f} GB")
        print(f"  Location: {dest_file}")
        _verify_galaxy10(dest_file)
    return success


def _verify_galaxy10(filepath):
    """Quick verification that the HDF5 file is readable."""
    try:
        import h5py
        with h5py.File(filepath, "r") as f:
            images_shape = f["images"].shape
            labels_shape = f["ans"].shape
            print(f"  Verified: images={images_shape}, labels={labels_shape}")
    except ImportError:
        print("  Skipping verification (h5py not installed)")
        print("  Install: pip install h5py")
    except Exception as e:
        print(f"  Verification failed: {e}")


def download_galaxy_zoo():
    """
    Galaxy Zoo Challenge - 61,578 galaxy images with 37 morphological labels.
    424x424 px SDSS images, ~4 GB compressed.
    Requires Kaggle API key.

    Setup:
        1. pip install kaggle
        2. Place kaggle.json in ~/.kaggle/
        3. Accept competition rules at:
           https://www.kaggle.com/c/galaxy-zoo-the-galaxy-challenge/rules
    """
    print("\n" + "=" * 60)
    print("GALAXY ZOO CHALLENGE")
    print("  61,578 images | 424x424 px | ~4 GB compressed")
    print("  37 continuous morphological probability labels")
    print("=" * 60)

    dest_dir = RAW_DIR / "galaxy-zoo"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    if (dest_dir / "images_training_rev1").exists():
        print(f"  Already downloaded: {dest_dir}")
        return True

    # Check for Kaggle CLI
    kaggle_check = subprocess.run(["which", "kaggle"], capture_output=True, text=True)
    if kaggle_check.returncode != 0:
        print("  ERROR: Kaggle CLI not found.")
        print("  Install: pip install kaggle")
        print("  Then place your API key at ~/.kaggle/kaggle.json")
        print("  Get key from: https://www.kaggle.com/settings -> API -> Create New Token")
        return False

    # Check for API key
    kaggle_key = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_key.exists():
        print(f"  ERROR: Kaggle API key not found at {kaggle_key}")
        print("  Get key from: https://www.kaggle.com/settings -> API -> Create New Token")
        return False

    print("  Downloading via Kaggle CLI...")
    print("  NOTE: You must accept competition rules first at:")
    print("  https://www.kaggle.com/c/galaxy-zoo-the-galaxy-challenge/rules")

    result = subprocess.run(
        [
            "kaggle", "competitions", "download",
            "-c", "galaxy-zoo-the-galaxy-challenge",
            "-p", str(dest_dir),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        print(f"  Download failed: {result.stderr}")
        return False

    # Extract zip files
    import zipfile
    for zf in dest_dir.glob("*.zip"):
        print(f"  Extracting: {zf.name}")
        with zipfile.ZipFile(zf, "r") as z:
            z.extractall(dest_dir)

    print(f"  Downloaded to: {dest_dir}")
    return True


def download_galaxiesml():
    """
    GalaxiesML - 286,401 galaxy images in 5 bands, ~116 GB total.
    From Hyper Suprime-Cam Survey PDR2.
    Rich labels: redshifts, photometry, Sersic indices, ellipticity.

    WARNING: This is a very large download (~116 GB).
    """
    print("\n" + "=" * 60)
    print("GALAXIESML")
    print("  286,401 images | 5 bands (g/r/i/z/y) | ~116 GB")
    print("  Labels: redshifts, photometry, Sersic indices, ellipticity")
    print("  WARNING: Very large download!")
    print("=" * 60)

    dest_dir = RAW_DIR / "galaxiesml"
    dest_dir.mkdir(parents=True, exist_ok=True)

    zenodo_record = "https://zenodo.org/api/records/11117528"

    print("  Fetching file list from Zenodo...")
    try:
        import json
        req = urllib.request.Request(zenodo_record)
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())

        files = data.get("files", [])
        if not files:
            print("  ERROR: No files found in Zenodo record.")
            print(f"  Check manually: https://zenodo.org/records/11117528")
            return False

        total_size = sum(f.get("size", 0) for f in files)
        print(f"  Found {len(files)} files, total: {total_size / (1024**3):.1f} GB")
        print()

        for i, f in enumerate(files, 1):
            filename = f["key"]
            url = f["links"]["self"]
            size_mb = f.get("size", 0) / (1024 ** 2)
            dest_file = dest_dir / filename

            if dest_file.exists():
                print(f"  [{i}/{len(files)}] Skipping (exists): {filename}")
                continue

            print(f"  [{i}/{len(files)}] {filename} ({size_mb:.1f} MB)")
            download_with_retry(url, str(dest_file))

    except Exception as e:
        print(f"  ERROR: Failed to fetch Zenodo record: {e}")
        print(f"  Download manually from: https://zenodo.org/records/11117528")
        return False

    print(f"  Downloaded to: {dest_dir}")
    return True


def check_gpu():
    """Check for available GPU."""
    print("\nGPU Check:")
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
         "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        print(f"  {result.stdout.strip()}")
    else:
        print("  WARNING: nvidia-smi not found. GPU may not be available.")

    # Check PyTorch CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print(f"  PyTorch CUDA: {torch.cuda.get_device_name(0)}")
            vram = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
            print(f"  VRAM: {vram:.1f} GB")
        else:
            print("  PyTorch CUDA: Not available")
    except ImportError:
        print("  PyTorch: Not installed (pip install torch torchvision)")


def check_dependencies():
    """Check required Python packages."""
    print("\nDependency Check:")
    packages = {
        "torch": "PyTorch (pip install torch torchvision)",
        "h5py": "HDF5 reader (pip install h5py)",
        "numpy": "NumPy (pip install numpy)",
        "matplotlib": "Plotting (pip install matplotlib)",
        "astropy": "Astronomy tools (pip install astropy)",
    }
    for pkg, desc in packages.items():
        try:
            __import__(pkg)
            print(f"  [OK] {pkg}")
        except ImportError:
            print(f"  [MISSING] {desc}")


def main():
    parser = argparse.ArgumentParser(
        description="CLADE Dataset Downloader",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Datasets:
  galaxy10      Galaxy10 DECaLS - 17K images, 2.5 GB (recommended start)
  galaxy-zoo    Galaxy Zoo Challenge - 61K images, 4 GB (needs Kaggle key)
  galaxiesml    GalaxiesML - 286K images, 116 GB (full scale)
  all           Download all datasets

Examples:
  python download_datasets.py --dataset galaxy10
  python download_datasets.py --dataset all --check
        """,
    )
    parser.add_argument(
        "--dataset",
        choices=["galaxy10", "galaxy-zoo", "galaxiesml", "all"],
        default="galaxy10",
        help="Dataset to download (default: galaxy10)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check GPU and dependencies before downloading",
    )

    args = parser.parse_args()

    print("CLADE - Dataset Downloader")
    print(f"Download directory: {RAW_DIR.resolve()}")

    if args.check:
        check_gpu()
        check_dependencies()

    downloaders = {
        "galaxy10": download_galaxy10,
        "galaxy-zoo": download_galaxy_zoo,
        "galaxiesml": download_galaxiesml,
    }

    if args.dataset == "all":
        for name, fn in downloaders.items():
            fn()
    else:
        downloaders[args.dataset]()

    print("\nDone.")


if __name__ == "__main__":
    main()
