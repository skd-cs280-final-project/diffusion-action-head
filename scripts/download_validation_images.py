"""Install or audit the two camera views for the frozen CS280 validation split."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "configs/course/validation-images.json"
BASE_URL = "https://github.com/skd-cs280-final-project/diffusion-action-head/releases/download/offline-val-seed42-v1"
PNG = b"\x89PNG\r\n\x1a\n"


def expected_images(split_path, labels_path):
    trajectories = json.loads(split_path.read_text(encoding="utf-8"))["val"]
    validation = set(trajectories)
    if len(trajectories) != 761 or len(validation) != 761:
        raise ValueError("Expected 761 distinct validation trajectories")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+/[a-fA-F0-9-]{36}", path) for path in validation):
        raise ValueError("Unexpected scene or trajectory identifier")
    names = set()
    seen = set()
    frames = 0
    for row in json.loads(labels_path.read_text(encoding="utf-8")):
        trajectory = row["traj_rel_dir"]
        if trajectory not in validation:
            continue
        image = row["img_name"]
        if not re.fullmatch(r"[0-9]+\.png", image):
            raise ValueError(f"Invalid image name {image!r}")
        seen.add(trajectory)
        frames += 1
        for camera in ("frontcamera", "downcamera"):
            names.add(f"{trajectory}/{camera}/{image}")
    if seen != validation or frames != 41176 or len(names) != 82352:
        raise ValueError("Check annotation and split versions: expected 41,176 distinct validation frames")
    return names


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def fetch(name, destination):
    subprocess.run(
        ["curl", "--fail", "--location", "--retry", "4", "--connect-timeout", "30",
         "--silent", "--show-error", "--output", str(destination), f"{BASE_URL}/{name}"],
        check=True,
    )


def get_archive(item, cache):
    name = item["name"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+-val-[0-9]+\.zip", name):
        raise ValueError(f"Invalid archive name: {name}")
    archive = cache / name
    if archive.exists():
        if archive.stat().st_size != item["size"] or sha256(archive) != item["sha256"]:
            raise ValueError(f"Cached ZIP differs from the manifest. Move it aside and retry: {archive}")
        return archive
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        pending = Path(temp) / name
        fetch(name, pending)
        if pending.stat().st_size != item["size"] or sha256(pending) != item["sha256"]:
            raise ValueError(f"Downloaded ZIP failed verification: {name}")
        pending.replace(archive)
    return archive


def install_archive(archive, root, remaining):
    with zipfile.ZipFile(archive) as reader:
        for info in reader.infolist():
            name = info.filename
            if name not in remaining:
                raise ValueError(f"Unexpected or duplicate archive entry: {name}")
            image = reader.read(info)
            if not image.startswith(PNG):
                raise ValueError(f"Invalid PNG: {name}")
            target = root / name
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Image path leaves the data root: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.read_bytes() != image:
                    raise ValueError(f"Existing image differs from release: {target}")
            else:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
                    temp.write(image)
                pending = Path(temp.name)
                try:
                    pending.replace(target)
                finally:
                    pending.unlink(missing_ok=True)
            remaining.remove(name)


def verify(root, names):
    missing = []
    for name in sorted(names):
        path = root / name
        if not path.is_file():
            missing.append(name)
            continue
        with path.open("rb") as stream:
            if stream.read(len(PNG)) != PNG:
                missing.append(name)
    if missing:
        raise ValueError(f"{len(missing)} missing or invalid PNGs. First entries: {missing[:5]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT / "dataset_raw")
    parser.add_argument("--data-json", type=Path, default=PROJECT / "data/aerovla_train_dataset.json")
    parser.add_argument("--split-json", type=Path, default=PROJECT / "data/continuous_split_seed42.json")
    parser.add_argument("--cache", type=Path, default=PROJECT / "eval_results/validation-images")
    parser.add_argument("--verify-only", action="store_true", help="Check paths and PNG signatures without downloading")
    args = parser.parse_args()
    root = args.data_root.resolve()
    names = expected_images(args.split_json, args.data_json)
    if args.verify_only:
        verify(root, names)
    else:
        remaining = names.copy()
        packages = json.loads(MANIFEST.read_text(encoding="utf-8"))["packages"]
        for index, item in enumerate(packages, 1):
            print(f"[{index}/{len(packages)}] {item['name']}", flush=True)
            archive = get_archive(item, args.cache)
            install_archive(archive, root, remaining)
        if remaining:
            raise ValueError(f"{len(remaining)} required PNGs absent from release: {min(remaining)}")
    print("OK: 761 trajectories, 41,176 frames, 82,352 PNGs (frontcamera + downcamera)")


if __name__ == "__main__":
    main()
