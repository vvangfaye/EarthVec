"""SpaceNet chip discovery shared by the building and road adapters."""

import warnings
from pathlib import Path

from .base import list_images, match_label


def chip_directories(base, aois, image_dirs, label_dirs):
    """Resolve either a flat split or AOIs, never matching labels across cities."""
    root = Path(base)
    cities = sorted(p for p in root.glob("AOI_*") if p.is_dir())
    if aois is not None:
        values = [aois] if isinstance(aois, (str, int)) else aois
        requested = {str(item).lower() for item in values}
        cities = [
            city for city in cities if requested.intersection({city.name.lower(), *city.name.lower().split("_", 2)[1:]})
        ]
        if not cities:
            raise FileNotFoundError(f"No matching AOIs in {root}: {aois}")

    for directory in cities or [root]:
        images = next((directory / d for d in image_dirs if (directory / d).is_dir()), None)
        if images is None:
            raise FileNotFoundError(f"SpaceNet image directory not found under {directory}")
        labels = next((directory / d for d in label_dirs if (directory / d).is_dir()), None)
        paths = list_images(str(images))
        complete = [p for p in paths if not Path(p + ".aria2").exists()]
        if len(complete) < len(paths):
            warnings.warn(f"{directory}: skipping {len(paths) - len(complete)} unfinished aria2 downloads")
        yield complete, str(labels) if labels else None


def chip_label(image, directory, kinds, extensions):
    """Try identical stems, AWS product infixes and older product prefixes."""
    direct = match_label(image, directory, extensions)
    if direct:
        return direct
    stem = Path(image).stem
    for token in ("PS-RGB_", "RGB-PanSharpen_", "MUL-PanSharpen_"):
        prefix, found, suffix = stem.partition(token)
        if not found:
            continue
        for kind in (*kinds, ""):
            for ext in extensions:
                path = Path(directory) / f"{prefix}{kind}{suffix}{ext}"
                if path.is_file():
                    return str(path)
    return None
