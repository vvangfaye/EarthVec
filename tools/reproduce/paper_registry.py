"""Published targets are metadata, never substitutes for measured results.

Run from a checkout. Each benchmark maps to a default deployment YAML and an
explicit evaluation split. AP, overlap, F1 and APLS targets use percentage points.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
HOLI = {"whu_building": "whubuilding", "glh_water": "glhwater", "vhr_road": "vhrroad"}
HOLI_REPO = "https://github.com/vvangfaye/HoliTracer"
SAM_REPO = "https://github.com/htcr/sam_road"


@dataclass(frozen=True)
class Dataset:
    split: str
    protocol: str
    source: str
    directories: tuple[str, ...]


DATASETS = {
    **{
        name: Dataset(
            "test",
            "Released full-scene test images, masks and coco_label_with_inter.json",
            HOLI_REPO + "#2-datasets",
            (f"datasets/{folder}", folder),
        )
        for name, folder in zip(HOLI, ("WHU_building_dataset", "GLH_water_dataset", "VHR_road_dataset"))
    },
    "crowdai": Dataset(
        "val",
        "Public Mapping Challenge validation labels (300 px chips)",
        "https://www.aicrowd.com/challenges/mapping-challenge",
        ("crowdai",),
    ),
    "inria": Dataset(
        "val",
        "IDs 1–5 per city from the labeled training archive, 25 scenes",
        "https://project.inria.fr/aerialimagelabeling/",
        ("v6_raw/inria/unpacked/AerialImageDataset", "AerialImageDataset"),
    ),
    "cityscale": Dataset(
        "test",
        "Released CityScale data_split.json, 2048 px scenes at 1 m/px",
        SAM_REPO + "#cityscale",
        ("cityscale", "CityScale"),
    ),
    "spacenet3_roads": Dataset(
        "test",
        "Use the authors' split of 2549 non-empty training chips at 1 m/px (400 px). "
        "Sat2Graph uses 80/15/5 train/test/val. SAM-Road reports 382 test images. Raw AWS train is not a test split.",
        SAM_REPO + "#spacenet",
        ("spacenet_1m", "spacenet3", "spacenet", "v6_raw/spacenet/SN3_roads", "SN3_roads"),
    ),
    "spacenet5_roads": Dataset(
        "test",
        "Transfer evaluation only. Supply a labeled holdout.",
        "https://spacenet.ai/sn5-challenge/",
        ("spacenet5", "v6_raw/spacenet/SN5_roads", "SN5_roads"),
    ),
}


@dataclass(frozen=True)
class Benchmark:
    config: str
    targets: dict[str, float]
    table: Optional[str] = None
    note: str = ""
    alternatives: tuple[str, ...] = ()


@dataclass(frozen=True)
class Paper:
    title: str
    venue: str
    year: int
    publication: str
    github: Optional[str]
    weights: Optional[str]
    loader: str
    benchmarks: dict[str, Benchmark]

    @property
    def configs(self):
        return tuple(
            dict.fromkeys(path for row in self.benchmarks.values() for path in (row.config, *row.alternatives))
        )


def polygon(name):
    return f"configs/polygon/{name}.yaml"


def roads(name, city, space):
    config = f"configs/line/{name}_spacenet_paper.yaml"
    return {
        "cityscale": Benchmark(
            f"configs/line/{name}_cityscale_paper.yaml",
            {"APLS": city},
            "Table 1",
            "Use the paper-specific split manifest. Sat2Graph reports 27 test tiles, SAM-Road reports 29.",
        ),
        "spacenet3_roads": Benchmark(
            config, {"APLS": space}, "Table 1", "71.6 rounded to one decimal" if name == "sam_road" else ""
        ),
        "spacenet5_roads": Benchmark(config, {}, note="Transfer only, no published target"),
    }


PAPERS = {
    "hisup": Paper(
        "HiSup: Accurate polygonal mapping of buildings in satellite imagery with hierarchical supervision",
        "ISPRS JPRS",
        2023,
        "https://doi.org/10.1016/j.isprsjprs.2023.03.006",
        "https://github.com/SarahwXU/HiSup",
        "https://github.com/SarahwXU/HiSup#testing",
        "HiSupVectorizer.load_checkpoint(strict=True) / from_official(dataset)",
        {
            "crowdai": Benchmark(
                polygon("hisup_crowdai"),
                {"AP": 79.4},
                "Table 1",
                "HRNetV2-W48, https://arxiv.org/pdf/2208.00609",
            ),
            "inria": Benchmark(polygon("hisup_inria"), {}),
        },
    ),
    "ffl": Paper(
        "Polygonal Building Extraction by Frame Field Learning",
        "CVPR",
        2021,
        "https://arxiv.org/abs/2004.14875",
        "https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning",
        "https://github.com/Lydorn/Polygonization-by-Frame-Field-Learning#download-trained-models",
        "FFLVectorizer.from_official",
        {
            "crowdai": Benchmark(
                polygon("ffl_crowdai"),
                {"AP": 61.3, "MTA": 31.9},
                "Table 2 (AP), Table 1 (MTA in degrees)",
                "UResNet101 with field and ACM polygonization",
            ),
            "inria": Benchmark(polygon("ffl_inria_unet16"), {}, alternatives=(polygon("ffl_inria"),)),
        },
    ),
    "holitracer": Paper(
        "HoliTracer: Holistic Vectorization of Geographic Objects from Large-Size Remote Sensing Imagery",
        "ICCV",
        2025,
        "https://arxiv.org/abs/2507.16251",
        HOLI_REPO,
        HOLI_REPO + "#3-model-zoo",
        "load_legacy_holitracer_checkpoint(seg_path, tracer_path)",
        {
            "whu_building": Benchmark(
                polygon("holitracer_whubuilding"),
                {"PoLiS": 3.63, "CIoU": 82.30, "AP": 61.07, "IoU": 91.60, "F1": 95.41},
                "Table 1",
            ),
            "glh_water": Benchmark(polygon("holitracer_glhwater"), {"PoLiS": 81.87, "CIoU": 59.24}, "Table 1"),
            "vhr_road": Benchmark(polygon("holitracer_vhrroad"), {"PoLiS": 134.13, "CIoU": 6.10}, "Table 1"),
        },
    ),
    "polyworld": Paper(
        "PolyWorld: Polygonal Building Extraction with Graph Neural Networks in Satellite Images",
        "CVPR",
        2022,
        "https://arxiv.org/abs/2111.15491",
        "https://github.com/zorzi-s/PolyWorldPretrainedNetwork",
        "https://github.com/zorzi-s/PolyWorldPretrainedNetwork#installation",
        "PolyWorldVectorizer.from_official (three-part release)",
        {
            "crowdai": Benchmark(
                polygon("polyworld_crowdai_paper"), {"AP": 63.3, "AP50": 88.6, "AP75": 70.5}, "Table 1", "Offset on"
            )
        },
    ),
    "polybuilding": Paper(
        "PolyBuilding: Polygon Transformer for End-to-End Building Extraction",
        "ISPRS JPRS",
        2023,
        "https://arxiv.org/abs/2211.01589",
        None,
        None,
        "Train in EarthVec, no verified public PyTorch release. load_state_dict",
        {
            "crowdai": Benchmark(
                polygon("polybuilding_crowdai_paper"), {"AP": 78.7, "AP50": 96.3, "AP75": 89.2}, "Table IV (arXiv)"
            ),
            "inria": Benchmark(polygon("polybuilding_inria_paper"), {}),
        },
    ),
    "sat2graph": Paper(
        "Sat2Graph: Road Graph Extraction through Graph-Tensor Encoding",
        "ECCV",
        2020,
        "https://arxiv.org/abs/2007.09547",
        "https://github.com/songtaohe/Sat2Graph",
        None,
        "Original TensorFlow weights incompatible. Train in EarthVec and use load_state_dict",
        roads("sat2graph", 63.14, 64.43),
    ),
    "sam_road": Paper(
        "Segment Anything Model for Road Network Graph Extraction",
        "CVPRW",
        2024,
        "https://arxiv.org/abs/2403.16051",
        SAM_REPO,
        "https://huggingface.co/congrui/sam_road",
        "SAMRoadVectorizer.from_official (full model, not just Meta SAM)",
        roads("sam_road", 68.37, 71.64),
    ),
}


def resolve_root(base: Path, name: str) -> Path:
    """Accept the dataset itself, a collection or the local HoliTracer data root."""
    for relative in (name, *DATASETS[name].directories):
        if (base / relative).is_dir():
            base = base / relative
            break
    if name == "cityscale" and (base / "data/data_split.json").is_file():
        return base / "data"
    return base
