"""Single source of truth for BDD100K MOT class IDs, names, aliases, and colors.

All training (bdd_mot.yaml), conversion, TrackEval export, benchmarking, CLI
inference, and Streamlit demo code import from here so class IDs never drift.
"""

from typing import Dict, List, Optional, Tuple

# The 8 official BDD100K MOT evaluated categories (exact TrackEval order)
CLASS_NAMES: List[str] = [
    "pedestrian",   # 0
    "rider",        # 1
    "car",          # 2
    "truck",        # 3
    "bus",          # 4
    "train",        # 5
    "motorcycle",   # 6
    "bicycle",      # 7
]

CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# BDD100K MOT categories explicitly ignored by the official benchmark
IGNORE_CATEGORIES = frozenset({
    "other person",
    "other vehicle",
    "trailer",
})

# Legacy BDD100K 2018 category aliases (mapped explicitly if encountered)
CATEGORY_ALIASES: Dict[str, str] = {
    "person": "pedestrian",
    "motor": "motorcycle",
    "bike": "bicycle",
}

# BGR colors for OpenCV visualization (distinct, high-contrast palette)
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (0, 200, 255),    # pedestrian - amber/yellow
    1: (255, 165, 0),    # rider      - cyan-blue
    2: (0, 220, 0),      # car        - green
    3: (255, 80, 80),    # truck      - blue
    4: (200, 0, 255),    # bus        - magenta
    5: (128, 0, 128),    # train      - purple
    6: (0, 120, 255),    # motorcycle - orange
    7: (255, 255, 0),    # bicycle    - cyan
}


def resolve_category(raw_category: str) -> Optional[str]:
    """Normalize a raw BDD100K category string.

    Returns:
        Canonical class name if it belongs to the 8 evaluated classes,
        or None if it is in IGNORE_CATEGORIES or unrecognized.
    """
    cat = raw_category.strip().lower()
    if cat in IGNORE_CATEGORIES:
        return None
    if cat in CATEGORY_ALIASES:
        cat = CATEGORY_ALIASES[cat]
    if cat in CLASS_TO_ID:
        return cat
    return None
