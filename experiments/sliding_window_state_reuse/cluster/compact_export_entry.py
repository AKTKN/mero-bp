"""Launch the read-only exporter with the source shipped in the PBS checkout."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mero_bp_sliding_ablation.compact_export import main

main()
