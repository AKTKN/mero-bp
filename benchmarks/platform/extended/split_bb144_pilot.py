"""Prepare two operational rosters for the fixed 4-GiB BB144 pilot."""

import argparse
from copy import deepcopy
from pathlib import Path

import yaml


def split(campaign: Path, directory: Path) -> None:
    remainder = yaml.safe_load(campaign.read_text(encoding="utf-8"))
    full_tesseract = deepcopy(remainder)
    [target] = [decoder for decoder in remainder["decoders"] if decoder["id"] == "tesseract"]
    if target["adapter"] != "tesseract_upstream_matrix" or target["views"] != ["xyz", "z_only"]:
        raise ValueError("Expected the fixed two-view official Tesseract pilot")
    full_tesseract["decoders"] = [deepcopy(target)]
    full_tesseract["decoders"][0]["views"] = ["xyz"]
    target["views"] = ["z_only"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, record in (("other-cases", remainder), ("tesseract-xyz", full_tesseract)):
        with (directory / f"{name}.yaml").open("x", encoding="utf-8") as stream:
            yaml.safe_dump(record, stream, sort_keys=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    split(args.campaign, args.directory)
