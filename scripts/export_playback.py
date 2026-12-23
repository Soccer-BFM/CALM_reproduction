"""Write the original CALM policy weights and normalizers to a playback checkpoint."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error("Choose a different path for the playback checkpoint.")

    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = {name: source[name] for name in ("model", "running_mean_std", "reward_mean_std")}
    for name in ("amp_input_mean_std", "epoch", "frame"):
        if name in source:
            weights[name] = source[name]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".pth", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        torch.save(weights, path)
        path.replace(args.output)
    finally:
        path.unlink(missing_ok=True)
    print(f"{args.output} · {args.output.stat().st_size / 2**20:.1f} MiB · epoch {weights.get('epoch', 'unknown')}")


if __name__ == "__main__":
    main()
