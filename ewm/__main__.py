"""Entry point for training, evaluation and three-seed reporting."""

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

from .report import SEEDS


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("train", "evaluate"):
        p = actions.add_parser(name)
        p.add_argument("task", choices=("qatd", "talkmoves", "mooccubex"))
        p.add_argument("--data", type=Path, default=Path("data"))
        p.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
        p.add_argument("--output", type=Path, default=Path("runs"))
        p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
        p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = actions.add_parser("prepare")
    p.add_argument("task", choices=("all", "qatd", "talkmoves", "mooccubex"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument(
        "--offline", action="store_true", help="Check for missing input files without downloading"
    )
    p = actions.add_parser("report")
    p.add_argument("--input", type=Path, default=Path("runs"))
    p.add_argument("--output", type=Path, default=Path("report"))
    p.add_argument("--check", type=Path, help="Compare against a full-precision reference CSV")
    args = parser.parse_args()
    if args.action == "prepare":
        from .prepare import prepare

        return prepare(args)
    if args.action == "report":
        from .report import report

        return report(args.input, args.output, args.check)
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for small tests.")
    args.device = torch.device(args.device)
    torch.set_num_threads(2 if args.task == "qatd" else 1)
    args.checkpoints = args.checkpoints / args.task
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique seed IDs.")
    if args.action == "train":
        if any(any(args.checkpoints.glob(f"*_{s}.pt")) for s in args.seeds):
            parser.error("Existing training outputs. Choose a fresh --checkpoints directory.")
        args.checkpoints.mkdir(exist_ok=True, parents=True)
    import_module("." + args.task, package=__package__).run(args)


if __name__ == "__main__":
    main()
