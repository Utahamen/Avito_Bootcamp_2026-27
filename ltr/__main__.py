import argparse
from pathlib import Path

from .runtime import configure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "audit", "import-reference", "reproduce"])
    parser.add_argument("--config", type=Path, default=Path("configs/project.yaml"))
    args = parser.parse_args()
    cfg, peak = configure(args.config)
    try:
        if args.command == "prepare":
            from .data import prepare

            prepare(cfg)
        elif args.command == "audit":
            from .audit import audit

            audit(cfg)
        elif args.command == "import-reference":
            from .tracking import import_reference

            import_reference(cfg)
        else:
            from .reproduce import reproduce

            reproduce(cfg, args.config, peak)
    finally:
        print(f"Peak memory (bytes): {peak():,}")


if __name__ == "__main__":
    main()
