"""CLI for the reproducible Both E5-base pipeline."""

import argparse
import os
from pathlib import Path

from .release_config import CANDIDATE, DEFAULT, load_release
from .runtime import configure_values


def parser():
    cli = argparse.ArgumentParser(description="Both E5-base search ranking")
    commands = cli.add_subparsers(dest="action", required=True)
    for name in (
        "assets",
        "prepare",
        "validate",
        "fit",
        "infer",
        "submission",
        "verify",
        "pack",
        "regression",
        "review",
    ):
        command = commands.add_parser(name)
        if name == "review":
            command.add_argument("--out", type=Path, required=True)
            continue
        command.add_argument("--config", type=Path, default=DEFAULT)
        command.add_argument("--raw", type=Path)
        command.add_argument("--parquet", type=Path)
        command.add_argument("--encoder-assets", type=Path)
        command.add_argument("--embedding-cache", type=Path)
        if name not in ("assets", "prepare"):
            command.add_argument("--out", type=Path, default=Path("artifacts/both-e5-base"))
        if name == "prepare":
            command.add_argument("--split", choices=["train", "test", "all"], default="all")
        if name == "validate":
            command.add_argument("--fold", choices=["A", "B", "control"], action="append")
        if name in ("infer", "regression"):
            command.add_argument("--reference", type=Path, required=name == "regression")
        if name in ("pack", "regression"):
            command.add_argument("--packer", type=Path)
        if name == "regression":
            command.add_argument(
                "--infer", action="store_true", help="Recompute scores with the saved weights"
            )
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    action = args.action
    if action == "review":
        from .review_command import snapshot

        print(snapshot(Path.cwd(), args.out, with_zip=True))
        return
    for field, env in (
        ("encoder_assets", "LTR_ENCODER_ASSETS"),
        ("embedding_cache", "LTR_EMBEDDING_CACHE"),
    ):
        path = getattr(args, field)
        if path is not None:
            os.environ[env] = str(path.resolve())
    if action == "assets":
        from .encoder_assets import assets

        path, spec = assets("base", fetch=True)
        print(path, spec["revision"])
        return
    import yaml

    resources = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    threads, ram = resources["threads"], resources["memory_limit_gb"]
    if type(ram) not in (int, float) or not 1 <= ram <= 24:
        cli.error("Memory limit must be at most 24 GB")
    _, peak = configure_values({"threads": threads, "memory_bytes": int(ram * 1e9)})
    cfg = load_release(args.config)
    for key in ("raw", "parquet"):
        if (value := getattr(args, key)) is not None:
            cfg[key] = str(value.resolve())
    if action == "prepare":
        from .data import prepare

        prepare(
            {"raw": cfg["raw"], "cache": cfg["parquet"]},
            ("train", "test") if args.split == "all" else (args.split,),
        )
        return
    from .release import (
        locked,
        make_plan,
        prepared,
        run_models,
        validate,
        verify_or_package,
        write_results,
    )

    out = args.out.resolve()
    reference = getattr(args, "reference", None)
    if reference and out.is_relative_to(reference.resolve().parent):
        cli.error("Choose an output outside the historical release directory")
    with locked(out / "release.lock"):
        if action == "validate":
            validate(cfg, args.config, out, list(dict.fromkeys(args.fold or ["A", "B"])), peak)
            return
        root = out / "final"
        plan = make_plan(
            cfg,
            args.config,
            root,
            "final",
            write=action in ("fit", "regression") or bool(reference),
        )
        names = cfg["candidates"][CANDIDATE]["order"]
        if action == "fit":
            runs = run_models(cfg, plan, root, "final", names, fit=True)
            for name in runs:
                print(name, runs[name]["fit"]["sha256"])
        elif action == "infer":
            test = prepared(cfg, "test")
            if reference:
                from .regression import Reference

                runs = Reference(reference, cfg, plan, test).runs(cfg, root, infer=True)
            else:
                runs = run_models(cfg, plan, root, "final", names, data=test)
            write_results(cfg, plan, root, "final", [CANDIDATE], runs, peak)
        elif action == "regression":
            from .regression import regression

            regression(cfg, plan, root, reference, peak, infer=args.infer, packer=args.packer)
        else:
            verify_or_package(
                cfg, plan, root, CANDIDATE, action, packer=getattr(args, "packer", None)
            )


if __name__ == "__main__":
    main()
