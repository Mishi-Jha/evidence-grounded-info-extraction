"""Command line: ``crf download | run | evaluate | compare | tune | submit``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from crf_extraction.config import ExperimentConfig
from crf_extraction.data import loader
from crf_extraction.evaluation.metrics import Report
from crf_extraction.evaluation.submission import write_submission
from crf_extraction.postprocess import PostprocessConfig
from crf_extraction.runner import RunStore, Scorer, build_extractor, compare


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crf", description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch the official datasets")
    for name, text in {
        "run": "extract predictions (resumes an interrupted run)",
        "evaluate": "score a finished run, stage by stage",
        "compare": "paired comparison of a finished proposed run with a baseline run",
        "tune": "choose the abstention threshold on this split",
        "submit": "write the official submission file and ZIP",
    }.items():
        p = sub.add_parser(name, help=text)
        p.add_argument("--config", required=True)
        p.add_argument("--split", choices=list(loader.SPLIT_REPOS), default="development")
        p.add_argument("--lang", choices=loader.LANGUAGES, default="en")
        p.add_argument("--limit", type=int, help="only the first N notes")
        if name in ("evaluate", "submit"):
            p.add_argument("--threshold", type=float, help="fixed abstention threshold (from `tune`)")
        if name == "compare":
            p.add_argument("--baseline", required=True, help="config of the baseline run")
        if name != "run":
            p.add_argument("--view", choices=["normalized", "literal"], default="normalized")
    return parser


def _print_reports(rows: dict[str, Report]) -> None:
    print(f"{'stage':<28}{'macro-F1':>9}{'P known':>9}{'R known':>9}{'F1 known':>9}{'grounded':>9}{'ECE':>7}")
    for name, r in rows.items():
        extra = [f"{x:.3f}" if x is not None else "-" for x in (r.grounded_rate, r.calibration_error)]
        print(
            f"{name:<28}{100 * r.macro_f1:>9.1f}{r.known_precision:>9.3f}{r.known_recall:>9.3f}"
            f"{r.known_f1:>9.3f}{extra[0]:>9}{extra[1]:>7}"
        )


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    if args.command == "download":
        for path in loader.download(args.data_dir):
            print(path)
        return 0

    config = ExperimentConfig.load(args.config)
    items = loader.load_items(args.data_dir)
    notes = loader.load_notes(args.data_dir, args.split, args.lang)[: args.limit]
    loader.validate_notes(notes, items)
    store = RunStore(Path(args.output_dir) / config.name / f"{args.split}_{args.lang}")

    if args.command == "run":
        store.check_config(config)
        train = loader.load_notes(args.data_dir, "train", args.lang)
        extractor = build_extractor(config, items, train)
        start = time.perf_counter()

        last = start

        def progress(n: int) -> None:
            nonlocal last
            now = time.perf_counter()
            if now - last >= 30:
                last = now
                print(f"{n} items, {(now - start) / n:.2f} s/item", flush=True)

        written = store.run(extractor, notes, progress)
        print(f"wrote {written} predictions in {time.perf_counter() - start:.0f} s to {store.path}")
        return 0

    scorer = Scorer(notes, store.predictions(notes, items), items, args.view)
    if args.command == "tune":
        print(f"threshold {scorer.tune()} (tuned on {len(notes)} {args.split} notes)")
        return 0
    if args.command == "compare":
        other = ExperimentConfig.load(args.baseline)
        if (config.approach, other.approach) != ("evidence_grounded", "baseline") or len(notes) < 2:
            raise SystemExit("compare needs a proposed --config, a --baseline config and 2+ notes")
        other_store = RunStore(Path(args.output_dir) / other.name / store.directory.name)
        reference = Scorer(notes, other_store.predictions(notes, items), items, args.view)
        results = compare(scorer.ablation(), reference.ablation())
        print(f"{config.name} vs {other.name} | {len(notes)} notes | macro-F1 points, 95% paired bootstrap")
        for name, c in results.items():
            print(
                f"{name:<32}{100 * c.difference:>+6.1f}  [{100 * c.ci_low:+.1f}, {100 * c.ci_high:+.1f}]"
                f"  better/worse on {c.better}/{c.worse} notes"
            )
        out = store.directory / f"comparison_{args.view}.json"
        out.write_text(
            json.dumps({k: c.model_dump() for k, c in results.items()}, indent=2), encoding="utf-8"
        )
        return 0
    fixed = PostprocessConfig(threshold=args.threshold)
    if args.command == "submit":
        if config.approach != "evidence_grounded":
            fixed = PostprocessConfig(validate_predictions=False)
        path = write_submission(store.directory / "submission.jsonl", scorer.final(fixed), items, args.view)
        print(path, path.with_suffix(".zip"), sep="\n")
        return 0

    rows = scorer.ablation()
    if args.threshold is not None and config.approach == "evidence_grounded":
        rows[f"fixed threshold {args.threshold}"] = scorer.report(fixed)
    print(f"{config.name} | {args.split} {args.lang} | {len(notes)} notes | {args.view} labels")
    _print_reports(rows)
    out = store.directory / f"scores_{args.view}.json"
    out.write_text(
        json.dumps({k: r.model_dump() for k, r in rows.items()}, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
