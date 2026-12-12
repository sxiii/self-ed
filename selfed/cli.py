"""CLI entry point: selfed <command>."""
from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(prog="selfed", description=__doc__)
    p.add_argument("-c", "--config", default=None, help="config YAML override")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("seed", help="import seed/holdout tasks (Exercism, HumanEval...)")
    sub.add_parser("loop", help="run the autonomous loop")
    pl = sub.add_parser("eval")
    pl.add_argument("--suite", default="holdout_rust")
    pl.add_argument("--model", default=None, help="model version (default: current)")
    sub.add_parser("curate", help="curate trajectories into the training pool")
    sub.add_parser("train", help="build dataset + run one QLoRA job")
    pg = sub.add_parser("gate")
    pg.add_argument("--candidate", required=True)
    pp = sub.add_parser("promote", help="re-point current to a version")
    pp.add_argument("version")
    sub.add_parser("report", help="print current state summary")
    sub.add_parser("status", help="show engine + DB status")

    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from .config import load_config
    cfg = load_config(args.config)

    if args.cmd == "loop":
        from .loop import Loop
        Loop(cfg).run()
    elif args.cmd == "seed":
        from .seed import seed_all
        from .store import Store
        n = seed_all(Store(cfg["paths"]["db"]), cfg)
        print(f"seeded {n} tasks")
    elif args.cmd == "eval":
        from .engine import Engine
        from .eval_harness import eval_suite
        from .store import Store
        store = Store(cfg["paths"]["db"])
        cur = store.current_version()
        model = args.model or (cur["version"] if cur else "base")
        eng = Engine(cfg["engine"]["url"], cfg["engine"].get("api_key", ""))
        m = eval_suite(eng, store, cfg, args.suite, model)
        print(json.dumps(m, indent=2))
    elif args.cmd == "curate":
        from .store import Store
        from .curator import curate
        ids = curate(Store(cfg["paths"]["db"]), cfg)
        print(f"curated {len(ids)} trajectories")
    elif args.cmd == "train":
        from .store import Store
        from .trainer import train
        meta = train(Store(cfg["paths"]["db"]), cfg)
        print(json.dumps(meta, indent=2))
    elif args.cmd == "gate":
        from .engine import Engine
        from .gate import run_gate, format_report
        from .store import Store
        store = Store(cfg["paths"]["db"])
        eng = Engine(cfg["engine"]["url"], cfg["engine"].get("api_key", ""))
        print(format_report(run_gate(eng, store, cfg, args.candidate)))
    elif args.cmd == "promote":
        from .store import Store
        store = Store(cfg["paths"]["db"])
        store.set_version_status(args.version, "current")
        print(f"promoted {args.version}")
    elif args.cmd == "report":
        _report(cfg)
    elif args.cmd == "status":
        _status(cfg)


def _report(cfg):
    from .store import Store
    store = Store(cfg["paths"]["db"])
    print(f"tasks: {store.task_count()} active "
          f"({store.task_count('llm_api')} llm_api, "
          f"{store.task_count('seed')} seed)")
    cur = store.current_version()
    print(f"current model: {cur['version'] if cur else '(none)'}")
    print(f"iteration count: {store.get_state('iter_count', '0')}")
    print(f"train failures: {store.get_state('train_failures', '0')}")


def _status(cfg):
    from .engine import Engine
    eng = Engine(cfg["engine"]["url"], cfg["engine"].get("api_key", ""))
    print(f"engine {cfg['engine']['url']}: "
          + ("OK" if eng.healthy() else "UNREACHABLE"))


if __name__ == "__main__":
    sys.exit(main())