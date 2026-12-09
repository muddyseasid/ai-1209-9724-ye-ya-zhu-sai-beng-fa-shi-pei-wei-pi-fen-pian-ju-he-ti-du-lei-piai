"""Command-line entrypoint for demo, linear bench, fault replay, and HTTP serving."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from typing import Sequence

from .coordinator import PumpRankCoordinator
from .http_api import PumpHttpServer
from .manifold_replay_bench.service import ManifoldReplayBenchService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piston-pump-rank",
        description="Axial piston pump and valve manifold ranking micro-batch aggregator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end diagnostic batch and parity check")
    demo_p.add_argument("--db", default=":memory:", help="SQLite WAL path (default :memory:)")

    bench_p = sub.add_parser("bench", help="Run O(N) linear throughput and tracemalloc bench")
    bench_p.add_argument("--items", type=int, default=1500, help="Total candidate items")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch slice size")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay numerical stability, cavitation quarantine, and rollback drills",
    )

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("PISTON_PUMP_DB", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = PumpRankCoordinator(db_path=args.db)
        try:
            report = coord.run_demo()
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report.get("parity_passed") else 1
        finally:
            coord.close()

    if args.command == "bench":
        bench = ManifoldReplayBenchService()
        report = bench.run_linear_bench(items_count=args.items, batch_size=args.batch_size)
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.linear_ok else 1

    if args.command in {"fault-replay", "fuzz"}:
        bench = ManifoldReplayBenchService()
        report = bench.run_fault_replay()
        print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    if args.command == "serve":
        coord = PumpRankCoordinator(db_path=args.db)
        server = PumpHttpServer(coord, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            coord.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
