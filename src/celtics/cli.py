"""`celtics` command-line entry point."""

import argparse
import sys
from datetime import date
from pathlib import Path

from celtics.config import N_SIMS, Paths
from celtics.data.cache import refresh, refresh_players
from celtics.data.fetch import FetchBlockedError
from celtics.data.validate import DataValidationError
from celtics.pipeline import run_backtest, run_props_backtest, run_train, run_update


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="celtics", description="Celtics season prediction model")
    parser.add_argument(
        "--date", type=date.fromisoformat, default=None, help="treat this YYYY-MM-DD as today"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="refresh the local data cache")
    sub.add_parser("train", help="refit the model now")
    update = sub.add_parser("update", help="daily run: fetch, simulate, write site JSON")
    update.add_argument("--offline", action="store_true", help="use cached data only")
    update.add_argument("--force-train", action="store_true")
    update.add_argument("--sims", type=int, default=N_SIMS)
    update.add_argument(
        "--props-only", action="store_true", help="only re-project and re-pick player props (cached history)"
    )
    backtest = sub.add_parser(
        "backtest", help="walk-forward backtests -> site/data/backtest.json, props_backtest.json"
    )
    backtest.add_argument("--offline", action="store_true")
    backtest.add_argument("--props", action="store_true", help="run only the props backtest")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    paths = Paths(Path.cwd())
    today = args.date or date.today()
    try:
        if args.cmd == "fetch":
            games = refresh(paths.raw_dir, today)
            players = refresh_players(paths.raw_dir, today)
            print(f"cached {len(games)} games, {len(players)} player rows")
        elif args.cmd == "train":
            run_train(paths, today)
            print("model trained")
        elif args.cmd == "update" and args.props_only:
            props = run_update(paths, today, offline=args.offline, props_only=True)
            print(f"props: {len(props['picks'])} picks ({'available' if props['available'] else 'no lines'})")
        elif args.cmd == "update":
            pred = run_update(
                paths, today, offline=args.offline, force_train=args.force_train, n_sims=args.sims
            )
            s = pred["team_summary"]
            print(
                f"{s['team']} {s['wins']}-{s['losses']} | proj {s['proj_wins_median']:.0f} wins "
                f"(80%: {s['proj_wins_p10']:.0f}-{s['proj_wins_p90']:.0f}) | "
                f"playoffs {s['p_playoffs']:.0%}"
            )
        elif args.cmd == "backtest":
            if not args.props:
                report = run_backtest(paths, today, offline=args.offline)
                for name, m in report["models"].items():
                    print(f"{name:10s} log_loss={m['log_loss']:.4f} brier={m['brier']:.4f} acc={m['accuracy']:.3f}")
                print(f"coverage={report['coverage']} chosen_team_sd={report['chosen_team_sd']}")
            props = run_props_backtest(paths, today, offline=args.offline)
            for market, m in props["mae"].items():
                on = "ON" if market in props["enabled_markets"] else "off"
                print(
                    f"{market:<4} model={m['model']:.2f} last10={m['last10']:.2f} season={m['season']:.2f} {on}"
                )
    except FetchBlockedError as exc:
        print(f"fetch blocked: {exc}", file=sys.stderr)
        return 2
    except DataValidationError as exc:
        print(f"data validation failed: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
