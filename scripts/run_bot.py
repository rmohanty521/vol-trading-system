"""Rebalance the paper portfolio once, and report metrics to Datadog.

Default is a dry run: prints the orders it would send and trades nothing.
--paper sends real orders to your Alpaca PAPER account (needs
ALPACA_API_KEY / ALPACA_SECRET_KEY). There is no live-money mode.

usage:
    python scripts/run_bot.py                 # dry run
    python scripts/run_bot.py --paper         # paper trade
    python scripts/run_bot.py --paper --pnl   # only report equity / P&L, no trading

If the market is closed, a rebalance queues its orders for the next open. Each
rebalance has an id (--id=2026-12-25, default: this week's), so running it twice
doesn't trade twice.
"""

import json
import sys
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

from voltrade import config
from voltrade.live import AlpacaBroker, DryRunBroker, compute_targets, rebalance
from voltrade.monitoring import Metrics


NY = ZoneInfo("America/New_York")


def rebalance_id(argv, today):
    """The --id= value, or the ISO week, e.g. 2026w52."""
    for a in argv:
        if a.startswith("--id="):
            return a.removeprefix("--id=")
    year, week, _ = today.isocalendar()
    return f"{year}w{week:02d}"


def main(argv, metrics):
    paper = "--paper" in argv
    broker = AlpacaBroker() if paper else DryRunBroker()

    metrics.record_portfolio(broker.equity(), broker.last_equity())
    metrics.gauge("rebalance.fill_rate", broker.last_fill_rate())
    if "--pnl" in argv:
        return

    today = datetime.now(NY).date()
    market_open = broker.is_open()
    if not market_open:
        print("market closed: orders will queue for the next open")

    targets, fc_vol, asof = compute_targets(unfinished_day=today if market_open else None)
    metrics.record_forecasts(fc_vol)
    print(f"signal as of {asof.date()}: gross target {targets.sum():.2f}x, "
          f"vol target {config.VOL_TARGET:.0%}")
    print("top weights:", targets.sort_values(ascending=False).head(5).round(3).to_dict())

    results, summary = rebalance(broker, targets, tag=rebalance_id(argv, today),
                                 market_open=market_open)
    for r in results:
        print(f"  {r.side:4} {r.symbol:5} ${r.notional:>10,.2f}  {r.status}")
    print(json.dumps(summary, indent=2))

    metrics.record_rebalance(results, summary)
    metrics.event("voltrade rebalance",
                  f"{summary['n_orders']} orders, ${summary['traded_notional']:,.0f} traded, "
                  f"queued for open: {summary['queued_for_open']}, "
                  f"fill rate {summary['fill_rate']}")


def run(argv):
    """Entry point shared by the CLI and scripts/ci_run.py. Always flushes metrics."""
    metrics = Metrics(tags=[f"mode:{'paper' if '--paper' in argv else 'dry_run'}"])
    try:
        main(argv, metrics)
    except Exception:
        metrics.event("voltrade bot failed", traceback.format_exc()[-2000:], alert_type="error")
        raise
    finally:
        metrics.flush()


if __name__ == "__main__":
    run(sys.argv[1:])
