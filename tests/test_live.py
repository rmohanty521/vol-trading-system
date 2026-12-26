import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from voltrade.live import (
    AlpacaBroker, DryRunBroker, OrderResult, drop_unfinished_bar, plan_orders, rebalance,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run_bot import rebalance_id  # noqa: E402


def test_plan_orders_deltas_and_sells_first():
    targets = pd.Series({"AAA": 0.5, "BBB": 0.5})
    positions = {"AAA": 70_000.0, "CCC": 10_000.0}  # CCC is no longer wanted
    orders = plan_orders(targets, equity=100_000, positions=positions)

    assert [o[1] for o in orders] == ["sell", "sell", "buy"]
    as_dict = {(s, side): n for s, side, n in orders}
    assert as_dict[("AAA", "sell")] == pytest.approx(20_000)
    assert as_dict[("CCC", "sell")] == pytest.approx(10_000)
    assert as_dict[("BBB", "buy")] == pytest.approx(50_000)


def test_tiny_trades_are_skipped():
    targets = pd.Series({"AAA": 0.5})
    orders = plan_orders(targets, equity=100_000, positions={"AAA": 49_990.0})
    assert orders == []


def test_dry_run_sends_nothing_real():
    broker = DryRunBroker(equity=10_000)
    results, summary = rebalance(broker, pd.Series({"AAA": 0.6, "BBB": 0.6}))
    assert summary["n_orders"] == 2
    assert summary["traded_notional"] == pytest.approx(12_000)
    assert all(r.status == "dry_run" for r in results)


class FakeAlpaca:
    """Stands in for AlpacaBroker: remembers order ids and rejects repeats."""

    def __init__(self):
        self.sent = {}
        self.fill_checks = 0

    def equity(self):
        return 100_000.0

    def positions(self):
        return {}

    def sent_symbols(self, tag):
        return {s for t, s in self.sent if t == tag}

    def submit(self, symbol, side, notional, tag=""):
        assert (tag, symbol) not in self.sent, "Alpaca rejects a repeated order id"
        self.sent[(tag, symbol)] = notional
        return OrderResult(symbol, side, notional, order_id="x", status="accepted", latency_ms=5)

    def check_fill(self, res):
        self.fill_checks += 1
        res.filled, res.status = True, "filled"
        return res


TARGETS = pd.Series({"AAA": 0.6, "BBB": 0.4})


def test_closed_market_queues_orders_instead_of_skipping():
    broker = FakeAlpaca()
    results, summary = rebalance(broker, TARGETS, fill_wait_s=0, tag="2026-12-25", market_open=False)
    assert summary["n_orders"] == 2 and summary["queued_for_open"]
    assert summary["fill_rate"] is None and broker.fill_checks == 0
    assert all(r.status == "accepted" for r in results)


def test_open_market_checks_fills():
    broker = FakeAlpaca()
    _, summary = rebalance(broker, TARGETS, fill_wait_s=0, tag="2026-12-25", market_open=True)
    assert summary["fill_rate"] == 1.0 and not summary["queued_for_open"]


def test_same_rebalance_twice_trades_once():
    broker = FakeAlpaca()
    rebalance(broker, TARGETS, tag="2026-12-25", market_open=False)
    _, again = rebalance(broker, TARGETS, tag="2026-12-25", market_open=False)
    assert again["n_orders"] == 0
    _, next_week = rebalance(broker, TARGETS, tag="2027-01-01", market_open=False)
    assert next_week["n_orders"] == 2


def test_unfinished_bar_is_dropped():
    px = pd.DataFrame({"x": [1, 2]}, index=pd.to_datetime(["2026-12-24", "2026-12-28"]))
    assert list(drop_unfinished_bar(px, date(2026, 12, 28))["x"]) == [1]


def _alpaca(orders):
    broker = AlpacaBroker.__new__(AlpacaBroker)  # skip __init__: no keys needed
    broker.client = SimpleNamespace(
        get_orders=lambda req: orders,
        submit_order=lambda order_data: SimpleNamespace(
            id="1", status=SimpleNamespace(value="accepted"), req=order_data),
    )
    return broker


def _order(cid, status):
    return SimpleNamespace(client_order_id=cid, symbol=cid.rsplit("-", 1)[1],
                           status=SimpleNamespace(value=status))


def test_alpaca_reads_only_its_own_orders():
    broker = _alpaca([
        _order("voltrade-2026-12-25-AAA", "filled"), _order("voltrade-2026-12-25-BBB", "canceled"),
        _order("voltrade-2026-12-18-CCC", "filled"), _order("manual-DDD", "new"),
    ])
    assert broker.sent_symbols("2026-12-25") == {"AAA", "BBB"}
    assert broker.last_fill_rate() == 0.5


def test_fill_rate_waits_for_queued_orders():
    assert _alpaca([_order("voltrade-2026-12-25-AAA", "accepted")]).last_fill_rate() is None
    assert _alpaca([]).last_fill_rate() is None


def test_real_order_request_is_valid():
    res = _alpaca([]).submit("AAPL", "buy", 1234.567, tag="2026-12-25")
    assert res.status == "accepted" and res.notional == 1234.57


def test_rebalance_id():
    assert rebalance_id(["--paper", "--id=2026-12-25"], date(2026, 12, 26)) == "2026-12-25"
    assert rebalance_id([], date(2026, 12, 26)) == "2026w52"
