from __future__ import annotations

from collections.abc import Callable
from typing import Any


def as_backtrader(factory: Callable[..., Any], **params: Any):
    import backtrader as bt

    class SignalAdapter(bt.Strategy):
        def __init__(self) -> None:
            self.signal = factory(**params)

        def next(self) -> None:
            target = self.signal.on_data(float(self.data.close[0]))
            self.order_target_percent(target=target)

    SignalAdapter.__name__ = f"{getattr(factory, '__name__', 'Signal')}BT"
    return SignalAdapter
