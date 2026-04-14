"""
Signal feed module — loads and serves geopolitical/macro signals.

In production this would pull from live news APIs and intelligence feeds.
For hackathon: returns rich mock data from data/geopolitical_signals.json.
"""

import json
import os
from models import Signal, SignalsResponse


DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "geopolitical_signals.json")


class SignalFeed:
    def __init__(self):
        self._signals: list[Signal] = []
        self._load()

    def _load(self):
        with open(DATA_FILE, "r") as f:
            raw = json.load(f)
        self._signals = [Signal(**s) for s in raw["signals"]]

    def get_signals(self) -> SignalsResponse:
        return SignalsResponse(signals=self._signals, total=len(self._signals))

    def get_by_category(self, category: str) -> list[Signal]:
        return [s for s in self._signals if s.category == category]

    def get_by_severity(self, severity: str) -> list[Signal]:
        return [s for s in self._signals if s.severity == severity]

    def get_relevant_signals(self, entities: list[str]) -> list[Signal]:
        """
        Filter signals whose affected_assets or affected_regions overlap
        with the given entity list. Used by the reasoning engine.
        """
        entities_lower = {e.lower() for e in entities}
        relevant = []
        for signal in self._signals:
            signal_terms = {
                t.lower()
                for t in signal.affected_assets + signal.affected_regions + [signal.title]
            }
            if entities_lower & signal_terms:
                relevant.append(signal)
        return relevant
