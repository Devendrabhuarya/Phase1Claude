"""Reputation update and quarantine (Architecture README 6.7).

* Per-round score  sᵢ = TSᵢ if client i survived Multi-Krum, else 0.
* Reputation (EMA) rᵢ ← β·rᵢ + (1 − β)·sᵢ,  β = 0.8,  initial rᵢ = 0.5.
* If rᵢ < τ = 0.3 the client is quarantined for 5 rounds; afterwards it is
  re-admitted on probation with rᵢ = ``probation_value`` (README: τ).
* [NOT IN README] hysteresis: for ``grace_rounds`` rounds after release a client
  cannot fall below τ (it is held at τ). Releasing at exactly τ with no grace
  meant one weak round sent a client straight back into quarantine (seen on
  CICIoT2023: honest clients cycling quarantine -> 1 round -> quarantine).

Reputation lives in the ABAC attribute registry, so the next round's
admission decision uses it (closed loop).
"""

from __future__ import annotations

from typing import Mapping, Optional

from src.abac.registry import AttributeRegistry


class ReputationManager:
    """Updates reputations and quarantine fields of an :class:`AttributeRegistry`."""

    def __init__(self, registry: AttributeRegistry, beta: float, threshold: float,
                 quarantine_rounds: int, probation_value: float,
                 max_quarantined: Optional[int] = None, grace_rounds: int = 0):
        self.registry = registry
        self.beta, self.tau = beta, threshold
        self.quarantine_rounds, self.probation_value = quarantine_rounds, probation_value
        # [NOT IN README] at most this many clients in quarantine at once (None = no cap).
        self.max_quarantined = max_quarantined
        self.grace_rounds = int(grace_rounds)
        self._in_quarantine: set = set()
        self._grace_until: dict = {}     # client -> first round it can be quarantined again
        self.events: list = []           # (round, client_id, "quarantined" | "released")

    def release_expired(self, rnd: int) -> list:
        """Start of round ``rnd``: clients whose quarantine ended return on probation (r = τ)."""
        released = []
        for cid in sorted(self._in_quarantine):
            rec = self.registry.get(cid)
            if rec.quarantined_until < rnd:
                rec.reputation = self.probation_value
                self._in_quarantine.discard(cid)
                if self.grace_rounds > 0:
                    self._grace_until[cid] = rnd + self.grace_rounds
                released.append(cid)
                self.events.append((rnd, cid, "released"))
        return released

    def update(self, rnd: int, scores: Mapping[str, float]) -> list:
        """End of round ``rnd``: EMA update for every scored client; returns newly quarantined ids.

        With ``max_quarantined`` set, if more clients fall below τ than free
        quarantine slots, the lowest reputations are quarantined and the rest
        are held at τ (so ABAC still admits them). Without the cap, honest
        non-IID clients can all end up quarantined together, leaving rounds
        with no participants at all (seen on CICIoT2023).
        """
        below = []
        for cid, s in scores.items():
            rec = self.registry.get(cid)
            if rec is None:
                continue
            rec.reputation = self.beta * rec.reputation + (1 - self.beta) * float(s)
            if rec.reputation < self.tau and rnd < self._grace_until.get(cid, 0):
                rec.reputation = self.tau             # probation grace: held at tau
                self.events.append((rnd, cid, "held_grace"))
                continue
            if rec.reputation < self.tau and cid not in self._in_quarantine:
                below.append(cid)
        below.sort(key=lambda c: (self.registry.get(c).reputation, c))
        if self.max_quarantined is not None:
            free = max(0, self.max_quarantined - len(self._in_quarantine))
            for cid in below[free:]:
                self.registry.get(cid).reputation = self.tau
                self.events.append((rnd, cid, "held_at_tau"))
            below = below[:free]
        for cid in below:
            self.registry.get(cid).quarantined_until = rnd + self.quarantine_rounds
            self._in_quarantine.add(cid)
            self.events.append((rnd, cid, "quarantined"))
        return sorted(below)

    @property
    def quarantined(self) -> list:
        return sorted(self._in_quarantine)
