"""Tests for nbachallenge.power: the batches make the five cases in batch order."""

from nbachallenge import power, sdt


def test_combine_joins_the_batches_of_each_case_in_order() -> None:
    done = {(c, b): [float(c), sdt.CRIT_MIX + 1 if b == 0 else 0.0] for c in range(5) for b in reversed(range(power.BATCHES))}
    r = power.combine(done)
    assert list(r) == ["0.2", "0.3", "0.4", "0.3 rho -0.5", "0.3 rho +0.5"]
    assert r["0.4"]["lrs"][:4] == [2.0, sdt.CRIT_MIX + 1, 2.0, 0.0] and r["0.4"]["reps"] == 50
    assert r["0.2"]["power"] == 1 / 50 and r["0.3 rho -0.5"]["rho"] == -0.5
