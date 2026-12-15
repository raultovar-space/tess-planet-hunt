"""Single events seen on several different stars at the same time are spacecraft systematics, not planets."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vet_all import COINCIDENT_MIN, coincident_counts  # noqa: E402


def test_coincident_counts():
    ev = [(1, 3642.00), (2, 3642.10), (3, 3641.90), (4, 2000.0), (4, 2000.1), (5, 2500.0)]
    n = coincident_counts(ev)
    assert n[(1, 3642.00)] == 3 >= COINCIDENT_MIN      # three stars at once: vetoed
    assert n[(4, 2000.0)] == 1 < COINCIDENT_MIN        # same star twice counts once: kept
    assert n[(5, 2500.0)] == 1


if __name__ == "__main__":
    test_coincident_counts()
    print("ok")
