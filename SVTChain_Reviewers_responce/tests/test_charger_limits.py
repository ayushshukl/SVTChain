import unittest

import pandas as pd

from _bootstrap import ROOT  # noqa: F401
from objective3.scheduling.state import EVSession


class ChargerLimitTest(unittest.TestCase):
    def test_delivery_is_clipped_to_slot_limit(self):
        session = EVSession("s", "MG1", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01 01:00"), 5, 5, 4, "UTC", "x")
        self.assertAlmostEqual(session.deliver(10, 0.25), 1.0)


if __name__ == "__main__":
    unittest.main()



def test_urgency_score_is_bounded_at_deadline_capacity_limit() -> None:
    from objective3.scheduling.urgency import urgency_score

    timestamp = pd.Timestamp("2020-01-01T00:00:00Z")
    session = EVSession(
        session_id="urgent",
        microgrid_id="MG1",
        arrival=timestamp,
        departure=timestamp + pd.Timedelta(minutes=15),
        requested_energy_kwh=1.75,
        observed_delivered_energy_kwh=1.75,
        max_charging_kw=7.0,
        timezone="UTC",
        source_file="unit-test",
    )
    assert urgency_score(session, timestamp, 15) == 1.0
