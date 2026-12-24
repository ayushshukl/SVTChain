"""Dataset ingestion, alignment, audit, and scenario construction.

The package deliberately keeps measured observations separate from derived
scenario values.  In particular, ACN locations are behavior pools and are not
represented as physically synchronized microgrids.
"""

from .acn_loader import (
    CANONICAL_SESSION_COLUMNS,
    ACNSessionParseError,
    discover_acn_files,
    load_acn_sessions,
    load_acn_trace,
)
from .alignment import (
    assert_complete_sessions,
    assert_same_requested_energy,
    canonical_requested_energy,
    select_complete_sessions,
)
from .floating_pv_loader import FloatingPVUnavailableError, load_floating_pv
from .india_pv_loader import aggregate_india_pv, load_india_pv
from .nsrdb_loader import load_nsrdb, read_nsrdb_csv
from .scenario_builder import (
    MICROGRID_IDS,
    Scenario,
    build_five_microgrid_scenario,
    build_uncontrolled_ev_profile,
)

__all__ = [
    "ACNSessionParseError",
    "CANONICAL_SESSION_COLUMNS",
    "FloatingPVUnavailableError",
    "MICROGRID_IDS",
    "Scenario",
    "aggregate_india_pv",
    "assert_complete_sessions",
    "assert_same_requested_energy",
    "build_five_microgrid_scenario",
    "build_uncontrolled_ev_profile",
    "canonical_requested_energy",
    "discover_acn_files",
    "load_acn_sessions",
    "load_acn_trace",
    "load_floating_pv",
    "load_india_pv",
    "load_nsrdb",
    "read_nsrdb_csv",
    "select_complete_sessions",
]
