"""Explicit unit conversions.

All internal physics uses SI-style units: metres, watts, hertz, seconds and
bits.  Public helper functions convert the units used by the paper (Table I)
and by the simulator config into those internal units.
"""

import math


def dbm_to_watt(dbm: float) -> float:
    return 10.0 ** (float(dbm) / 10.0) / 1000.0


def watt_to_dbm(watt: float) -> float:
    return 10.0 * math.log10(float(watt) * 1000.0)


def km_to_m(km: float) -> float:
    return float(km) * 1000.0


def m_to_km(m: float) -> float:
    return float(m) / 1000.0


def megabyte_to_megabit(mb: float) -> float:
    """Megabytes -> megabits (1 MB = 8 Mb)."""
    return float(mb) * 8.0


def kilobyte_to_megabit(kb: float) -> float:
    """Kilobytes -> megabits (1 KB = 8 Kb = 0.008 Mb)."""
    return float(kb) * 8.0 / 1000.0


def megabyte_to_kilobyte(mb: float) -> float:
    return float(mb) * 1000.0


def mbps_to_bps(mbps: float) -> float:
    return float(mbps) * 1e6


def bps_to_mbps(bps: float) -> float:
    return float(bps) / 1e6
