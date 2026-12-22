import math

from .units import dbm_to_watt, km_to_m


def shannon_rate(
    distance: float,
    bandwidth_mhz: float = 20.0,
    tx_power_dbm: float = 46.0,
    noise_dbm: float = -100.0,
    path_loss_alpha: float = 4.0,
    interference_dbm: float | None = None,
    distance_unit: str = "km",
) -> float:
    """Wireless rate in Mbps (Eq. 1 in IEEE IoTJ 2023).

    ``distance`` is expressed in ``distance_unit`` (km by default), powers are
    dBm, bandwidth is MHz.  Conversion to SI happens internally.
    """
    d_m = km_to_m(distance) if distance_unit == "km" else float(distance)
    d_m = max(d_m, 1.0)
    p_watt = dbm_to_watt(tx_power_dbm)
    noise_watt = dbm_to_watt(noise_dbm)
    interference_watt = 0.0 if interference_dbm is None else dbm_to_watt(interference_dbm)
    snr = p_watt * (d_m ** (-float(path_loss_alpha))) / (noise_watt + interference_watt)
    bps = float(bandwidth_mhz) * 1e6 * math.log2(1.0 + snr)
    return bps / 1e6
