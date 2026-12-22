from dataclasses import dataclass

QUEUE_SEMANTICS = ("cpu_backlog", "busy_until")


@dataclass
class DelayBreakdown:
    tx_in: float
    wait_queue: float
    exec_time: float
    tx_out: float
    total_delay: float
    new_queue: float


def compute_local_delay(cpu_cycles: float, q_local: float, f_local: float) -> DelayBreakdown:
    exec_time = cpu_cycles / f_local
    new_q = q_local + exec_time
    return DelayBreakdown(
        tx_in=0.0,
        wait_queue=q_local,
        exec_time=exec_time,
        tx_out=0.0,
        total_delay=new_q,
        new_queue=new_q,
    )


def compute_vehicle_delay(
    cpu_cycles: float,
    size_in: float,
    size_out: float,
    q_vehicle: float,
    f_vehicle: float,
    rate_in: float,
    rate_out: float,
    queue_semantics: str = "cpu_backlog",
) -> DelayBreakdown:
    """Delay for a vehicular server, Eq. (10)-(11).

    Sizes are in megabits and rates in Mbps, so all times are seconds.
    ``cpu_backlog`` (paper) keeps Q as remaining CPU work:
        Q_new = max(0, Q - D_b2s) + D_e
    ``busy_until`` keeps Q as the instant the server becomes free:
        Q_new = max(D_b2s, Q) + D_e
    """
    if queue_semantics not in QUEUE_SEMANTICS:
        raise ValueError(f"Unsupported queue_semantics: {queue_semantics}")
    tx_in = size_in / rate_in
    exec_time = cpu_cycles / f_vehicle
    wait_q = max(0.0, q_vehicle - tx_in)
    tx_out = size_out / rate_out
    total = tx_in + wait_q + exec_time + tx_out
    if queue_semantics == "cpu_backlog":
        new_q = wait_q + exec_time
    else:
        new_q = max(tx_in, q_vehicle) + exec_time
    return DelayBreakdown(
        tx_in=tx_in,
        wait_queue=wait_q,
        exec_time=exec_time,
        tx_out=tx_out,
        total_delay=total,
        new_queue=new_q,
    )


def compute_cloud_delay(
    cpu_cycles: float,
    size_in: float,
    size_out: float,
    f_cloud: float,
    backhaul_mbps: float,
) -> DelayBreakdown:
    tx_in = size_in / backhaul_mbps
    tx_out = size_out / backhaul_mbps
    exec_time = cpu_cycles / f_cloud
    total = tx_in + tx_out + exec_time
    return DelayBreakdown(
        tx_in=tx_in,
        wait_queue=0.0,
        exec_time=exec_time,
        tx_out=tx_out,
        total_delay=total,
        new_queue=0.0,
    )


def compute_tolerance(delay: float, deadline: float) -> float:
    return max(0.0, delay - deadline)


def compute_reward(delay: float, deadline: float, mode: str = "negative_tolerance") -> float:
    tol = compute_tolerance(delay, deadline)
    if mode == "negative_tolerance":
        return -tol
    if mode == "tolerance":
        return tol
    raise ValueError(f"Unsupported reward_mode: {mode}")
