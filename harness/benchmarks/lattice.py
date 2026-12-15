"""Random-sequential parity-modulated contact process with absorbing boundaries in state space."""
import numpy as np


def simulate(protocol, rule, paired=False, independent_streams=False):
    """Independent trajectories within each cell. Optionally share random numbers across rates."""
    if (type(paired) is not bool or type(independent_streams) is not bool
            or type(protocol["n_seeds"]) is not int or type(protocol["t_max"]) is not int
            or any(type(size) is not int for size in protocol["system_sizes"])):
        raise ValueError("Invalid sampling options or simulation dimensions")
    rates = np.array(protocol["lambda_scan"], dtype=float)
    sizes = np.array(protocol["system_sizes"], dtype=int)
    nr, nt = protocol["n_seeds"], protocol["t_max"]
    dt = rule["dt"]
    weights = rule["left_neighbor_weight"], rule["right_neighbor_weight"]
    parity = [rule["site_parity_scale"][s] for s in ("even", "odd")]
    if (rule["boundary_condition"] != "periodic" or rule["update_scheme"] != "random_sequential"
            or rule["initial_condition"] != "fully_active_for_each_trajectory"
            or rule["state_space"] != [0, 1]):
        raise ValueError("Unsupported process")
    if (rates.ndim != 1 or sizes.ndim != 1 or not len(rates) or not len(sizes)
            or not np.all(np.diff(sizes)>0) or np.any(sizes < 2) or nr < 1 or nt < 1 or not 0 < dt <= 1
            or not np.all(np.isfinite(rates) & (rates >= 0)) or not np.all(np.diff(rates) > 0)
            or not np.all(np.isfinite(weights+tuple(parity))) or min(*weights,*parity) < 0):
        raise ValueError("Invalid lattice simulation parameters")
    # Precompute the exact probability that a visited site is active after an update.
    # Pack the pre-update center, left and right into three bits, plus the parity bit.
    table = np.zeros((len(rates), 16))
    for key in range(16):
        neighbours = weights[0]*((key >> 1) & 1) + weights[1]*(key & 1)
        table[:,key] = (1-dt if key & 4 else np.minimum(1., rates * dt * parity[key >> 3] * neighbours))
    trajectories = np.empty((len(sizes), len(rates), nr, nt), dtype=float)
    rngs = np.random.SeedSequence(protocol["seed"]).spawn(len(sizes))
    batch = nr * len(rates)
    rows = np.arange(batch)
    series = rows // nr
    for k, length in enumerate(sizes):
        rng = np.random.default_rng(rngs[k])
        state = np.ones((batch,length), dtype=np.uint8)
        left = (np.arange(length)-1) % length
        right = (np.arange(length)+1) % length
        phase = ((np.arange(length) % 2)*8).astype(np.uint8)
        width = nr if paired else batch
        if independent_streams:
            streams = [np.random.default_rng(child) for child in rngs[k].spawn(width)]
        for t in range(nt):
            if independent_streams:
                sites = np.stack([stream.integers(0, length, length) for stream in streams], axis=1)
                draws = np.stack([stream.random(length) for stream in streams], axis=1)
            else:
                sites = rng.integers(0, length, (length,width))
                draws = rng.random((length,width))
            if paired:
                sites = np.tile(sites, (1,len(rates)))
                draws = np.tile(draws, (1,len(rates)))
            # Each visit sees all updates from earlier visits in the same sweep.
            for i, u in zip(sites, draws):
                key = phase[i] + 4*state[rows,i] + 2*state[rows,left[i]] + state[rows,right[i]]
                state[rows,i] = u < table[series,key]
            trajectories[k,:,:,t] = state.mean(axis=1).reshape(len(rates),nr)
    return trajectories
