"""Batched physics: many MuJoCo simulations advanced in parallel under held servo commands
(`BatchPhysics`), restorable exactly from saved INTEGRATION snapshots."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from .errors import RuntimeFault

INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION  # saved snapshots; includes ctrl


class BatchPhysics:
    """Engine interface: a batch of simulations advanced under held servo commands.

    CPU implementation: one persistent MjData per environment, stepped in parallel by a
    thread pool (MuJoCo releases the GIL in mj_step). Persistent data keeps each
    environment's solver warm start, so stepping is bit-identical to a single live
    simulation and to the frozen evaluator. (`mujoco.rollout` restarts the warm start
    on every call, which differs by about 1e-9 per control step.)
    """

    def __init__(self, model, batch, threads):
        if not 1 <= batch <= 65536 or not 1 <= threads <= 64:
            raise RuntimeFault("invalid_batch", "Use 1..65536 environments and 1..64 threads")
        self.model, self.batch = model, batch
        self.datas = [mujoco.MjData(model) for _ in range(batch)]
        self.chunks = np.array_split(np.arange(batch), min(threads, batch))
        self.pool = ThreadPoolExecutor(max_workers=len(self.chunks))

    def set_state(self, indices, integration_states):
        """Restore environments exactly from saved INTEGRATION snapshots (incl. commands).

        Validates everything first, so a bad request changes no environment."""
        indices = [int(i) for i in indices]
        states = [np.asarray(s, dtype=float) for s in integration_states]
        size = mujoco.mj_stateSize(self.model, INTEGRATION)
        if len(indices) != len(states):
            raise RuntimeFault("invalid_state", "One saved state per environment index")
        if any(not 0 <= i < self.batch for i in indices) or len(set(indices)) != len(indices):
            raise RuntimeFault("invalid_state", f"Indices must be distinct, in 0..{self.batch - 1}")
        if any(s.shape != (size,) for s in states):
            raise RuntimeFault("invalid_state", f"Saved states must have {size} values")
        for index, state in zip(indices, states, strict=True):
            data = self.datas[index]
            mujoco.mj_resetData(self.model, data)
            mujoco.mj_setState(self.model, data, state, INTEGRATION)
            mujoco.mj_forward(self.model, data)

    def step(self, ctrl, nstep):
        """Hold `ctrl` (B, nu) for `nstep` physics steps. Returns:

        time (B, nstep), qpos (B, nstep, nq), qvel (B, nstep, nv): after each step;
        sensordata (B, nstep, nsensordata): computed inside each step, i.e. contacts at
            the state before that step's integration (what the evaluator samples after
            each mj_step);
        final_sensordata (B, nsensordata): from mj_forward on the final state, as the
            evaluator measures it. mj_forward does not change the trajectory."""
        ctrl = np.asarray(ctrl, dtype=float)
        if ctrl.shape != (self.batch, self.model.nu):
            raise RuntimeFault("invalid_ctrl", f"Commands must be ({self.batch}, {self.model.nu})")
        if not 1 <= nstep <= 1000:
            raise RuntimeFault("invalid_nstep", "Use 1..1000 physics steps")
        m = self.model
        out = {
            "time": np.empty((self.batch, nstep)),
            "qpos": np.empty((self.batch, nstep, m.nq)),
            "qvel": np.empty((self.batch, nstep, m.nv)),
            "sensordata": np.empty((self.batch, nstep, m.nsensordata)),
            "final_sensordata": np.empty((self.batch, m.nsensordata)),
        }

        def run(indices):
            for i in indices:
                data = self.datas[i]
                data.ctrl[:] = ctrl[i]
                for k in range(nstep):
                    mujoco.mj_step(m, data)
                    out["time"][i, k] = data.time
                    out["qpos"][i, k] = data.qpos
                    out["qvel"][i, k] = data.qvel
                    out["sensordata"][i, k] = data.sensordata
                mujoco.mj_forward(m, data)
                out["final_sensordata"][i] = data.sensordata

        list(self.pool.map(run, self.chunks))
        return out

    def current(self, indices):
        """The current state of some environments, as `step` reports a final state:
        time (n,), qpos (n, nq), qvel (n, nv), sensordata (n, nsensordata), ctrl (n, nu)."""
        datas = [self.datas[i] for i in indices]
        return {
            "time": np.array([d.time for d in datas]),
            "qpos": np.array([d.qpos for d in datas]),
            "qvel": np.array([d.qvel for d in datas]),
            "sensordata": np.array([d.sensordata for d in datas]),
            "ctrl": np.array([d.ctrl for d in datas]),
        }

    def get_state(self, indices):
        """Exact INTEGRATION snapshots (incl. servo commands), restorable by `set_state`."""
        size = mujoco.mj_stateSize(self.model, INTEGRATION)
        states = np.empty((len(indices), size))
        for row, index in enumerate(indices):
            mujoco.mj_getState(self.model, self.datas[index], states[row], INTEGRATION)
        return states

    def close(self):
        self.pool.shutdown()
