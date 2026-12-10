"""What the time-step plan (``ashen.tstep_plan``) is built from: how the
GMRES iteration count grows with the time step, and which jobs compare.

The limit that matters is the solver's: a step fails when GMRES does not
converge in ``gmres_max_iter`` iterations (see ``ashen.tstep_history``). Its
iteration count N rises with the time step dt, and steeply near the limit:
for preconditioned GMRES, N ~ ln(tol) / ln(rho) with a convergence factor rho
growing with dt times the coupling the preconditioner leaves out, so N runs
away as rho -> 1. Locally that is N ~ dt^q. The exponent is measured where
the same state was stepped with two time steps (a crashed job and its
restart at a smaller step, matched by start time): in the qa2.1_g1.8,
eta = 1e-5 run, dt = 1 against dt = 0.5 gave 200 against 44 iterations
(q ~ 2.2) where both refactorised every step.

A step that took N iterations at dt would take N_target at about
dt * (N_target / N)^(1/q).

Everything is in JOREK time units (t0 = sqrt(mu0 rho0)).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ashen.namelist import NamelistError, effective_fields, normalise_key
from ashen.tstep_history import SOLVER_KEYS, JobHistory, auto_families, format_families

__all__ = ["Pair", "find_pairs", "exponent_range", "planned_settings", "mode_families",
           "restart_time"]

#: q (N ~ dt^q) assumed with no same-time pairs to measure it from.
Q_ASSUMED = (1.0, 3.0)
#: Measured q is kept within this range: a pair of small counts can give anything.
Q_BOUNDS = (0.5, 6.0)
#: Pairs need both counts at least this: one or two iterations measure nothing.
MIN_PAIR_ITERS = 5
#: Steps with fewer iterations than this are not extrapolated from on their
#: own: the count is at its floor. (tstep_plan.MAX_GROWTH still bounds them.)
MIN_ITERS = 3
#: Steps before the restart time counted as "the state it starts from".
RECENT_STEPS = 50


@dataclass(frozen=True)
class Pair:
    """One state stepped with two time steps."""

    t: float
    dt_a: float
    n_a: int
    dt_b: float
    n_b: int
    fresh: bool                #: both steps refactorised the preconditioner

    @property
    def q(self) -> float:
        return math.log(self.n_a / self.n_b) / math.log(self.dt_a / self.dt_b)


# =============================================================================
# Same-time pairs and the exponent q
# =============================================================================


def _same_time(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a))


def find_pairs(jobs: list[JobHistory]) -> list[Pair]:
    """Steps of two jobs (same solver settings, different time steps) that
    started from the same time. A step that failed is left out: it only
    says N >= the cap."""
    pairs = []
    for i, a in enumerate(jobs):
        for b in jobs[i + 1:]:
            if a.solver_key() != b.solver_key():
                continue
            ta, tb = a.t_start, b.t_start
            fa, fb = a.failed_step(), b.failed_step()
            for ia in range(len(ta)):
                if ia == fa:
                    continue
                ib = int(np.searchsorted(tb, ta[ia] - 1e-6 * max(1.0, abs(ta[ia]))))
                if ib >= len(tb) or ib == fb or not _same_time(ta[ia], tb[ib]):
                    continue
                if _same_time(a.dt[ia], b.dt[ib]):
                    continue
                na, nb = int(a.iters[ia]), int(b.iters[ib])
                if na < MIN_PAIR_ITERS or nb < MIN_PAIR_ITERS:
                    continue
                pairs.append(Pair(float(ta[ia]), float(a.dt[ia]), na, float(b.dt[ib]), nb,
                                  bool(a.refactor[ia] and b.refactor[ib])))
    return pairs


def exponent_range(pairs: list[Pair]) -> tuple[tuple[float, float], str] | None:
    """(q_low, q_high) and where it came from, None without pairs. Pairs where
    both steps refactorised are used if there are any: a reused, staler
    preconditioner adds iterations to one side only."""
    if not pairs:
        return None
    fresh = [p for p in pairs if p.fresh]
    use = fresh or pairs
    qs = np.clip([p.q for p in use], *Q_BOUNDS)
    what = "both refactorised" if fresh else "preconditioner reused on one side"
    return (float(qs.min()), float(qs.max())), f"{len(use)} same-time pair(s), {what}"


# =============================================================================
# Limits
# =============================================================================


def _step_limit(dt: float, n: int, n_target: float, q: tuple[float, float],
                failed: bool) -> float:
    """The time step at which a step that took n iterations at dt would take
    n_target, on the safe side of q. A failed step's n is a lower bound
    (it is the cap), which the smallest q already treats safely."""
    q_low, q_high = q
    if failed or n >= n_target:
        return dt * (n_target / max(n, 1)) ** (1.0 / q_low)
    return dt * (n_target / max(n, MIN_ITERS)) ** (1.0 / q_high)


def _comparable(jobs: list[JobHistory], planned: dict) -> tuple[list[JobHistory], list[str]]:
    """The jobs whose iteration counts compare with the planned run's, and
    notes on those left out. A setting the planned namelist does not give is
    not compared."""
    keep, notes = [], []
    for job in jobs:
        differ = [f"{k} {job.params.get(k)!r} vs {_planned_value(planned, k, job)!r}"
                  for k in SOLVER_KEYS
                  if _planned_value(planned, k, job) is not None and job.params.get(k) is not None
                  and not _equal(job.params.get(k), _planned_value(planned, k, job))]
        if differ:
            notes.append(f"{job.source} left out, solver settings differ: {', '.join(differ)}")
        else:
            keep.append(job)
    return keep, notes


def _planned_value(planned: dict, key: str, job: JobHistory):
    """The planned setting ``key`` in the form the job's log gives it. The
    default mode families ("auto") depend on n_tor, taken from the job:
    a job with another n_tor differs in n_tor anyway."""
    value = planned.get(key)
    if key == "pc_families" and value == "auto":
        n_tor = job.params.get("n_tor")
        return auto_families(int(n_tor)) if isinstance(n_tor, (int, float)) else None
    return value


def _equal(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9)
    return str(a).strip().lower() == str(b).strip().lower()


def planned_settings(run_dir: Path, *, restart: bool, options: dict | None = None) -> dict:
    """The solver settings the next job will run with, from in_main_r (a
    restart) or in_main, for what they give. ``options``: the shotfile's
    namelist_options, which preparing the folder writes over them (a plan
    is made before the folder is prepared again)."""
    path = run_dir / ("in_main_r" if restart else "in_main")
    try:
        fields = effective_fields(path)
    except (OSError, NamelistError):
        if not options:
            return {}
        fields = {}
    for key, value in (options or {}).items():
        if isinstance(key, str):
            fields[normalise_key(key)] = value
    names = {"gmres_tol": "gmres_tol", "gmres_4": "gmres_4", "gmres_m": "gmres_m",
             "iter_precon": "iter_precon", "time_evol_scheme": "time_evol_scheme",
             "n_radial": "n_radial", "n_pol": "n_pol", "gmres_max_iter": "gmres_max_iter"}
    planned = {key: fields[normalise_key(name)] for key, name in names.items()
               if normalise_key(name) in fields}
    if fields.get("use_strumpack") is True:
        planned["solver"] = "strumpack"
    elif fields.get("use_mumps") is True:
        planned["solver"] = "mumps"
    elif fields.get("use_pastix") is True:
        planned["solver"] = "pastix"
    families = mode_families(fields)
    if families is not None:
        planned["pc_families"] = families
    return planned


_FAMILY_KEY = re.compile(r"^mode_families_modes\((\d+),(\d*)(?::(\d*))?\)$")
_COUNT_KEY = re.compile(r"^modes_per_family\((\d+)\)$")


def _as_list(value) -> list:
    return list(value) if isinstance(value, (list, tuple)) else [value]


def mode_families(fields: dict) -> str | None:
    """The preconditioner's mode families the namelist fields (normalised
    keys) set: "auto" for JOREK's default (autodistribute_modes, which
    preset_parameters.f90 turns on), else the layout ("1,2,3,4,5" for one
    family of five; see tstep_history.format_families). None where the
    families are set in a form not read here, as whole arrays: then they are
    not compared."""
    if fields.get("autodistribute_modes") is not False:
        return "auto"
    n_families = fields.get("n_mode_families")
    if not isinstance(n_families, int) or n_families < 1:
        return None
    counts: dict[int, int] = {}
    if "modes_per_family" in fields:
        counts = {i + 1: c for i, c in enumerate(_as_list(fields["modes_per_family"]))}
    modes: dict[int, dict[int, int]] = {}
    for key, value in fields.items():
        m = _COUNT_KEY.match(key)
        if m:
            counts[int(m.group(1))] = value
            continue
        m = _FAMILY_KEY.match(key)
        if m:
            first = int(m.group(2)) if m.group(2) else 1
            for j, mode in enumerate(_as_list(value)):
                modes.setdefault(int(m.group(1)), {})[first + j] = mode
    families = []
    for i in range(1, n_families + 1):
        have = modes.get(i, {})
        count = counts.get(i, len(have))
        if not isinstance(count, int) or count < 1 or any(j not in have for j in range(1, count + 1)):
            return None
        families.append([have[j] for j in range(1, count + 1)])
    try:
        return format_families(families)
    except (TypeError, ValueError):
        return None


def restart_time(run_dir: Path) -> float | None:
    """The time JOREK will restart from: jorek_restart.h5's t_now. None if
    there is no restart file (a new run) or it cannot be read."""
    path = run_dir / "jorek_restart.h5"
    if not path.is_file():
        return None
    try:
        import h5py  # lazy, as elsewhere: the package imports without it

        with h5py.File(path, "r") as f:
            return float(np.asarray(f["t_now"]).ravel()[0])
    except (OSError, KeyError, ImportError, ValueError):
        return None


def _round_down(dt: float) -> float:
    """Two significant figures, rounded down: a suggestion never rounds up."""
    if dt <= 0:
        return dt
    scale = 10 ** (math.floor(math.log10(dt)) - 1)
    return math.floor(dt / scale + 1e-9) * scale
