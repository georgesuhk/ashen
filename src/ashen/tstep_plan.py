"""Planning JOREK's time steps as a sequence of stages.

JOREK takes up to ten stages, ``tstep_n`` / ``nstep_n`` (jorek2_main.f90:
``do jstep = 1, 10``), so one job can run its linear phase at a large step
and its nonlinear phase at a small one. This module plans that sequence
from the GMRES iteration counts on record (``ashen.tstep_history``).

**What limits a step.** The limit is the solver's, as in
``ashen.tstep_suggest``: a step fails when GMRES does not converge in
``gmres_max_iter`` iterations, and its count N grows with the step as N ~
dt^q. A step that took N iterations at dt allows about dt * (N_target /
N)^(1/q), N_target = tstep_safety * gmres_max_iter, and never more than
MAX_GROWTH times dt: beyond that the record says nothing.

**When it binds.** The count rises steeply where the run turns nonlinear.
Over the campaign's runs (Columbia/NL_kinks, 2026-12-09) the first hard
steps came between about 1/gamma before and 4/gamma after the onset that
``tstep_history.linear_growth`` finds, at onsets from t = 30 to over 3000. So
another run's steps are placed on this run's time line by their phase:

- steps more than STARTUP_EFOLDS / gamma before that run's onset keep their
  own time: the start-up transients (the RE fluid settling, t of order 10)
  happen at the same time in every run;
- later steps are placed at this run's onset plus their time after their
  run's onset, times gamma_theirs / gamma_ours (within STRETCH_RANGE): a
  slower-growing run spends longer in each phase.

**Whose steps.** Only jobs whose counts compare: the same solver settings
and grid (``tstep_history.SOLVER_KEYS``, the preconditioner's mode families
among them), the same with_refluid, and the
same build class (``tstep_history.build_class``: -O0 against optimised,
from the compile flags JOREK writes in each log and carries in the binary).
Of those, the NEIGHBOURS tracks nearest in the run's parameters (equilibrium,
eta, density, and each job's own RE transport settings: re_adv_fact, Dre_*,
tgnum_nre); a track is one run's jobs with one set of settings. A copied
log counts once. For a restart, the run's own steps ahead of the restart
time come first, and the others fill in where it has none.

**The onset and gamma of this run.** Measured, for a restart past its onset.
A restart still linear: gamma from its own record, and the onset from the
energy it has reached (it grows as exp(2 gamma t) up to
``tstep_history.NONLINEAR_ONSET``). A new run: the earliest onset of runs with
the same equilibrium (same build first, then any), and gamma their median.
An estimated onset is moved ONSET_MARGIN_EFOLDS / gamma earlier.

**The sequence.** The allowed step on a grid over the job's span is the
smallest of every placed step's limit there, of tstep_accuracy / gamma, and
of half the step of a NaN crash ahead. Where nothing is on record the
neighbouring values' smaller one holds, and after the last record the
smallest since the onset. The stages are the at most MAX_STAGES pieces of
constant step under that curve that take the fewest steps, each step
rounded down to two figures. A stage never takes more than MAX_STEP_RATIO
times the step before it (nor the restart's last step): variable-step
Gears (BDF2, ``zeta = 2 tstep / (tstep + tstep_prev)``) is zero-stable for a
ratio below 1 + sqrt(2). A larger rise goes through a ramp of RAMP_STEPS
steps at each doubling.

Everything is in JOREK time units (t0 = sqrt(mu0 rho0)).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ashen.tstep_history import (
    NONLINEAR_ONSET, RECORD_FILE, JobHistory, RunHistory, _VERSION as RECORD_VERSION,
    build_class,
    find_histories, harvest, load_history,
)
from ashen.tstep_suggest import (
    MIN_ITERS, Q_ASSUMED, RECENT_STEPS, _comparable, _round_down, exponent_range, find_pairs,
    planned_settings, restart_time,
)

__all__ = ["Settings", "Stage", "Plan", "plan", "format_plan", "planned_features",
           "exe_build", "MAX_STAGES"]

#: JOREK's stages: jorek2_main.f90 loops ``do jstep = 1, 10``.
MAX_STAGES = 10
#: A stage's step is at most this times the step before it (see the module docstring).
MAX_STEP_RATIO = 2.0
#: Steps in each stage of a ramp up.
RAMP_STEPS = 10
#: A placed step allows at most this times its own step.
MAX_GROWTH = 2.0
#: Cells of the grid the allowed step is found on.
N_CELLS = 400
#: Tracks (one run, one set of settings) of other runs used.
NEIGHBOURS = 3
#: Steps this many e-folds (1/gamma) before their run's onset keep their own time.
STARTUP_EFOLDS = 3.0
#: An estimated onset is moved this many e-folds earlier.
ONSET_MARGIN_EFOLDS = 2.0
#: Growth rates below this (1/t0) are taken as failed fits, not as rates.
GAMMA_MIN = 1e-3
#: gamma_theirs / gamma_ours is kept in this range when placing their steps.
STRETCH_RANGE = (0.5, 20.0)
#: Diffusion coefficients below this count as none, on the log scale of the distance.
D_FLOOR = 1e-6


@dataclass(frozen=True)
class Settings:
    safety: float = 0.7        #: N_target = safety * gmres_max_iter (shotfile tstep_safety)
    accuracy: float = 0.1      #: dt <= accuracy / gamma (shotfile tstep_accuracy)


@dataclass
class Stage:
    dt: float
    nstep: int
    t_from: float
    why: str = ""

    @property
    def t_to(self) -> float:
        return self.t_from + self.dt * self.nstep


@dataclass
class Plan:
    run_dir: Path
    t_start: float
    span: float
    stages: list[Stage] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    build: str | None = None
    onset: float | None = None
    onset_source: str = ""
    gamma: float | None = None
    gamma_source: str = ""
    q: tuple[float, float] = Q_ASSUMED
    q_source: str = ""
    n_target: float | None = None
    max_iter: int | None = None
    tracks: list[str] = field(default_factory=list)

    @property
    def tstep_n(self) -> list[float]:
        return [s.dt for s in self.stages]

    @property
    def nstep_n(self) -> list[int]:
        return [s.nstep for s in self.stages]


# =============================================================================
# What is planned: build and parameters
# =============================================================================


_FLAGS_IN_BINARY = re.compile(rb"[\x20-\x7e]*-fpp[\x20-\x7e]*")


def exe_build(path: Path | str) -> tuple[str | None, str]:
    """The build class of a JOREK binary, from the compile flags it carries
    (the string its log prints as ``compile_flags``), and the flags. (None,
    reason) if the file cannot be read or holds no such string."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        return None, f"{path} not readable: {exc}"
    marker = data.find(b"-qopenmp")
    candidates = []
    if marker >= 0:
        start = marker
        while start > 0 and 0x20 <= data[start - 1] <= 0x7e:
            start -= 1
        end = marker
        while end < len(data) and 0x20 <= data[end] <= 0x7e:
            end += 1
        candidates.append(data[start:end])
    candidates += [m.group(0) for m in _FLAGS_IN_BINARY.finditer(data)
                   if b"-r8" in m.group(0) or b"-fdefault-real-8" in m.group(0)]
    for flags in candidates:
        text = flags.decode("ascii", "replace").strip()
        if re.search(r"(?:^|\s)-O", text) or "-fpp" in text:
            return build_class(text), text
    return None, f"no compile flags found in {path.name}"


def _log_d(value) -> float:
    return math.log10(max(float(value), D_FLOOR))


def planned_features(shot) -> dict:
    """The planned run's parameters, for finding runs like it: from a
    ShotParams (or anything with its attributes), namelist_options winning
    over the shotfile's own fields, as they do in in_main."""
    options = {k.lower(): v for k, v in (getattr(shot, "namelist_options", None) or {}).items()
               if isinstance(k, str)}

    def get(name):
        if name.lower() in options:
            return options[name.lower()]
        return getattr(shot, name, None)

    out = {}
    if get("eta"):
        out["log_eta"] = math.log10(float(get("eta")))
    if get("rho_const"):
        out["log_n0"] = math.log10(float(get("rho_const")))
    for key in ("qa", "g"):
        if get(key) is not None:
            out[key] = float(get(key))
    if getattr(shot, "current_qa", None) is not None:
        out["qa"] = float(shot.current_qa)
    if getattr(shot, "current_li", None) is not None:
        out["li"] = float(shot.current_li)
    if get("re_adv_fact") is not None:
        out["re_adv_fact"] = float(get("re_adv_fact"))
    for key in ("Dre_par", "Dre_num", "Dre_iso"):
        if get(key) is not None:
            out[f"log_{key}"] = _log_d(get(key))
    if get("tgnum_nre") is not None:
        out["tgnum_nre"] = float(get("tgnum_nre"))
    if get("vpar_re_sign") is not None:
        out["vpar_re_sign"] = float(get("vpar_re_sign"))
    return out


def _job_features(history: RunHistory, job: JobHistory) -> dict:
    """A job's parameters: its own log's RE settings and eta, the run's
    shotfile for the equilibrium and density."""
    shot, p = history.shot, job.params
    out = {}
    eta = p.get("eta") or shot.get("eta")
    if eta:
        out["log_eta"] = math.log10(float(eta))
    n0 = shot.get("rho_const") or (p.get("central_density") or 0) * 1e20
    if n0:
        out["log_n0"] = math.log10(float(n0))
    for key in ("qa", "g"):
        if shot.get(key) is not None:
            out[key] = float(shot[key])
    if shot.get("current_qa") is not None:
        out["qa"] = float(shot["current_qa"])
    if shot.get("current_li") is not None:
        out["li"] = float(shot["current_li"])
    adv = p.get("re_adv_fact", shot.get("re_adv_fact"))
    if isinstance(adv, (int, float)):
        out["re_adv_fact"] = float(adv)
    for key in ("Dre_par", "Dre_num", "Dre_iso"):
        if isinstance(p.get(key), (int, float)):
            out[f"log_{key}"] = _log_d(p[key])
    for key in ("tgnum_nre", "vpar_re_sign"):
        if isinstance(p.get(key), (int, float)):
            out[key] = float(p[key])
    return out


#: How far apart one unit of each feature is, in the distance between runs.
_SCALES = {"log_eta": 1.0, "log_n0": 1.0, "qa": 0.5, "g": 0.5, "li": 0.2,
           "re_adv_fact": 0.5, "log_Dre_par": 1.0, "log_Dre_num": 1.0, "log_Dre_iso": 1.0,
           "tgnum_nre": 2.0, "vpar_re_sign": 1.0}


def _distance(a: dict, b: dict) -> float:
    shared = [k for k in _SCALES if k in a and k in b]
    if not shared:
        return math.inf
    return math.sqrt(sum(((a[k] - b[k]) / _SCALES[k]) ** 2 for k in shared))


def _same_equilibrium(a: dict, b: dict) -> bool:
    """Same equilibrium, resistivity and density: what sets the growth rate
    and, mostly, the onset."""
    for key, tol in (("qa", 0.05), ("g", 0.05), ("li", 0.02), ("log_eta", 0.1), ("log_n0", 0.1)):
        if (key in a) != (key in b):
            return False
        if key in a and abs(a[key] - b[key]) > tol:
            return False
    return "qa" in a


def _describe(f: dict) -> str:
    parts = []
    if "qa" in f:
        parts.append(f"qa {f['qa']:g}")
    if "g" in f:
        parts.append(f"g {f['g']:g}")
    if "li" in f:
        parts.append(f"l_i {f['li']:g}")
    if "log_eta" in f:
        parts.append(f"eta {10 ** f['log_eta']:.3g}")
    if "re_adv_fact" in f:
        parts.append(f"adv {f['re_adv_fact']:g}")
    for key, name in (("log_Dre_par", "Dre_par"), ("log_Dre_num", "Dre_num"),
                      ("log_Dre_iso", "Dre_iso")):
        if key in f:
            # below D_FLOOR every value compares as equal: say so, not "0"
            parts.append(f"{name} {f'<={D_FLOOR:g}' if f[key] <= math.log10(D_FLOOR) else f'{10 ** f[key]:.3g}'}")
    if "tgnum_nre" in f:
        parts.append(f"tgnum_nre {f['tgnum_nre']:g}")
    return ", ".join(parts)


# =============================================================================
# Tracks: one run's jobs with one set of settings
# =============================================================================


@dataclass
class _Track:
    history: RunHistory
    jobs: list[JobHistory]
    features: dict
    distance: float = math.inf

    @property
    def name(self) -> str:
        return self.history.run_dir.name

    @property
    def label(self) -> str:
        parent = self.history.run_dir.parent.name
        return f"{parent}/{self.name}" if parent else self.name


def _tracks(history: RunHistory, jobs: list[JobHistory]) -> list[_Track]:
    groups: dict[tuple, _Track] = {}
    for job in jobs:
        f = _job_features(history, job)
        key = tuple(sorted((k, round(v, 6)) for k, v in f.items()))
        if key not in groups:
            groups[key] = _Track(history, [], f)
        groups[key].jobs.append(job)
    return list(groups.values())


def _sane(growth: dict | None) -> bool:
    return bool(growth and growth.get("gamma") and growth["gamma"] >= GAMMA_MIN)


# =============================================================================
# The plan
# =============================================================================


def _step_allows(dt: float, n: int, n_target: float, q: tuple[float, float],
                 failed: bool) -> float:
    q_low, q_high = q
    if failed or n >= n_target:
        lim = dt * (n_target / max(n, 1)) ** (1.0 / q_low)
    else:
        lim = dt * (n_target / max(n, MIN_ITERS)) ** (1.0 / q_high)
    return min(lim, MAX_GROWTH * dt)


def _untried(value: float, dt: float) -> bool:
    """True when a step's allowance is MAX_GROWTH x the step itself: the
    solver had room to spare and only the untried larger steps limit it."""
    return value >= MAX_GROWTH * dt * (1.0 - 1e-9)


@dataclass
class _Evidence:
    """Per grid cell, what the records allow, kept as two kinds:

    ``lim``: the smallest step the solver itself limits (iterations near the
    target, or a failed step): any one such record binds.
    ``soft``: the largest step tried with room to spare, times MAX_GROWTH:
    a record of an easy small step says nothing against the larger step
    another record ran easily at the same point, so the largest one counts.
    """
    lim: np.ndarray
    why: list
    soft: np.ndarray
    soft_why: list

    @classmethod
    def empty(cls, n):
        return cls(np.full(n, np.inf), [""] * n, np.zeros(n), [""] * n)

    def add(self, cell: int, value: float, why: str, untried: bool = False) -> None:
        if untried:
            if value > self.soft[cell]:
                self.soft[cell] = value
                self.soft_why[cell] = why
        elif value < self.lim[cell]:
            self.lim[cell] = value
            self.why[cell] = why

    @property
    def has(self) -> np.ndarray:
        return np.isfinite(self.lim) | (self.soft > 0)

    def resolved(self) -> tuple[np.ndarray, list]:
        """Per cell the binding value: the smaller of the two kinds."""
        soft = np.where(self.soft > 0, self.soft, np.inf)
        use_soft = soft < self.lim
        lim = np.where(use_soft, soft, self.lim)
        why = [self.soft_why[i] if use_soft[i] else self.why[i] for i in range(len(lim))]
        return lim, why


def plan(run_dir: Path | str, campaign_root: Path | str | None = None, *,
         span: float, planned: dict | None = None, build: str | None = None,
         settings: Settings = Settings(), t_now: float | None = ...,
         onset: float | None = None, last_dt: float | None = None,
         write_records: bool = True, options: dict | None = None) -> Plan:
    """Plan the next job's time steps in ``run_dir``.

    ``span``: how long the job is to run (JOREK time units). ``planned``: its
    parameters (planned_features), default the run's record. ``build``: its
    build class ("O0" or "optimised", see exe_build), default that of the
    run's last job; None and no job: every build is used, with a note.
    ``t_now``: the time it restarts from (default: jorek_restart.h5's; None
    for a new run). ``onset``: the time it turns nonlinear, when known better
    than the record (shotfile tstep_onset). ``campaign_root``: where other
    runs' records are (default: none). ``write_records``: update this run's
    record, and other runs' records from an older ashen; False reads their
    logs without writing. ``options``: the shotfile's namelist_options,
    over the folder's namelist (planned_settings): the solver settings a
    plan compares jobs by are those the job will run with."""
    run_dir = Path(run_dir).resolve()
    if t_now is ...:
        t_now = restart_time(run_dir)
    restart = t_now is not None
    t_start = float(t_now) if restart else 0.0
    history = harvest(run_dir, write=write_records)
    solver = planned_settings(run_dir, restart=restart, options=options)
    own_jobs, notes = _comparable(history.jobs, solver)
    if build is None and own_jobs:
        build = next((job.build for job in reversed(own_jobs) if job.build), None)
    out = Plan(run_dir, t_start, float(span), notes=notes, build=build)
    if build is None:
        out.notes.append("build class unknown: runs of every build are used")
    else:
        mixed = [job for job in own_jobs if job.build not in (None, build)]
        if mixed:
            out.notes.append(f"{len(mixed)} of this run's jobs ran a different build "
                             f"({mixed[0].build}): left out")
            own_jobs = [job for job in own_jobs if job not in mixed]
    mine = planned if planned is not None else (
        _job_features(history, own_jobs[-1]) if own_jobs else {})

    max_iter = solver.get("gmres_max_iter") or next(
        (job.max_iter for job in reversed(own_jobs) if job.max_iter), None)
    others = _other_runs(run_dir, campaign_root, history, solver, write_records)
    if max_iter is None:
        max_iter = next((job.max_iter for o, jobs in others for job in jobs if job.max_iter), None)
    if max_iter is None:
        out.notes.append("no gmres_max_iter known (in_main or a log): nothing to plan from")
        return out
    out.max_iter = int(max_iter)
    out.n_target = settings.safety * float(max_iter)

    # tracks of other runs: same build, nearest in parameters, a copied log once
    seen = {job.sha256 for job in own_jobs}
    tracks = []
    for other, jobs in others:
        if build is not None:
            jobs = [job for job in jobs if job.build == build]
        jobs = [job for job in jobs if job.sha256 not in seen]
        seen |= {job.sha256 for job in jobs}
        for track in _tracks(other, jobs):
            track.distance = _distance(mine, track.features)
            tracks.append(track)
    tracks.sort(key=lambda tr: tr.distance)
    near = tracks[:NEIGHBOURS]
    out.tracks = [f"{tr.label} ({_describe(tr.features)}; distance {tr.distance:.2g})"
                  for tr in near]

    # q: this run's pairs, else the near tracks' runs'
    found = exponent_range(find_pairs(own_jobs))
    if found is None:
        pooled = [p for tr in near for p in find_pairs(tr.history.jobs)]
        found = exponent_range(pooled)
        if found is not None:
            found = (found[0], found[1].replace("pair(s)", "pair(s) in similar runs"))
    out.q, out.q_source = found if found else (
        Q_ASSUMED, "assumed: no same-time pairs to measure it from")

    _onset_and_gamma(out, history, restart, t_start, mine, build, others, near, onset)

    # the grid
    t_end = t_start + out.span
    edges = np.linspace(t_start, t_end, N_CELLS + 1)

    def cell(t: float) -> int | None:
        if t < t_start - 1e-9 * max(1.0, abs(t_start)) or t >= t_end:
            return None
        return min(int(np.searchsorted(edges, t, side="right")) - 1, N_CELLS - 1)

    own = _Evidence.empty(N_CELLS)
    theirs = _Evidence.empty(N_CELLS)
    if restart and own_jobs:
        _own_evidence(own, own_jobs, t_now, out, cell)
    elif own_jobs:
        out.notes.append("a new run: this folder's own jobs are earlier attempts from t = 0")
        for job in own_jobs:
            _place(own, job, out, lambda t: t, cell, "this run")
    for tr in near:
        place = _placement(tr.history.growth, out)
        for job in tr.jobs:
            _place(theirs, job, out, place, cell, tr.label)
    if not (own.has.any() or theirs.has.any()):
        out.notes.append("no comparable history in this run or in similar runs: nothing to plan")
        return out

    lim, why = _combine(own, theirs, out, edges)

    # caps over the whole job
    if out.gamma:
        acc = settings.accuracy / out.gamma
        cap = acc < lim
        lim = np.where(cap, acc, lim)
        for i in np.flatnonzero(cap):
            why[i] = f"accuracy: tstep_accuracy {settings.accuracy:g} / gamma {out.gamma:.3g}"
    else:
        out.notes.append("no linear growth rate known: no accuracy limit")
    if restart:
        for job in own_jobs:
            if job.outcome == "nan" and job.t_end >= t_now:
                half = 0.5 * float(job.dt[-1])
                cap = half < lim
                lim = np.where(cap, half, lim)
                for i in np.flatnonzero(cap):
                    why[i] = (f"{job.source} ended with NaNs at t = {job.t_end:.6g}, "
                              f"dt = {job.dt[-1]:g} (half that: a heuristic)")
    if last_dt is None and restart:
        before = [job for job in own_jobs if job.t0 < t_now]
        if before:
            latest = max(before, key=lambda job: job.t_end)
            mask = latest.t_start < t_now - 1e-6 * max(1.0, abs(t_now))
            if mask.any():
                last_dt = float(latest.dt[mask][-1])
    out.stages = _staircase(lim, why, edges, last_dt)
    return out


def _other_runs(run_dir, campaign_root, history, solver, write_records):
    """Other runs' records, refreshed if an older ashen wrote them, with their
    comparable jobs."""
    if campaign_root is None:
        return []
    found = []
    folders = set(find_histories(campaign_root)) | set(_unrecorded_runs(campaign_root))
    for folder in sorted(folders):
        if folder.resolve() == run_dir:
            continue
        try:
            if (folder / RECORD_FILE).is_file():
                other = load_history(folder)
                if other.version != RECORD_VERSION:
                    other = harvest(folder, write=write_records)
            else:
                other = harvest(folder, write=write_records)
        except (OSError, ValueError, KeyError):
            continue
        if bool(other.shot.get("with_refluid")) != bool(history.shot.get("with_refluid")):
            continue
        comparable, _ = _comparable(other.jobs, solver)
        if comparable:
            found.append((other, comparable))
    return found


def _unrecorded_runs(root: Path | str, max_depth: int = 4) -> list[Path]:
    """Run folders (a shotfile.py and a log or logs/) with no record yet."""
    root = Path(root)
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        if "shotfile.py" in filenames and ("log" in filenames or "logs" in dirnames):
            if RECORD_FILE not in filenames:
                found.append(here)
            dirnames[:] = []
            continue
        if len(here.relative_to(root).parts) >= max_depth:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
    return found


def _onset_and_gamma(out: Plan, history, restart, t_start, mine, build, others, near,
                     onset_given) -> None:
    own = history.growth
    if _sane(own):
        out.gamma, out.gamma_source = own["gamma"], f"this run (n = {own['n']})"
    if onset_given is not None:
        out.onset, out.onset_source = float(onset_given), "given (tstep_onset)"
    elif own and own.get("t_onset") is not None:
        out.onset, out.onset_source = float(own["t_onset"]), "this run's"
    elif restart and _sane(own) and own.get("ratio_last") and own["ratio_last"] > 0:
        gamma = own["gamma"]
        ahead = math.log(NONLINEAR_ONSET / own["ratio_last"]) / (2.0 * gamma)
        out.onset = own["t_last"] + max(ahead, 0.0) - ONSET_MARGIN_EFOLDS / gamma
        out.onset_source = (f"estimated from this run's energy ({own['ratio_last']:.2g} of "
                            f"n = 0 at t = {own['t_last']:.6g}, growing at 2 gamma), "
                            f"{ONSET_MARGIN_EFOLDS:g}/gamma early")

    def features(o):
        return _job_features(o, o.jobs[0]) if o.jobs else dict(o.shot)

    no_eta = {k: v for k, v in mine.items() if k != "log_eta"}
    matched = [o for o, _ in others if _same_equilibrium(mine, features(o))]
    same_build = [o for o in matched if build is None or any(job.build == build for job in o.jobs)]
    other_eta = [o for o, _ in others if _same_equilibrium(
        no_eta, {k: v for k, v in features(o).items() if k != "log_eta"})]
    if out.gamma is None:
        for group, what in ((same_build, "same equilibrium, same build"),
                            (matched, "same equilibrium, any build"),
                            (other_eta, "same equilibrium, other eta"),
                            ([tr.history for tr in near], "the nearest runs")):
            rates = [o.growth["gamma"] for o in group if _sane(o.growth)]
            if rates:
                out.gamma = float(np.median(rates))
                out.gamma_source = f"median of {len(rates)} run(s): {what}"
                break
    if out.onset is None:
        for group, what in ((same_build, "same build"), (matched, "any build")):
            onsets = [o.growth["t_onset"] for o in group
                      if o.growth and o.growth.get("t_onset") is not None]
            if onsets:
                early = min(onsets)
                margin = ONSET_MARGIN_EFOLDS / out.gamma if out.gamma else 0.0
                out.onset = max(early - margin, 0.0)
                out.onset_source = (f"earliest of {len(onsets)} run(s) with the same "
                                    f"equilibrium ({what}): t = {early:.6g}"
                                    + (f", {ONSET_MARGIN_EFOLDS:g}/gamma early" if margin else ""))
                break
    if out.onset is None:
        out.notes.append("onset unknown: other runs' steps are placed at their own times")
    if out.gamma is None:
        out.notes.append("growth rate unknown")


def _placement(growth: dict | None, out: Plan):
    """Where a step of the run with ``growth`` falls on this run's time line."""
    if not (growth and growth.get("t_onset") is not None and _sane(growth)
            and out.onset is not None and out.gamma):
        return lambda t: t
    t_on, g_on = float(growth["t_onset"]), float(growth["gamma"])
    stretch = min(max(g_on / out.gamma, STRETCH_RANGE[0]), STRETCH_RANGE[1])
    early = t_on - STARTUP_EFOLDS / g_on

    def place(t: float) -> float:
        if t < early:
            return t
        return out.onset + (t - t_on) * stretch
    return place


def _spanned(cell, a: float, b: float) -> range:
    """The cells a step from a to b (this run's time line) covers: a step is
    evidence for the whole interval it ran over, not only where it began."""
    first = cell(a)
    if first is None:
        return range(0)
    last = cell(b * (1 - 1e-12) if b > 0 else b)
    if last is None:
        last = N_CELLS - 1
    return range(first, max(first, last) + 1)


def _place(ev: _Evidence, job: JobHistory, out: Plan, place, cell, label: str) -> None:
    failed = job.failed_step()
    for i in range(len(job.iters)):
        t0 = float(job.t_start[i])
        n = int(job.iters[i])
        dt = float(job.dt[i])
        value = _step_allows(dt, n, out.n_target, out.q, i == failed)
        why = (f"{label}, {job.source}: t = {job.t_start[i]:.6g}, dt = {job.dt[i]:g}, "
               f"{n} iterations" + (" -- did not converge" if i == failed else ""))
        for c in _spanned(cell, place(t0), place(t0 + dt)):
            ev.add(c, value, why, untried=_untried(value, dt))


def _own_evidence(ev: _Evidence, jobs, t_now, out: Plan, cell) -> None:
    """A restart: its own steps from the restart time on, and the steps just
    before it standing for the state it starts from, for as long as they lasted."""
    tol = 1e-6 * max(1.0, abs(t_now))
    furthest = max(job.t_end for job in jobs)
    for job in jobs:
        ahead = np.flatnonzero(job.t_start >= t_now - tol)
        failed = job.failed_step()
        for i in ahead:
            t0 = float(job.t_start[i])
            n = int(job.iters[i])
            dt = float(job.dt[i])
            value = _step_allows(dt, n, out.n_target, out.q, i == failed)
            why = (f"this run, {job.source}: t = {job.t_start[i]:.6g}, dt = {job.dt[i]:g}, "
                   f"{n} iterations" + (" -- did not converge" if i == failed else ""))
            for c in _spanned(cell, t0, t0 + dt):
                ev.add(c, value, why, untried=_untried(value, dt))
    latest = max(jobs, key=lambda job: job.t_end if job.t0 < t_now else -math.inf)
    before = np.flatnonzero(latest.t_start < t_now - tol)[-RECENT_STEPS:]
    if len(before):
        failed = latest.failed_step()
        lasted = float(latest.t_start[before[-1]] + latest.dt[before[-1]] - latest.t_start[before[0]])
        worst = min((_step_allows(float(latest.dt[i]), int(latest.iters[i]), out.n_target, out.q,
                                  i == failed), i) for i in before)
        i = worst[1]
        first = cell(t_now)
        stop = cell(t_now + lasted)
        for c in range(0 if first is None else first, N_CELLS if stop is None else stop + 1):
            ev.add(c, worst[0], f"this run before the restart, {latest.source}: "
                                f"t = {latest.t_start[i]:.6g}, dt = {latest.dt[i]:g}, "
                                f"{latest.iters[i]} iterations",
                   untried=_untried(worst[0], float(latest.dt[i])))
    if furthest <= t_now + tol:
        out.notes.append(f"no job of this run has gone past t = {furthest:.6g}")
    else:
        out.notes.append(f"this run's own record ahead of the restart: to t = {furthest:.6g}")


def _combine(own: _Evidence, theirs: _Evidence, out: Plan, edges):
    """Own evidence where there is some, others' elsewhere; then the gaps."""
    own_lim, own_why = own.resolved()
    their_lim, their_why = theirs.resolved()
    lim = np.where(own.has, own_lim, their_lim)
    why = [own_why[i] if own.has[i] else their_why[i] for i in range(N_CELLS)]
    has = np.isfinite(lim)
    idx = np.flatnonzero(has)
    last = idx[-1]
    for i in range(N_CELLS):
        if has[i]:
            continue
        prev = idx[idx < i]
        nxt = idx[idx > i]
        if len(nxt) == 0:
            continue
        cands = [j for j in (prev[-1] if len(prev) else None, nxt[0]) if j is not None]
        j = min(cands, key=lambda k: lim[k])
        lim[i], why[i] = lim[j], f"nothing on record here; the nearer records' smaller: {why[j]}"
    if last < N_CELLS - 1:
        t_last = edges[last + 1]
        after = idx
        if out.onset is not None and (idx_on := idx[edges[idx] >= out.onset]).size:
            after = idx_on
        j = after[np.argmin(lim[after])]
        lim[last + 1:] = lim[j]
        for i in range(last + 1, N_CELLS):
            why[i] = f"beyond any record (from t = {t_last:.6g}): the smallest since the onset: {why[j]}"
        out.notes.append(f"from t = {t_last:.6g} on nothing is on record: the plan holds "
                         f"the smallest step {'since the onset' if out.onset is not None else 'seen'}")
    return lim, why


def _nice(dt: float) -> float:
    """Two figures, rounded down, written cleanly (0.0024, not 0.0024000000000000002)."""
    return float(f"{_round_down(dt):.2g}")


def _staircase(lim: np.ndarray, why: list, edges: np.ndarray, last_dt: float | None) -> list[Stage]:
    """At most MAX_STAGES constant steps under ``lim``, ramps included,
    taking the fewest steps: the best piecewise-constant cover for each
    number of pieces (a dynamic programme), each then put through the ratio
    rule (which may add ramp stages), and the cheapest kept."""
    n = len(lim)
    budget = MAX_STAGES
    cost = np.full((budget + 1, n + 1), math.inf)
    back = np.zeros((budget + 1, n + 1), dtype=int)
    cost[0][0] = 0.0
    for j in range(1, n + 1):
        seg_min = np.minimum.accumulate(lim[:j][::-1])[::-1]     # min over cells i..j-1
        dts = np.array([_nice(v) for v in seg_min])
        steps = np.ceil((edges[j] - edges[:j]) / dts - 1e-9)
        for k in range(1, budget + 1):
            total = cost[k - 1][:j] + steps
            i = int(np.argmin(total))
            cost[k][j], back[k][j] = total[i], i
    best = None
    for pieces in range(1, budget + 1):
        if not math.isfinite(cost[pieces][n]):
            continue
        cuts, j, k = [], n, pieces
        while k > 0:
            i = back[k][j]
            cuts.append((i, j))
            j, k = i, k - 1
        cuts.reverse()
        merged: list[list] = []
        for i, j in cuts:
            c = min(range(i, j), key=lambda c: lim[c])
            stage = Stage(_nice(float(lim[c])), 0, float(edges[i]), why[c])
            if merged and math.isclose(merged[-1][0].dt, stage.dt):
                merged[-1][1] = float(edges[j])
            else:
                merged.append([stage, float(edges[j])])
        stages = _ratio_rule([m[0] for m in merged], [m[1] for m in merged], last_dt)
        total = sum(s.nstep for s in stages)
        if len(stages) <= MAX_STAGES and (best is None or total < best[0]):
            best = (total, stages)
    return best[1] if best else []


def _ratio_rule(stages: list[Stage], ends: list[float], last_dt: float | None) -> list[Stage]:
    """Each stage's step at most MAX_STEP_RATIO times the one before (and the
    restart's last step): a larger rise goes through ramp stages of RAMP_STEPS
    steps while the MAX_STAGES budget lasts, else the stage is held down."""
    out: list[Stage] = []
    prev = last_dt
    spare = MAX_STAGES - len(stages)
    for s, t_to in zip(stages, ends):
        t_from, dt, why = (out[-1].t_to if out else s.t_from), s.dt, s.why
        if prev is not None:
            while dt > MAX_STEP_RATIO * prev * (1 + 1e-9) and spare > 0:
                step = _nice(MAX_STEP_RATIO * prev)
                if t_from + RAMP_STEPS * step >= t_to:
                    break
                out.append(Stage(step, RAMP_STEPS, t_from,
                                 f"ramp up: at most x{MAX_STEP_RATIO:g} per stage (variable-step Gears)"))
                t_from, prev, spare = out[-1].t_to, step, spare - 1
            if dt > MAX_STEP_RATIO * prev * (1 + 1e-9):
                why = (f"held to x{MAX_STEP_RATIO:g} the step before (variable-step Gears); "
                       f"the record allows {dt:g}: {why}")
                dt = _nice(MAX_STEP_RATIO * prev)
        if t_to <= t_from:
            continue
        out.append(Stage(dt, max(1, math.ceil((t_to - t_from) / dt - 1e-9)), t_from, why))
        prev = dt
    return out


# =============================================================================
# Report
# =============================================================================


def format_plan(p: Plan) -> str:
    lines = []
    where = (f"restart from t = {p.t_start:.6g}" if p.t_start else "a new run from t = 0")
    lines.append(f"time steps for {p.run_dir.name}: {where}, {p.span:g} time units")
    if p.build:
        lines.append(f"  build: {p.build}; only runs of that build are compared")
    if p.max_iter:
        lines.append(f"  aim: at most {p.n_target:g} GMRES iterations per step "
                     f"(tstep_safety x gmres_max_iter {p.max_iter})")
    lines.append(f"  N ~ dt^q, q = {p.q[0]:.2g}..{p.q[1]:.2g}: {p.q_source}")
    if p.gamma:
        lines.append(f"  gamma = {p.gamma:.3g}: {p.gamma_source}")
    if p.onset is not None:
        lines.append(f"  onset t = {p.onset:.6g}: {p.onset_source}")
    for track in p.tracks:
        lines.append(f"  similar: {track}")
    if p.stages:
        lines.append("  stages:")
        for s in p.stages:
            lines.append(f"    dt = {s.dt:<8g} x {s.nstep:>6d}   t = {s.t_from:.6g} .. "
                         f"{s.t_to:.6g}   {s.why}")
    for note in p.notes:
        lines.append(f"  note: {note}")
    if p.stages:
        lines.append(f"  tstep_n = {p.tstep_n}")
        lines.append(f"  nstep_n = {p.nstep_n}")
    else:
        lines.append("  no plan: nothing in the history to go on")
    return "\n".join(lines)
