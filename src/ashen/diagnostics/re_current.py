"""How much of the toroidal current is carried by runaways, and how much by
the thermal plasma: per radial position, and in total.

For a run with the RE fluid (``with_refluid``), JOREK's Ohm's law acts on
the current that is *not* runaway current: its resistive term is
``eta (zj - zj_RE)``, with ``zj_RE = Vlight F0 / (|B| R) n_RE``
(mod_integrals3D.f90, mod_expression.f90). So the split used here is the
model's own:

    j_thermal = j_total - j_RE

Per radial position, from two jorek2_postproc expressions gathered on the
outer midplane (SI units, A/m^2, toroidally averaged), against Psi_N or,
with the case's ``re_current_coords``, against R as well:

- ``currdens``    = -zj / (R mu0)            the total toroidal current density
- ``recurrdens``  = -zj_RE / (R mu0)         the runaways' share of it

Both carry the same sign convention, so they subtract directly.

In total, from the zeroD cache: ``Ip_tot`` and ``Ipre_tot``. These two do
NOT share a sign convention: ``Ip_tot`` integrates ``-zj/R``, ``Ipre_tot``
integrates ``+|Vlight| F0/(|B| R) n_RE / R`` (mod_integrals3D.f90, where
the RE integrand takes ``abs(Vlight)``). The runaway current in Ip_tot's
convention is therefore ``-sign(vpar_re_sign) * Ipre_tot`` (total_re_current).

A midplane profile is a cut, not a flux-surface average, and gives no
current enclosed by a surface: that needs the poloidal plane, not a line.

Inside the plasma only (``region="plasma"``): zeroD's own ``Ip_in`` and
``Ipre_in`` will not do for an extended domain. JOREK's "in" is psi_N <= 1
normalised to ES%psi_bnd (mod_integrals3D.f90, get_psi_n), and there psi_bnd
is the grid's boundary, not the real plasma edge, so "in" is nearly the
whole domain. Instead each total is multiplied by the share of its own
integrand that lies inside the real plasma edge (n = 0 psi_N <=
real_psi_edge), integrated over the restart's poloidal plane
(:func:`plasma_share`). JOREK's exact totals carry the amount; the
restart-based integral only splits it, so its quadrature error (0.2-0.5 %
on the whole domain, qa3.3_g3.2) largely cancels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ashen import namelist as nml
from ashen.diagnostics.profiles import gather_profiles, read_profile_series
from ashen.jorek2 import Jorek2Run
from ashen.paths import RunPaths
from ashen.postproc import read_zeroD

__all__ = [
    "COORDS", "COORDS_VAR", "TOR_MODE", "VARIABLES",
    "CurrentDensity", "CurrentTotals", "PlasmaShare", "RatioMap", "REGIONS",
    "current_density_series", "current_ratio_map", "current_totals", "gather_re_current",
    "plasma_share",
    "total_re_current", "vpar_re_sign",
]

#: The two postproc expressions, their radial coordinates and the cut.
VARIABLES = ("currdens", "recurrdens")
#: The radial coordinates the profiles can be gathered against: JOREK-grid
#: psi_N, or major radius R [m]. COORDS_VAR is the default.
COORDS = ("Psi_N", "R")
COORDS_VAR = "Psi_N"
TOR_MODE = "midplane outer"
#: Where current_totals integrates: the whole grid (JOREK's Ip_tot/Ipre_tot),
#: or inside the real plasma edge only.
REGIONS = ("domain", "plasma")


@dataclass(frozen=True)
class CurrentDensity:
    """Toroidal current density on the outer midplane at one step [A/m^2]."""

    #: The radial coordinate: JOREK-grid psi_N (1 at the domain edge), or
    #: R [m] -- coords_var says which.
    x: np.ndarray
    total: np.ndarray
    re: np.ndarray
    thermal: np.ndarray   #: total - re
    coords_var: str = COORDS_VAR


@dataclass(frozen=True)
class CurrentTotals:
    """Toroidal current through the whole poloidal plane, per step [A]."""

    steps: list[int]
    time: np.ndarray      #: seconds; nan where the step has no zeroD cache
    total: np.ndarray     #: Ip_tot
    re: np.ndarray        #: in Ip_tot's sign convention (total_re_current)
    thermal: np.ndarray   #: total - re


@dataclass(frozen=True)
class RatioMap:
    """thermal / runaway current density against step and the radial
    coordinate (psi_N or R)."""

    steps: list[int]
    x: np.ndarray         #: the common radial grid, shape (n_x,)
    #: shape (n_steps, n_x). nan where the step's profile does not reach
    #: that position or carries no current there (see current_ratio_map);
    #: +-inf where there is current but no runaway current at all.
    ratio: np.ndarray
    coords_var: str = COORDS_VAR


def gather_re_current(
    run: Jorek2Run,
    paths: RunPaths,
    steps: list[int],
    *,
    n_points: int = 200,
    n_workers: int = 4,
    force: bool = False,
    on_progress: Callable[[int, int, int, str, str], None] | None = None,
    coords_var: str = COORDS_VAR,
) -> int:
    """Gather both expressions for every step against ``coords_var`` (two
    jorek2_postproc calls per step, cached like any other profile). Returns
    how many (step, variable) profiles are now cached."""
    succeeded = gather_profiles(
        run, paths, steps, list(VARIABLES), coords_var=coords_var, tor_modes=[TOR_MODE],
        n_points=n_points, n_workers=n_workers, force=force, on_progress=on_progress,
    )
    return succeeded[TOR_MODE]


def current_density_series(
    paths: RunPaths, steps: list[int], coords_var: str = COORDS_VAR,
) -> dict[int, CurrentDensity]:
    """{step: CurrentDensity} for the steps that have both profiles cached
    against ``coords_var``."""
    total = read_profile_series(paths, steps, coords_var, "currdens", TOR_MODE)
    runaway = read_profile_series(paths, steps, coords_var, "recurrdens", TOR_MODE)
    series: dict[int, CurrentDensity] = {}
    for step in steps:
        if step not in total or step not in runaway:
            continue
        x, j_total = total[step]
        x_re, j_re = runaway[step]
        if x.size == 0 or x_re.size == 0:
            continue
        order = np.argsort(x)
        x, j_total = x[order], j_total[order]
        # Same command, same linepoints: the two grids are the same. Put the
        # RE profile on the total's grid anyway rather than assume it.
        order_re = np.argsort(x_re)
        j_re = np.interp(x, x_re[order_re], j_re[order_re])
        series[step] = CurrentDensity(x, j_total, j_re, j_total - j_re, coords_var)
    return series


def current_ratio_map(
    densities: dict[int, CurrentDensity], *, n_psi: int = 200, floor: float = 1e-3,
) -> RatioMap:
    """j_thermal / j_RE on one radial grid for every step in ``densities``.

    Each step's profile is put on a common grid: for psi_N from 0, for R
    from the smallest R any step reaches, to the largest any step reaches;
    a step is nan beyond its own range, never extrapolated. Where a step's total current density is below ``floor``
    times that step's largest, the ratio is nan: with next to no current
    (the vacuum of an extended boundary) it is one small number over another.
    """
    steps = sorted(densities)
    if not steps:
        return RatioMap([], np.linspace(0.0, 1.0, n_psi), np.empty((0, n_psi)))
    coords_var = densities[steps[0]].coords_var
    start = 0.0 if coords_var == "Psi_N" else min(float(densities[s].x.min()) for s in steps)
    grid = np.linspace(start, max(float(densities[s].x.max()) for s in steps), n_psi)
    ratio = np.full((len(steps), n_psi), np.nan)
    for i, step in enumerate(steps):
        d = densities[step]
        total = np.interp(grid, d.x, d.total, left=np.nan, right=np.nan)
        runaway = np.interp(grid, d.x, d.re, left=np.nan, right=np.nan)
        peak = np.nanmax(np.abs(d.total)) if d.total.size else 0.0
        carries = np.abs(total) >= floor * peak if peak > 0 else np.zeros(n_psi, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            row = (total - runaway) / runaway
        ratio[i] = np.where(carries, row, np.nan)
    return RatioMap(steps, grid, ratio, coords_var)


def vpar_re_sign(paths: RunPaths) -> float | None:
    """``vpar_re_sign`` from the run's ``in_main``; None if it is not set
    there (then the sign of the total RE current cannot be told)."""
    try:
        return float(nml.read_field(paths.in_main, "vpar_re_sign"))
    except (OSError, nml.NamelistError, TypeError, ValueError):
        return None


def total_re_current(ipre_tot: float, sign: float) -> float:
    """zeroD's ``Ipre_tot`` in ``Ip_tot``'s sign convention.

    Ip_tot integrates -zj/R. Ipre_tot integrates +|Vlight| F0/(|B| R)
    n_RE / R, while the RE part of zj is Vlight F0/(|B| R) n_RE, so the
    RE current comparable with Ip_tot is -sign(Vlight) * Ipre_tot, and
    sign(Vlight) is ``vpar_re_sign``'s.
    """
    return -float(np.sign(sign)) * float(ipre_tot)


@dataclass(frozen=True)
class PlasmaShare:
    """The share of each current's JOREK integrand that lies inside the real
    plasma edge, at one restart."""

    total: float
    re: float


def _area_inside(values: np.ndarray, level: float) -> np.ndarray:
    """For each triangle (rows of its three corner ``values``), the share of
    its area where the linearly interpolated value is <= ``level``."""
    v = np.sort(values, axis=1)
    v0, v1, v2 = v[:, 0], v[:, 1], v[:, 2]
    out = np.where(level >= v2, 1.0, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        low = (level - v0) ** 2 / ((v1 - v0) * (v2 - v0))            # v0 < level <= v1
        high = 1.0 - (v2 - level) ** 2 / ((v2 - v0) * (v2 - v1))    # v1 < level < v2
    out = np.where((level > v0) & (level <= v1) & (v1 > v0), low, out)
    out = np.where((level > v1) & (level < v2), high, out)
    return np.clip(np.nan_to_num(out, nan=1.0), 0.0, 1.0)


def plasma_share(restart, real_psi_edge: float, F0: float | None = None) -> PlasmaShare:
    """Share of Ip_tot's integrand (-zj/R) and of Ipre_tot's
    (|Vlight| F0/(|B| R) nre/R, i.e. F0/(|B| R) n_RE up to a constant) inside
    n = 0 psi_N <= ``real_psi_edge``.

    Toroidally averaged: zj's n = 0 part (it enters linearly), and n_RE's
    n = 0 part with |B| from the n = 0 psi -- |B|'s toroidal variation is
    second order in the perturbation. Integrated over the restart's
    triangles at their centroids; a triangle the edge cuts counts the share
    of its area inside, for psi_N linear across it (:func:`_area_inside`).
    Without ``F0``, F0/(|B| R) is taken as 1 (B_pol neglected, ~1 % in
    the weighting). nan for a current whose integrand is zero everywhere.
    """
    from ashen.diagnostics.re_density import read_re_density

    d = read_re_density(restart)
    t = d.triangles
    r, z = d.R[t], d.Z[t]
    det = (r[:, 1] - r[:, 0]) * (z[:, 2] - z[:, 0]) - (r[:, 2] - r[:, 0]) * (z[:, 1] - z[:, 0])
    ok = np.abs(det) > 1e-14 * np.abs(det).max()
    r, z, det, t = r[ok], z[ok], det[ok], t[ok]
    area = 0.5 * np.abs(det)
    Rc = r.mean(axis=1)
    inside = _area_inside(d.psi_n[t], real_psi_edge)
    w_total = -d.zj[t].mean(axis=1) / Rc * area
    if F0 is None:
        b_factor = 1.0
    else:
        ps = d.psi[t]
        dR = ((ps[:, 1] - ps[:, 0]) * (z[:, 2] - z[:, 0]) - (ps[:, 2] - ps[:, 0]) * (z[:, 1] - z[:, 0])) / det
        dZ = ((r[:, 1] - r[:, 0]) * (ps[:, 2] - ps[:, 0]) - (r[:, 2] - r[:, 0]) * (ps[:, 1] - ps[:, 0])) / det
        b_factor = F0 / np.sqrt(F0**2 + dR**2 + dZ**2)          # F0 / (|B| R)
    w_re = b_factor * d.n0[t].mean(axis=1) * area

    def share(w):
        whole = float(np.sum(w))
        return float(np.sum(w * inside)) / whole if whole != 0.0 else float("nan")

    return PlasmaShare(total=share(w_total), re=share(w_re))


def current_totals(
    paths: RunPaths, steps: list[int], sign: float | None, *,
    region: str = "domain", real_psi_edge: float = 1.0, F0: float | None = None,
) -> CurrentTotals:
    """Total, RE and thermal current at each step from the zeroD caches.

    A step without a usable cache is nan. With ``sign`` None (vpar_re_sign
    unknown) the RE and thermal currents are nan: their sign would be a guess.
    ``region="plasma"``: only the current inside the real plasma edge
    (:func:`plasma_share`, from each step's restart; nan where the step has
    no readable restart).
    """
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, got {region!r}")
    n = len(steps)
    time, total, runaway = (np.full(n, np.nan) for _ in range(3))
    for i, step in enumerate(steps):
        try:
            values = read_zeroD(paths.zero_d(step))
        except (OSError, ValueError):
            continue
        time[i] = values.get("Time", np.nan)
        total[i] = values.get("Ip_tot", np.nan)
        if sign is not None and "Ipre_tot" in values:
            runaway[i] = total_re_current(values["Ipre_tot"], sign)
        if region == "plasma":
            try:
                share = plasma_share(paths.restart(step), real_psi_edge, F0)
            except (OSError, ValueError, KeyError):
                total[i] = runaway[i] = np.nan
                continue
            total[i] *= share.total
            runaway[i] *= share.re
    return CurrentTotals(list(steps), time, total, runaway, total - runaway)
