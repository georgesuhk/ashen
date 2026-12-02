"""Where is the runaway density changing, and which term of its equation
has that shape? The actual change between restarts, set against the n_RE
equation's E x B and parallel-streaming terms, compared by position.

JOREK's RE-fluid equation (models/model600/mod_elt_matrix_fft.f90:2137-2145;
``factor`` is 1 outside term extraction; left-hand side v R (1 + zeta) nre,
:4578), divided by the test function and R::

    d nre/dt = 2 nre u_Z + R (nre_R u_Z - nre_Z u_R)                  E x B
             - Vlight_adv / (F0 R) (R (nre_R psi_Z - nre_Z psi_R)
                                    + nre psi_Z + F0 nre_phi)          streaming
             - diffusion (Dre_*) + sources + numerical terms

Vlight_adv = re_adv_fact vpar_re_sign c sqrt(mu_0 rho_0) sqrt(1 - 1/gamma_rel^2)
(:289-290). The E x B part is exactly -div(nre v_E) with jorek2_postproc's
v_E (re_flow). ``nre`` is R n_RE up to a constant (re_density), so each
term is turned into a rate of the physical density by dividing by R.

The comparison is by **position**: :meth:`TermBalance.correlations` gives
the signed pattern correlation of each term with the actual change, which
does not depend on any term's strength. Smooth large-scale changes all look
alike (an up-down dipole matches an up-down dipole whatever made it), so
:meth:`TermBalance.rigid_shift` gives the baseline: how well the change is
matched by the n_RE profile simply sliding in R and Z. A term's r means
something only if it clearly beats that. On the runs checked so far the
terms as written are 10^4 to 10^8 times stronger than the change actually
seen (n_RE transport README, 2026-12-02), so the strengths are reported
(:meth:`TermBalance.fit`) but are not what the comparison rests on.

Fields are taken from the grid nodes (re_flow, re_density): cubic fits,
every harmonic, on a regular grid. Good for where, not for percent-level
amounts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ashen.diagnostics.re_density import ReDensity, read_re_density
from ashen.diagnostics.re_flow import node_mesh, read_exb_flow

__all__ = [
    "StreamingParameters", "streaming_parameters", "TermBalance", "term_balance", "TERMS",
]

_SPEED_OF_LIGHT = 299792458.0

#: JOREK's defaults (models/preset_parameters.f90:25-36), used only when
#: neither the log nor in_main gives the value.
_JOREK_DEFAULTS = {"re_adv_fact": 1.0e-3, "vpar_re_sign": -1.0, "gamma_rel": 39.0}

#: The terms compared with the actual change, in display order.
TERMS = ("exb", "streaming")


@dataclass(frozen=True)
class StreamingParameters:
    """What the streaming term needs, and where each value came from
    ("log", "in_main" or "JOREK default")."""

    re_adv_fact: float
    vpar_re_sign: float
    F0: float
    gamma_rel: float
    sources: dict = field(default_factory=dict)

    def vlight_adv(self, fact_time: float) -> float:
        """Vlight_adv in JOREK units (mod_elt_matrix_fft.f90:289-290)."""
        return (self.re_adv_fact * self.vpar_re_sign * _SPEED_OF_LIGHT * fact_time
                * math.sqrt(1.0 - 1.0 / self.gamma_rel**2))


def streaming_parameters(log: Path | str, in_main: Path | str) -> StreamingParameters:
    """Each value from the run's log (what the binary ran with; the last
    time it was logged), else in_main, else JOREK's default. F0 has no
    default: without it there is no streaming term to draw."""
    from ashen.logfile import LogfileError, extract_from_file
    from ashen.namelist import NamelistError, read_field

    values, sources = {}, {}
    for key in ("re_adv_fact", "vpar_re_sign", "F0", "gamma_rel"):
        try:
            values[key] = float(extract_from_file(log, key, occurrence="last"))
            sources[key] = "log"
            continue
        except LogfileError:
            pass
        try:
            values[key] = float(read_field(in_main, key))
            sources[key] = "in_main"
            continue
        except (OSError, NamelistError, TypeError, ValueError):
            pass
        if key not in _JOREK_DEFAULTS:
            raise ValueError(f"no {key} in {Path(log).name} or {Path(in_main).name}")
        values[key], sources[key] = _JOREK_DEFAULTS[key], "JOREK default"
    return StreamingParameters(**values, sources=sources)


def _weights(n_harmonics: int, n_period: int, phi: float) -> np.ndarray:
    """JOREK's toroidal basis at ``phi``: 1, cos(n phi), sin(n phi), ..."""
    w = np.ones(n_harmonics)
    for i in range(1, (n_harmonics - 1) // 2 + 1):
        w[2 * i - 1] = np.cos(i * n_period * phi)
        w[2 * i] = np.sin(i * n_period * phi)
    return w


def _phi_derivative_weights(n_harmonics: int, n_period: int, phi: float) -> np.ndarray:
    """d/dphi of :func:`_weights`."""
    w = np.zeros(n_harmonics)
    for i in range(1, (n_harmonics - 1) // 2 + 1):
        n = i * n_period
        w[2 * i - 1] = -n * np.sin(n * phi)
        w[2 * i] = n * np.cos(n * phi)
    return w


class _GridFields:
    """Each toroidal harmonic of a nodal field interpolated once onto the
    regular grid, with its gradient, so any toroidal angle is a weighted
    sum and any product of fields is cheap."""

    def __init__(self, R, Z, triangles, harmonics: np.ndarray, RR, ZZ, *, gradient: bool):
        from matplotlib.tri import CubicTriInterpolator

        mesh, nodes = node_mesh(R, Z, triangles)
        values, d_R, d_Z = [], [], []
        for h in harmonics:
            interp = CubicTriInterpolator(mesh, h[nodes], kind="geom")
            values.append(np.ma.filled(interp(RR, ZZ), np.nan))
            if gradient:
                gR, gZ = interp.gradient(RR, ZZ)
                d_R.append(np.ma.filled(gR, np.nan))
                d_Z.append(np.ma.filled(gZ, np.nan))
        self.values = np.array(values)
        self.d_R = np.array(d_R) if gradient else None
        self.d_Z = np.array(d_Z) if gradient else None

    @staticmethod
    def combine(stack: np.ndarray, w: np.ndarray) -> np.ndarray:
        """The field at the toroidal angle whose basis weights are ``w``."""
        return np.tensordot(w, stack, axes=1)


def _psi_harmonics(path: Path | str) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as f:
        return f["values"][0, 0, :, :]


@dataclass(frozen=True)
class TermBalance:
    """The actual change and each term on a regular grid, m^-3 s^-1,
    masked outside the mesh."""

    R: np.ndarray
    Z: np.ndarray
    #: (n_RE[following] - n_RE[previous]) / (t[following] - t[previous])
    dn_dt: np.ma.MaskedArray
    #: {"exb": ..., "streaming": ...}: each term as written, at the middle restart
    terms: dict
    #: n_RE at the middle restart (same phi, or n = 0 with the toroidal average)
    density: np.ma.MaskedArray
    #: (dn/dR, dn/dZ) of that density, m^-4: the rigid-shift baseline's basis
    density_gradient: tuple
    #: (previous, middle, following) restart indices
    steps: tuple[int, int, int]
    #: t[following] - t[previous], seconds
    dt: float
    #: largest |v_E| of the flow drawn, m/s
    max_speed: float
    phi: float
    toroidal_average: bool
    #: "kink" (u's n > 0 part) or "all"
    flow: str
    parameters: StreamingParameters

    @property
    def max_shift(self) -> float:
        """How far the fastest flow moves in half the time difference, m.
        The time difference describes the middle restart only if this is
        small against the structures."""
        return self.max_speed * self.dt / 2

    def _valid(self) -> np.ndarray:
        bad = np.ma.getmaskarray(self.dn_dt)
        for t in self.terms.values():
            bad = bad | np.ma.getmaskarray(t)
        return ~bad

    def correlations(self) -> dict[str, float]:
        """{term: signed pattern correlation with dn_dt}. Independent of
        either side's strength: +1 is the same shape in the same places,
        -1 the same shape with the opposite sign, ~0 no match."""
        ok = self._valid()
        y = np.ma.getdata(self.dn_dt)[ok]
        out = {}
        for name, t in self.terms.items():
            x = np.ma.getdata(t)[ok]
            out[name] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else math.nan
        return out

    def rigid_shift(self) -> dict[str, float]:
        """The baseline: the best rigid slide of the n_RE profile,
        dn/dt = -(v_R dn/dR + v_Z dn/dZ), by least squares. ``{"r": pattern
        correlation of that fit with dn_dt, "v_R", "v_Z": m/s}``."""
        ok = self._valid() & np.isfinite(self.density_gradient[0]) & np.isfinite(self.density_gradient[1])
        y = np.ma.getdata(self.dn_dt)[ok]
        A = -np.column_stack([np.asarray(g)[ok] for g in self.density_gradient])
        if not len(y) or not np.any(A) or not y.std() > 0:
            return {"r": math.nan, "v_R": math.nan, "v_Z": math.nan}
        (v_R, v_Z), *_ = np.linalg.lstsq(A, y, rcond=None)
        fit = A @ [v_R, v_Z]
        r = float(np.corrcoef(fit, y)[0, 1]) if fit.std() > 0 else math.nan
        return {"r": r, "v_R": float(v_R), "v_Z": float(v_Z)}

    def fit(self) -> dict[str, float]:
        """Least squares dn_dt = sum(coefficient * term): ``{term:
        coefficient, "explained": share of dn_dt's variance}``. Each
        coefficient is 1 if that term acts at the strength the equation
        says."""
        ok = self._valid()
        y = np.ma.getdata(self.dn_dt)[ok]
        A = np.column_stack([np.ma.getdata(self.terms[name])[ok] for name in TERMS])
        if not len(y) or not np.any(A):
            return {**{name: math.nan for name in TERMS}, "explained": math.nan}
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ coef
        syy = float(np.sum(y * y))
        out = {name: float(c) for name, c in zip(TERMS, coef)}
        out["explained"] = 1.0 - float(np.sum(resid * resid)) / syy if syy > 0 else math.nan
        return out


def term_balance(
    previous: Path | str,
    now: Path | str,
    following: Path | str,
    parameters: StreamingParameters,
    *,
    phi: float = 0.0,
    toroidal_average: bool = False,
    flow: str = "kink",
    n_grid: int = 120,
) -> TermBalance:
    """The balance at restart ``now``, the time difference from
    ``previous`` to ``following`` (either may be ``now`` itself: a one-sided
    difference at the first or last restart). ``phi`` in radians, ignored
    with ``toroidal_average`` (both sides averaged over the toroidal angle:
    the n = 0 balance). ``flow``: the E x B term from u's n > 0 part
    ("kink") or every harmonic ("all"); the density is always complete.
    """
    if flow not in ("kink", "all"):
        raise ValueError(f"flow must be 'kink' or 'all', got {flow!r}")
    d_now = read_re_density(now)
    exb_flow = read_exb_flow(now)
    psi_h = _psi_harmonics(now)
    d_prev = d_now if Path(previous) == Path(now) else read_re_density(previous)
    d_next = d_now if Path(following) == Path(now) else read_re_density(following)
    dt = d_next.time - d_prev.time
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(
            f"restarts {d_prev.index} and {d_next.index} give no positive time difference "
            f"(t = {d_prev.time}, {d_next.time})"
        )
    ft = exb_flow.fact_time
    v_adv = parameters.vlight_adv(ft)
    F0 = parameters.F0

    R = np.linspace(d_now.R.min(), d_now.R.max(), n_grid)
    Z = np.linspace(d_now.Z.min(), d_now.Z.max(), n_grid)
    RR, ZZ = np.meshgrid(R, Z)

    def grid(d: ReDensity, harmonics, *, gradient):
        return _GridFields(d.R, d.Z, d.triangles, harmonics, RR, ZZ, gradient=gradient)

    q = grid(d_now, d_now.harmonics * d_now.R, gradient=True)      # q = R n_RE, ~ nre
    u = grid(d_now, exb_flow.u, gradient=True)
    ps = grid(d_now, psi_h, gradient=True)
    n_prev = grid(d_prev, d_prev.harmonics, gradient=False)
    n_next = grid(d_next, d_next.harmonics, gradient=False)

    n_period = d_now.n_period
    if toroidal_average:
        i_max = max(len(d_now.harmonics), len(exb_flow.u), len(psi_h)) // 2
        n_phi = 4 * i_max + 4                    # exact for products of the series
        phis = np.arange(n_phi) * (2 * np.pi / n_period) / n_phi
    else:
        phis = np.array([phi])

    C = _GridFields.combine
    exb_all, par_all, dn_all, dens_all, dnR_all, dnZ_all, speeds = [], [], [], [], [], [], []
    for p in phis:
        wq = _weights(len(d_now.harmonics), n_period, p)
        dwq = _phi_derivative_weights(len(d_now.harmonics), n_period, p)
        wu = _weights(len(exb_flow.u), n_period, p)
        if flow == "kink":
            wu[0] = 0.0
        wp = _weights(len(psi_h), n_period, p)
        qv, qR, qZ, qP = C(q.values, wq), C(q.d_R, wq), C(q.d_Z, wq), C(q.values, dwq)
        uR, uZ = C(u.d_R, wu), C(u.d_Z, wu)
        pR, pZ = C(ps.d_R, wp), C(ps.d_Z, wp)
        # d q / dt in JOREK time units, then -> d n_RE / dt in s^-1: / R / fact_time
        exb_all.append((RR * (qR * uZ - qZ * uR) + 2 * qv * uZ) / RR / ft)
        par_all.append(-(v_adv / (F0 * RR)) * (RR * (qR * pZ - qZ * pR) + qv * pZ + F0 * qP) / RR / ft)
        dn_all.append((C(n_next.values, _weights(len(d_next.harmonics), d_next.n_period, p))
                       - C(n_prev.values, _weights(len(d_prev.harmonics), d_prev.n_period, p))) / dt)
        dens_all.append(qv / RR)
        dnR_all.append((qR - qv / RR) / RR)          # n = q / R
        dnZ_all.append(qZ / RR)
        speeds.append(np.nanmax(np.hypot(RR * uZ, RR * uR)) / ft)

    dn_dt, exb, par, dens, dnR, dnZ = (
        np.mean(a, axis=0) for a in (dn_all, exb_all, par_all, dens_all, dnR_all, dnZ_all)
    )
    mask = ~(np.isfinite(dn_dt) & np.isfinite(exb) & np.isfinite(par))
    masked = lambda a: np.ma.array(a, mask=mask)
    return TermBalance(
        R=R, Z=Z, dn_dt=masked(dn_dt), terms={"exb": masked(exb), "streaming": masked(par)},
        density=masked(dens), density_gradient=(dnR, dnZ), steps=(d_prev.index, d_now.index, d_next.index), dt=float(dt),
        max_speed=float(np.nanmax(speeds)), phi=float(phi),
        toroidal_average=bool(toroidal_average), flow=flow, parameters=parameters,
    )
