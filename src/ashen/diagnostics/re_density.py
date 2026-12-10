"""The runaway-electron density of JOREK's RE fluid, read from a restart.

No JOREK tool is run: the node values of every toroidal harmonic are in the
restart file. For model600 built with the RE fluid, n_RE is the last
variable (``var_nre``, models/model600/mod_model_settings.f90:67).

SI units as jorek2_postproc's ``nre`` expression gives them
(diagnostics/new_diag/mod_expression.f90:2021, :2053)::

    n_RE [m^-3] = nre * sqrt(rho_0 / mu_0) / (e R),   rho_0 = central_density 1e20 central_mass amu

Toroidal basis (elements/basis_at_gaussian.f90:78-88): harmonic 1 is n = 0,
harmonic 2i is cos(i n_period phi), harmonic 2i+1 is sin(i n_period phi).

What is here is the field **on the grid nodes**. Between nodes a plot
interpolates linearly, where JOREK uses cubic Bezier elements: good for
looking at where the runaways are, not for measuring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ashen.physics import ELEMENTARY_CHARGE, MU_0

__all__ = [
    "DensityChange", "ReDensity", "RE_FLUID_FIELDS", "density_change", "has_re_fluid",
    "node_volumes", "read_re_density", "sample_nodes",
]

_SPEED_OF_LIGHT = 299792458.0
_ATOMIC_MASS_UNIT = 1.66053906660e-27


@dataclass(frozen=True)
class ReDensity:
    """n_RE on the nodes of one restart, every toroidal harmonic."""

    #: JOREK's index_now for this restart.
    index: int
    #: Seconds; nan if the restart does not say.
    time: float
    R: np.ndarray
    Z: np.ndarray
    #: (n_triangles, 3) node indices: each grid element as two triangles.
    triangles: np.ndarray
    #: Axisymmetric (n = 0) psi and zj on the nodes, JOREK units.
    psi: np.ndarray
    zj: np.ndarray
    #: (n_tor, n_nodes), m^-3. Signed so that the total n = 0 density (its
    #: volume integral) is positive; local undershoots may stay negative
    #: (JOREK stores it with the sign of the runaways' parallel velocity).
    harmonics: np.ndarray
    n_period: int
    #: |Ipre_tot| JOREK itself recorded for this step, A; nan if not in the file.
    ipre_tot: float
    #: psi at the magnetic axis and the boundary JOREK recorded for this
    #: step (psi_axis_t/psi_bnd_t), JOREK units; nan if not in the file.
    psi_axis: float = float("nan")
    psi_bnd: float = float("nan")

    @property
    def psi_n(self) -> np.ndarray:
        """JOREK's normalised flux on the nodes, from the n = 0 psi:
        ``(psi - psi_axis) / (psi_bnd - psi_axis)``, as get_psi_n does
        (jorek2_poincare.f90). Raises ValueError without the two values."""
        if not (np.isfinite(self.psi_axis) and np.isfinite(self.psi_bnd)):
            raise ValueError(f"restart {self.index}: no psi_axis_t/psi_bnd_t to normalise psi by")
        return (self.psi - self.psi_axis) / (self.psi_bnd - self.psi_axis)

    @property
    def n0(self) -> np.ndarray:
        """The axisymmetric part."""
        return self.harmonics[0]

    def at(self, phi: float, *, perturbation: bool = False) -> np.ndarray:
        """n_RE on the nodes at toroidal angle ``phi`` (radians).
        ``perturbation``: the n > 0 part alone."""
        return _at(self.harmonics, self.n_period, phi, perturbation=perturbation)

    def mode_amplitudes(self) -> dict[int, float]:
        """{toroidal mode number n: largest amplitude of that mode on any
        node}, m^-3. n = 0 is the largest |n_RE,0|."""
        out = {0: float(np.abs(self.n0).max())}
        for i in range(1, (self.harmonics.shape[0] - 1) // 2 + 1):
            out[i * self.n_period] = float(
                np.hypot(self.harmonics[2 * i - 1], self.harmonics[2 * i]).max()
            )
        return out

    def current(self) -> float:
        """e c times the integral of the n = 0 density over the poloidal
        plane, A: the runaway current if every runaway moved toroidally at
        c. Linear over each triangle, and without JOREK's B_phi / |B|, so it
        sits a little off Ipre_tot (0.06% on a 60 x 60 grid); what it is for
        is seeing whether runaways have left."""
        t = self.triangles
        r, z = self.R[t], self.Z[t]
        area = 0.5 * np.abs(
            (r[:, 1] - r[:, 0]) * (z[:, 2] - z[:, 0]) - (r[:, 2] - r[:, 0]) * (z[:, 1] - z[:, 0])
        )
        return float(ELEMENTARY_CHARGE * _SPEED_OF_LIGHT * (self.n0[t].mean(axis=1) * area).sum())


def sample_nodes(
    R: np.ndarray, Z: np.ndarray, triangles: np.ndarray, values: np.ndarray,
    r: np.ndarray, z: np.ndarray,
) -> np.ndarray:
    """Node ``values`` at the points (r, z), linear over the triangle each
    point falls in; nan outside the grid. Triangles of zero area (the
    collapsed elements at a polar grid's centre) are skipped, which
    matplotlib's TriFinder cannot do: it rejects such a grid outright."""
    r, z = np.atleast_1d(np.asarray(r, float)), np.atleast_1d(np.asarray(z, float))
    tr, tz = R[triangles], Z[triangles]
    x0, y0 = tr[:, 0], tz[:, 0]
    a, b = tr[:, 1] - x0, tr[:, 2] - x0
    c, d = tz[:, 1] - y0, tz[:, 2] - y0
    det = a * d - b * c
    keep = np.abs(det) > 1e-14 * np.abs(det).max()
    tri, x0, y0, a, b, c, d, det = (v[keep] for v in (triangles, x0, y0, a, b, c, d, det))
    out = np.full(r.shape, np.nan)
    eps = 1e-10
    for i, (px, py) in enumerate(zip(r, z)):
        dx, dy = px - x0, py - y0
        u = (d * dx - b * dy) / det
        v = (-c * dx + a * dy) / det
        inside = np.flatnonzero((u >= -eps) & (v >= -eps) & (u + v <= 1 + eps))
        if inside.size:
            k = inside[0]
            n0, n1, n2 = values[tri[k]]
            out[i] = n0 + u[k] * (n1 - n0) + v[k] * (n2 - n0)
    return out


def _at(harmonics: np.ndarray, n_period: int, phi: float, *, perturbation: bool = False) -> np.ndarray:
    """The field the harmonics (JOREK's toroidal basis) give at ``phi``."""
    out = np.zeros_like(harmonics[0]) if perturbation else harmonics[0].copy()
    for i in range(1, (harmonics.shape[0] - 1) // 2 + 1):
        angle = i * n_period * phi
        out += harmonics[2 * i - 1] * np.cos(angle) + harmonics[2 * i] * np.sin(angle)
    return out


@dataclass(frozen=True)
class DensityChange:
    """How much n_RE differs between two restarts on the same grid, relative
    to the reference restart. Zero only when the two are identical node for
    node, every harmonic."""

    #: JOREK's index_now of the reference restart.
    reference_index: int
    #: RMS of the difference over the torus (volume weighted, every
    #: harmonic) / RMS of the reference density.
    rms: float
    #: Largest |difference| on any node at any of the sampled toroidal
    #: angles / largest reference density there.
    peak: float
    #: The same two for the axisymmetric (n = 0) part alone.
    rms_n0: float
    peak_n0: float

    @property
    def identical(self) -> bool:
        return self.rms == 0.0 and self.peak == 0.0


def node_volumes(d: ReDensity) -> np.ndarray:
    """Each node's share of the volume per radian, R dA with each triangle's
    area split equally between its three corners."""
    return _node_volumes(d.R, d.Z, d.triangles)


def _node_volumes(R: np.ndarray, Z: np.ndarray, t: np.ndarray) -> np.ndarray:
    r, z = R[t], Z[t]
    area = 0.5 * np.abs((r[:, 1] - r[:, 0]) * (z[:, 2] - z[:, 0]) - (r[:, 2] - r[:, 0]) * (z[:, 1] - z[:, 0]))
    out = np.zeros_like(R)
    np.add.at(out, t.ravel(), np.repeat(area / 3.0, 3))
    return out * R


def density_change(now: ReDensity, ref: ReDensity, *, n_phi: int = 32) -> DensityChange:
    """How much ``now``'s n_RE differs from ``ref``'s (DensityChange).

    The RMS is exact for the toroidal basis: over a full turn the n = 0
    part counts once and each cos/sin part half. The peak samples ``n_phi``
    toroidal angles. Raises ValueError for two different grids.
    """
    if now.R.shape != ref.R.shape or not (np.allclose(now.R, ref.R) and np.allclose(now.Z, ref.Z)):
        raise ValueError(
            f"steps {now.index} and {ref.index} are on different grids: their densities cannot be "
            "compared node for node"
        )
    size = max(now.harmonics.shape[0], ref.harmonics.shape[0])

    def padded(h):
        return np.vstack([h, np.zeros((size - h.shape[0], h.shape[1]))])

    a, b = padded(now.harmonics), padded(ref.harmonics)
    diff = a - b
    weights = node_volumes(ref)
    mode_weight = np.r_[1.0, np.full(size - 1, 0.5)][:, None]

    def rms(h):
        return float(np.sqrt((mode_weight * h**2 * weights).sum() / weights.sum()))

    def ratio(x, y):
        return 0.0 if x == 0.0 else (x / y if y > 0.0 else float("inf"))

    phis = np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)
    diff_peak = max(float(np.abs(_at(diff, ref.n_period, p)).max()) for p in phis)
    ref_peak = max(float(np.abs(_at(b, ref.n_period, p)).max()) for p in phis)
    d0 = diff[:1]
    return DensityChange(
        reference_index=ref.index,
        rms=ratio(rms(diff), rms(b)),
        peak=ratio(diff_peak, ref_peak),
        rms_n0=ratio(rms(d0), rms(b[:1])),
        peak_n0=ratio(float(np.abs(d0).max()), float(np.abs(b[0]).max())),
    )


def read_re_density(path: Path | str) -> ReDensity:
    """n_RE from one restart. Raises ValueError, saying what is missing, for
    a file without the datasets the conversion to m^-3 needs.

    The caller must know the run has the RE fluid: nothing in a restart
    says which variable is which, and without it the last variable is
    something else.
    """
    import h5py  # lazy, as elsewhere: the package imports without it

    path = Path(path)
    with h5py.File(path, "r") as f:
        missing = [k for k in ("values", "x", "central_density", "central_mass") if k not in f]
        if missing:
            raise ValueError(f"{path.name}: no {', '.join(missing)} in this restart")
        # Only the three variables used: on a large grid `values` is tens of
        # MB per restart, and a time series reads hundreds of them.
        n_var = f["values"].shape[0]
        psi_n0 = f["values"][0, 0, 0, :]
        zj_n0 = f["values"][2, 0, 0, :]
        nre = f["values"][n_var - 1, 0, :, :]
        x = f["x"][()]
        rho_0 = float(f["central_density"][0]) * 1e20 * float(f["central_mass"][0]) * _ATOMIC_MASS_UNIT
        index = int(f["index_now"][0]) if "index_now" in f else 0
        n_period = int(f["n_period"][0]) if "n_period" in f else 1
        time = float("nan")
        if "t_now" in f and "sqrt_mu0_rho0" in f:
            time = float(f["t_now"][0]) * float(f["sqrt_mu0_rho0"][0])
        ipre = float("nan")
        if "Ipre_tot_t" in f and 0 < index <= f["Ipre_tot_t"].shape[0]:
            ipre = abs(float(f["Ipre_tot_t"][index - 1]))
        psi_axis = psi_bnd = float("nan")
        if "psi_axis_t" in f and "psi_bnd_t" in f and 0 < index <= f["psi_axis_t"].shape[0]:
            psi_axis = float(f["psi_axis_t"][index - 1])
            psi_bnd = float(f["psi_bnd_t"][index - 1])
        quads = None
        if "vertex" in f:
            n_elements = int(f["n_elements"][0]) if "n_elements" in f else f["vertex"].shape[1]
            quads = f["vertex"][:, :n_elements].T - 1

    R, Z = x[0, 0, 0, :], x[1, 0, 0, :]
    if quads is None:
        # no element list (a file not written by JOREK): any triangulation of the nodes
        from matplotlib.tri import Triangulation

        triangles = Triangulation(R, Z).triangles
    else:
        triangles = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])

    harmonics = nre * np.sqrt(rho_0 / MU_0) / (ELEMENTARY_CHARGE * R)
    # JOREK stores n_RE with the sign of the runaways' parallel velocity.
    # Take the sign from the total (the volume integral of n = 0), not from
    # the largest value: in a nonlinear phase undershoots can make a local
    # negative pocket deeper than the peak, and that must not flip the field.
    if harmonics.shape[1] and np.sum(harmonics[0] * _node_volumes(R, Z, triangles)) < 0:
        harmonics = -harmonics
    return ReDensity(
        index=index, time=time, R=R, Z=Z, triangles=triangles,
        psi=psi_n0, zj=zj_n0,
        harmonics=harmonics, n_period=n_period, ipre_tot=ipre,
        psi_axis=psi_axis, psi_bnd=psi_bnd,
    )


#: in_main fields that only a run with the RE fluid sets.
RE_FLUID_FIELDS = ("vpar_re_sign", "re_initialize", "initial_re_current_fraction")


def has_re_fluid(in_main: Path | str) -> bool:
    """Whether in_main sets any RE-fluid field. A restart does not say which
    variable is which, so this is what stands between an n_RE figure and
    showing some other model's last variable as n_RE."""
    from ashen.namelist import NamelistError, read_field

    for name in RE_FLUID_FIELDS:
        try:
            read_field(in_main, name)
            return True
        except (OSError, NamelistError):
            continue
    return False
