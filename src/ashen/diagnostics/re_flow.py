"""The poloidal E x B flow, read from a restart -- the flow that carries the
runaway density in JOREK's RE-fluid equation.

In the reduced model the poloidal E x B velocity comes from the potential
variable u (``var_u``, variable 2) alone. jorek2_postproc's expressions
(diagnostics/new_diag/mod_expression.f90:2309-2313)::

    V_ExB_R = -R du/dZ / fact_time,   V_ExB_Z = R du/dR / fact_time,
    fact_time = sqrt(mu_0 rho_norm)   (:1979; the restart's sqrt_mu0_rho0)

and the n_RE transport term carries n_RE with this same flow
(``R^2 [nre, u]``, models/model600/mod_elt_matrix_fft.f90:2140). So the
contours of u at a fixed toroidal angle are the streamlines of the
poloidal flow there.

As in re_density, this uses the field on the grid nodes, not JOREK's Bezier
elements: u is interpolated over the nodes with a smooth (cubic) fit, and
its gradient taken from that. Good for seeing the flow pattern, not for
measuring speeds to a percent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ashen.physics import MU_0

__all__ = ["ExBFlow", "read_exb_flow", "node_mesh"]

_ATOMIC_MASS_UNIT = 1.66053906660e-27


def node_mesh(R: np.ndarray, Z: np.ndarray, triangles: np.ndarray):
    """A matplotlib Triangulation of the grid that its TriFinder accepts, and
    the node index each of its points came from.

    Coincident nodes (the corners of a polar grid's collapsed centre
    elements, several nodes at one point) are merged, and the triangles
    that become degenerate are dropped. Matplotlib rejects the grid as it
    is (re_density.sample_nodes works around the same thing point by point).
    """
    from matplotlib.tri import Triangulation

    key = np.round(np.column_stack([R, Z]), 10)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    t = inverse[triangles]
    r, z = R[first][t], Z[first][t]
    area = 0.5 * ((r[:, 1] - r[:, 0]) * (z[:, 2] - z[:, 0]) - (r[:, 2] - r[:, 0]) * (z[:, 1] - z[:, 0]))
    distinct = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
    keep = distinct & (np.abs(area) > 1e-14 * np.abs(area).max())
    return Triangulation(R[first], Z[first], t[keep]), first


@dataclass(frozen=True)
class ExBFlow:
    """u on the nodes of one restart, every toroidal harmonic."""

    index: int
    R: np.ndarray
    Z: np.ndarray
    triangles: np.ndarray
    #: (n_tor, n_nodes), JOREK units
    u: np.ndarray
    n_period: int
    #: seconds per JOREK time unit, sqrt(mu_0 rho_norm)
    fact_time: float

    def u_at(self, phi: float, *, perturbation: bool = False) -> np.ndarray:
        """u on the nodes at toroidal angle ``phi`` (radians);
        ``perturbation``: the n > 0 part alone."""
        from ashen.diagnostics.re_density import _at

        return _at(self.u, self.n_period, phi, perturbation=perturbation)

    def velocity_on_grid(
        self, phi: float, *, perturbation: bool = False, n_grid: int = 120,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(R, Z, v_R, v_Z)``: the poloidal E x B velocity [m/s] at
        toroidal angle ``phi`` on a regular ``n_grid`` x ``n_grid`` grid over
        the mesh's extent. ``R``/``Z`` are 1-D; ``v_R``/``v_Z`` are
        (len(Z), len(R)) masked arrays, masked outside the mesh."""
        from matplotlib.tri import CubicTriInterpolator

        mesh, nodes = node_mesh(self.R, self.Z, self.triangles)
        u = self.u_at(phi, perturbation=perturbation)[nodes]
        Rg = np.linspace(self.R.min(), self.R.max(), n_grid)
        Zg = np.linspace(self.Z.min(), self.Z.max(), n_grid)
        RR, ZZ = np.meshgrid(Rg, Zg)
        du_dR, du_dZ = CubicTriInterpolator(mesh, u, kind="geom").gradient(RR, ZZ)
        v_R = -RR * du_dZ / self.fact_time
        v_Z = RR * du_dR / self.fact_time
        return Rg, Zg, np.ma.masked_invalid(v_R), np.ma.masked_invalid(v_Z)


def read_exb_flow(path: Path | str) -> ExBFlow:
    """u from one restart. Like re_density.read_re_density, the caller must
    know the model: variable 2 is u in JOREK's reduced MHD models."""
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        missing = [k for k in ("values", "x") if k not in f]
        if missing:
            raise ValueError(f"{path.name}: no {', '.join(missing)} in this restart")
        u = f["values"][1, 0, :, :]
        x = f["x"][()]
        index = int(f["index_now"][0]) if "index_now" in f else 0
        n_period = int(f["n_period"][0]) if "n_period" in f else 1
        if "sqrt_mu0_rho0" in f:
            fact_time = float(f["sqrt_mu0_rho0"][0])
        elif "central_density" in f and "central_mass" in f:
            rho = float(f["central_density"][0]) * 1e20 * float(f["central_mass"][0]) * _ATOMIC_MASS_UNIT
            fact_time = float(np.sqrt(MU_0 * rho))
        else:
            raise ValueError(f"{path.name}: no sqrt_mu0_rho0 or central_density/central_mass "
                             "to put the flow in m/s")
        quads = None
        if "vertex" in f:
            n_elements = int(f["n_elements"][0]) if "n_elements" in f else f["vertex"].shape[1]
            quads = f["vertex"][:, :n_elements].T - 1
    R, Z = x[0, 0, 0, :], x[1, 0, 0, :]
    if quads is None:
        from matplotlib.tri import Triangulation
        triangles = Triangulation(R, Z).triangles
    else:
        triangles = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return ExBFlow(index=index, R=R, Z=Z, triangles=triangles, u=u, n_period=n_period,
                   fact_time=fact_time)
