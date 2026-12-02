"""n_RE in the connection-length figures' flux coordinates.

The LC/LCTT and LCtheta figures put psi_n on the y-axis in the convention
cases.toml's psi_n_in uses: JOREK's normalised flux divided by
real_psi_edge (see diagnostics.connection_length, KNOWN_ISSUES.md #7). The
functions here put n_RE on that same axis, so the figures can be read
against each other row for row:

- :func:`surface_profile`: the n = 0 density averaged over each psi_n bin
  (volume weighted), for the time view (plot --diag lc_nre).
- :func:`theta_psi_field`: n_RE on the nodes at one toroidal angle, placed
  at each node's (theta, psi_n), for contours over the LCtheta map.

psi_n on a node comes from the axisymmetric (n = 0) psi, normalised with
the psi_axis/psi_bnd JOREK recorded for that step. Like everything in
re_density, this works on the grid nodes, with no Bezier interpolation:
a bin average is the mean of the nodes inside it, not an integral over the
surface. Good for seeing where n_RE moves, not for measuring it to a
percent.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ashen.diagnostics.re_density import ReDensity, node_volumes, read_re_density

__all__ = [
    "SurfaceProfile",
    "surface_profile",
    "read_surface_profile",
    "theta_psi_field",
]


@dataclass(frozen=True)
class SurfaceProfile:
    """The n = 0 n_RE averaged over each psi_n bin of one restart."""

    index: int
    #: seconds; nan if the restart does not say
    time: float
    #: (n_bins,) m^-3; nan for a bin with no node in it
    values: np.ndarray


def surface_profile(d: ReDensity, edges: np.ndarray, *, real_psi_edge: float) -> np.ndarray:
    """Volume-weighted mean of the n = 0 density over the nodes in each
    bin of ``edges`` (psi_n in the psi_n_in convention: JOREK's psi_n /
    real_psi_edge). nan for an empty bin."""
    y = d.psi_n / real_psi_edge
    w = node_volumes(d)
    which = np.digitize(y, edges) - 1
    n_bins = len(edges) - 1
    ok = (which >= 0) & (which < n_bins)
    total = np.bincount(which[ok], weights=(w * d.n0)[ok], minlength=n_bins)
    weight = np.bincount(which[ok], weights=w[ok], minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight > 0, total / weight, np.nan)


def read_surface_profile(path: Path | str, edges: np.ndarray, real_psi_edge: float) -> SurfaceProfile:
    """:func:`surface_profile` for one restart file. Top level (and taking
    only picklable arguments) so a process pool can run it."""
    d = read_re_density(path)
    return SurfaceProfile(
        index=d.index, time=d.time,
        values=surface_profile(d, np.asarray(edges), real_psi_edge=real_psi_edge),
    )


def theta_psi_field(
    d: ReDensity, axis: tuple[float, float], phi: float, *, real_psi_edge: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(theta, psi_n, n_RE)`` on every node at toroidal angle ``phi``
    (every harmonic), theta = atan2(Z - Z_axis, R - R_axis) -- the LCtheta
    figure's x-axis -- and psi_n in the psi_n_in convention.

    Nodes that coincide (the collapsed corners at a polar grid's centre)
    are kept once.
    """
    theta = np.arctan2(d.Z - axis[1], d.R - axis[0])
    y = d.psi_n / real_psi_edge
    values = d.at(phi)
    _, keep = np.unique(np.round(np.column_stack([d.R, d.Z]), 12), axis=0, return_index=True)
    keep = np.sort(keep)
    return theta[keep], y[keep], values[keep]
