"""LC / LCTT connection-length colour maps.

Ports data_jorek.py:597 color_con_length_plot. The matrix itself moved to
diagnostics.connection_length (no matplotlib import) -- this module is
drawing only.

Legacy filename convention preserved: LCTT_ for the true-time x-axis, LC_
for the step-index x-axis (data_jorek.py:663,666) -- the other
sub-plotter, connection_length_line_plot (L2_/L2TT_ line plots), is out
of scope; KNOWN_ISSUES.md #4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ashen.diagnostics.connection_length import ThetaConnectionLengths, smooth_ignoring_inf
from ashen.plotting import DEFAULT_DPI, style

__all__ = [
    "draw_connection_length_map",
    "plot_connection_length_map",
    "draw_theta_connection_length_map",
    "plot_theta_connection_length_map",
    "draw_nre_contours",
    "plot_lc_nre",
    "plot_edge_connection_map",
    "NRE_CONTOUR_FRACTIONS",
]

#: n_RE contour levels over the LCtheta map, as fractions of the largest
#: n_RE in the plotted region.
NRE_CONTOUR_FRACTIONS = (0.02, 0.1, 0.3, 0.5, 0.7, 0.9)

#: Legacy hardcoded bounds (data_jorek.py:605-606,655) -- connection lengths
#: below/above these saturate the colour scale. Kept as-is; not a physics
#: change to the matrix, only where the log colour scale clips.
_LOG_VMIN = 10.0
_LOG_VMAX = 60000.0
_LINEAR_VMAX = 50000.0


def draw_connection_length_map(
    ax,
    matrix: np.ndarray,
    x: np.ndarray,
    psi_n: np.ndarray,
    *,
    log: bool = True,
    smooth: bool = False,
    xlabel: str = "",
) -> "object":
    """Draw one ``(n_steps, n_psi)`` connection-length matrix as a
    ``pcolormesh`` onto ``ax``. Returns the mappable, for an external
    colourbar -- unlike the legacy version, which always drew its own.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    Z = matrix.T  # (n_psi, n_steps), matching data_jorek.py:610 `L_matrix.T`
    if smooth:
        Z = smooth_ignoring_inf(Z, window=3)

    X, Y = np.meshgrid(x, psi_n)
    Z_masked = np.ma.masked_where(np.isinf(Z), Z)

    cmap = plt.get_cmap("RdYlGn_r").with_extremes(bad="black")

    if log:
        pcm = ax.pcolormesh(
            X, Y, Z_masked, cmap=cmap, shading="auto",
            norm=LogNorm(vmin=_LOG_VMIN, vmax=_LOG_VMAX),
        )
    else:
        pcm = ax.pcolormesh(X, Y, Z_masked, cmap=cmap, shading="auto", vmax=_LINEAR_VMAX)

    ax.set_ylabel(r"$\Psi_N$")
    if xlabel:
        ax.set_xlabel(xlabel)
    return pcm


def plot_connection_length_map(
    matrix: np.ndarray,
    steps: list[int],
    psi_n: np.ndarray,
    out_dir: Path | str,
    *,
    true_times: list[float] | None = None,
    plot_true_times: bool = True,
    log: bool = True,
    smooth: bool = False,
    figsize: tuple[float, float] = (7, 5),
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Draw and save one LC/LCTT figure. ``true_times`` is required when
    ``plot_true_times=True`` -- ports ``data_jorek.py:598-600``'s
    ``x = np.array(true_times)*1e6`` vs ``x = restart_times`` branch.
    """
    import matplotlib.pyplot as plt

    if plot_true_times:
        if true_times is None:
            raise ValueError("plot_true_times=True needs true_times")
        x = np.asarray(true_times) * 1e6
        prefix, xlabel = "LCTT", r"t [$\mu s$]"
    else:
        x = np.asarray(steps)
        prefix, xlabel = "LC", "Time step"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{prefix}_{min(steps)}_{max(steps)}.png"

    with style():
        fig, ax = plt.subplots(figsize=figsize)
        pcm = draw_connection_length_map(ax, matrix, x, psi_n, log=log, smooth=smooth, xlabel=xlabel)
        fig.colorbar(pcm, ax=ax, label="Connection Length [m]")
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _row_edges(values: np.ndarray) -> np.ndarray:
    """Cell edges for the psi_n rows: midway between neighbours, the outer
    rows extended by half their neighbour gap (0.05 for a lone row)."""
    v = np.asarray(values, dtype=float)
    if v.size == 1:
        return np.array([v[0] - 0.05, v[0] + 0.05])
    mids = 0.5 * (v[1:] + v[:-1])
    return np.concatenate([[v[0] - (mids[0] - v[0])], mids, [v[-1] + (v[-1] - mids[-1])]])


def _periodic_theta_edges(theta: np.ndarray) -> np.ndarray:
    """Cell edges for sorted angular samples on a circle: each sample owns
    the arc up to halfway to its neighbours, wrapping last -> first. The
    edges may run past [-pi, pi]; the caller draws shifted copies."""
    if theta.size == 1:
        return np.array([theta[0] - np.pi, theta[0] + np.pi])
    wrap = 0.5 * (theta[-1] + theta[0] + 2 * np.pi)
    mids = 0.5 * (theta[1:] + theta[:-1])
    return np.concatenate([[wrap - 2 * np.pi], mids, [wrap]])


def draw_theta_connection_length_map(
    ax,
    data: ThetaConnectionLengths,
    psi_n: np.ndarray,
    *,
    log: bool = True,
    show_samples: bool = True,
) -> "object | None":
    """Each psi_n row is split into cells, one per angular sample, coloured
    by that field line's own connection length. Samples are not evenly
    spaced in theta (they are evenly spaced along the flux-surface file), so
    each row gets its own cell edges. Same colour scale and confined-line
    (black) convention as :func:`draw_connection_length_map`. Returns the
    mappable, or None if no row had any samples.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    cmap = plt.get_cmap("RdYlGn_r").with_extremes(bad="black")
    norm = LogNorm(vmin=_LOG_VMIN, vmax=_LOG_VMAX) if log else Normalize(vmin=0.0, vmax=_LINEAR_VMAX)

    order = np.argsort(psi_n)
    psi_sorted = np.asarray(psi_n, dtype=float)[order]
    y_edges = _row_edges(psi_sorted)

    pcm = None
    for row, i in enumerate(order):
        th, L = data.theta[i], data.length[i]
        if th.size == 0:
            continue
        x_edges = _periodic_theta_edges(th)
        Z = np.ma.masked_where(~np.isfinite(L), L)[None, :]
        Y = np.array([[y_edges[row]], [y_edges[row + 1]]]) * np.ones((1, x_edges.size))
        for shift in (-2 * np.pi, 0.0, 2 * np.pi):
            X = np.vstack([x_edges + shift, x_edges + shift])
            pcm = ax.pcolormesh(X, Y, Z, cmap=cmap, norm=norm, shading="flat")
        if show_samples:
            # mid-grey: visible on both the colour map and black (confined) cells
            ax.plot(th, np.full(th.size, psi_sorted[row]), ".", color="0.5", ms=1.5)

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlabel(r"$\theta$ of start point (about the magnetic axis)")
    ax.set_ylabel(r"$\Psi_N$")
    return pcm


def draw_nre_contours(ax, theta: np.ndarray, psi_n: np.ndarray, values: np.ndarray) -> "object | None":
    """Contours of n_RE given on scattered nodes at (theta, psi_n), over
    whatever ``ax`` already shows, within its current limits. Levels are
    :data:`NRE_CONTOUR_FRACTIONS` of the largest value in view, labelled as
    those fractions. White with a black edge, to read over both the colour
    map and black (confined) cells. None if no node is in view.

    Nodes are copied at theta +- 2 pi so contours run through the +-pi
    seam, triangulated (in theta, 2 pi psi_n, so both axes weigh about the
    same) and interpolated linearly onto a regular grid.
    """
    import matplotlib.patheffects as pe
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    y_lo, y_hi = ax.get_ylim()
    margin = 0.1 * (y_hi - y_lo)
    sel = (psi_n >= y_lo - margin) & (psi_n <= y_hi + margin) & np.isfinite(values)
    if sel.sum() < 3:
        return None
    th = np.concatenate([theta[sel] + k * 2 * np.pi for k in (-1, 0, 1)])
    yy = np.tile(psi_n[sel], 3)
    vv = np.tile(values[sel], 3)
    near = np.abs(th) <= np.pi + 1.0
    th, yy, vv = th[near], yy[near], vv[near]
    tri = Triangulation(th, yy, Triangulation(th, 2 * np.pi * yy).triangles)
    TH, Y = np.meshgrid(np.linspace(-np.pi, np.pi, 361), np.linspace(y_lo, y_hi, 241))
    grid = LinearTriInterpolator(tri, vv)(TH, Y)
    peak = float(np.nanmax(grid)) if np.ma.count(grid) else 0.0
    if not peak > 0:
        return None
    levels = [peak * f for f in NRE_CONTOUR_FRACTIONS]
    cs = ax.contour(TH, Y, grid, levels=levels, colors="w", linewidths=0.9)
    cs.set(path_effects=[pe.withStroke(linewidth=2.0, foreground="k")])
    ax.clabel(cs, fmt={lev: f"{f:g}" for lev, f in zip(cs.levels, NRE_CONTOUR_FRACTIONS)}, fontsize=7)
    return cs


def plot_theta_connection_length_map(
    data: ThetaConnectionLengths,
    psi_n: np.ndarray,
    step: int,
    out_dir: Path | str,
    *,
    true_time: float | None = None,
    nre: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    nre_phi: float = 0.0,
    log: bool = True,
    prefix: str = "LCtheta",
    label: str = "Connection Length [m]",
    note: str | None = None,
    figsize: tuple[float, float] = (7, 5),
    dpi: int = DEFAULT_DPI,
) -> Path | None:
    """Draw and save one step's LCtheta figure. None (nothing written) if
    no requested surface has cached lines. ``prefix``, ``label`` and
    ``note`` (a title line) let the same layout show another per-line
    length, e.g. the length to the grid edge (LCedgetheta).

    ``nre``: ``(theta, psi_n, n_RE)`` on the nodes
    (re_flux.theta_psi_field) to contour over the map; ``nre_phi`` is the
    toroidal angle it was taken at, for the title."""
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{prefix}_{step}.png"

    with style():
        fig, ax = plt.subplots(figsize=figsize)
        pcm = draw_theta_connection_length_map(ax, data, np.asarray(psi_n), log=log)
        if pcm is None:
            plt.close(fig)
            return None
        fig.colorbar(pcm, ax=ax, label=label)
        title = f"step {step}"
        if true_time is not None:
            title += rf", t = {true_time * 1e6:.1f} $\mu s$"
        if note:
            title += "\n" + note
        if nre is not None and draw_nre_contours(ax, *nre) is not None:
            title += (
                "\n" + rf"contours: $n_{{RE}}$ at $\varphi$ = {np.degrees(nre_phi):g}$^\circ$"
                " (the Poincare section), fraction of its max"
            )
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_lc_nre(
    matrix: np.ndarray,
    lc_times: np.ndarray,
    psi_n: np.ndarray,
    nre_times: np.ndarray,
    nre_edges: np.ndarray,
    nre_change: np.ndarray,
    out_path: Path | str,
    *,
    front: np.ndarray,
    ref_time: float,
    log: bool = True,
    smooth: bool = False,
    figsize: tuple[float, float] = (7, 7.5),
    dpi: int = DEFAULT_DPI,
) -> Path:
    """The LCnRE figure: the LCTT map (top) over the change in the
    surface-averaged n = 0 n_RE since the reference restart (bottom), on
    one time axis and the same psi_n axis.

    ``nre_change`` is (n_times, n_bins) over the bins ``nre_edges``,
    already normalised (by the reference profile's peak). ``front``: per
    LC time, the innermost requested psi_n with any field line leaving
    (nan if none) -- drawn dashed on both panels. Times in seconds.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x_lc = np.asarray(lc_times) * 1e6
    x_nre = np.asarray(nre_times) * 1e6
    centres = 0.5 * (nre_edges[1:] + nre_edges[:-1])

    with style():
        fig, (top, bottom) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        pcm = draw_connection_length_map(top, matrix, x_lc, psi_n, log=log, smooth=smooth)
        fig.colorbar(pcm, ax=top, label="Connection Length [m]")

        span = float(np.nanmax(np.abs(nre_change))) if np.isfinite(nre_change).any() else 0.0
        span = span if span > 0 else 1.0
        cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.85")
        pc2 = bottom.pcolormesh(
            x_nre, centres, np.ma.masked_invalid(nre_change.T), cmap=cmap,
            norm=Normalize(vmin=-span, vmax=span), shading="nearest",
        )
        fig.colorbar(
            pc2, ax=bottom,
            label=r"$\Delta\langle n_{RE,0}\rangle$ / peak $\langle n_{RE,0}\rangle$"
            + rf" at {ref_time * 1e6:.1f} $\mu s$",
        )
        for ax, color in ((top, "w"), (bottom, "k")):
            if np.isfinite(front).any():
                ax.plot(x_lc, front, color=color, lw=1.2, ls="--", marker=".", ms=3)
        bottom.set_ylim(top.get_ylim())
        bottom.set_ylabel(r"$\Psi_N$")
        bottom.set_xlabel(r"t [$\mu s$]")
        top.set_title(
            "Connection length (top) and change in the surface-averaged n=0 $n_{RE}$ (bottom)\n"
            "dashed: innermost surface with a field line leaving",
            fontsize=10,
        )
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_edge_connection_map(
    fraction: np.ndarray,
    length: np.ndarray,
    times: np.ndarray,
    psi_n: np.ndarray,
    out_path: Path | str,
    *,
    max_turns: int,
    transit: str | None = None,
    log: bool = True,
    figsize: tuple[float, float] = (7, 7.5),
    dpi: int = DEFAULT_DPI,
) -> Path:
    """The LCedge figure: per requested surface and time, the share of its
    field lines that reach the edge of the grid (top) and the harmonic-mean
    length along them to it (bottom; black where none do within
    ``max_turns``). ``times`` in seconds; ``transit``: a title line saying
    how long streaming would take over such lengths."""
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(times) * 1e6
    with style():
        fig, (top, bottom) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        X, Y = np.meshgrid(x, psi_n)
        cmap = plt.get_cmap("viridis").with_extremes(bad="0.85")
        pc = top.pcolormesh(X, Y, np.ma.masked_invalid(fraction.T), cmap=cmap,
                            vmin=0.0, vmax=1.0, shading="auto")
        fig.colorbar(pc, ax=top, label="share reaching the grid edge")
        top.set_ylabel(r"$\Psi_N$")
        pcm = draw_connection_length_map(bottom, length, x, psi_n, log=log,
                                         xlabel=r"t [$\mu s$]")
        fig.colorbar(pcm, ax=bottom, label="length to the grid edge [m]")
        lines = [
            "Field lines reaching the edge of the grid",
            f"black: none within the {max_turns} turns traced",
        ]
        if transit:
            lines.append(transit)
        top.set_title("\n".join(lines), fontsize=10)
        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
