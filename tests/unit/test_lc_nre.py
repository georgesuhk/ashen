"""n_RE on the connection-length figures' flux axes: re_flux, plot --diag
lc_nre, and the n_RE contours over plot --diag lc_theta."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

h5py = pytest.importorskip("h5py")

from ashen.cli import plot as plot_cli  # noqa: E402
from ashen.diagnostics import poincare_cache as pc  # noqa: E402
from ashen.diagnostics.re_density import read_re_density  # noqa: E402
from ashen.diagnostics.re_flux import surface_profile, theta_psi_field  # noqa: E402
from ashen.paths import write_float  # noqa: E402
from ashen.physics import ELEMENTARY_CHARGE, MU_0  # noqa: E402
import ashen.plotting.connection_length as plc  # noqa: E402

AXIS = (1.5, 0.05)
N_PEAK = 5.0e16
RHO_0 = 0.01 * 1e20 * 2.0 * 1.66053906660e-27
PSI_AXIS, PSI_BND = -2.0, 0.5


def _restart(path, *, index, n_si=None, n_rho=21, n_theta=32):
    """A polar grid of quads around AXIS with psi_N = rho^2 (psi_axis_t /
    psi_bnd_t set so), and n_RE = n_si(psi_N) (default N_PEAK (1 - psi_N))
    with an n = 1 cos part of 1e-3 of it."""
    rho, theta = np.meshgrid(
        np.linspace(0, 1, n_rho), np.linspace(0, 2 * np.pi, n_theta, endpoint=False), indexing="ij"
    )
    R = (AXIS[0] + 0.4 * rho * np.cos(theta)).ravel()
    Z = (AXIS[1] + 0.4 * rho * np.sin(theta)).ravel()
    node = np.arange(n_rho * n_theta).reshape(n_rho, n_theta)
    quads = np.array([
        [node[i, j], node[i + 1, j], node[i + 1, (j + 1) % n_theta], node[i, (j + 1) % n_theta]]
        for i in range(n_rho - 1) for j in range(n_theta)
    ])
    psi_n = rho.ravel() ** 2
    n = (n_si or (lambda p: N_PEAK * (1 - p)))(psi_n)
    stored = n * ELEMENTARY_CHARGE * R / np.sqrt(RHO_0 / MU_0)
    values = np.zeros((8, 4, 3, R.size))
    values[0, 0, 0] = PSI_AXIS + psi_n * (PSI_BND - PSI_AXIS)
    values[7, 0, 0] = stored
    values[7, 0, 1] = 1e-3 * stored
    x = np.zeros((2, 4, 1, R.size))
    x[0, 0, 0], x[1, 0, 0] = R, Z
    with h5py.File(path, "w") as f:
        f["values"], f["x"] = values, x
        f["central_density"], f["central_mass"] = [0.01], [2.0]
        f["index_now"], f["n_period"] = [index], [1]
        f["t_now"], f["sqrt_mu0_rho0"] = [float(index)], [1.0e-7]
        trace = np.full(index, np.nan)
        f["psi_axis_t"] = np.r_[trace[:-1], PSI_AXIS]
        f["psi_bnd_t"] = np.r_[trace[:-1], PSI_BND]
        f["vertex"], f["n_elements"] = quads.T + 1, [len(quads)]
    return psi_n


# --- re_flux ------------------------------------------------------------------------


def test_psi_n_on_nodes_uses_the_steps_axis_and_boundary(tmp_path):
    psi_n = _restart(tmp_path / "jorek00100.h5", index=100)
    d = read_re_density(tmp_path / "jorek00100.h5")
    assert (d.psi_axis, d.psi_bnd) == (PSI_AXIS, PSI_BND)
    np.testing.assert_allclose(d.psi_n, psi_n, atol=1e-12)


def test_psi_n_without_axis_values_says_so(tmp_path):
    _restart(tmp_path / "jorek00100.h5", index=100)
    with h5py.File(tmp_path / "jorek00100.h5", "a") as f:
        del f["psi_axis_t"]
    with pytest.raises(ValueError, match="psi_axis_t"):
        read_re_density(tmp_path / "jorek00100.h5").psi_n


def test_surface_profile_of_a_flux_function(tmp_path):
    _restart(tmp_path / "jorek00100.h5", index=100, n_si=lambda p: np.full_like(p, 3e16))
    d = read_re_density(tmp_path / "jorek00100.h5")
    # psi_n_in = psi_N / real_psi_edge: with 0.5, psi_N in [0, 1] spans y in [0, 2]
    edges = np.linspace(0, 2.5, 11)
    prof = surface_profile(d, edges, real_psi_edge=0.5)
    filled = np.isfinite(prof)
    np.testing.assert_allclose(prof[filled], 3e16, rtol=1e-12)
    assert filled[:8].all() and not filled[-1]          # nothing beyond y = 2


def test_surface_profile_follows_the_profile(tmp_path):
    _restart(tmp_path / "jorek00100.h5", index=100)
    d = read_re_density(tmp_path / "jorek00100.h5")
    edges = np.linspace(0, 1.0, 6)
    prof = surface_profile(d, edges, real_psi_edge=1.0)
    assert np.all(np.diff(prof) < 0)
    for lo, hi, v in zip(edges[:-1], edges[1:], prof):
        assert N_PEAK * (1 - hi) <= v <= N_PEAK * (1 - lo)


def test_theta_psi_field_places_nodes_and_drops_coincident_ones(tmp_path):
    _restart(tmp_path / "jorek00100.h5", index=100, n_rho=5, n_theta=8)
    d = read_re_density(tmp_path / "jorek00100.h5")
    theta, y, values = theta_psi_field(d, AXIS, 0.0, real_psi_edge=0.5)
    assert theta.size == 4 * 8 + 1                       # 8 centre nodes kept once
    off = y > 0
    np.testing.assert_allclose(
        np.sort(np.unique(np.round(theta[off], 9))),
        np.sort(np.unique(np.round(np.angle(np.exp(1j * np.linspace(0, 2 * np.pi, 8, endpoint=False))), 9))),
    )
    np.testing.assert_allclose(y.max(), 2.0)
    np.testing.assert_allclose(values, 1.001 * N_PEAK * (1 - 0.5 * y), rtol=1e-9)


# --- plot CLI -----------------------------------------------------------------------


def _write_cache(run_dir, step):
    path = run_dir / "poinc_dir" / f"poinc_s{step:06d}.h5"
    with pc.open_cache(path, step=step, pad_width=6) as h:
        for psi_n in (0.25, 0.64):
            for th0 in np.linspace(-3, 3, 4):
                r0 = 0.4 * math.sqrt(psi_n)
                key = pc.LineKey(psi_n=psi_n, R=AXIS[0] + r0 * math.cos(th0),
                                 Z=AXIS[1] + r0 * math.sin(th0), phi=0.0)
                th = np.angle(np.exp(1j * (th0 + 0.4 * np.arange(1, 11))))
                n_in = 10 if psi_n < 0.5 else 4
                psi = np.where(np.arange(10) < n_in, psi_n, 1.2)
                pc.append_line(h, key, {
                    "R": (AXIS[0] + 0.4 * np.sqrt(psi) * np.cos(th)).astype(np.float32),
                    "Z": (AXIS[1] + 0.4 * np.sqrt(psi) * np.sin(th)).astype(np.float32),
                    "rho": np.sqrt(psi).astype(np.float32),
                    "theta": th.astype(np.float32),
                }, n_turns=10, terminated=False)


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    run_dir = tmp_path / "qa2.1_g2.3" / "eta1e-3_RE"
    run_dir.mkdir(parents=True)
    write_float(run_dir / "real_psi_edge.dat", 1.0)
    (run_dir / "log").write_text("R_axis = 1.5\n", encoding="utf-8")
    (run_dir / "in_main").write_text(" &in1\n vpar_re_sign = -1\n&end\n", encoding="utf-8")
    (run_dir / "postproc").mkdir()
    for step in (100, 150, 200):
        lost = 0.0 if step == 100 else 0.1
        _restart(run_dir / f"jorek{step:06d}.h5", index=step,
                 n_si=lambda p, lost=lost: N_PEAK * (1 - p) * (1 - lost * (p > 0.5)))
    for step in (100, 200):
        _write_cache(run_dir, step)
    (tmp_path / "cases.toml").write_text(
        '[cases."qa2.1_g2.3/eta1e-3_RE"]\nsteps = [100, 200]\npsi_n_in = [0.25, 0.64]\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    return run_dir


def _spy(monkeypatch, module, name):
    calls = []
    real = getattr(module, name)

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


def test_lc_nre_reads_every_restart_in_range_against_the_first(campaign, monkeypatch, capsys):
    calls = _spy(monkeypatch, plot_cli, "plot_lc_nre")
    assert plot_cli.main(["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "lc_nre"]) == 0
    assert (campaign / "poinc_dir" / "LCnRE_100_200.png").is_file()
    assert "n_RE from 3 restart(s), steps 100 to 200" in capsys.readouterr().out
    (matrix, lc_times, psi, nre_times, edges, change, _), kw = calls[0]
    np.testing.assert_allclose(nre_times, [1e-5, 1.5e-5, 2e-5])     # restart t_now, no zeroD here
    np.testing.assert_allclose(lc_times, [1e-5, 2e-5])
    assert np.all(np.nan_to_num(change[0]) == 0)
    centres = 0.5 * (edges[1:] + edges[:-1])
    filled = np.isfinite(change).all(axis=0)          # the coarse test grid leaves bins empty
    lost_where = change[1:].min(axis=0, where=filled, initial=0.0) < 0
    assert lost_where[filled & (centres > 0.55)].all()
    assert not lost_where[filled & (centres < 0.45)].any()
    # front: the 0.64 surface has lines leaving, the 0.25 one does not
    np.testing.assert_allclose(kw["front"], [0.64, 0.64])


def test_lc_nre_skips_a_run_without_the_re_fluid(campaign, capsys):
    (campaign / "in_main").write_text(" &in1\n eta = 1e-5\n&end\n", encoding="utf-8")
    plot_cli.main(["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "lc_nre"])
    assert "sets no RE-fluid field" in capsys.readouterr().out
    assert not list((campaign / "poinc_dir").glob("LCnRE_*.png"))


def test_lc_theta_contours_n_re_unless_asked_not_to(campaign, monkeypatch):
    calls = _spy(monkeypatch, plc, "draw_nre_contours")
    assert plot_cli.main(["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "lc_theta", "--step", "200"]) == 0
    assert (campaign / "poinc_dir" / "LCtheta_200.png").is_file()
    assert len(calls) == 1
    calls.clear()
    plot_cli.main(["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "lc_theta", "--step", "200",
                   "--no-nre-contours"])
    assert calls == []
