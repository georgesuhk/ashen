"""Field lines reaching the edge of the grid: edge_connection, edge_theta."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ashen.cli import plot as plot_cli  # noqa: E402
from ashen.diagnostics import connection_length as cl  # noqa: E402
from ashen.diagnostics import poincare_cache as pc  # noqa: E402
from ashen.paths import write_float  # noqa: E402

pytest.importorskip("h5py")

AXIS = (1.5, 0.0)
R0 = 1.5
TURN = 2 * math.pi * R0


def _line(psi_n, theta0, *, n_turns=50, left_after=None, real_psi_edge=1.0):
    """A line on a circle around AXIS. ``left_after``: it left the grid
    after that many turns (terminated, fewer punctures than turns)."""
    r0 = 0.4 * math.sqrt(psi_n)
    key = pc.LineKey(psi_n=psi_n * real_psi_edge, R=AXIS[0] + r0 * math.cos(theta0),
                     Z=AXIS[1] + r0 * math.sin(theta0), phi=0.0).quantised()
    n = left_after if left_after is not None else n_turns
    th = np.angle(np.exp(1j * (theta0 + 0.37 * np.arange(1, n + 1))))
    psi = np.full(n, psi_n * real_psi_edge)
    arrays = {
        "R": (AXIS[0] + r0 * np.cos(th)).astype(np.float32),
        "Z": (AXIS[1] + r0 * np.sin(th)).astype(np.float32),
        "rho": np.sqrt(psi).astype(np.float32),
        "theta": th.astype(np.float32),
    }
    return key, arrays, n_turns, left_after is not None


# psi_n 0.3: confined; 0.8: two of four lines leave, after 10 and 40 turns
SPEC = [(0.3, t, None) for t in (-2.5, -1.0, 0.5, 2.0)] + \
       [(0.8, -2.5, 10), (0.8, -1.0, None), (0.8, 0.5, 40), (0.8, 2.0, None)]


def _records():
    out = {}
    for psi, th, left in SPEC:
        key, a, n_turns, terminated = _line(psi, th, left_after=left)
        out[key] = pc.LineRecord(key=key, n_turns=n_turns, terminated=terminated, n_segments=1, **a)
    return out


def test_line_edge_length_counts_turns_before_leaving():
    recs = {0.3: [], 0.8: []}
    for r in _records().values():
        recs[round(r.key.psi_n, 6)].append(cl.line_edge_length(r, R0))
    assert all(math.isinf(L) for L in recs[0.3])
    assert sorted(recs[0.8]) == [10 * TURN, 40 * TURN, math.inf, math.inf]


def test_edge_connection_share_and_harmonic_length():
    records = _records()
    e = cl.edge_connection({100: records, 200: {}}, [100, 200], [0.3, 0.8, 0.5], R0=R0)
    np.testing.assert_allclose(e.fraction[0], [0.0, 0.5, np.nan])
    assert math.isinf(e.length[0, 0]) and np.isnan(e.length[0, 2])
    assert e.length[0, 1] == pytest.approx(4 / (1 / (10 * TURN) + 1 / (40 * TURN)))
    assert np.isnan(e.fraction[1]).all() and e.max_turns == 50


def test_theta_map_can_show_the_edge_length():
    data = cl.theta_connection_lengths(
        _records(), [0.3, 0.8], real_psi_edge=1.0, R0=R0,
        length=lambda r: cl.line_edge_length(r, R0),
    )
    np.testing.assert_allclose(data.theta[1], [-2.5, -1.0, 0.5, 2.0], atol=1e-6)
    np.testing.assert_allclose(data.length[1], [10 * TURN, np.inf, 40 * TURN, np.inf])


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    run_dir = tmp_path / "qa2.1_g2.3" / "eta1e-3_RE"
    run_dir.mkdir(parents=True)
    write_float(run_dir / "real_psi_edge.dat", 1.0)
    (run_dir / "log").write_text(f"R_axis = {R0}\n re_adv_fact = 0.1\n F0 = 3.0\n", encoding="utf-8")
    (run_dir / "in_main").write_text(" &in1\n vpar_re_sign = -1\n&end\n", encoding="utf-8")
    (run_dir / "postproc").mkdir()
    for step, t in ((100, 1e-5), (200, 2e-5)):
        (run_dir / f"jorek{step:06d}.h5").write_bytes(b"")
        (run_dir / "postproc" / f"zeroD_quantities_s{step:06d}.dat").write_text(
            f"Time Energy\n{t} 1.0\n", encoding="utf-8")
        with pc.open_cache(run_dir / "poinc_dir" / f"poinc_s{step:06d}.h5", step=step, pad_width=6) as h:
            for psi, th, left in SPEC:
                key, a, n_turns, terminated = _line(psi, th, left_after=left)
                pc.append_line(h, key, a, n_turns=n_turns, terminated=terminated)
    (tmp_path / "cases.toml").write_text(
        '[cases."qa2.1_g2.3/eta1e-3_RE"]\nsteps = [100, 200]\npsi_n_in = [0.3, 0.8]\n',
        encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return run_dir


def test_cli_edge_connection_map(campaign, monkeypatch, capsys):
    calls = []
    real = plot_cli.plot_edge_connection_map
    monkeypatch.setattr(plot_cli, "plot_edge_connection_map",
                        lambda *a, **k: calls.append((a, k)) or real(*a, **k))
    assert plot_cli.main(["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "edge_connection"]) == 0
    assert (campaign / "poinc_dir" / "LCedge_100_200.png").is_file()
    (fraction, length, times, psi, _), kw = calls[0]
    np.testing.assert_allclose(fraction, [[0.0, 0.5], [0.0, 0.5]])
    np.testing.assert_allclose(times, [1e-5, 2e-5])
    assert kw["max_turns"] == 50
    # median of the finite lengths (one surface: the harmonic mean) at 0.1 c
    assert kw["transit"].startswith("streaming at 3e+07 m/s: median length")


def test_cli_edge_theta_and_a_legacy_step(campaign, capsys):
    assert plot_cli.main(["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "edge_theta",
                          "--step", "200", "--step", "300"]) == 0
    assert (campaign / "poinc_dir" / "LCedgetheta_200.png").is_file()
    out = capsys.readouterr().out
    assert "step 300 skipped, no Poincare cache in the new format" in out
    assert "step 200: no n_RE contours" in out          # the restart here is not a real file
