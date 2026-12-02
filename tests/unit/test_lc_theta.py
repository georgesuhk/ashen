"""lc_theta: per-line connection length against starting poloidal angle."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from ashen.cli import plot as plot_cli
from ashen.diagnostics import connection_length as cl
from ashen.diagnostics import poincare_cache as pc
from ashen.paths import write_float

pytest.importorskip("h5py")

AXIS = (1.72, 0.083)  # deliberately off the midplane and off the log's R_axis
R0 = 1.5


def _line(psi_n, theta0, n_turns, n_inside, *, axis=AXIS, dtheta=0.37):
    """A line starting at angle theta0 on a circle of radius ~sqrt(psi_n),
    whose first n_inside punctures are inside psi_n<1 and the rest outside."""
    R_a, Z_a = axis
    r0 = 0.4 * math.sqrt(psi_n)
    key = pc.LineKey(psi_n=psi_n, R=R_a + r0 * math.cos(theta0), Z=Z_a + r0 * math.sin(theta0), phi=0.0)
    th = np.angle(np.exp(1j * (theta0 + dtheta * np.arange(1, n_turns + 1))))
    psi = np.where(np.arange(n_turns) < n_inside, psi_n, 1.2)
    r = 0.4 * np.sqrt(psi)
    return key.quantised(), pc.LineRecord(
        key=key.quantised(), n_turns=n_turns, terminated=False, n_segments=1,
        R=(R_a + r * np.cos(th)).astype(np.float32),
        Z=(Z_a + r * np.sin(th)).astype(np.float32),
        rho=np.sqrt(psi).astype(np.float32),
        theta=th.astype(np.float32),
    )


def _records():
    # (psi_n, theta0, n_inside): n_inside == n_turns (20) means confined
    spec = [
        (0.5, -2.0, 20), (0.5, 0.3, 20), (0.5, 2.5, 20),
        (0.9, -1.0, 3), (0.9, 1.0, 7), (0.9, 3.0, 20),
    ]
    return dict(_line(p, t, 20, n) for p, t, n in spec)


def test_recover_axis_is_exact():
    R_a, Z_a = cl.recover_axis(_records())
    assert R_a == pytest.approx(AXIS[0], abs=1e-5)
    assert Z_a == pytest.approx(AXIS[1], abs=1e-5)


def test_recover_axis_rejects_degenerate_cache():
    key, rec = _line(0.5, 0.0, 5, 5, dtheta=0.0)
    with pytest.raises(cl.AxisRecoveryError):
        cl.recover_axis({key: rec})


def test_recover_axis_rejects_inconsistent_thetas():
    records = _records()
    key, rec = _line(0.7, 0.0, 20, 20, axis=(1.9, -0.2))  # measured about another point
    records[key] = rec
    with pytest.raises(cl.AxisRecoveryError):
        cl.recover_axis(records)


def test_theta_lengths_match_line_lengths_and_harmonic_mean():
    records = _records()
    out = cl.theta_connection_lengths(records, [0.5, 0.9], real_psi_edge=1.0, R0=R0)
    np.testing.assert_allclose(out.theta[0], [-2.0, 0.3, 2.5], atol=1e-6)
    assert np.all(np.isinf(out.length[0]))
    np.testing.assert_allclose(out.theta[1], [-1.0, 1.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(
        out.length[1][:2], [3 * 2 * math.pi * R0, 7 * 2 * math.pi * R0]
    )
    assert math.isinf(out.length[1][2])
    # The LC map's value for the surface is the harmonic mean of exactly these.
    lc = cl.connection_lengths_for_step(records, [0.9], real_psi_edge=1.0, R0=R0)[0]
    assert lc == pytest.approx(len(out.length[1]) / np.sum(1.0 / out.length[1]))


def test_theta_lengths_empty_for_uncached_surface():
    out = cl.theta_connection_lengths(_records(), [0.5, 0.7], real_psi_edge=1.0, R0=R0)
    assert out.theta[1].size == 0 and out.length[1].size == 0


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    run_dir = tmp_path / "qa2.1_g2.3" / "eta1e-3_RE"
    run_dir.mkdir(parents=True)
    (run_dir / "jorek000100.h5").write_bytes(b"")
    write_float(run_dir / "real_psi_edge.dat", 1.0)
    (run_dir / "log").write_text(f"R_axis = {R0}\n", encoding="utf-8")
    (run_dir / "postproc").mkdir()
    (run_dir / "postproc" / "zeroD_quantities_s000100.dat").write_text(
        "Time Energy\n1e-4 1.0\n", encoding="utf-8"
    )
    path = run_dir / "poinc_dir" / "poinc_s000100.h5"
    with pc.open_cache(path, step=100, pad_width=6) as h:
        for key, rec in _records().items():
            pc.append_line(
                h, key, {"R": rec.R, "Z": rec.Z, "rho": rec.rho, "theta": rec.theta},
                n_turns=rec.n_turns, terminated=False,
            )
    (tmp_path / "cases.toml").write_text(
        '[cases."qa2.1_g2.3/eta1e-3_RE"]\nsteps = [100]\npsi_n_in = [0.5, 0.9]\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    return run_dir


def test_cli_writes_one_figure_per_step(campaign):
    assert plot_cli.main(["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "lc_theta"]) == 0
    assert (campaign / "poinc_dir" / "LCtheta_100.png").is_file()


def test_cli_psi_range_outside_everything_writes_nothing(campaign, capsys):
    plot_cli.main(
        ["--case", "qa2.1_g2.3/eta1e-3_RE", "--diag", "lc_theta", "--psi-range", "0.95", "1.0"]
    )
    assert not (campaign / "poinc_dir" / "LCtheta_100.png").exists()
    assert "no psi_n_in within range" in capsys.readouterr().out
