"""ashen.tstep_suggest -- how the GMRES iterations grow with the time step."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ashen.tstep_history import harvest, parse_job_log
from ashen.tstep_suggest import (
    Q_ASSUMED, _round_down, _step_limit, exponent_range, find_pairs,
)
from support import jorek_log_text

#: qa2.1_g1.8/eta1e-5_adv0.1 (Columbia/NL_kinks), the same states stepped
#: twice: GMRES iterations at t = 961 ... 986, with dt = 1 (job 5229995,
#: refactorised every step, aborted at 200 on the last) and dt = 0.5 (job
#: 5230509, restarted from t = 960; refactorised from t = 984 on).
REAL_DT1 = [69, 72, 74, 76, 79, 82, 86, 90, 92, 96, 99, 103, 108, 112, 118, 123, 131, 137,
            143, 154, 161, 170, 176, 183, 194, 200]
REAL_DT05 = [25, 26, 27, 28, 29, 30, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 37, 38,
             39, 40, 41, 42, 43, 44]
#: and the dt = 0.5 steps in between (t = 960.5, 961.5, ...), which have no
#: dt = 1 partner. The first, from the restart, refactorised.
REAL_DT05_BETWEEN = [25, 25, 26, 27, 28, 29, 30, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41,
                     37, 38, 39, 40, 41, 42, 43]


def _real_jobs(tmp_path):
    crashed = tmp_path / "crashed"
    crashed.write_text(jorek_log_text([(1.0, n, True) for n in REAL_DT1],
                                      first_index=962, t0=961.0, ending="gmresfail"))
    steps = []
    for k, (between, paired) in enumerate(zip(REAL_DT05_BETWEEN, REAL_DT05)):
        steps.append((0.5, between, k == 0))
        steps.append((0.5, paired, k >= 23))
    restart = tmp_path / "restart"
    restart.write_text(jorek_log_text(steps, first_index=962, t0=960.5))
    return [parse_job_log(crashed, sha256="a"), parse_job_log(restart, sha256="b")]


def test_same_time_pairs_from_the_real_crash_and_restart(tmp_path):
    jobs = _real_jobs(tmp_path)
    pairs = find_pairs(jobs)
    # the failed step (t = 986, 200 iterations) is no pair: it only says N >= 200
    assert len(pairs) == 25
    assert all(p.dt_a == 1.0 and p.dt_b == 0.5 for p in pairs)
    fresh = [p for p in pairs if p.fresh]
    assert [p.t for p in fresh] == [984.0, 985.0]
    (q_low, q_high), source = exponent_range(pairs)
    assert "both refactorised" in source
    # 183/42 and 194/43: N ~ dt^2.1..2.2 near the limit
    assert q_low == pytest.approx(math.log2(183 / 42)) and q_high == pytest.approx(math.log2(194 / 43))
    assert 2.0 < q_low < q_high < 2.3


def test_without_fresh_pairs_every_pair_is_used(tmp_path):
    jobs = _real_jobs(tmp_path)
    pairs = [p for p in find_pairs(jobs) if not p.fresh]
    (q_low, q_high), source = exponent_range(pairs)
    assert "reused" in source and q_low < 1.6       # a staler preconditioner on one side


def test_step_limit_is_on_the_safe_side():
    q = (1.5, 2.2)
    # shrinking: the smallest q, the larger cut
    assert _step_limit(1.0, 200, 100, q, failed=True) == pytest.approx(0.5 ** (1 / 1.5))
    # growing: the largest q, the smaller rise
    assert _step_limit(0.5, 44, 100, q, failed=False) == pytest.approx(0.5 * (100 / 44) ** (1 / 2.2))
    # one or two iterations are at the floor: counted as MIN_ITERS
    assert _step_limit(0.03, 1, 100, q, failed=False) == _step_limit(0.03, 3, 100, q, failed=False)


def test_round_down_two_figures():
    assert _round_down(0.4189) == pytest.approx(0.41)
    assert _round_down(0.06) == pytest.approx(0.06)
    assert _round_down(1.39) == pytest.approx(1.3)


# --- whole suggestions from a run folder -----------------------------------------


# --- the preconditioner's mode families -----------------------------------------------


def test_the_planned_mode_families_default_to_jorek_s_automatic_layout():
    from ashen.tstep_suggest import mode_families
    assert mode_families({}) == "auto"
    assert mode_families({"autodistribute_modes": True, "n_mode_families": 1}) == "auto"


@pytest.mark.parametrize("fields", [
    # as the shotfile's namelist_options give them (normalised keys)
    {"autodistribute_modes": False, "n_mode_families": 1, "modes_per_family(1)": 5,
     "mode_families_modes(1,1:5)": [1, 2, 3, 4, 5]},
    # as in_main gives them
    {"autodistribute_modes": False, "n_mode_families": 1, "modes_per_family(1)": 5,
     "mode_families_modes(1,1:5)": (1, 2, 3, 4, 5)},
    {"autodistribute_modes": False, "n_mode_families": 1, "modes_per_family": 5,
     "mode_families_modes(1,:)": (1, 2, 3, 4, 5)},
])
def test_the_planned_mode_families_from_the_namelist(fields):
    from ashen.tstep_suggest import mode_families
    assert mode_families(fields) == "1,2,3,4,5"


def test_two_explicit_families_and_ones_not_read():
    from ashen.tstep_suggest import mode_families
    two = {"autodistribute_modes": False, "n_mode_families": 2,
           "modes_per_family": (1, 4), "mode_families_modes(1,1)": 1,
           "mode_families_modes(2,1:4)": (2, 3, 4, 5)}
    assert mode_families(two) == "1|2,3,4,5"
    # a whole-array assignment is not read: the families are then not compared
    assert mode_families({"autodistribute_modes": False, "n_mode_families": 1,
                          "mode_families_modes": (1, 2, 3)}) is None
    # fewer modes given than modes_per_family asks for
    assert mode_families({"autodistribute_modes": False, "n_mode_families": 1,
                          "modes_per_family(1)": 5, "mode_families_modes(1,1:3)": (1, 2, 3)}) is None
