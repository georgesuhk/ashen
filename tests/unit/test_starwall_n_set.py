"""STARWALL responses for another set of toroidal harmonics: the n set in the
archived name and batch job name, and the n_tor/n_harm consistency check."""

import dataclasses

import pytest

from ashen.runner import (
    LEGACY_RESPONSE_N_TOR,
    prepare_run,
    response_n_tor,
    starwall_response_name,
    submit_starwall,
)
from ashen.shotfile import ShotfileError

from tests.unit.test_runner import _with_starwall_source


def _with_n(params, n_tor, n_harm=None):
    options = {"n_tor": n_tor}
    if n_harm is not None:
        options["n_harm"] = n_harm
    return dataclasses.replace(params, starwall_options=options)


def test_no_n_tor_is_the_legacy_set_and_keeps_the_old_name(synthetic_campaign):
    _, _, params = synthetic_campaign
    assert response_n_tor(params) == LEGACY_RESPONSE_N_TOR
    assert starwall_response_name(params) == "starwall-response_qa2.1_g2.300.dat"


def test_the_legacy_set_given_explicitly_keeps_the_old_name(synthetic_campaign):
    _, _, params = synthetic_campaign
    for n_tor in ([1, 2], "1,2", "1, 2,"):
        assert starwall_response_name(_with_n(params, n_tor, 2)) == "starwall-response_qa2.1_g2.300.dat"


def test_another_n_set_enters_the_name_after_n_pol(synthetic_campaign):
    _, _, params = synthetic_campaign
    five = _with_n(params, [1, 2, 3, 4, 5], 5)
    assert response_n_tor(five) == (1, 2, 3, 4, 5)
    assert starwall_response_name(five) == "starwall-response_qa2.1_g2.300_n1-5.dat"
    assert starwall_response_name(five, 60) == "starwall-response_qa2.1_g2.300_n1-5.dat"
    assert starwall_response_name(five, 80) == "starwall-response_qa2.1_g2.300_npol80_n1-5.dat"
    assert starwall_response_name(_with_n(params, [1, 3, 5], 3)) == "starwall-response_qa2.1_g2.300_n1_3_5.dat"
    assert starwall_response_name(_with_n(params, 1, 1)) == "starwall-response_qa2.1_g2.300_n1.dat"
    # keys are case-insensitive, as in Fortran
    upper = dataclasses.replace(params, starwall_options={"N_TOR": "1,2,3", "N_HARM": 3})
    assert starwall_response_name(upper) == "starwall-response_qa2.1_g2.300_n1-3.dat"


@pytest.mark.parametrize("n_tor, n_harm, match", [
    ([1, 2, 3], None, "needs n_harm = 3"),
    ([1, 2, 3], 2, "needs n_harm = 3"),
    ([2, 1], 2, "increasing order"),
    ([1, 1], 2, "distinct"),
    ([0, 1], 2, "n >= 1"),
    ("1,x", 2, "not a list of integers"),
])
def test_inconsistent_n_tor_is_refused(synthetic_campaign, n_tor, n_harm, match):
    _, _, params = synthetic_campaign
    with pytest.raises(ShotfileError, match=match):
        starwall_response_name(_with_n(params, n_tor, n_harm))


def test_n_harm_alone_is_refused_unless_it_matches_the_template(synthetic_campaign):
    _, _, params = synthetic_campaign
    assert response_n_tor(dataclasses.replace(params, starwall_options={"n_harm": 2})) == (1, 2)
    with pytest.raises(ShotfileError, match="without n_tor"):
        response_n_tor(dataclasses.replace(params, starwall_options={"n_harm": 5}))


def test_prepare_looks_for_the_n_set_response(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    site = _with_starwall_source(site, tmp_path)
    five = _with_n(params, [1, 2, 3, 4, 5], 5)
    with pytest.raises(FileNotFoundError, match="_n1-5.dat"):
        prepare_run(five, site, tmp_path / "run", dry_run=True)

    (template_dir / "symlink" / "starwall" / "starwall-response_qa2.1_g2.300_n1-5.dat").write_text("x")
    prepare_run(five, site, tmp_path / "run", dry_run=True)


def test_batch_job_name_carries_the_n_set(synthetic_campaign, tmp_path):
    site, _, params = synthetic_campaign
    site = _with_starwall_source(site, tmp_path)
    (site.jobscripts / "1node_starwall_2h").write_text("#!/bin/sh\n")
    five = dataclasses.replace(_with_n(params, [1, 2, 3, 4, 5], 5),
                               starwall_jobscript="1node_starwall_2h")
    result = prepare_run(five, site, tmp_path / "run", dry_run=True, run_sw=True)
    sw = submit_starwall(result.paths, site, five, dry_run=True)[1]
    assert sw.rstrip().endswith("log_sw sw_qa2.1_g2.300_n1-5")
