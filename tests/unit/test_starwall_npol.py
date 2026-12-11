"""STARWALL responses for another poloidal resolution: n_pol in the archived
name, the N_bnd check against the run's n_pol, and STARWALL as a batch job
archived afterwards (--archive_sw)."""

import dataclasses

import pytest

from ashen.paths import RunPaths
from ashen.runner import (
    archive_starwall,
    prepare_run,
    response_n_bnd,
    run_n_pol,
    starwall_response_name,
    submit_starwall,
)
from ashen.shotfile import ShotfileError


def _response_bytes(n_bnd: int) -> bytes:
    """The start of a STARWALL response file as JOREK reads it: a comment,
    then ``#@intparam  <name padded to 24>`` and a little-endian int32."""
    def intparam(name, value):
        return b"#@intparam  " + name.ljust(24).encode() + value.to_bytes(4, "little")

    comment = b"#@content STARWALL VACUUM RESPONSE DATA FOR THE JOREK CODE".ljust(512)
    return (comment + intparam("file_version", 6) + intparam("n_bnd", n_bnd)
            + intparam("nd_bez", 8 * n_bnd) + b"\0" * 64)


def _set_template_n_pol(template_dir, n_pol):
    for name in ("in_eq", "in_main", "in_main_r"):
        path = template_dir / "copy" / name
        path.write_text(path.read_text().replace("&end", f" n_pol = {n_pol}\n&end", 1))


def test_the_name_carries_n_pol_unless_it_is_the_legacy_60(synthetic_campaign):
    _, _, params = synthetic_campaign
    assert starwall_response_name(params) == "starwall-response_qa2.1_g2.300.dat"
    assert starwall_response_name(params, 60) == "starwall-response_qa2.1_g2.300.dat"
    assert starwall_response_name(params, 90) == "starwall-response_qa2.1_g2.300_npol90.dat"


def test_n_pol_from_namelist_options_else_the_template(synthetic_campaign):
    site, template_dir, params = synthetic_campaign
    assert run_n_pol(params, site) is None  # the synthetic template has none
    _set_template_n_pol(template_dir, 60)
    assert run_n_pol(params, site) == 60
    with_option = dataclasses.replace(params, namelist_options={"N_POL": 90})
    assert run_n_pol(with_option, site) == 90


def test_response_n_bnd_reads_the_header(tmp_path):
    path = tmp_path / "r.dat"
    path.write_bytes(_response_bytes(90))
    assert response_n_bnd(path) == 90
    path.write_text("1.0 2.0\n")
    assert response_n_bnd(path) is None
    assert response_n_bnd(tmp_path / "missing.dat") is None


def test_prepare_looks_for_the_n_pol_response(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    _set_template_n_pol(template_dir, 90)
    with pytest.raises(FileNotFoundError, match="n_pol = 90"):
        prepare_run(params, site, tmp_path / "run", dry_run=True)

    archive = template_dir / "symlink" / "starwall" / "starwall-response_qa2.1_g2.300_npol90.dat"
    archive.write_bytes(_response_bytes(90))
    prepare_run(params, site, tmp_path / "run", dry_run=True)


def test_prepare_refuses_a_response_made_for_another_n_pol(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    _set_template_n_pol(template_dir, 60)
    legacy = template_dir / "symlink" / "starwall" / "starwall-response_qa2.1_g2.300.dat"
    legacy.write_bytes(_response_bytes(60))
    prepare_run(params, site, tmp_path / "ok", dry_run=True)

    legacy.write_bytes(_response_bytes(90))
    with pytest.raises(ShotfileError, match="N_bnd = 90.*n_pol = 60"):
        prepare_run(params, site, tmp_path / "bad", dry_run=True)


def _batch_params(site, params, name="1node_starwall_2h"):
    (site.jobscripts / name).write_text("#!/bin/sh\n")
    return dataclasses.replace(params, starwall_jobscript=name)


def test_batch_starwall_is_submitted_and_not_archived(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    _set_template_n_pol(template_dir, 90)
    params = _batch_params(site, params)
    result = prepare_run(params, site, tmp_path / "run", dry_run=True, run_sw=True)

    commands = submit_starwall(result.paths, site, params, dry_run=True)

    assert len(commands) == 2
    assert commands[0].startswith(site.launch.interactive_prelude)  # eq stage as before
    sw = commands[1]
    assert sw.startswith(site.launch.batch_prelude)
    assert ("./submit_jorek.sh jobscripts/1node_starwall_2h ./exe/STARWALL_JOREK_Linux "
            "./input_starwall log_sw sw_qa2.1_g2.300_npol90") in sw
    assert "starwall-response" not in " ".join(commands)  # archived later


def test_batch_starwall_needs_the_jobscript(synthetic_campaign, tmp_path):
    site, _, params = synthetic_campaign
    params = dataclasses.replace(params, starwall_jobscript="nope")
    result = prepare_run(params, site, tmp_path / "run", dry_run=True, run_sw=True)
    with pytest.raises(FileNotFoundError, match="nope"):
        submit_starwall(result.paths, site, params, dry_run=True)


def _finished_starwall_folder(site, template_dir, params, tmp_path, *, n_bnd=90, log="Program FINISH\n"):
    _set_template_n_pol(template_dir, 90)
    run_dir = tmp_path / "sw"
    prepare_run(params, site, run_dir, run_sw=True)
    (run_dir / "starwall-response.dat").write_bytes(_response_bytes(n_bnd))
    (run_dir / "log_sw").write_text(" ...\n " + log)
    return RunPaths(run_dir)


def test_archive_copies_and_links_back(synthetic_campaign, tmp_path, symlinks_maybe_bypassed):
    site, template_dir, params = synthetic_campaign
    paths = _finished_starwall_folder(site, template_dir, params, tmp_path)
    target = template_dir / "symlink" / "starwall" / "starwall-response_qa2.1_g2.300_npol90.dat"

    preview = archive_starwall(paths, site, params, dry_run=True, check_log=True)
    assert str(target) in preview and not target.exists()

    archive_starwall(paths, site, params, check_log=True)

    assert response_n_bnd(target) == 90
    assert response_n_bnd(paths.run_dir / "starwall-response.dat") == 90  # linked back
    # a second archive finds the link, not a fresh output
    with pytest.raises(FileNotFoundError, match="symlink"):
        archive_starwall(paths, site, params, check_log=True)


def test_archive_refuses_an_unfinished_starwall(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    paths = _finished_starwall_folder(site, template_dir, params, tmp_path, log="writing a_pp\n")
    with pytest.raises(ShotfileError, match="Program FINISH"):
        archive_starwall(paths, site, params, check_log=True)
    assert (paths.run_dir / "starwall-response.dat").is_file()


def test_archive_refuses_a_wrong_n_bnd(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    paths = _finished_starwall_folder(site, template_dir, params, tmp_path, n_bnd=60)
    with pytest.raises(ShotfileError, match="N_bnd = 60"):
        archive_starwall(paths, site, params, check_log=True)


def test_archive_never_replaces_an_archived_response(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    paths = _finished_starwall_folder(site, template_dir, params, tmp_path)
    target = template_dir / "symlink" / "starwall" / "starwall-response_qa2.1_g2.300_npol90.dat"
    target.write_text("in use by other runs\n")
    with pytest.raises(FileExistsError):
        archive_starwall(paths, site, params, check_log=True)
    assert target.read_text() == "in use by other runs\n"


def test_run_sw_refuses_before_starwall_when_the_archive_exists(synthetic_campaign, tmp_path):
    """The fixture already has starwall-response_qa2.1_g2.300.dat: nothing runs."""
    site, _, params = synthetic_campaign
    result = prepare_run(params, site, tmp_path / "run", dry_run=True, run_sw=True)
    with pytest.raises(FileExistsError, match="never replaced"):
        submit_starwall(result.paths, site, params, dry_run=True)


def test_archive_dry_run_still_checks(synthetic_campaign, tmp_path):
    site, template_dir, params = synthetic_campaign
    paths = _finished_starwall_folder(site, template_dir, params, tmp_path, log="writing a_pp\n")
    with pytest.raises(ShotfileError, match="Program FINISH"):
        archive_starwall(paths, site, params, dry_run=True, check_log=True)


def test_cli_run_sw_failure_exits_non_zero(synthetic_campaign, tmp_path, monkeypatch):
    from ashen.cli import run_jorek

    site, _, params = synthetic_campaign
    monkeypatch.setattr(run_jorek, "submit_starwall",
                        lambda *a, **k: (_ for _ in ()).throw(FileExistsError("taken")))
    args = run_jorek.build_parser().parse_args(["shotfile.py", "--run_sw"])
    result = prepare_run(params, site, tmp_path / "run", dry_run=True, run_sw=True)
    assert run_jorek._submit(args, result.paths, site, params, dry_run=True) == 1
