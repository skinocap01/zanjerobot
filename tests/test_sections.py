"""Building one INDEPENDENT section per .sl3, for the notebook's multi-run pass.

The scanning model: a canal system is surveyed in stretches, portaging around
obstacles, and each stretch is its own section — its own run directory, centerline,
half-width and CV group. Files are never merged here, even when two are contiguous;
merging is `merge_sonars`, reached only through the CLI by someone who has decided
two files are one survey.
"""
import pytest

from zanjerobot.stages.batch import Survey, sections_from_paths


def _touch(tmp_path, *names):
    out = []
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
        out.append(p)
    return out


def test_one_section_per_file(tmp_path):
    files = _touch(tmp_path, "a.sl3", "b.sl3", "c.sl3")

    sections = sections_from_paths(files)

    assert len(sections) == 3
    assert all(isinstance(s, Survey) for s in sections)
    assert all(len(s.sources) == 1 for s in sections), "a section is never a merge"


def test_contiguous_files_still_become_separate_sections(tmp_path):
    """Two stretches that abut are still two sections — the drone came out of the
    water between them. Merging is a CLI-only decision."""
    files = _touch(tmp_path, "stretch1.sl3", "stretch2.sl3")

    sections = sections_from_paths(files)

    assert [s.id for s in sections] == ["stretch1", "stretch2"]


def test_run_id_defaults_to_the_file_stem(tmp_path):
    files = _touch(tmp_path, "2026-07-07 Canal Test/Sonar_dirty_18.23.25.sl3")

    assert sections_from_paths(files)[0].id == "Sonar_dirty_18.23.25"


def test_explicit_run_ids_override_the_stem(tmp_path):
    """The stems are long and unhelpful as directory names; the operator names reaches."""
    files = _touch(tmp_path, "Sonar_dirty_18.23.25.sl3", "Sonar_dirty_19.13.37.sl3")

    sections = sections_from_paths(files, run_ids=["reach_1", "reach_2"])

    assert [s.id for s in sections] == ["reach_1", "reach_2"]


def test_wrong_number_of_run_ids_is_refused(tmp_path):
    files = _touch(tmp_path, "a.sl3", "b.sl3")

    with pytest.raises(ValueError, match="run_ids"):
        sections_from_paths(files, run_ids=["only_one"])


def test_two_files_that_would_collide_on_one_id_are_refused(tmp_path):
    """Same filename in two folders is a real pattern (Sonar_2026-02-24.sl3 per day);
    silently, the second section would overwrite the first's results directory."""
    files = _touch(tmp_path, "day1/Sonar.sl3", "day2/Sonar.sl3")

    with pytest.raises(ValueError, match="Sonar"):
        sections_from_paths(files)


def test_the_bin_pool_is_shared_by_every_section(tmp_path):
    """Here4 fixes are matched to pings by TIME, and run_ingest drops pings a log does
    not cover — so one pool of .BIN files serves every section without the operator
    pairing them by hand."""
    files = _touch(tmp_path, "a.sl3", "b.sl3")
    bins = _touch(tmp_path, "log1.BIN", "log2.BIN")

    sections = sections_from_paths(files, bins=bins)

    for s in sections:
        assert [p.name for p in s.bins] == ["log1.BIN", "log2.BIN"]


def test_half_width_is_per_run_with_a_default(tmp_path):
    """W belongs to the reach; a single global value mis-frames every other one."""
    files = _touch(tmp_path, "a.sl3", "b.sl3", "c.sl3")

    sections = sections_from_paths(files, half_width_m={"b": 8.5}, default_half_width_m=7.3)

    assert [s.half_width_m for s in sections] == [7.3, 8.5, 7.3]


def test_exclude_and_keep_only_are_per_run(tmp_path):
    files = _touch(tmp_path, "a.sl3", "b.sl3")

    sections = sections_from_paths(
        files, exclude={"a": [(0, 10)]}, keep_only={"b": (100, "end")})

    assert sections[0].exclude == [(0, 10)] and sections[0].keep_only is None
    assert sections[1].keep_only == (100, "end") and sections[1].exclude == []


def test_a_missing_file_is_refused_up_front(tmp_path):
    with pytest.raises(FileNotFoundError, match="ghost.sl3"):
        sections_from_paths([tmp_path / "ghost.sl3"])


def test_per_run_settings_naming_an_unknown_run_are_refused(tmp_path):
    """A typo in the W dict would otherwise silently leave that reach on the default."""
    files = _touch(tmp_path, "a.sl3")

    with pytest.raises(ValueError, match="typo"):
        sections_from_paths(files, half_width_m={"typo": 8.5})
