"""`train-detector` must be told WHICH corpus and WHICH annotator to train on.

Both options used to default to `features/features.csv` and `labels/labels.geojson`.
Neither path has existed since labels moved to per-annotator stores
(`labels/by_annotator/<who>.geojson`, one feature table each), so the bare command simply
failed on a missing file.

Making them required is not just tidying a broken default. There is no longer a canonical
single label store, and measured 2026-09-03 the choice of store CHANGES THE ANSWER: the
same model scores 0.162 on one annotator's polygons and 0.581 on another's, and the model
ranking inverts between them. A default would pick one silently. The user has to say.
"""
import pytest
from click.testing import CliRunner

from zanjerobot.cli import main


def _opt(name):
    for p in main.commands["train-detector"].params:
        if name in getattr(p, "opts", []):
            return p
    raise AssertionError(f"{name} not found on train-detector")


@pytest.mark.parametrize("opt", ["--features", "--labels"])
def test_is_required_and_carries_no_path_default(opt):
    """Asserted as 'no string default' rather than `default is None`: click versions
    differ on what an unset default looks like (this one uses a sentinel), but a PATH
    default is the thing that must not come back."""
    p = _opt(opt)

    assert p.required is True
    assert not isinstance(p.default, str), f"{opt} still has a path default: {p.default!r}"


def test_bare_invocation_names_the_missing_option_not_a_missing_file():
    """The old failure blamed a path the user never typed. The new one names the choice
    they have to make."""
    r = CliRunner().invoke(main, ["train-detector"])

    assert r.exit_code != 0
    assert "--features" in r.output
    assert "features/features.csv" not in r.output, "still advertising the dead default"


def test_missing_labels_alone_is_also_caught(tmp_path):
    f = tmp_path / "f.csv"
    f.write_text("run\n")

    r = CliRunner().invoke(main, ["train-detector", "--features", str(f)])

    assert r.exit_code != 0
    assert "--labels" in r.output
    assert "labels/labels.geojson" not in r.output


def test_the_help_explains_why_there_is_no_default():
    r = CliRunner().invoke(main, ["train-detector", "--help"])

    assert r.exit_code == 0
    assert "by_annotator" in r.output, "help must point at the per-annotator stores"
