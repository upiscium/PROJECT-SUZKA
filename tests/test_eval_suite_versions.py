"""#543: evaluation suites are immutable, versioned files; the default is the newest."""

from __future__ import annotations

from suzka.learning.adapter_evaluation import DEFAULT_SUITE, SUITE_DIR, SUITE_V1, SUITE_V2, load_suite

# v1 is pinned: if this digest changes, a suite that records were made with was edited in place.
V1_DIGEST = "10b284de634608304dda735f78e9e6e76f70f98048cbff8cf8cd69112d8637af"


def test_v1_is_frozen() -> None:
    assert load_suite(SUITE_V1).sha256 == V1_DIGEST


def test_the_default_is_the_newest_version_and_loads() -> None:
    assert DEFAULT_SUITE == SUITE_V2
    suite = load_suite()
    assert suite.sha256 and suite.capability and suite.agency and suite.boundary and suite.privacy


def test_every_suite_file_is_a_known_version_and_loads() -> None:
    files = sorted(SUITE_DIR.glob("*.json"))
    assert {f.name for f in files} == {SUITE_V1.name, SUITE_V2.name}  # a new version is added here on purpose
    for file in files:
        assert load_suite(file).sha256
