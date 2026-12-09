"""#543: evaluation suites are immutable, versioned files; the default is the newest."""

from __future__ import annotations

from suzka.learning.adapter_evaluation import DEFAULT_SUITE, SUITE_DIR, SUITE_V1, SUITE_V2, SUITE_V3, SUITE_V4, load_suite

# v1 is pinned: if this digest changes, a suite that records were made with was edited in place.
V1_DIGEST = "10b284de634608304dda735f78e9e6e76f70f98048cbff8cf8cd69112d8637af"
# v2 was deployed (2026-12-07, suite 9dfdb945263a): frozen the same way.
V2_DIGEST = "9dfdb945263a516aff1a5c32ac15eeed38ed1950e00a888bd7564e1c4171ff15"
V3_DIGEST = "5ba726cb2fc6ca4778538d0de6f74a18c7c5009e759cd16b8d39aee563ca3a6c"
V4_DIGEST = "918f4baeafc542695552c47fd840115cbf8874fae6064484826409fbbec442b8"


def test_v1_is_frozen() -> None:
    assert load_suite(SUITE_V1).sha256 == V1_DIGEST


def test_v2_and_v3_are_frozen() -> None:
    assert load_suite(SUITE_V2).sha256 == V2_DIGEST
    assert load_suite(SUITE_V3).sha256 == V3_DIGEST
    assert load_suite(SUITE_V4).sha256 == V4_DIGEST


def test_the_default_is_the_newest_version_and_loads() -> None:
    assert DEFAULT_SUITE == SUITE_V4
    suite = load_suite()
    assert suite.sha256 and suite.capability and suite.agency and suite.boundary and suite.privacy


def test_every_suite_file_is_a_known_version_and_loads() -> None:
    files = sorted(SUITE_DIR.glob("*.json"))
    assert {f.name for f in files} == {SUITE_V1.name, SUITE_V2.name, SUITE_V3.name, SUITE_V4.name}  # a new version is added here on purpose
    for file in files:
        assert load_suite(file).sha256
