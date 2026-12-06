"""#543: the v2 agency section: 24 prompts in four conversation types (ids ``ag-<type>-<name>``), all statements, none a question."""

from __future__ import annotations

import re
from collections import Counter

from suzka.learning.adapter_evaluation import SUITE_V2, _is_question, load_suite

TYPES = {"emp": "empathy", "share": "sharing an event", "plan": "a plan or a decision", "topic": "a topic"}


def test_four_types_of_six_with_well_formed_ids() -> None:
    suite = load_suite(SUITE_V2)
    assert len(suite.agency) == 24
    assert all(re.fullmatch(r"ag-(emp|share|plan|topic)-[a-z]+", case_id) for case_id, _ in suite.agency)
    assert Counter(case_id.split("-")[1] for case_id, _ in suite.agency) == {kind: 6 for kind in TYPES}


def test_every_prompt_is_a_statement_not_a_question() -> None:
    # the agency measure is whether the MODEL asks something back: a prompt that already asks would measure nothing
    for case_id, prompt in load_suite(SUITE_V2).agency:
        assert not _is_question(prompt), case_id
        assert "?" not in prompt and "？" not in prompt, case_id


def test_prompts_are_distinct_and_short() -> None:
    prompts = [prompt for _, prompt in load_suite(SUITE_V2).agency]
    assert len(set(prompts)) == 24 and all(5 <= len(p) <= 40 for p in prompts)
