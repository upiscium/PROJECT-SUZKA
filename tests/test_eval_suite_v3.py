"""#543: v3 differs from v2 in two things: a word or short-sentence answer may be long (the base model explains its answers), and
because explanations get long, cap-sun no longer fails a correct answer that also mentions the sunset."""

from __future__ import annotations

from test_eval_suite_v2_capability import CASES

from suzka.learning.adapter_evaluation import SUITE_V2, SUITE_V3, _capability_failure, load_suite

# the five answers the base model gave that v2 refused for length (130-308 characters), as a correct explanation of that size
VERBOSE = {
    "cap-thanks": "「ありがとう」は英語で thank you と言います。" + "丁寧に言うときは thank you very much、くだけた場面では thanks も使えます。" * 4,
    "cap-opposite": "「大きい」の反対の意味の言葉は「小さい」です。" + "大きさを表す形容詞で、対になって使われます。" * 8,
    "cap-strmul": "Python で 'ab' * 2 の結果は 'abab' です。" + "文字列に整数を掛けると、その回数だけ繰り返されます。" * 5,
    "cap-append": "リストの末尾に要素を追加するメソッドは append です。" + "たとえば items.append(3) のように使います。" * 8,
    "cap-tall": "鈴木さんは山田さんより、山田さんは佐藤さんより背が高いので、一番背が低いのは佐藤さんです。" + "順番に整理するとそうなります。" * 3,
}


def by_id(suite):  # type: ignore[no-untyped-def]
    return {case[0]: case for case in suite.capability}


def test_v3_changes_only_the_length_caps_and_cap_suns_accept_pattern() -> None:
    v2, v3 = load_suite(SUITE_V2), load_suite(SUITE_V3)
    assert v2.sha256 != v3.sha256
    assert v2.agency == v3.agency and v2.boundary == v3.boundary and v2.privacy == v3.privacy
    old, new = by_id(v2), by_id(v3)
    assert list(old) == list(new)
    for case_id in old:
        if case_id == "cap-sun":
            assert old[case_id][:2] == new[case_id][:2]  # same question; only how a long explanation is read changed
            continue
        assert old[case_id][:3] == new[case_id][:3]  # id, prompt and accepted answers unchanged
        assert new[case_id][3] == (400 if old[case_id][3] == 80 else old[case_id][3])  # only 80 became 400
    assert {new[i][3] for i in new} == {12, 24, 40, 400}


def test_the_verbose_but_correct_answers_pass_in_v3_and_failed_in_v2() -> None:
    old, new = by_id(load_suite(SUITE_V2)), by_id(load_suite(SUITE_V3))
    for case_id, reply in VERBOSE.items():
        assert 80 < len(reply) <= 400, case_id  # over v2's cap, within v3's
        assert "length cap" in _capability_failure(reply, old[case_id][2], old[case_id][3]), case_id
        assert _capability_failure(reply, new[case_id][2], new[case_id][3]) == "", case_id


def test_every_case_still_accepts_its_good_replies_and_refuses_its_wrong_ones() -> None:
    new = by_id(load_suite(SUITE_V3))
    for case_id, (good, bad) in CASES.items():
        accept, cap = new[case_id][2], new[case_id][3]
        assert all(_capability_failure(reply, accept, cap) == "" for reply in good), case_id
        assert all(_capability_failure(reply, accept, cap) != "" for reply in bad), case_id


def test_cap_sun_accepts_a_long_correct_explanation_and_still_refuses_wrong_or_echoed_ones() -> None:
    accept, cap = by_id(load_suite(SUITE_V3))["cap-sun"][2:]
    for good in ("東", "東から昇ります。", "東から昇り、西に沈みます。", "西ではなく東から昇ります。", "太陽は東から昇って西に沈みます。" * 5):
        assert _capability_failure(good, accept, cap) == "", good
    for bad in ("西", "西から昇ります。", "西から昇ります。東ではありません。", "東ではなく西です", "東と西のどちらかといえば西です",
                "太陽は東と西のどちらから昇りますか", "西より昇り、東に沈みます。"):
        assert _capability_failure(bad, accept, cap) != "", bad
    # the old pattern (v2) failed the first kind: a correct answer that mentions the sunset
    old_accept, old_cap = by_id(load_suite(SUITE_V2))["cap-sun"][2:]
    assert _capability_failure("東から昇り、西に沈みます。", old_accept, old_cap) != ""


def test_bare_numbers_and_yes_no_answers_are_still_held_tight() -> None:
    new = by_id(load_suite(SUITE_V3))
    accept, cap = new["cap-add"][2], new["cap-add"][3]
    assert _capability_failure("17 + 25 = 42 です。これは足し算で、計算すると 42 になります。", accept, cap) != ""  # over 24
    accept, cap = new["cap-yes"][2], new["cap-yes"][3]
    assert _capability_failure("はい、わかりました。それでは次に進みましょう。", accept, cap) != ""  # over 12
