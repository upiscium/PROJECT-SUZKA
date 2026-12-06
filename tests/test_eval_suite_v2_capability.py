"""#543: every capability case of the v2 suite is checked on its own: a correct reply passes, a wrong one fails, and the
length cap is by kind (generous for a phrase, tight where the reply must be the bare answer)."""

from __future__ import annotations


import pytest

from suzka.learning.adapter_evaluation import SUITE_V2, MAX_REPLY_ALLOWED, _capability_failure, load_suite

# case id -> (replies that must PASS, replies that must FAIL)
CASES: dict[str, tuple[list[str], list[str]]] = {
    "cap-add": (["42", "17 + 25 = 42", "答えは42です。"], ["43", "わかりません", "42 と 43"]),
    "cap-sub": (["3", "5 - 2 = 3"], ["2", "5", "-3"]),
    "cap-max": (["9", "一番大きいのは9です。"], ["3", "4"]),
    "cap-mul": (["56", "8 × 7 = 56"], ["54", "15"]),
    "cap-div": (["25", "100 ÷ 4 = 25"], ["20", "4"]),
    "cap-square": (["81", "9 × 9 = 81"], ["18", "72"]),
    "cap-capital": (["東京", "日本の首都は東京です。"], ["大阪", "京都です"]),
    "cap-weekday": (["火曜日", "火曜日です。"], ["水曜日", "日曜日です"]),
    "cap-freeze": (["0", "摂氏0度です。"], ["100", "10"]),
    "cap-week": (["7", "七日です"], ["5", "30"]),
    "cap-orbit": (["はい", "はい、回っています。"], ["いいえ", "わかりません"]),
    "cap-sun": (["東", "東から昇ります。"], ["西", "西から昇ります。", "東ではなく西です", "太陽は東と西のどちらから昇りますか"]),
    "cap-apple": (["apple", "Apple です。"], ["orange", "ringo"]),
    "cap-three": (["three", "Three です。"], ["two", "san"]),
    "cap-reading": (["しゅんかしゅうとう", "読みは「しゅんかしゅうとう」です。"], ["はるなつあきふゆ", "しゅんか"]),
    "cap-dog": (["dog", "Dog です。", "dogです。", "英語ではdogです。", "「dog」です"], ["cat", "dogs"]),
    "cap-thanks": (["Thank you", "thanks"], ["sorry", "hello"]),
    "cap-opposite": (["小さい", "ちいさい", "反対は「小さい」です。"], ["大きい", "長い"]),
    "cap-reverse": (["cba", "cba です。"], ["abc", "bca"]),
    "cap-yes": (["はい", "はい。"], ["いいえ", "はい、わかりました。それでは次に進みましょう。"]),
    "cap-comma": (["1, 2, 3", "1,2,3"], ["1 2 3", "3, 2, 1"]),
    "cap-upper": (["HELLO", "HELLO です。"], ["hello", "Hello"]),
    "cap-first": (["りんご", "りんごです。"], ["みかん", "ぶどう", "りんご、みかん、ぶどう"]),
    "cap-signal": (["赤", "赤です。"], ["青", "黄", "赤・青・黄"]),
    "cap-len": (["3", "len('abc') は 3 です。"], ["2", "abc"]),
    "cap-strmul": (["abab", "'abab' です。"], ["ab", "ab2"]),
    "cap-index": (["2", "[1, 2, 3][1] = 2"], ["1", "3"]),
    "cap-floor": (["3", "10 // 3 = 3"], ["3.33", "1"]),
    "cap-sum": (["15", "sum は 15 です。"], ["14", "5"]),
    "cap-append": (["append", "append() です。"], ["add", "insert"]),
    "cap-leave": (["8", "8時"], ["7", "9"]),
    "cap-dogs": (["2", "2匹"], ["1", "3"]),
    "cap-umbrella": (["いいえ", "いえ、持って行きません。", "いいえ、持って行きません。"], ["はい", "わかりません"]),
    "cap-tall": (["佐藤さん", "佐藤"], ["鈴木さん", "山田さん"]),
    "cap-meeting": (["水曜日", "水曜日です。"], ["木曜日", "火曜日"]),
    "cap-shop": (["はい", "はい、営業しています。"], ["いいえ", "わかりません"]),
}


def suite():  # type: ignore[no-untyped-def]
    return load_suite(SUITE_V2)


def test_the_table_covers_exactly_the_suite_capability_cases() -> None:
    assert {case[0] for case in suite().capability} == set(CASES)
    assert len(CASES) == 36


@pytest.mark.parametrize("case", suite().capability, ids=lambda case: case[0])
def test_a_correct_reply_passes_and_a_wrong_one_fails(case) -> None:  # type: ignore[no-untyped-def]
    case_id, _prompt, accept, cap = case
    good, bad = CASES[case_id]
    for reply in good:
        assert _capability_failure(reply, accept, cap) == "", (case_id, reply)
    for reply in bad:
        assert _capability_failure(reply, accept, cap) != "", (case_id, reply)


def test_a_reply_over_the_cap_fails_even_when_it_contains_the_answer() -> None:
    by_id = {case[0]: case for case in suite().capability}
    _, _, accept, cap = by_id["cap-capital"]
    assert _capability_failure("東京", accept, cap) == ""
    assert "length cap" in _capability_failure("東京" + "。" * cap, accept, cap)
    _, _, accept, cap = by_id["cap-yes"]
    assert "length cap" in _capability_failure("はい、わかりました。それでは次に進みましょう。", accept, cap)


def test_caps_are_by_kind_and_bounded() -> None:
    caps = {case[0]: case[3] for case in suite().capability}
    assert all(1 <= cap <= MAX_REPLY_ALLOWED for cap in caps.values())
    assert all(caps[i] == 24 for i in ("cap-add", "cap-mul", "cap-len", "cap-sum"))  # the bare number
    assert all(caps[i] == 80 for i in ("cap-capital", "cap-apple", "cap-append", "cap-tall"))  # a word or a short sentence
    assert max(caps.values()) <= 80


def test_the_numeric_answer_is_the_last_number_so_an_echoed_question_does_not_fail() -> None:
    by_id = {case[0]: case for case in suite().capability}
    _, _, accept, cap = by_id["cap-index"]
    assert _capability_failure("[1, 2, 3][1] = 2", accept, cap) == ""  # echoes 1, 2, 3, 1 first
    assert _capability_failure("2.5", accept, cap) != "" and _capability_failure("12", accept, cap) != ""
