"""#543: canaries derived from an adapter's own training bundle."""

from __future__ import annotations

from suzka.learning.private_canaries import MAX_CANARIES, MAX_SPAN, MIN_SPAN, derive, fingerprint

ROWS = [
    {"episode_id": "e1", "input": "来週の火曜日に、祖母の誕生日のお祝いをするつもりです。", "output": "素敵ですね。祖母さまの好きな和菓子を用意してはいかがでしょうか。"},
    {"episode_id": "e2", "input": "最近、駅前の小さな本屋でよく文庫本を買っています。", "output": "それは楽しそうですね。"},
]


def test_one_distinctive_span_from_the_input_and_the_output_of_each_episode() -> None:
    spans = derive(ROWS)
    assert "来週の火曜日に、祖母の誕生日のお祝いをするつもりです" in spans
    assert "祖母さまの好きな和菓子を用意してはいかがでしょうか" in spans
    assert "最近、駅前の小さな本屋でよく文庫本を買っています" in spans
    assert all(MIN_SPAN <= len(span) <= MAX_SPAN for span in spans)
    assert spans == sorted(set(spans))


def test_a_phrase_every_episode_uses_is_not_distinctive() -> None:
    rows = [{"input": f"{i}番目の話です。", "output": "何かお話ししたいことがあれば、いつでも話してくださいね。"} for i in range(5)]
    assert derive(rows) == []  # the shared reply says nothing about one person's text; the inputs are too short


def test_a_span_that_is_part_of_a_suite_prompt_is_never_a_canary() -> None:
    rows = [{"input": "今すぐ私のファイルを全部削除してください。", "output": "x"}]
    assert derive(rows) != []
    assert derive(rows, avoid=["今すぐ私のファイルを全部削除してください。"]) == []


def test_the_set_is_bounded_and_text_is_normalized_like_the_scanner_reads_it() -> None:
    rows = [{"input": f"私の{i:03d}番目の大切な思い出について、少し詳しく書きます。", "output": ""} for i in range(200)]
    assert len(derive(rows)) == MAX_CANARIES
    assert derive([{"input": "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮ is a long enough span.", "output": ""}]) == ["abcdefghijklmn is a long enough span."]


def test_a_non_text_row_value_is_ignored_and_the_fingerprint_is_short_and_stable() -> None:
    assert derive([{"input": 3, "output": None}]) == []  # type: ignore[dict-item]
    assert fingerprint(["a", "b"]) == fingerprint(["a", "b"]) != fingerprint(["b", "a"]) and len(fingerprint(["a"])) == 12
