"""The offline HSK crosswalk must distinguish the printed senses and course sequence."""

import pytest
from scripts.audit_hsk_vocabulary import Row, Target, parse_page, placements, report, status


def page_lines():
    lines = [f"{i} 1 水 shuǐ 名" for i in range(1, 41)]
    lines[1] = "2 1（3）（5） 一起走 yìqǐ zǒu 动、（副）"
    lines[3] = "4 1 本1 běn 量"
    return ["序号 等级 词语 拼音 词性", *lines, "80"]


def test_rows_preserve_numbered_senses_and_phrases():
    rows = list(parse_page(80, "\n".join(page_lines())))
    assert len(rows) == 40
    assert rows[1] == Row(2, 1, "一起走", "yìqǐ zǒu")
    assert rows[3].word == "本1"
    assert rows[3].head == "本"


@pytest.mark.parametrize("replacement", ["", "2 1 水 shuǐ 名", "3 2 水 shuǐ 名", "3 1 水", "3 1 水 名"])
def test_rows_reject_missing_repeated_wrong_level_and_malformed_entries(replacement):
    lines = page_lines()
    lines[3] = replacement
    with pytest.raises(ValueError):
        list(parse_page(80, "\n".join(lines)))


def test_rows_reject_incomplete_last_page():
    with pytest.raises(ValueError):
        list(parse_page(80, "\n".join(page_lines()[:-2])))


def test_homographs_cannot_fill_other_rows_and_late_work_stays_visible(capsys):
    rows = [Row(486, 2, "站1", "zhàn"), Row(966, 3, "站2", "zhàn"), Row(769, 3, "米", "mǐ")]
    verb = Target(2, "pack", 1, "站", "posture")
    noun = Target(3, "task", 4, "站-noun", "stops")
    grain = Target(3, "task", 2, "米", "food")
    matches = list(placements(rows, {"站": [verb, noun], "米": [grain]}))
    assert [target for _, target in matches] == [noun, verb, None]
    assert [status(*pair) for pair in matches] == ["later", "earlier", "unmatched"]
    assert report(matches, gaps_only=True) == 2
    assert [line.split("\t")[0] for line in capsys.readouterr().out.splitlines()[1:]] == ["486", "769"]


def test_choose_first_primary_placement_and_prefer_a_task_in_the_same_level():
    head = Row(1, 1, "家", "jiā")
    earlier = Target(1, "task", 8, "household", "introductions")
    later = Target(2, "task", 1, "counter", "shops")
    pack = Target(1, "pack", 1, "home", "accommodation")
    assert list(placements([head], {"家": [later, pack, earlier]})) == [(head, earlier)]
    assert list(placements([head], {"家": [later, pack]})) == [(head, pack)]
    assert list(placements([head], {"家": [later, pack]}, tasks_only=True)) == [(head, later)]
    assert list(placements([head], {"家": [pack]}, tasks_only=True)) == [(head, None)]


def test_level_boundary_inside_a_page():
    lines = [f"{i} {1 if i <= 300 else 2} 水 shuǐ 名" for i in range(281, 321)]
    rows = list(parse_page(87, "\n".join(lines)))
    assert (rows[19].number, rows[19].level) == (300, 1)
    assert (rows[20].number, rows[20].level) == (301, 2)
    lines[20] = "301 1 水 shuǐ 名"
    with pytest.raises(ValueError, match="301"):
        list(parse_page(87, "\n".join(lines)))


def test_unknown_homographs_require_explicit_disambiguation():
    rows = [Row(1101, 4, "同1", "tóng"), Row(1102, 4, "同2", "tóng")]
    match = Target(4, "task", 1, "same", "similarities")
    assert list(placements(rows, {"同": [match]})) == [(rows[0], None), (rows[1], None)]


def test_teaching_a_secondary_sense_does_not_move_the_first_placement():
    rows = [Row(16, 1, "菜", "cài"), Row(298, 1, "坐", "zuò"), Row(3098, 5, "所1", "suǒ"), Row(4854, 6, "所2", "suǒ")]
    dish = Target(1, "task", 27, "菜", "meal")
    produce = Target(1, "task", 35, "菜-蔬菜", "market")
    travel = Target(1, "task", 29, "坐", "travel")
    sit = Target(3, "task", 58, "坐-坐下", "park")
    classifier = Target(5, "task", 19, "所", "schools")
    particle = Target(6, "task", 19, "所-助词", "report")
    matches = placements(rows, {"菜": [produce, dish], "坐": [sit, travel], "所": [particle, classifier]})
    assert [t for _, t in matches] == [dish, travel, classifier, particle]
    gaps = placements(rows, {"菜": [produce], "坐": [sit], "所": [particle]})
    assert [t for _, t in gaps] == [None, None, None, particle]
