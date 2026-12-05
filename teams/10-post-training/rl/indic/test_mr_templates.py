"""Answer keys of the Marathi templates, worked out again from each prompt (not from the template's own expressions).

These are checks of the keys and accepted forms after Team 2's first read and the review on #1170. They do not judge
the Marathi wording: that is for the Marathi readers.

Run:  python -m pytest teams/10-post-training/rl/indic/test_mr_templates.py -q -p no:cacheprovider
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("g10_indic_generate_mr", HERE / "generate.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
iv = g.iv

TEMPLATES = {t["id"]: t for t in g.load_templates(HERE / "templates" / "indic_templates.yaml")}
DIRS = ["उत्तर", "पूर्व", "दक्षिण", "पश्चिम"]


def items(tid: str, n: int = 200) -> list[dict]:
    return g.Template(TEMPLATES[tid]).generate(n, 99)


def scores(tid: str, item: dict, answer: str) -> int:
    meta = {"id": "x", "answer_type": TEMPLATES[tid]["answer_type"], "script": TEMPLATES[tid]["script"]}
    return iv.score(iv.prepare(meta, item["accepted"]), iv.wrap(answer))["reward"]


def only_this_direction_scores(tid: str, item: dict, right: str) -> bool:
    return scores(tid, item, right) == 1 and not any(scores(tid, item, d) for d in DIRS if d != right)


def test_two_turns_end_at_the_start_when_the_second_one_is_left():
    got = items("mr_logic_direction_2step")
    assert len(got) == 200 and any("पुन्हा डावीकडे" in it["prompt"] for it in got)
    for it in got:
        start = DIRS.index(re.search(r"(\S+) दिशेकडे तोंड", it["prompt"]).group(1))
        turned = start + (-1 if "पुन्हा डावीकडे" in it["prompt"] else 1) + 1
        assert only_this_direction_scores("mr_logic_direction_2step", it, DIRS[turned % 4]), it["prompt"]


def test_every_turn_count_makes_items_and_the_key_is_the_clockwise_result():
    got = items("mr_f3_direction_turn")
    assert {int(re.search(r"उजवीकडे (\d+) वेळा", it["prompt"]).group(1)) % 4 for it in got} == {1, 2, 3}
    for it in got:
        m = re.search(r"(\S+) दिशेकडे तोंड.*उजवीकडे (\d+) वेळा", it["prompt"])
        assert only_this_direction_scores("mr_f3_direction_turn", it, DIRS[(DIRS.index(m.group(1)) + int(m.group(2))) % 4])


def test_the_plural_of_mulga_is_mulge_and_every_key_is_the_listed_plural():
    plural = {"मुलगा": "मुलगे", "मुलगी": "मुली", "नदी": "नद्या", "पुस्तक": "पुस्तके", "रस्ता": "रस्ते", "वही": "वह्या",
              "फूल": "फुले", "माणूस": "माणसे", "झाड": "झाडे", "घोडा": "घोडे", "आंबा": "आंबे", "दार": "दारे"}
    got = items("mr_gram_vachan_plural", 12)
    assert {re.search(r"'(\S+)'", it["prompt"]).group(1) for it in got} == set(plural)
    for it in got:
        assert it["accepted"] == [plural[re.search(r"'(\S+)'", it["prompt"]).group(1)]]
    assert next(it for it in got if "'मुलगा'" in it["prompt"])["wrong"] == ["मुलगाँ"]


def test_the_bare_place_name_is_accepted_as_well_as_the_inflected_one():
    bare = {"मुंबईला": "मुंबई", "कोल्हापूरला": "कोल्हापूर", "साताऱ्याला": "सातारा"}
    got = items("mr_f5_passage_place")
    assert {it["accepted"][0] for it in got} == set(bare)
    for it in got:
        assert it["accepted"] == [it["accepted"][0], bare[it["accepted"][0]]]
        assert scores("mr_f5_passage_place", it, bare[it["accepted"][0]]) == 1
        assert all(scores("mr_f5_passage_place", it, w) == 0 for w in it["wrong"])


def test_both_spellings_of_the_month_are_accepted():
    got = [it for it in items("mr_f3_month_marathi") if "अश्विन" in it["accepted"]]
    assert got
    for it in got:
        assert scores("mr_f3_month_marathi", it, "अश्विन") == 1 and scores("mr_f3_month_marathi", it, "आश्विन") == 1


def test_verbs_agree_with_the_noun_in_the_two_passage_templates():
    ending = {"फळे": "आणली", "भाजी": "आणली", "तांदूळ": "आणले", "गूळ": "आणला"}
    for it in items("mr_f5_passage_who", 300):
        noun, verb = re.search(r"तिने (\S+) (\S+?)\.", it["prompt"]).groups()
        assert verb == ending[noun]
    for it in items("mr_f5_passage_neg_order", 300):
        assert not re.search(r"(चित्रकला|रांगोळी|नाटिका)( पूर्ण)? केले", it["prompt"]), it["prompt"]
        assert not re.search(r"(निबंधलेखन|गायन|वक्तृत्व|नृत्य|वाचन)( पूर्ण)? केली", it["prompt"]), it["prompt"]
        assert not re.search(r"\S ने ", it["prompt"]), it["prompt"]
        assert "खेळ केले" not in it["prompt"], it["prompt"]


def test_shambhar_and_half_uses_locative_phrasing():
    for it in items("mr_f2_shambhar_and_half", 200):
        question = it["prompt"].splitlines()[0]
        assert " मध्ये " not in question, question
        assert re.search(r"(शेमध्ये|हजारांत|लाखांत)", question), question


def test_the_suffix_is_joined_to_the_name_in_the_ranking_template():
    for it in items("mr_logic_ranking_4", 100):
        assert not re.search(r"\S पेक्षा", it["prompt"]) and it["prompt"].count("पेक्षा") == 3


def test_the_number_words_use_the_readers_spelling():
    for tid in ("mr_f2_words_to_digits", "mr_f2_crore_words_to_digits"):
        words = TEMPLATES[tid]["lists"]["w"]
        assert {"पासष्ट", "अडुसष्ट", "त्रेसष्ट", "सत्त्याण्णव"} <= set(words)
        assert not {"पासष्ठ", "अडुसष्ठ", "त्रेसष्ठ", "सत्याण्णव"} & set(words)
