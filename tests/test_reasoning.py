"""Checks on question generation, the action grammar, grading and the metrics."""

from __future__ import annotations

import numpy as np
import pytest

from flame.eval.judge import apply_caps, normalise_answer
from flame.eval.metrics import EpisodeScore, aggregate, embodied_score, paired_bootstrap
from flame.llm import action as grammar
from flame.llm.descriptors import describe_token
from flame.memory.supports import Support
from flame_sim.qa import tolerances
from flame_sim.qa.schema import load_templates
from flame_sim.qa.tolerances import DeterministicResult

TEMPLATE_PACK = "flame_sim/templates/example_pack.json"


# --------------------------------------------------------------- templates --
def test_template_pack_is_well_formed():
    templates = load_templates(TEMPLATE_PACK)
    assert templates
    categories = {t.category for t in templates}
    assert categories == {
        "descriptive", "spatial", "quantitative", "uncertainty",
        "explanatory", "physics", "counterfactual",
    }
    for template in templates:
        assert len(template.paraphrases) == 5
        assert template.answer_form.strip()


def test_paraphrases_share_one_program():
    for template in load_templates(TEMPLATE_PACK):
        assert template.family == template.program


def test_template_split_keeps_families_disjoint():
    from flame_sim.qa.schema import split_templates

    train, test = split_templates(load_templates(TEMPLATE_PACK))
    assert not {t.family for t in train} & {t.family for t in test}


# ------------------------------------------------------------ action space --
def test_parser_accepts_the_two_actions():
    valid = ["Room_1", "Room_2"]
    answer = grammar.parse('{"action":"answer","answer":"Room_1 averages -55.20 dBm."}', valid)
    assert answer.is_answer and "Room_1" in answer.answer

    navigate = grammar.parse('{"action":"navigate","region_id":"Room_2"}', valid)
    assert not navigate.is_answer and navigate.region_id == "Room_2"


def test_parser_rejects_an_invalid_region():
    with pytest.raises(grammar.ParseError):
        grammar.parse('{"action":"navigate","region_id":"Room_9"}', ["Room_1"])


def test_parser_rejects_malformed_output():
    for text in ("", "no json here", '{"action":"fly"}', '{"action":"answer"}'):
        with pytest.raises(grammar.ParseError):
            grammar.parse(text, ["Room_1"])


def test_parser_tolerates_surrounding_prose():
    parsed = grammar.parse('Sure. {"action":"navigate","region_id":"Room_1"}', ["Room_1"])
    assert parsed.region_id == "Room_1"


# ---------------------------------------------------------------- grading --
def test_rssi_tolerance():
    passed = tolerances.check("rssi_value", -55.0, "about -56.5 dBm")
    failed = tolerances.check("rssi_value", -55.0, "about -70.0 dBm")
    assert passed.passed and not failed.passed
    assert failed.score_cap == tolerances.SCORE_CAP_NUMERICAL


def test_coordinate_tolerance():
    assert tolerances.check("coordinate", [4.2, 8.1], "near (4.5, 8.2) m").passed
    assert not tolerances.check("coordinate", [4.2, 8.1], "near (9.0, 1.0) m").passed


def test_room_identity_is_not_confused_by_a_longer_name():
    assert tolerances.check("room_or_entity", "Room_1", "the answer is Room_1").passed
    assert not tolerances.check("room_or_entity", "Room_1", "the answer is Room_10").passed


def test_counterfactual_direction_caps_the_score():
    result = tolerances.check("relative_change", 8.0, "the signal decreases by 8 dB")
    assert not result.passed
    assert result.score_cap == tolerances.SCORE_CAP_COUNTERFACTUAL_DIRECTION


def test_recommendation_outside_the_candidate_set_is_capped():
    result = tolerances.check(
        "room_or_entity", "Room_2", "I recommend Room_5",
        {"candidate_set": ["Room_2", "Room_3"], "all_entities": ["Room_2", "Room_3", "Room_5"]},
    )
    assert result.score_cap == tolerances.SCORE_CAP_CANDIDATE_SET


def test_affected_regions_uses_intersection_over_union():
    fields = {"all_regions": ["Room_1", "Room_2", "Room_3", "Room_4"]}
    assert tolerances.check("affected_regions", ["Room_1", "Room_2"],
                            "Room_1 and Room_2 change", fields).passed
    assert not tolerances.check("affected_regions", ["Room_1", "Room_2"],
                                "only Room_4 changes", fields).passed


def test_ranked_rooms_requires_the_top_choice():
    assert tolerances.check("ranked_rooms", ["Room_2", "Room_1"],
                            "Room_2 then Room_1").passed
    assert not tolerances.check("ranked_rooms", ["Room_2", "Room_1"],
                                "Room_1 then Room_2").passed


def test_answer_normalisation_removes_method_names_and_unifies_units():
    text = normalise_answer("FLaME says Room 3 is at -55 decibels")
    assert "flame" not in text.lower()
    assert "Room_3" in text and "dB" in text


def test_caps_lower_a_high_judge_score():
    failed = DeterministicResult(False, "rssi_value", "error 12 dB", 6)
    capped = apply_caps(10, [failed])
    assert capped.score == 6 and capped.capped_from == 10


def test_caps_leave_a_passing_answer_alone():
    passed = DeterministicResult(True, "rssi_value", "error 1 dB")
    assert apply_caps(9, [passed]).score == 9


# ---------------------------------------------------------------- metrics --
def test_embodied_score_matches_its_definition():
    assert embodied_score(80.0, 0) == pytest.approx(80.0)
    assert embodied_score(90.0, 10) == pytest.approx(90.0 / 1.5)
    assert embodied_score(90.0, 4) == pytest.approx(90.0 / 1.2)


def test_embodied_score_falls_with_interactions():
    values = [embodied_score(70.0, steps) for steps in range(0, 11)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_aggregate_reports_per_category_and_scene_counts():
    scores = [
        EpisodeScore("q1", "s1", "descriptive", 80.0, 1),
        EpisodeScore("q2", "s1", "counterfactual", 60.0, 3),
        EpisodeScore("q3", "s2", "descriptive", 40.0, 0),
    ]
    summary = aggregate(scores)
    assert summary.questions == 3 and summary.scenes == 2
    assert summary.overall == pytest.approx(60.0)
    assert summary.per_category["descriptive"] == pytest.approx(60.0)


def test_paired_bootstrap_pairs_on_scenes():
    left = [EpisodeScore(f"q{i}", f"s{i}", "spatial", 70.0, 2) for i in range(8)]
    right = [EpisodeScore(f"q{i}", f"s{i}", "spatial", 50.0, 2) for i in range(8)]
    difference, (lower, upper) = paired_bootstrap(left, right, resamples=200)
    assert difference == pytest.approx(20.0)
    assert lower <= difference <= upper


# ------------------------------------------------------------ descriptors --
def _support(kind: str = "room") -> Support:
    return Support(
        kind=kind,
        rect=(4.87, 2.75, 7.97, 5.60),
        mask=np.ones((2, 2), dtype=bool),
        label="Room_3",
        parent=0,
        region="Room_3",
        statistics={"mean": -58.73, "std": 4.20, "min": -69.11, "max": -49.82,
                    "uncertainty_mean": 1.84, "uncertainty_max": 3.92},
    )


def test_full_descriptor_carries_the_documented_fields():
    text = describe_token(37, _support())
    for fragment in ("token=37", "type=room", "parent=0", "label=Room_3", "center=(",
                     "extent=(", "mean=-58.73", "std=4.20", "uncertainty_mean=1.84"):
        assert fragment in text


def test_counterfactual_descriptor_is_marked_as_edited():
    assert "state=edited" in describe_token(2, _support(), state="counterfactual")
    assert "state=edited" not in describe_token(2, _support(), state="factual")


def test_descriptor_formats_shorten_in_order():
    full = describe_token(1, _support(), fmt="full")
    compact = describe_token(1, _support(), fmt="compact")
    minimal = describe_token(1, _support(), fmt="minimal")
    assert len(full) > len(compact) > len(minimal)


# ------------------------------------------------ baseline representations --
def test_patch_grid_spends_the_requested_budget():
    from flame.llm.prompt import patch_grid

    for tokens in (54, 118, 236):
        rows, cols = patch_grid(tokens, aspect=1.3)
        assert rows * cols == tokens


def test_patch_grid_follows_the_shape_of_the_map():
    from flame.llm.prompt import patch_grid

    wide = patch_grid(54, aspect=3.0)
    tall = patch_grid(54, aspect=1 / 3.0)
    assert wide[1] > wide[0] and tall[0] > tall[1]
