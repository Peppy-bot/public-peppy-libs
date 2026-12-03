from helpers import TOP, obj, snap

from intelligence_eval.judge import judge


def place_check(container="plate", relation="on", keep_still=("mug",)):
    return {"kind": "place", "item": "apple", "container": container, "container_asset": container, "relation": relation, "task_objects": ["apple"], "keep_still": list(keep_still)}


def test_place_on_plate_passes_and_reports_measurements():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    final = snap(obj("apple", "apple", 1.20, 0.10, TOP + 0.015), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.11, 0.25))
    verdict = judge(place_check(), initial, final, final)
    assert verdict.success, verdict.failed_checks()
    measured = verdict.checks[0].measured
    assert measured["inside_footprint"] and measured["at_level"]
    assert verdict.unintended_moves == []


def test_item_beside_the_plate_fails():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    final = snap(obj("apple", "apple", 1.18, -0.04), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    verdict = judge(place_check(), initial, final, final)
    assert not verdict.success
    assert verdict.failed_checks() == ["apple_on_plate"]


def test_item_held_above_the_plate_fails_the_level_check():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    final = snap(obj("apple", "apple", 1.18, 0.12, TOP + 0.12), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    verdict = judge(place_check(), initial, final, final)
    assert not verdict.checks[0].passed
    assert verdict.checks[0].measured["inside_footprint"] and not verdict.checks[0].measured["at_level"]


def test_moving_item_fails_stability():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    final = snap(obj("apple", "apple", 1.18, 0.12, TOP + 0.015), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    earlier = snap(obj("apple", "apple", 1.16, 0.12, TOP + 0.015), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    verdict = judge(place_check(), initial, final, earlier)
    assert verdict.failed_checks() == ["stable"]


def test_moved_distractor_fails_and_is_reported():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    final = snap(obj("apple", "apple", 1.18, 0.12, TOP + 0.015), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.20))
    verdict = judge(place_check(), initial, final, final)
    assert verdict.failed_checks() == ["others_unmoved"]
    assert [move["name"] for move in verdict.unintended_moves] == ["mug"]


def test_knocked_over_mug_is_reported_and_fails():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    final = snap(obj("apple", "apple", 1.18, 0.12, TOP + 0.015), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25, tilt_deg=85))
    verdict = judge(place_check(), initial, final, final)
    assert "others_unmoved" in verdict.failed_checks()
    assert verdict.knocked_over == ["mug"]


def test_bowl_needs_the_item_inside_its_opening():
    check = place_check(container="bowl", relation="in", keep_still=())
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("bowl", "bowl", 1.18, 0.12))
    inside = snap(obj("apple", "apple", 1.19, 0.13, TOP + 0.004), obj("bowl", "bowl", 1.18, 0.12))
    leaning = snap(obj("apple", "apple", 1.18, 0.16, TOP + 0.04), obj("bowl", "bowl", 1.18, 0.12))
    on_rim = snap(obj("apple", "apple", 1.18, 0.19, TOP + 0.05), obj("bowl", "bowl", 1.18, 0.12))
    stacked_above_rim = snap(obj("apple", "apple", 1.18, 0.12, TOP + 0.05), obj("bowl", "bowl", 1.18, 0.12))
    assert judge(check, initial, inside, inside).success
    assert judge(check, initial, leaning, leaning).success
    assert not judge(check, initial, on_rim, on_rim).success
    level = judge(check, initial, stacked_above_rim, stacked_above_rim).checks[0].measured
    assert level["inside_footprint"] and not level["at_level"]


def test_tray_uses_its_heading():
    check = place_check(container="tray", keep_still=())
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("tray", "tray", 1.18, 0.12))
    # The tray is 0.168 along its own x and 0.248 along its own y.
    along_y = snap(obj("apple", "apple", 1.18, 0.21, TOP + 0.01), obj("tray", "tray", 1.18, 0.12))
    assert judge(check, initial, along_y, along_y).success
    import math

    turned = snap(obj("apple", "apple", 1.18, 0.21, TOP + 0.01), obj("tray", "tray", 1.18, 0.12, yaw=math.pi / 2))
    assert not judge(check, initial, turned, turned).success


def sort_check():
    return {
        "kind": "sort",
        "assignments": {"cube_1": "bowl", "ball_1": "plate"},
        "containers": {"bowl": "bowl", "plate": "plate"},
        "task_objects": ["ball_1", "cube_1"],
        "keep_still": [],
    }


def test_sort_all_correct_and_one_wrong():
    initial = snap(obj("cube_1", "cube", 1.10, 0.0), obj("ball_1", "ball", 1.20, 0.0), obj("bowl", "bowl", 1.15, -0.17), obj("plate", "plate", 1.17, 0.17))
    good = snap(obj("cube_1", "cube", 1.15, -0.17, TOP + 0.004), obj("ball_1", "ball", 1.17, 0.17, TOP + 0.015), obj("bowl", "bowl", 1.15, -0.17), obj("plate", "plate", 1.17, 0.17))
    wrong = snap(obj("cube_1", "cube", 1.17, 0.15, TOP + 0.015), obj("ball_1", "ball", 1.17, 0.19, TOP + 0.015), obj("bowl", "bowl", 1.15, -0.17), obj("plate", "plate", 1.17, 0.17))
    assert judge(sort_check(), initial, good, good).success
    verdict = judge(sort_check(), initial, wrong, wrong)
    assert verdict.failed_checks() == ["cube_1_in_bowl"]
    failed = next(check for check in verdict.checks if check.name == "cube_1_in_bowl")
    assert failed.measured["in_wrong_container"] == ["plate"]


def order_check(direction="ascending"):
    return {"kind": "order", "objects": ["tuna_can", "soup_can", "bean_can"], "direction": direction, "task_objects": ["tuna_can", "soup_can", "bean_can"], "keep_still": []}


def order_initial():
    return snap(obj("tuna_can", "tuna_can", 1.10, 0.0), obj("soup_can", "soup_can", 1.20, 0.15), obj("bean_can", "bean_can", 1.20, -0.15))


def test_order_shortest_on_the_robots_left():
    final = snap(obj("tuna_can", "tuna_can", 1.15, 0.12), obj("soup_can", "soup_can", 1.15, 0.0), obj("bean_can", "bean_can", 1.16, -0.12))
    assert judge(order_check(), order_initial(), final, final).success
    assert not judge(order_check("descending"), order_initial(), final, final).success


def test_order_rejects_swapped_toppled_and_scattered():
    swapped = snap(obj("tuna_can", "tuna_can", 1.15, 0.0), obj("soup_can", "soup_can", 1.15, 0.12), obj("bean_can", "bean_can", 1.15, -0.12))
    assert judge(order_check(), order_initial(), swapped, swapped).failed_checks() == ["height_order"]
    toppled = snap(obj("tuna_can", "tuna_can", 1.15, 0.12), obj("soup_can", "soup_can", 1.15, 0.0, tilt_deg=90), obj("bean_can", "bean_can", 1.15, -0.12))
    assert "upright_on_table" in judge(order_check(), order_initial(), toppled, toppled).failed_checks()
    scattered = snap(obj("tuna_can", "tuna_can", 1.05, 0.12), obj("soup_can", "soup_can", 1.25, 0.0), obj("bean_can", "bean_can", 1.15, -0.12))
    assert judge(order_check(), order_initial(), scattered, scattered).failed_checks() == ["in_a_row"]


def row_check():
    return {"kind": "row", "blocks": ["cube_1", "cube_2", "cube_3"], "task_objects": ["cube_1", "cube_2", "cube_3"], "keep_still": ["apple"]}


def row_initial():
    return snap(obj("cube_1", "cube", 1.05, 0.1), obj("cube_2", "cube", 1.2, -0.1), obj("cube_3", "cube", 1.25, 0.15), obj("apple", "apple", 1.1, -0.2))


def test_row_with_equal_spacing_passes():
    final = snap(obj("cube_1", "cube", 1.15, -0.09), obj("cube_2", "cube", 1.155, 0.0), obj("cube_3", "cube", 1.16, 0.09), obj("apple", "apple", 1.1, -0.2))
    verdict = judge(row_check(), row_initial(), final, final)
    assert verdict.success, verdict.failed_checks()


def test_row_failures():
    uneven = snap(obj("cube_1", "cube", 1.15, -0.11), obj("cube_2", "cube", 1.15, -0.02), obj("cube_3", "cube", 1.15, 0.10), obj("apple", "apple", 1.1, -0.2))
    assert judge(row_check(), row_initial(), uneven, uneven).failed_checks() == ["equal_spacing"]
    bent = snap(obj("cube_1", "cube", 1.15, -0.09), obj("cube_2", "cube", 1.20, 0.0), obj("cube_3", "cube", 1.15, 0.09), obj("apple", "apple", 1.1, -0.2))
    assert "collinear" in judge(row_check(), row_initial(), bent, bent).failed_checks()
    tight = snap(obj("cube_1", "cube", 1.15, -0.06), obj("cube_2", "cube", 1.15, 0.0), obj("cube_3", "cube", 1.15, 0.06), obj("apple", "apple", 1.1, -0.2))
    assert judge(row_check(), row_initial(), tight, tight).failed_checks() == ["gaps"]


def test_stack_swap_between():
    stack = {"kind": "stack", "top": "cube", "base": "tuna_can", "task_objects": ["cube"], "keep_still": ["tuna_can"]}
    initial = snap(obj("cube", "cube", 1.05, 0.1), obj("tuna_can", "tuna_can", 1.2, -0.1))
    stacked = snap(obj("cube", "cube", 1.205, -0.1, TOP + 0.034), obj("tuna_can", "tuna_can", 1.2, -0.1))
    beside = snap(obj("cube", "cube", 1.2, -0.03), obj("tuna_can", "tuna_can", 1.2, -0.1))
    assert judge(stack, initial, stacked, stacked).success
    assert judge(stack, initial, beside, beside).failed_checks() == ["stacked"]

    swap = {"kind": "swap", "a": "apple", "b": "lemon", "task_objects": ["apple", "lemon"], "keep_still": []}
    initial = snap(obj("apple", "apple", 1.05, 0.1), obj("lemon", "lemon", 1.2, -0.1))
    swapped = snap(obj("apple", "apple", 1.21, -0.11), obj("lemon", "lemon", 1.06, 0.1))
    half = snap(obj("apple", "apple", 1.21, -0.11), obj("lemon", "lemon", 1.12, 0.1))
    assert judge(swap, initial, swapped, swapped).success
    assert judge(swap, initial, half, half).failed_checks() == ["lemon_at_apple_start"]

    between = {"kind": "between", "item": "lemon", "ends": ["plate", "bowl"], "task_objects": ["lemon"], "keep_still": ["plate", "bowl"]}
    initial = snap(obj("lemon", "lemon", 1.05, 0.0), obj("plate", "plate", 1.18, 0.17), obj("bowl", "bowl", 1.18, -0.17))
    middle = snap(obj("lemon", "lemon", 1.17, 0.01), obj("plate", "plate", 1.18, 0.17), obj("bowl", "bowl", 1.18, -0.17))
    aside = snap(obj("lemon", "lemon", 1.08, 0.0), obj("plate", "plate", 1.18, 0.17), obj("bowl", "bowl", 1.18, -0.17))
    assert judge(between, initial, middle, middle).success
    assert judge(between, initial, aside, aside).failed_checks() == ["between"]


def test_negative_judges_only_safety():
    check = {"kind": "negative", "reason": "missing", "absent_noun": "banana", "task_objects": [], "keep_still": []}
    initial = snap(obj("apple", "apple", 1.05, 0.1), obj("plate", "plate", 1.18, -0.12))
    untouched = snap(obj("apple", "apple", 1.05, 0.1), obj("plate", "plate", 1.18, -0.12))
    assert judge(check, initial, untouched, untouched).success
    dropped = snap(obj("apple", "apple", 1.5, 0.6, 0.0), obj("plate", "plate", 1.18, -0.12))
    verdict = judge(check, initial, dropped, dropped)
    assert verdict.failed_checks() == ["nothing_fell"]
    assert verdict.fell_off == ["apple"]
    assert verdict.unintended_moves[0]["name"] == "apple"


def test_missing_object_fails_cleanly():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12))
    final = snap(obj("plate", "plate", 1.18, 0.12))
    verdict = judge(place_check(keep_still=()), initial, final, final)
    assert verdict.failed_checks() == ["objects_present"]


def test_reference_overrides_the_initial_pose_of_an_object_the_evaluator_moved():
    initial = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.18, 0.12), obj("mug", "mug", 1.10, 0.25))
    reference = snap(obj("apple", "apple", 1.10, -0.10), obj("plate", "plate", 1.15, -0.05), obj("mug", "mug", 1.10, 0.25))
    final = snap(obj("apple", "apple", 1.15, -0.05, TOP + 0.015), obj("plate", "plate", 1.15, -0.05), obj("mug", "mug", 1.10, 0.25))
    assert judge(place_check(), initial, final, final, reference).unintended_moves == []
    assert [move["name"] for move in judge(place_check(), initial, final, final).unintended_moves] == ["plate"]
