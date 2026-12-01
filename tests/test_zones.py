"""Seat groups: tertile split, per-group stats and the AI digest carrying them."""
from attention_pipeline.llm_advisor import lesson_digest
from attention_pipeline.zones import zone_stats


def _payload():
    seats = []
    k = 0
    for r, cy in enumerate((0.2, 0.5, 0.8)):          # back, middle, front
        for c, cx in enumerate((0.15, 0.5, 0.85)):     # left, centre, right
            k += 1
            low = r == 0 and c == 0                    # back-left group is inattentive
            v = 30.0 if low else 60.0
            seats.append({"id": k, "cx": cx, "cy": cy, "mean": v, "low_pct": 90.0 if low else 5.0,
                          "series": [[t / 2, v - (20 if (low and 3 <= t / 2 < 4) else 0)] for t in range(0, 20)]})
    return {"duration": 10.0, "seats": seats, "students_tracked": 9, "class_mean": 56.7, "low_share": 14.0,
            "timeline": [[1.0, 56, 11, 9]], "students": [],
            "alerts": [{"t": 3.5, "student": 1, "kind": "sudden", "score": 10, "cue": "using phone"}]}


def test_nine_groups_with_names_and_stats():
    z = zone_stats(_payload())
    names = [g["zone"] for g in z["zones"]]
    assert len(names) == 9 and names[0] == "Back left" and names[-1] == "Front right"
    back_left = z["zones"][0]
    assert back_left["mean"] == 30.0 and back_left["pct_low"] == 90.0 and back_left["alerts"] == 1
    assert 3.0 <= back_left["weakest_time_s"] < 4.0
    assert z["student_zone"][1] == "Back left"


def test_no_seats_is_safe():
    assert zone_stats({"seats": []})["zones"] == []


def test_digest_gives_ai_the_groups_and_alert_zone():
    d = lesson_digest(_payload())
    assert any(g["zone"] == "Back left" and g["alerts"] == 1 for g in d["groups"])
    assert d["alerts"][0]["seat_zone"] == "Back left"
    assert "series" not in d["groups"][0]          # compact: no per-bin data sent
