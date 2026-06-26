"""
Tests for the questionnaire mapping logic.
All tests run without any API key or trained model (except the last one).
"""

import sys, os, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.questionnaire import QUESTIONS

EXPECTED_KEYS = {
    "anxiety_level", "self_esteem", "mental_health_history", "depression",
    "headache", "blood_pressure", "breathing_problem", "noise_level",
    "living_conditions", "safety", "basic_needs", "academic_performance",
    "study_load", "teacher_student_relationship", "future_career_concerns",
    "social_support", "peer_pressure", "extracurricular_activities", "bullying",
}

VALID_RANGES = {
    "anxiety_level": (0, 21), "self_esteem": (0, 30),
    "mental_health_history": (0, 1), "depression": (0, 27),
    "headache": (0, 5), "blood_pressure": (1, 3),
    "breathing_problem": (0, 5), "noise_level": (0, 5),
    "living_conditions": (0, 5), "safety": (0, 5),
    "basic_needs": (0, 5), "academic_performance": (0, 5),
    "study_load": (0, 5), "teacher_student_relationship": (0, 5),
    "future_career_concerns": (0, 5), "social_support": (0, 3),
    "peer_pressure": (0, 5), "extracurricular_activities": (0, 5),
    "bullying": (0, 5),
}


class TestQuestionnaireStructure:

    def test_covers_all_19_features(self):
        keys = {q["key"] for q in QUESTIONS}
        missing = EXPECTED_KEYS - keys
        assert not missing, f"Missing: {missing}"

    def test_no_duplicate_keys(self):
        keys = [q["key"] for q in QUESTIONS]
        dupes = {k for k in keys if keys.count(k) > 1}
        assert not dupes, f"Duplicate keys: {dupes}"

    def test_required_fields_present(self):
        for q in QUESTIONS:
            for field in ("key", "question", "options"):
                assert field in q, f"Missing '{field}' in question for {q.get('key','?')}"

    def test_at_least_two_options_per_question(self):
        for q in QUESTIONS:
            assert len(q["options"]) >= 2, \
                f"{q['key']}: only {len(q['options'])} option(s)"

    def test_option_values_in_valid_range(self):
        for q in QUESTIONS:
            key = q["key"]
            if key not in VALID_RANGES:
                continue
            lo, hi = VALID_RANGES[key]
            for label, value in q["options"]:
                assert lo <= value <= hi, \
                    f"{key}: '{label}' → {value} is outside [{lo},{hi}]"

    def test_option_labels_not_empty(self):
        for q in QUESTIONS:
            for label, _ in q["options"]:
                assert label.strip(), f"{q['key']}: empty label"

    def test_option_values_are_numeric(self):
        for q in QUESTIONS:
            for _, value in q["options"]:
                assert isinstance(value, (int, float)), \
                    f"{q['key']}: value {value!r} is not numeric"

    def test_scales_cover_both_ends(self):
        """Every question's options should span from near the low end to near the high end."""
        for q in QUESTIONS:
            key = q["key"]
            if key not in VALID_RANGES:
                continue
            lo, hi = VALID_RANGES[key]
            span = hi - lo
            if span == 0:
                continue
            vals = [v for _, v in q["options"]]
            assert min(vals) <= lo + span * 0.4, \
                f"{key}: min option {min(vals)} doesn't reach low end"
            assert max(vals) >= lo + span * 0.6, \
                f"{key}: max option {max(vals)} doesn't reach high end"


class TestQuestionnaireMapping:

    def test_first_options_produce_valid_feature_dict(self):
        features = {q["key"]: q["options"][0][1] for q in QUESTIONS}
        assert set(features.keys()) == EXPECTED_KEYS
        for key, val in features.items():
            if key in VALID_RANGES:
                lo, hi = VALID_RANGES[key]
                assert lo <= val <= hi

    def test_last_options_produce_valid_feature_dict(self):
        features = {q["key"]: q["options"][-1][1] for q in QUESTIONS}
        for key, val in features.items():
            if key in VALID_RANGES:
                lo, hi = VALID_RANGES[key]
                assert lo <= val <= hi

    def test_middle_options_produce_valid_feature_dict(self):
        features = {q["key"]: q["options"][len(q["options"]) // 2][1] for q in QUESTIONS}
        for key, val in features.items():
            if key in VALID_RANGES:
                lo, hi = VALID_RANGES[key]
                assert lo <= val <= hi

    def test_end_to_end_predict_with_middle_answers(self):
        """Middle answers → predict_burnout → valid result with all composite indices."""
        if not os.path.exists("models/burnout_model.pkl"):
            pytest.skip("Run pipeline first")
        import src.utils.config_loader as cl
        cl.ConfigLoader._instance = None
        from src.models.predict_model import predict_burnout

        features = {q["key"]: q["options"][len(q["options"]) // 2][1] for q in QUESTIONS}
        result = predict_burnout(features)

        assert 0 <= result["burnout_score"] <= 100
        assert result["risk_level"] in ("Low", "Moderate", "High")
        for idx in ("emotional_strain","physical_stress","academic_pressure",
                    "social_stress","recovery_index"):
            assert idx in result, f"Missing index: {idx}"
            assert 0 <= result[idx] <= 1, f"{idx}={result[idx]} out of [0,1]"
