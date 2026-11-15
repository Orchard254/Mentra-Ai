from types import SimpleNamespace

from mentra.evaluation.graduation import graduation


def test_graduation_is_not_unconditional():
    lesson = SimpleNamespace(manifest={"engineering_only": False, "graduation": {
        "transfer": .9, "examination": .9, "retention": .9, "max_retention_drop": .1, "per_family": {}}})
    metrics = {"transfer": {"count": 2, "accuracy": .5, "by_family": {}},
               "examination": {"count": 2, "accuracy": 1, "by_family": {}}}
    reasons = graduation(lesson, metrics, {}, {}, {"complete": True, "costs": {"parameter_delta_l2": 1}})
    assert reasons == ["transfer mastery threshold not met"]
