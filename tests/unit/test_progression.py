from types import SimpleNamespace

from mentra.curriculum.progression import prerequisites, curriculum_status


def test_prerequisites_need_evidence_and_subjects_progress_independently():
    lesson = SimpleNamespace(manifest={"id": "b", "skill": "join", "engineering_only": False,
                                      "prerequisites": ["copy"], "subject": "symbols"})
    ledger = {"engineering_only": False, "competencies": {}, "history": []}
    assert prerequisites(lesson, ledger) == ["missing prerequisite evidence: copy"]
    ledger["competencies"]["copy"] = {"status": "completed"}
    assert prerequisites(lesson, ledger) == ["missing prerequisite evidence: copy"]
    ledger["competencies"]["copy"]["run_id"] = "verified-decision"
    ledger["history"].append({"run_id": "verified-decision", "skill": "copy", "status": "accepted"})
    assert not prerequisites(lesson, ledger)
    assert curriculum_status((lesson,), ledger)["competencies"][0]["status"] == "eligible"
