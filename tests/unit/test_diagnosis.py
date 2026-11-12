"""Failure-diagnosis classifier tests (fail closed; Issue #77)."""
def test_failure_diagnosis_names_the_cause_and_refuses_a_missing_measurement():
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    def verdict(**kwargs):
        base={'training_worked':True,'taught':good,'held_out':good,
              'accepted_skills':['same'],'retention_drops':(
                  {'skill':'same','before':.99,'after':.99,'established':True},)}
        base.update(kwargs)
        return classify_failure(**base)
    assert verdict()['state']=='passed'
    assert verdict(training_worked=False)['state']=='failed_training'
    # A run with no training evidence is a gap in the record, not a cause.
    unknown=verdict(training_worked=None)
    assert unknown['state']=='training_not_measured'
    assert 'training_not_measured' in unknown['reasons']
    # Aggregate accuracy can look perfect while a required hard category fails.
    hard={'accuracy':.99,'qualifies':False,'failing_metrics':{'cohort:3:first':.9375}}
    memorised=verdict(held_out=hard)
    assert memorised['state']=='memorized_without_generalization'
    assert 'unseen_items_not_generalized' in memorised['reasons']
    # A skill the parent never mastered cannot be reported as forgotten.
    unestablished=verdict(accepted_skills=['position2'],
                           retention_drops=({'skill':'position2','before':.81,'after':.65,
                                             'established':False},))
    assert unestablished['state']=='passed'
    assert unestablished['never_established_skills'][0]['skill']=='position2'
    # A mastered skill that regressed is forgetting.
    forgotten=verdict(retention_drops=({'skill':'same','before':.99,'after':.83,
                                         'established':True},))
    assert forgotten['state']=='forgetting'
    assert forgotten['regressed_skills'][0]['skill']=='same'
    # Fail closed: a missing split is never a pass.
    assert verdict(held_out={})['state']!='passed'
    assert 'missing_measurement' in verdict(held_out={})['reasons']
    assert verdict(taught={})['state']=='teaching_not_reproduced'
    # Without retention evidence the attempt cannot be called reusable.
    unmeasured=verdict(retention_measured=False)
    assert unmeasured['state']=='retention_not_measured'
    assert 'retention_not_measured' in unmeasured['reasons']


def test_failure_diagnosis_never_passes_without_a_declared_skill_inventory():
    """Issue #77: an omitted inventory is not an inventory of zero."""
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    base={'training_worked':True,'taught':good,'held_out':good}
    # No inventory at all: the attempt cannot be judged reusable.
    omitted=classify_failure(**base)
    assert omitted['state']=='retention_not_measured'
    assert omitted['state']!='passed'
    assert 'accepted_skill_inventory_missing' in omitted['reasons']
    assert omitted['checks']['accepted_skill_inventory_provided'] is False
    # An explicit count of zero is a first-skill attempt and is accepted.
    first_skill=classify_failure(**base,accepted_skill_count=0,retention_drops=())
    assert first_skill['state']=='passed'
    assert first_skill['accepted_skill_inventory']['count']==0
    # A count that does not match the evidence is refused.
    mismatched=classify_failure(**base,accepted_skill_count=2,
                                 retention_drops=({'skill':'same','before':.99,'after':.99,
                                                   'established':True},))
    assert mismatched['state']=='retention_not_measured'
    assert mismatched['state']!='passed'
    assert 'retention_coverage_mismatch' in mismatched['reasons']
    # A duplicated inventory entry is refused.
    duplicated=classify_failure(**base,accepted_skills=['same','same'])
    assert duplicated['state']=='retention_not_measured'
    assert 'accepted_skill_inventory_has_duplicates' in duplicated['reasons']


def test_failure_diagnosis_refuses_incomplete_or_contradictory_retention_rows():
    """Issue #77: missing, duplicated and unmarked rows never produce a pass."""
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    base={'training_worked':True,'taught':good,'held_out':good,
          'accepted_skills':['same','combine']}
    rows=({'skill':'same','before':.99,'after':.99,'established':True},
          {'skill':'combine','before':1.0,'after':1.0,'established':True})
    assert classify_failure(**base,retention_drops=rows)['state']=='passed'
    # A missing row: the inventory is not covered.
    missing=classify_failure(**base,retention_drops=rows[:1])
    assert missing['state']=='retention_not_measured'
    assert missing['state']!='passed'
    assert 'missing_retention_record' in missing['reasons']
    # A duplicated row: one skill is measured twice and another not at all.
    duplicated=classify_failure(**base,retention_drops=(rows[0],rows[0],rows[1]))
    assert duplicated['state']=='retention_not_measured'
    assert duplicated['state']!='passed'
    assert 'duplicate_retention_record' in duplicated['reasons']
    # A row for a skill outside the inventory: the inventory is not what it claims.
    unexpected=classify_failure(**base,retention_drops=rows+(
        {'skill':'position2','before':.8,'after':.8,'established':True},))
    assert unexpected['state']=='retention_not_measured'
    assert 'unexpected_retention_record' in unexpected['reasons']
    # A row that does not state mastery cannot be used at all.
    unmarked=classify_failure(**base,retention_drops=(
        {'skill':'same','before':.99,'after':.99},
        {'skill':'combine','before':1.0,'after':1.0,'established':True}))
    assert unmarked['state']=='retention_not_measured'
    assert 'invalid_retention_record' in unmarked['reasons']
    # A historical, never-accepted skill cannot be smuggled into the records.
    smuggled=classify_failure(**base,retention_drops=(
        {'skill':'same','before':.99,'after':.99,'established':True},
        {'skill':'combine','before':1.0,'after':1.0,'established':True},
        {'skill':'position2','before':.8,'after':.7,'established':True}),
        historical_skills=['position2'])
    assert smuggled['state']=='retention_not_measured'
    assert 'unexpected_retention_record' in smuggled['reasons']


def test_failure_diagnosis_separates_never_mastered_history_from_the_inventory():
    """Issue #77: a never-mastered skill is reported, never counted as forgotten."""
    from mentra.evaluation.diagnosis import classify_failure
    good={'accuracy':1.0,'qualifies':True,'failing_metrics':{}}
    verdict=classify_failure(training_worked=True,taught=good,held_out=good,
                              accepted_skills=['same'],
                              retention_drops=({'skill':'same','before':.99,'after':.99,
                                                'established':True},),
                              historical_skills=[{'skill':'position2',
                                                  'established_at_lineage_root':False}])
    assert verdict['state']=='passed'
    assert verdict['regressed_skills']==[]
    assert verdict['historical_skills'][0]['skill']=='position2'
    assert verdict['accepted_skill_inventory']['skills']==['same']


