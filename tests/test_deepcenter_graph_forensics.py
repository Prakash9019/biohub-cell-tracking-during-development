from validation.forensic_deepcenter_graph_failure import _degree_checks, _protected_oracle


def test_protected_oracle_keeps_correct_edge_and_replaces_conflict() -> None:
    baseline = {(1, 2), (3, 4)}
    gt_edges = [(10, 11), (12, 13)]
    preferred = {10: 1, 11: 2, 12: 3, 13: 5}
    candidates = {(1, 2), (3, 5)}
    selected, correct = _protected_oracle(baseline, gt_edges, preferred, candidates)
    assert correct == {(1, 2), (3, 5)}
    assert selected == {(1, 2), (3, 5)}


def test_degree_checks_reports_all_constraint_types() -> None:
    edges = {(1, 4), (2, 4), (1, 5), (1, 6), (7, 8)}
    frames = {1: 0, 2: 0, 4: 1, 5: 1, 6: 1, 7: 0, 8: 2}
    assert _degree_checks(edges, frames) == {
        "in_degree_violations": 1,
        "out_degree_violations": 1,
        "illegal_temporal_edges": 1,
    }
