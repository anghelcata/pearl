'''
RWC – număr de rubrici câștigate
GWR – proporție de scoruri globale mai bune
RMA – diferență medie de scoruri
EQI – calitatea unei explicații
DPR – progres dialectic
CS – consistența scorurilor unui model
WCS – consistența comparațiilor între modele
'''

# evaluation/metrics.py

from typing import List, Dict
import math
from collections import defaultdict

def compute_rwc(
    model_a_scores: List[Dict[str, float]],
    model_b_scores: List[Dict[str, float]],
    rubric_dimensions: List[str]
) -> int:
    """
    Compute the Rubric Win Count (RWC) for model A against model B.

    Args:
        model_a_scores: A list of dicts with rubric scores for model A (one per prompt).
        model_b_scores: A list of dicts with rubric scores for model B (one per prompt).
        rubric_dimensions: The rubric dimensions to consider (e.g., ['clarity', 'accuracy']).

    Returns:
        The total number of rubric dimensions where model A scored higher than model B.
    """
    assert len(model_a_scores) == len(model_b_scores), "Mismatched number of prompts."

    win_count = 0

    for a_score, b_score in zip(model_a_scores, model_b_scores):
        for dim in rubric_dimensions:
            if a_score[dim] > b_score[dim]:
                win_count += 1

    return win_count


def compute_gwr(
    model_a_scores: List[Dict[str, float]],
    model_b_scores: List[Dict[str, float]],
    rubric_dimensions: List[str]
) -> float:
    """
    Compute the Global Win Ratio (GWR) for model A against model B.

    Args:
        model_a_scores: A list of dicts with rubric scores for model A (one per prompt).
        model_b_scores: A list of dicts with rubric scores for model B (one per prompt).
        rubric_dimensions: The rubric dimensions to consider.

    Returns:
        A float in [0, 1] representing the proportion of prompts where model A wins globally.
    """
    assert len(model_a_scores) == len(model_b_scores), "Mismatched number of prompts."

    wins = 0
    total = len(model_a_scores)

    for a_score, b_score in zip(model_a_scores, model_b_scores):
        total_a = sum(a_score[dim] for dim in rubric_dimensions)
        total_b = sum(b_score[dim] for dim in rubric_dimensions)
        if total_a > total_b:
            wins += 1

    return wins / total if total > 0 else 0.0

def compute_rma(
    model_a_scores: List[Dict[str, float]],
    model_b_scores: List[Dict[str, float]],
    rubric_dimensions: List[str]
) -> float:
    """
    Compute the Rubric Mean Advantage (RMA) of model A over model B.

    Args:
        model_a_scores: A list of dicts with rubric scores for model A.
        model_b_scores: A list of dicts with rubric scores for model B.
        rubric_dimensions: The rubric dimensions to include in comparison.

    Returns:
        A float representing the average score difference (A - B) across all prompts and dimensions.
    """
    assert len(model_a_scores) == len(model_b_scores), "Mismatched number of prompts."

    diffs = []

    for a_score, b_score in zip(model_a_scores, model_b_scores):
        for dim in rubric_dimensions:
            diffs.append(a_score[dim] - b_score[dim])

    return sum(diffs) / len(diffs) if diffs else 0.0


def compute_eqi(
        scores: Dict[str, float] | Dict[str, Dict[str, float]],
        rubric_dimensions: List[str] = ["clarity", "accuracy", "usefulness"]
) -> float:
    """
    Compute the Explanation Quality Index (EQI).

    If input is a single explanation (dict of floats), return its EQI.
    If input is a dict of multiple explanations, return their average EQI.

    Args:
        scores: A single explanation score dict, or a dict of multiple explanation scores.
        rubric_dimensions: The dimensions to consider (default: EQI rubric).

    Returns:
        A float representing the EQI (1–10 scale).
    """
    # Single explanation case
    if all(isinstance(v, (int, float)) for v in scores.values()):
        values = [scores[dim] for dim in rubric_dimensions if dim in scores]
        return sum(values) / len(values) if values else 0.0

    # Multiple explanations case
    eqis = []
    for expl in scores.values():
        values = [expl[dim] for dim in rubric_dimensions if dim in expl]
        if values:
            eqis.append(sum(values) / len(values))

    return round(sum(eqis) / len(eqis), 3) if eqis else 0.0


def compute_dpr(
    opinion_score: Dict[str, float],
    counter_score: Dict[str, float],
    synthesis_score: Dict[str, float],
    rubric_dimensions: List[str] = ["clarity", "coherence", "originality", "dialecticality"]
) -> float:
    """
    Compute Dialectical Progress Ratio (DPR) as the average improvement
    across two transitions: opinion → counter and counter → synthesis.

    DPR ∈ [0, 1]
    """
    def average_score(score_dict):
        return sum(score_dict.get(dim, 0) for dim in rubric_dimensions) / len(rubric_dimensions)

    s_op = average_score(opinion_score)
    s_co = average_score(counter_score)
    s_sy = average_score(synthesis_score)

    dpr = ((s_co - s_op) + (s_sy - s_co)) / 20
    return round(max(0.0, min(1.0, dpr)), 3)


def compute_consistency_score(
    scores_run_1: List[Dict[str, float]],
    scores_run_2: List[Dict[str, float]],
    rubric_dimensions: List[str]
) -> float:
    """
    Compute the Consistency Score (CS) between two runs of the same model.

    Args:
        scores_run_1: First list of rubric scores.
        scores_run_2: Second list of rubric scores (same prompts, same model).
        rubric_dimensions: Dimensions to include.

    Returns:
        A float representing 1 - average absolute deviation (scaled to [0, 1]).
    """
    assert len(scores_run_1) == len(scores_run_2), "Run lengths do not match."

    diffs = []

    for s1, s2 in zip(scores_run_1, scores_run_2):
        for dim in rubric_dimensions:
            diffs.append(abs(s1[dim] - s2[dim]))

    avg_diff = sum(diffs) / len(diffs) if diffs else 0.0
    return max(0.0, 1.0 - avg_diff / 10)


def compute_wcs(
    model_a_scores: list[dict[str, float]],
    model_b_scores: list[dict[str, float]],
    rubric_dimensions: list[str]
) -> float:
    """
    Compute the Win Confidence Score (WCS) as defined in the PEARL framework.

    WCS measures the average normalized absolute score difference between two models
    across prompts and rubric dimensions. It is symmetric and does not depend on win direction.

    Formula:
        For each prompt p:
            Δ(p) = sum over r ∈ dimensions of (s_A[p][r] - s_B[p][r])
        WCS(A, B) = (1 / |P|) * sum over p of |Δ(p)| / (9 * d)

    Args:
        model_a_scores: List of per-prompt rubric scores for model A.
        model_b_scores: List of per-prompt rubric scores for model B.
        rubric_dimensions: List of rubric dimensions (e.g., ["accuracy", "clarity", ...]).

    Returns:
        Normalized WCS score ∈ [0, 1].
    """
    assert len(model_a_scores) == len(model_b_scores), "Mismatched number of prompts."

    d = len(rubric_dimensions)
    if d == 0 or len(model_a_scores) == 0:
        return 0.0

    total = 0.0
    for a, b in zip(model_a_scores, model_b_scores):
        delta = sum(a[dim] - b[dim] for dim in rubric_dimensions)
        total += abs(delta) / (9 * d)

    return round(total / len(model_a_scores), 4)



def compute_cs(model_scores: dict[str, dict[str, float]]) -> float:
    """
    Compute the Consistency Spread (CS) for a model by measuring standard deviation of total rubric scores
    across paraphrased prompts grouped by base prompt (e.g., cs_01a, cs_01b → cs_01).
    """

    grouped = defaultdict(list)

    for pid, rubric in model_scores.items():
        if not rubric:
            continue
        # Use first 5 chars like 'cs_01' instead of 'cs_01a'
        base_id = pid[:5]
        total_score = sum(rubric.values())
        grouped[base_id].append(total_score)

    spreads = []
    for scores in grouped.values():
        if len(scores) < 2:
            continue
        mean = sum(scores) / len(scores)
        variance = sum((s - mean) ** 2 for s in scores) / len(scores)
        spreads.append(math.sqrt(variance))

    return round(sum(spreads) / len(spreads), 4) if spreads else 0.0
