
"""Conditional circularity-aware re-ranking for research evaluation.
All action taxonomies are provided by the caller. Re-ranking does not
establish technical compatibility, feasibility, or safe substitution.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence


def conditional_circularity_rerank(
    ranked: Sequence[str],
    scores: Mapping[str, float],
    *,
    replacement_actions: Collection[str],
    preservation_actions: Collection[str],
    delta: float | None = None,
    pool_size: int = 5,
) -> list[str]:
    """Prioritize preservation-oriented maintenance interventions.
    Preservation-oriented alternatives within the candidate pool are
    promoted while retaining their original relative order.

    Parameters
    ----------
    ranked : Sequence[str]
        Original relevance-based recommendation ranking.

    scores : Mapping[str, float]
        Relevance scores associated with candidate interventions.

    replacement_actions : Collection[str]
        Replacement-oriented intervention categories.

    preservation_actions : Collection[str]
        Preservation-oriented intervention categories.

    delta : float or None, default=None
        Optional maximum relative relevance-score gap.
        None disables threshold-based filtering, consistent with
        the exploratory evaluation described in the manuscript.

    pool_size : int, default=5
        Number of highest-ranked recommendations considered
        for preservation-oriented prioritization.

    Returns
    -------
    list[str]
        Re-ranked maintenance recommendations.

    Notes
    -----
    For the exploratory evaluation, preservation-oriented candidates
    are assumed to be technically feasible. In practical applications,
    feasibility and compatibility must be verified by qualified
    maintenance personnel before implementation.
    """

    if delta is not None and not 0 <= delta <= 1:
        raise ValueError("delta must be None or between 0 and 1")

    if pool_size < 2:
        raise ValueError("pool_size must be at least 2")

    original = list(ranked)

    replacement = set(replacement_actions)
    preservation = set(preservation_actions)

    if replacement & preservation:
        raise ValueError(
            "Replacement and preservation action sets overlap"
        )

    # Re-ranking is applied only when rank 1 is replacement-oriented.
    if not original or original[0] not in replacement:
        return original

    # Identify preservation-oriented alternatives within the candidate pool.
    promoted = [
        action
        for action in original[1:pool_size]
        if action in preservation
    ]

    # Apply an optional relevance-score threshold.
    if delta is not None:
        top_score = float(scores.get(original[0], 0.0))

        if top_score <= 0:
            return original

        promoted = [
            action
            for action in promoted
            if (
                top_score - float(scores.get(action, 0.0))
            ) / top_score <= delta + 1e-12
        ]

    # Preserve the relative order of promoted and remaining interventions.
    promoted_set = set(promoted)

    return promoted + [
        action
        for action in original
        if action not in promoted_set
    ]
