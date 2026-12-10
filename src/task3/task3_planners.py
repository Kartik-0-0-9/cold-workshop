""" lawnmower sweep and adjacent-squares myopic (Task 3).

The simulator, route helpers and evaluation are provided.  The functions in
this module are the planner gaps.

"""

from __future__ import annotations

from typing import Iterable

from .lake import Lake
from .routes import grid_path
from .datatypes import Plan


def lawnmower_plan(
    lake: Lake,
    budget: float,
    start: int | None = None,
) -> Plan:
    """Boustrophedon sweep, truncated to the budget and returned to the dock.

    The sweep walks back and forth across the rows (left-to-right on even
    rows, right-to-left on odd rows), visiting every cell, until the move
    budget would be exceeded, then returns to ``start``.  Every entered cell is
    measured; the dock is not.

    Hint
    ----
    Build the ordered list of cells with a serpentine loop over the rows, walk
    them one by one with ``grid_path``, and before accepting each cell check
    ``cost + path_moves + lake.route_travel([cell, start]) <= budget`` so the
    boat can still return.  Finally walk ``grid_path`` back to ``start`` and
    add its length to ``cost``.

    Returns
    -------
    Plan
        ``route`` is the full 4-connected walk from ``start`` back to ``start``;
        ``selected`` is every unique non-dock cell entered; ``cost`` is the
        number of moves; ``info`` is the mutual information of ``selected``
        against the rest of the lake; ``feasible`` is True when ``cost <= budget``.
    """
    raise NotImplementedError("Task 3a: implement lawnmower_plan (boustrophedon sweep)")


def myopic_plan(
    lake: Lake,
    budget: float,
    start: int,
    end: int,
    committed: Iterable[int] = frozenset(),
) -> Plan:
    """Adjacent-squares greedy walk under a move budget.

    Unlike the waypoint greedy, this planner is **local**: at every step it
    looks only at the four neighbouring cells of the current cell and moves to
    the one that adds the most mutual information.

    The route is a 4-connected walk from ``start`` to ``end``.  **Every cell
    the boat enters is measured**; the budget is the number of moves, with the
    return to ``end`` included.

    Algorithm:

    1. Start at ``start``: ``route = [start]``, ``cost = 0``.
    2. Compute the marginal MI gain of every unmeasured cell once with
       ``lake.gains_all(selected, conditioned_on=committed)`` and keep a
       ``{node: gain}`` map.
    3. Enumerate the four adjacent cells (up/down/left/right) of the current
       cell via ``lake.rc`` and ``lake.node``, skipping out-of-bounds cells.
    4. For each neighbour, skip it if it is the dock, committed, already
       selected, or has non-positive gain.  Also require that moving there
       still allows a return to ``end``:
       ``cost + 1 + lake.route_travel([neighbour, end]) <= budget``.
    5. Move one step to the neighbour with the **highest positive gain**:
       append it to ``route``, add it to ``selected``, ``cost += 1``, and set
       ``current = neighbour``.
    6. Repeat until no feasible positive-gain neighbour remains.
    7. Walk the shortest path from ``current`` back to ``end``
       (``grid_path``), appending it to ``route`` and measuring any new
       non-dock, uncommitted cells on that path; add its length to ``cost``.

    Returns
    -------
    Plan
        ``route`` is the full 4-connected walk from ``start`` to ``end``;
        ``selected`` is every unique non-dock cell entered, excluding
        ``committed``; ``cost`` is the number of moves; ``info`` is the residual
        information ``MI(committed U selected) - MI(committed)``; ``feasible``
        is True when ``cost <= budget``.
    """
    raise NotImplementedError("Task 3b: implement myopic_plan (adjacent-squares greedy)")
