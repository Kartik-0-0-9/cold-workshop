"""Student planner task: sequential multi-robot allocation (Task 5).

The simulator, route helpers, baselines and evaluation are provided.  The
function in this module is the planner gap and raises ``NotImplementedError``
until the student fills it in.

This is a self-contained copy of the provided module, bundled so the task
folder runs standalone with only numpy / scipy / matplotlib.
"""

from __future__ import annotations

from .lake import Lake
from .datatypes import FleetPlan


def sequential_allocation(
    lake: Lake,
    budget: float,
    k: int,
    start: int,
    allocation: str = "equal",
    budget_split: str | float = "half",
    depth: int = 4,
    leaf_size: int = 8,
) -> FleetPlan:
    """Sequential allocation for ``k`` robots (Algorithm 1).

    Every robot gets the same battery budget ``B`` **moves**.  Plan robot 1
    with budget ``B``, commit every cell its walk measured, then plan robot 2
    with budget ``B`` and the committed set, and so on.  The fleet total is
    ``k * B`` moves. 

    Use the single-robot GRG planner for each robot, with the ``committed``
    set of cells measured by the previous robots.
    
    Parameters
    ----------
    allocation:
        ``"equal"`` gives ``budget`` to every robot.  ``"geometric"``
        re-distributes the same fleet total ``k * budget`` with a geometric
        decay (an experiment knob for P2).
    budget_split, depth, leaf_size:
        Forwarded to the single-robot GRG planner.

    Returns
    -------
    FleetPlan
        ``plans`` has ``k`` entries; ``selected`` is the union; ``info`` is
        the combined information.  Each robot's ``Plan.info`` should be its
        *residual* information given the earlier robots.

    Hint
    ----
    Keep ``committed`` as a frozenset.  After each robot, add its selected
    cells.  For ``k == 1`` the result should match a single GRG plan with the
    same budget.
    """
    raise NotImplementedError("Task 5: implement sequential_allocation")
