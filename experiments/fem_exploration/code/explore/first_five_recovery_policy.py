"""Preserve two exploratory contacts, briefly refine, then resume global search."""
from explore.first_five_policy import FirstFiveStraddlePolicy
from explore.policies import BudgetStraddlePolicy


class RecoveringFirstFivePolicy(FirstFiveStraddlePolicy):
    def __init__(self, pr_after_focus=True, **kwargs):
        if not isinstance(pr_after_focus, bool):
            raise ValueError("pr_after_focus must be boolean")
        super().__init__(**kwargs)
        self.pr_after_focus = pr_after_focus

    def select(self, smap, mesh, prior, budget_left):
        if self.pr_after_focus and smap.n_obs >= self.focus_until:
            # Keep the accumulated map. Only acquisition returns to PR #7.
            v = BudgetStraddlePolicy.select(self, smap, mesh, prior, budget_left)
            self.last_diagnostics = {"phase": "global_pr_recovery", "kappa": self.kappa(budget_left)}
            return v
        return super().select(smap, mesh, prior, budget_left)
