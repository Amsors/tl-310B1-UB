"""Choose independent UB tiles once per decoder and distinct prefill tail length."""

from tilelang.engine.ascend_ub import select_ub_tile


class DecoderTiling:
    def __init__(self, budget: int):
        self.budget = budget
        self.plans = {}
        self._compiled = {}

    def choose(self, factory, args: tuple, candidates):
        """The last factory argument is the tuning parameter, never a tensor extent."""
        key = (factory, args)
        if key not in self.plans:
            plan = select_ub_tile(factory, ((*args, n) for n in candidates), budget=self.budget)
            self._compiled[key] = plan.compile()
            self.plans[key] = plan
        return self._compiled[key], self.plans[key].args[-1]

    def report(self):
        for (factory, _), plan in self.plans.items():
            yield (
                f"{factory.__name__}{plan.args} uses {plan.peak}/{plan.budget} UB bytes, "
                f"{len(plan.rejected)} rejected"
            )
