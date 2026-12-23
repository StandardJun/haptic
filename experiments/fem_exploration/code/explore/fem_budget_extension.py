"""Continue the frozen first40-contact path into unused cached candidates."""
from explore.fem_coverage_policy import FEMCoveragePolicy


class FEMBudgetExtensionPolicy(FEMCoveragePolicy):
    """Keep the original horizon40 decisions; continue its terminal policy after40.

    Passing the longer total horizon into the original selector could change its
    first40 decisions. Pinning that hint allows a paired budget comparison. The
    classifier is unchanged and its use after40 is exploratory extrapolation.
    """
    def select(self, smap, mesh, prior, remaining):
        return super().select(smap, mesh, prior, max(40 - smap.n_obs, 1))
