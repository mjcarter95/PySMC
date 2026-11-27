import numpy as np
from scipy.stats import norm, t


class ChangePointSelection:
    """Select the iterations to recycle by dropping those before the constants change level.

    Early iterations of a fixed-target sampler are often far from the target, and their
    recycling constants (for example the ESS) sit at a different level from those of later
    iterations. Recycling them pulls the estimate towards the transient. This selection scans
    the constants c_0, c_1, ... in order and flags iteration k as a departure when c_k is
    outside the prediction interval of the n = k earlier constants::

        abs(c_k - mean) > q_n * max(sd, floor) * sqrt(1 + 1 / n)

    where mean and sd (with n - 1 degrees of freedom) are those of c_0..c_{k-1}, q_n is the
    Student-t quantile with n - 1 degrees of freedom at the two-sided level of ``z_threshold``
    standard normal deviations, and floor = relative_floor * abs(mean). The test doesn't depend on
    the scale of the constants; the t quantile keeps a short history from making noise look
    like a change; and the floor stops a run of identical constants from making every change
    a departure.
    The first run of ``patience`` consecutive departures marks a change point at its first
    iteration; that iteration and every later one are selected, and the earlier ones dropped.
    Within a run, each departure is measured against the mean and scale of the iterations
    before the run, so the new level doesn't inflate the scale it is compared with.
    Without a change point every iteration is selected. Only one change point is detected.

    Based on ``select_iteration_ess`` from #34 (Yifan Zhou), which compared a Gaussian density
    with an absolute threshold. That test depended on the scale of the constants: an ESS spread
    of more than about 40 made every iteration a departure.

    Args:
        z_threshold: Two-sided level of the departure test, in standard normal deviations
            (3: a 0.27% chance per iteration for Gaussian noise).
        patience: Number of consecutive departures that make a change point.
        min_history: Number of iterations used to estimate the level before any departure is
            counted.
        relative_floor: Floor on the standard deviation, relative to the running mean.
    """

    def __init__(self, z_threshold=3.0, patience=3, min_history=3, relative_floor=0.01):
        if patience < 1 or min_history < 2:
            raise ValueError("patience must be at least 1 and min_history at least 2.")
        self.z_threshold = z_threshold
        self.patience = patience
        self.min_history = min_history
        self.relative_floor = relative_floor
        self._tail = norm.sf(z_threshold)

    def change_point(self, constants):
        """First selected iteration: the change point, or 0 if there is none."""
        constants = np.asarray(constants, dtype=float)
        run, reference = 0, None
        for k in range(self.min_history, len(constants)):
            if not np.isfinite(constants[k]):
                run, reference = 0, None
                continue
            if run == 0:
                history = constants[:k][np.isfinite(constants[:k])]
                if len(history) < self.min_history:
                    continue
                n = len(history)
                mean = np.mean(history)
                sd = max(np.std(history, ddof=1), self.relative_floor * abs(mean))
                reference = mean, t.isf(self._tail, n - 1) * sd * np.sqrt(1 + 1 / n)
            mean, scale = reference
            distance = abs(constants[k] - mean)
            if (distance > scale) if scale > 0 else (distance > 0):
                run += 1
                if run == self.patience:
                    return k - self.patience + 1
            else:
                run, reference = 0, None
        return 0

    def __call__(self, constants):
        """Boolean mask over ``constants``: True for the iterations to recycle."""
        selected = np.zeros(len(constants), dtype=bool)
        selected[self.change_point(constants) :] = True
        return selected


def create_iteration_selection(iteration_selection):
    """Build the iteration selection named ``iteration_selection``: ``"all"`` (None) or
    ``"change_point"`` (:class:`ChangePointSelection` with its defaults)."""
    if iteration_selection == "all":
        return None
    if iteration_selection == "change_point":
        return ChangePointSelection()
    raise ValueError("Invalid iteration selection, available selections are: all, change_point.")
