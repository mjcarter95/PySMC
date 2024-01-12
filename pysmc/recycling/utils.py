import numpy as np

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


class ParetoDist:
    """ code is bsed on: Based on: https://github.com/avehtari/PSIS/blob/master/py/psis.py """

    def __init__(self, Reff=1.0, comm=None):
        self.Reff = Reff
        self.comm = comm

    def pareto_fit(self, log_w):
        if self.comm:
            log_w_all = self.comm.allgather(log_w)
            log_w_all = np.concatenate(log_w_all, axis=0)
            if self.comm.rank == 0:
                lw_out, kss = self._pareto_fit(log_w_all)
            else:
                lw_out = None
                kss = None
            lw_out_all = self.comm.allgather(lw_out)
            kss_all = self.comm.allgather(kss)
        else:
            lw_out, kss = self._pareto_fit(log_w)
            lw_out_all = [lw_out]
            kss_all = [kss]

        return lw_out_all[0], kss_all[0]

    def _pareto_fit(self, log_w, overwrite_lw=False):
        """            Pareto smoothed importance sampling (PSIS).

            Parameters
            ----------
            lw : ndarray
                Array of size n x m containing m sets of n log weights. It is also
                possible to provide one dimensional array of length n.

            Reff : scalar, optional
                relative MCMC efficiency ``N_eff / N``

            overwrite_lw : bool, optional
                If True, the input array `lw` is smoothed in-place, assuming the array
                is F-contiguous. By default, a new array is allocated.

            Returns
            -------
            lw_out : ndarray
                smoothed log weights
            kss : ndarray
                Pareto tail indices

            """
        if log_w.ndim == 2:
            n, m = log_w.shape
        elif log_w.ndim == 1:
            n = len(log_w)
            m = 1
        else:
            raise ValueError("Argument `lw` must be 1 or 2 dimensional.")
        if n <= 1:
            raise ValueError("More than one log-weight needed.")

        if overwrite_lw and log_w.flags.f_contiguous:
            # in-place operation
            lw_out = log_w
        else:
            # allocate new array for output
            lw_out = np.copy(log_w, order='F')

        # allocate output array for kss
        kss = np.empty(m)

        # precalculate constants
        cutoff_ind = - int(np.ceil(min(0.2 * n, 3 * np.sqrt(n / self.Reff)))) - 1
        cutoffmin = np.log(np.finfo(float).tiny)
        logn = np.log(n)
        k_min = 1 / 3

        # loop over sets of log weights
        for i, x in enumerate(lw_out.T if lw_out.ndim == 2 else lw_out[None, :]):
            # improve numerical accuracy
            x -= np.max(x)
            # sort the array
            x_sort_ind = np.argsort(x)
            # divide log weights into body and right tail
            xcutoff = max(
                x[x_sort_ind[cutoff_ind]],
                cutoffmin
            )
            expxcutoff = np.exp(xcutoff)
            tailinds, = np.where(x > xcutoff)
            x2 = x[tailinds]
            n2 = len(x2)
            if n2 <= 4:
                # not enough tail samples for gpdfitnew
                k = np.inf
            else:
                # order of tail samples
                x2si = np.argsort(x2)
                # fit generalized Pareto distribution to the right tail samples
                np.exp(x2, out=x2)
                x2 -= expxcutoff
                k, sigma = self.gpdfitnew(x2, sort=x2si)
            if k >= k_min and not np.isinf(k):
                # no smoothing if short tail or GPD fit failed
                # compute ordered statistic for the fit
                sti = np.arange(0.5, n2)
                sti /= n2
                qq = self.gpinv(sti, k, sigma)
                qq += expxcutoff
                np.log(qq, out=qq)
                # place the smoothed tail into the output array
                x[tailinds[x2si]] = qq
                # truncate smoothed values to the largest raw weight 0
                x[x > 0] = 0
            # renormalize weights
            x -= self.sumlogs(x)
            # store tail index k
            kss[i] = k

        # If the provided input array is one dimensional, return kss as scalar.
        if lw_out.ndim == 1:
            kss = kss[0]

        return lw_out, kss

    def gpdfitnew(self, x, sort=True, sort_in_place=False, return_quadrature=False):
        """Estimate the paramaters for the Generalized Pareto Distribution (GPD)

        Returns empirical Bayes estimate for the parameters of the two-parameter
        generalized Parato distribution given the data.

        Parameters
        ----------
        x : ndarray
            One dimensional data array

        sort : bool or ndarray, optional
            If known in advance, one can provide an array of indices that would
            sort the input array `x`. If the input array is already sorted, provide
            False. If True (default behaviour), the array is sorted internally.

        sort_in_place : bool, optional
            If `sort` is True and `sort_in_place` is True, the array is sorted
            in-place (False by default).

        return_quadrature : bool, optional
            If True, quadrature points and weight `ks` and `w` of the marginal posterior distribution of k are also calculated and returned. False by
            default.

        Returns
        -------
        k, sigma : float
            estimated parameter values

        ks, w : ndarray
            Quadrature points and weights of the marginal posterior distribution
            of `k`. Returned only if `return_quadrature` is True.

        Notes
        -----
        This function returns a negative of Zhang and Stephens's k, because it is
        more common parameterisation.

        """
        if x.ndim != 1 or len(x) <= 1:
            raise ValueError("Invalid input array.")

        # check if x should be sorted
        if sort is True:
            if sort_in_place:
                x.sort()
                xsorted = True
            else:
                sort = np.argsort(x)
                xsorted = False
        elif sort is False:
            xsorted = True
        else:
            xsorted = False

        n = len(x)
        PRIOR = 3
        m = 30 + int(np.sqrt(n))

        bs = np.arange(1, m + 1, dtype=float)
        bs -= 0.5
        np.divide(m, bs, out=bs)
        np.sqrt(bs, out=bs)
        np.subtract(1, bs, out=bs)
        if xsorted:
            bs /= PRIOR * x[int(n / 4 + 0.5) - 1]
            bs += 1 / x[-1]
        else:
            bs /= PRIOR * x[sort[int(n / 4 + 0.5) - 1]]
            bs += 1 / x[sort[-1]]

        ks = np.negative(bs)
        temp = ks[:, None] * x
        np.log1p(temp, out=temp)
        np.mean(temp, axis=1, out=ks)

        L = bs / ks
        np.negative(L, out=L)
        np.log(L, out=L)
        L -= ks
        L -= 1
        L *= n

        temp = L - L[:, None]
        np.exp(temp, out=temp)
        w = np.sum(temp, axis=1)
        np.divide(1, w, out=w)

        # remove negligible weights
        dii = w >= 10 * np.finfo(float).eps
        if not np.all(dii):
            w = w[dii]
            bs = bs[dii]
        # normalise w
        w /= w.sum()

        # posterior mean for b
        b = np.sum(bs * w)
        # Estimate for k, note that we return a negative of Zhang and
        # Stephens's k, because it is more common parameterisation.
        temp = (-b) * x
        np.log1p(temp, out=temp)
        k = np.mean(temp)
        if return_quadrature:
            np.negative(x, out=temp)
            temp = bs[:, None] * temp
            np.log1p(temp, out=temp)
            ks = np.mean(temp, axis=1)
        # estimate for sigma
        sigma = -k / b * n / (n - 0)
        # weakly informative prior for k
        a = 10
        k = k * n / (n + a) + a * 0.5 / (n + a)
        if return_quadrature:
            ks *= n / (n + a)
            ks += a * 0.5 / (n + a)

        if return_quadrature:
            return k, sigma, ks, w
        else:
            return k, sigma

    def gpinv(self, p, k, sigma):
        """Inverse Generalised Pareto distribution function."""
        x = np.empty(p.shape)
        x.fill(np.nan)
        if sigma <= 0:
            return x
        ok = (p > 0) & (p < 1)
        if np.all(ok):
            if np.abs(k) < np.finfo(float).eps:
                np.negative(p, out=x)
                np.log1p(x, out=x)
                np.negative(x, out=x)
            else:
                np.negative(p, out=x)
                np.log1p(x, out=x)
                x *= -k
                np.expm1(x, out=x)
                x /= k
            x *= sigma
        else:
            if np.abs(k) < np.finfo(float).eps:
                # x[ok] = - np.log1p(-p[ok])
                temp = p[ok]
                np.negative(temp, out=temp)
                np.log1p(temp, out=temp)
                np.negative(temp, out=temp)
                x[ok] = temp
            else:
                # x[ok] = np.expm1(-k * np.log1p(-p[ok])) / k
                temp = p[ok]
                np.negative(temp, out=temp)
                np.log1p(temp, out=temp)
                temp *= -k
                np.expm1(temp, out=temp)
                temp /= k
                x[ok] = temp
            x *= sigma
            x[p == 0] = 0
            if k >= 0:
                x[p == 1] = np.inf
            else:
                x[p == 1] = -sigma / k
        return x

    def sumlogs(self, x, axis=None, out=None):
        """Sum of vector where numbers are represented by their logarithms.

        Calculates ``np.log(np.sum(np.exp(x), axis=axis))`` in such a fashion that
        it works even when elements have large magnitude.

        """
        maxx = x.max(axis=axis, keepdims=True)
        xnorm = x - maxx
        np.exp(xnorm, out=xnorm)
        out = np.sum(xnorm, axis=axis, out=out)
        if isinstance(out, np.ndarray):
            np.log(out, out=out)
        else:
            out = np.log(out)
        out += np.squeeze(maxx)
        return out
