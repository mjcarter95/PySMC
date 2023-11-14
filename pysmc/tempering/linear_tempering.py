class LinearTempering():
    def calculate_phi(self, args):
        """
        Description
        -----------
        Calculate the new temperature through a linear schedule

        Parameters
        ----------
        args: Arguments required for this tempering scheme
              (k, K)

        Returns
        -------
        lambda: value of the linear schedule at iteration K
        """

        k, K = args

        if k == 0:
            return 1 / K

        increment = (1 - 1 / K) / (K - 1)

        return 1 / K + increment * k
