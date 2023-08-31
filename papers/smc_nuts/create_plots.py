import numpy as np
import matplotlib.pyplot as plt


def main():
    """
    Creates plot of estimated mean for the SMC-NUTS paper.
    Each subplot is a specific l-kernel:
        i) Asymptotically Optimal L Kernel with Adaptive Tempering and Accept/Reject
        ii) Forwards Proposal L Kernel with No Tempering or Accept/Reject
        iii) Gaussian Approximation to the Optimal L Kernel with No Tempering or Accept/Reject
    """

    ground_truth = [6.8217e-03, 9.5685e-01, -3.3612e-02, 1.6657e-01]

    asymptotic_mean_of_mean = np.genfromtxt("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc/papers/smc_nuts/output/benchmark-models/arma/256/50/ess/asymptotic/gaussian/gaussian/nuts/True/True/adaptive/False/False/csv/mean_of_mean.csv", delimiter=",")
    asymptotic_sd_of_mean = np.genfromtxt("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc/papers/smc_nuts/output/benchmark-models/arma/256/50/ess/asymptotic/gaussian/gaussian/nuts/True/True/adaptive/False/False/csv/mean_of_sd.csv", delimiter=",")
    fp_mean_of_mean = np.genfromtxt("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc/papers/smc_nuts/output/benchmark-models/arma/256/50/ess/forward/gaussian/gaussian/nuts/True/False/None/False/False/csv/mean_of_mean.csv", delimiter=",")
    fp_sd_of_mean = np.genfromtxt("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc/papers/smc_nuts/output/benchmark-models/arma/256/50/ess/forward/gaussian/gaussian/nuts/True/False/None/False/False/csv/mean_of_sd.csv", delimiter=",")
    gauss_mean_of_mean = np.genfromtxt("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc/papers/smc_nuts/output/benchmark-models/arma/256/50/ess/gauss/gaussian/gaussian/nuts/True/False/None/False/False/csv/mean_of_mean.csv", delimiter=",")
    gauss_sd_of_mean = np.genfromtxt("/mnt/43d3396d-0fde-4593-b19b-56bfdcb2a927/University/smcs/pysmc/papers/smc_nuts/output/benchmark-models/arma/256/50/ess/gauss/gaussian/gaussian/nuts/True/False/None/False/False/csv/mean_of_sd.csv", delimiter=",")

    fig, axs = plt.subplots(1, 3, figsize=(10, 5))
    for i in range(len(ground_truth)):
        axs[0].axhline(y=ground_truth[i], linestyle="--", color="g")
        axs[1].axhline(y=ground_truth[i], linestyle="--", color="g")
        axs[2].axhline(y=ground_truth[i], linestyle="--", color="g")
        # axs[0].plot(np.repeat(ground_truth[i], asymptotic_mean_of_mean.shape[0]), linestyle="--", color="g")
        # axs[1].plot(np.repeat(ground_truth[i], asymptotic_mean_of_mean.shape[0]), linestyle="--", color="g")
        # axs[2].plot(np.repeat(ground_truth[i], asymptotic_mean_of_mean.shape[0]), linestyle="--", color="g")
        axs[0].plot(asymptotic_mean_of_mean[:, i], "k", label="i")
        axs[0].fill_between(range(len(asymptotic_mean_of_mean)), asymptotic_mean_of_mean[:, i] - asymptotic_sd_of_mean[:, i], asymptotic_mean_of_mean[:, i] + asymptotic_sd_of_mean[:, i], alpha=0.2)
        axs[0].set_title("i")
        axs[1].plot(fp_mean_of_mean[:, i], "b", label="ii")
        axs[1].fill_between(range(len(asymptotic_mean_of_mean)), fp_mean_of_mean[:, i] - fp_sd_of_mean[:, i], fp_mean_of_mean[:, i] + fp_sd_of_mean[:, i], alpha=0.2)
        axs[1].set_title("ii")
        axs[2].plot(gauss_mean_of_mean[:, i], "r", label="iii")
        axs[2].fill_between(range(len(asymptotic_mean_of_mean)), gauss_mean_of_mean[:, i] - gauss_sd_of_mean[:, i], gauss_mean_of_mean[:, i] + gauss_sd_of_mean[:, i], alpha=0.2)
        axs[2].set_title("iii")
    for ax in axs.flat:
        ax.set(xlabel="Iteration", ylabel=r"E[$x$]")
    plt.tight_layout()
    plt.savefig("arma_mean.png")


if __name__ == "__main__":
    main()