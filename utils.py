import numpy as np
from matplotlib import pyplot as plt


def plot_da_results(xp, xx, yy, tseq, obs_inds, state_names, param_names,
                    param_transform=None, param_true=None, show_forecast=False):
    """Plot the results of an augmented-state DAPPER experiment.

    xp              : the experiment after xp.assimilate(...)
    xx, yy          : truth and observations from HMM_truth.simulate()
    tseq            : the Chronology (HMM.tseq)
    obs_inds        : indices of observed components, e.g. [1]
    state_names     : names of the physical states, e.g. ["S", "I"]
    param_names     : names of the parameters, e.g. ["beta"]
    param_transform : function from the estimated variable to the parameter
                      itself, e.g. np.exp if you estimate log(beta)
    param_true      : true parameter values (in physical units), for reference
    show_forecast   : also show forecast -> analysis jumps at each observation
    """
    if param_transform is None:
        param_transform = lambda v: v          # identity: no transform

    n_state = len(state_names)
    n_param = len(param_names)

    tt, tto, kko = tseq.tt, tseq.tto, tseq.kko
    mu_a, sp_a = xp.stats.mu.a, xp.stats.spread.a      # at observation times
    mu_f, sp_f = xp.stats.mu.f, xp.stats.spread.f
    truth_o = xx[kko]                                   # truth at observation times
    yy_arr = np.vstack(yy)                              # (num_obs_times, num_obs)

    def sawtooth(k):
        """Interleave forecast and analysis so the update jumps are visible."""
        t2 = np.repeat(tto, 2)
        m2 = np.column_stack([mu_f[:, k], mu_a[:, k]]).ravel()
        s2 = np.column_stack([sp_f[:, k], sp_a[:, k]]).ravel()
        return t2, m2, s2

    # ---------------- Figure 1: state trajectories ----------------
    fig1, axs = plt.subplots(n_state, 1, sharex=True,
                             figsize=(9, 2.6 * n_state), squeeze=False)
    for k, name in enumerate(state_names):
        ax = axs[k, 0]
        ax.plot(tt, xx[:, k], color="k", lw=1.5, label="truth")
        if show_forecast:
            t2, m2, s2 = sawtooth(k)
        else:
            t2, m2, s2 = tto, mu_a[:, k], sp_a[:, k]
        ax.plot(t2, m2, color="C0", lw=1.2, label="EnKF mean")
        ax.fill_between(t2, m2 - 2 * s2, m2 + 2 * s2, color="C0", alpha=0.25,
                        lw=0, label="±2 spread")
        if k in obs_inds:
            j = list(obs_inds).index(k)
            ax.plot(tto, yy_arr[:, j], ".", color="C3", ms=4, label="observations")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    # One legend for the whole figure, collected from every panel
    handles = {}
    for ax in axs[:, 0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    axs[0, 0].legend(handles.values(), handles.keys(),
                     loc="upper right", fontsize=8, ncol=4)
    axs[-1, 0].set_xlabel("time")
    fig1.suptitle("State: truth vs assimilation")
    fig1.tight_layout()

    # ---------------- Figure 2: parameter estimates ----------------
    fig2, axs = plt.subplots(n_param, 1, sharex=True,
                             figsize=(9, max(3.5, 2.6 * n_param)), squeeze=False)
    for p, name in enumerate(param_names):
        k = n_state + p                              # index in the augmented state
        ax = axs[p, 0]
        if show_forecast:
            t2, m2, s2 = sawtooth(k)
        else:
            t2, m2, s2 = tto, mu_a[:, k], sp_a[:, k]
        # Transform the band edges, not the spread: correct for monotone transforms
        ax.plot(t2, param_transform(m2), color="C0", lw=1.2, label="estimate")
        ax.fill_between(t2, param_transform(m2 - 2 * s2), param_transform(m2 + 2 * s2),
                        color="C0", alpha=0.25, lw=0, label="±2 spread")
        if param_true is not None:
            ax.axhline(param_true[p], color="k", ls="--", lw=1.2, label="true value")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(loc="upper right", fontsize=8, ncol=3)
    axs[-1, 0].set_xlabel("time")
    fig2.suptitle("Parameter estimates")
    fig2.tight_layout()

    # ---------------- Figure 3: errors vs spread ----------------
    err = mu_a - truth_o                               # signed analysis error
    fig3, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 6))

    # (a) each component: |error| vs spread, log scale
    ax = axs[0]
    # Parameter errors here are in the filter's variable (e.g. log beta)
    names = list(state_names) + [f"{n} (filter var)" for n in param_names]
    for k, name in enumerate(names):
        ax.semilogy(tto, np.abs(err[:, k]), color=f"C{k}", lw=1, label=f"|error| {name}")
        ax.semilogy(tto, sp_a[:, k], color=f"C{k}", lw=1, ls="--", label=f"spread {name}")
    ax.set_ylabel("magnitude")
    ax.set_title("Per-component analysis error (solid) and spread (dashed)", fontsize=10)
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax.grid(alpha=0.3, which="both")

    # (b) physical states only: RMSE vs RMS spread
    rmse = np.sqrt(np.mean(err[:, :n_state] ** 2, axis=1))
    rms_spread = np.sqrt(np.mean(sp_a[:, :n_state] ** 2, axis=1))
    ax = axs[1]
    ax.plot(tto, rmse, color="C3", label="RMSE (states)")
    ax.plot(tto, rms_spread, color="C0", ls="--", label="RMS spread (states)")
    ax.set_ylabel("RMS")
    ax.set_xlabel("time")
    ax.set_title(f"State RMSE vs spread  (time-mean RMSE = {rmse.mean():.3g}, "
                 f"spread = {rms_spread.mean():.3g})", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig3.tight_layout()

    return fig1, fig2, fig3