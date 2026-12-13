"""Scrambled antithetic Sobol integration and Supplementary Figure 3."""
import numpy as np
from scipy.special import ndtri, expit, softmax
from scipy.stats import chi2, qmc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from panels import DATA, save

NAMES = ["exp", "softplus", "bounded", "student", "mixture"]
SEEDS = range(31001, 31009)


def replicate(seed, frequencies):
    """Reuse a scramble across x and maps. Replicates, not points, determine the SE."""
    u = qmc.Sobol(d=5, scramble=True, seed=seed).random_base2(14)
    z = ndtri(u[:, :4])
    z = np.vstack([z, -z])
    scales = [np.sqrt(5/chi2.ppf(u[:, 4], 7)), np.where(u[:, 4]<.5, .5, np.sqrt(1.75))]
    result = []
    for x in frequencies:
        terms = []
        for count in (1, 2):
            c = np.arange(3) < count
            loading = np.where(c, .2, 1.) * np.sqrt(x)
            noise = .1*(z[:, :1]*loading + z[:, 1:]*np.sqrt(1-loading**2))
            mean = .01*(x-.04*c)
            y = mean + noise
            shares = [softmax(y, axis=1)]
            for weights in (np.logaddexp(0, 2*np.log(2)*y), expit(2*y)):
                shares.append(weights/weights.sum(axis=1,keepdims=True))
            for scale in scales:
                shares.append(softmax(mean + noise*np.tile(scale,2)[:,None], axis=1))
            terms.append(np.array([w[:, :count].sum(axis=1).mean() for w in shares])-count/3)
        result.append(450*((1-x)*terms[0]+x*terms[1]))
    return np.array(result)


def main():
    DATA.mkdir(exist_ok=True)
    x = np.linspace(.02,.98,49)
    draws = np.array([replicate(seed,x) for seed in SEEDS])
    save("sobol_replicates", "seed,x,"+",".join(NAMES),
         np.repeat(list(SEEDS),len(x)),np.tile(x,len(SEEDS)),*draws.reshape(-1,5).T)
    means = draws.mean(axis=0)
    se = draws.std(axis=0,ddof=1)/np.sqrt(len(draws))
    save("mapping_noise",",".join(["x"]+NAMES+[n+"_se" for n in NAMES]),x,*means.T,*se.T)
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.linewidth":.7})
    fig, axes = plt.subplots(1,2,figsize=(7.05,2.55),layout="constrained",sharey=True)
    for ax, ids, labels, panel in zip(axes,[(0,1,2),(0,3,4)],
            [["Exponential","Softplus","Bounded"],["Gaussian","Student t (7 df)","Scale mixture"]],"ab"):
        for i, label, col, style in zip(ids,labels,["#0072B2","#D55E00","#009E73"],["-","--","-."]):
            y, band = means[:,i], 1.96*se[:,i]
            ax.fill_between(x,y-band,y+band,color=col,alpha=.25,linewidth=0)
            ax.plot(x,y,style,color=col,lw=1.2,label=label)
        ax.plot(x,-.04+x*(.8-.64*x)/3,":",color="#232832",label="Weak limit",lw=1.2)
        ax.axhline(0,lw=.5,color=".7",zorder=0)
        ax.set(xlim=(0,1),xlabel="Cooperator frequency, $x$")
        ax.text(-.085,1.02,panel,weight="bold",transform=ax.transAxes,fontsize=10)
        ax.legend(frameon=False,loc="lower right",fontsize=7)
    axes[0].set_ylabel("Normalized gradient")
    fig.savefig(DATA/"Supplementary_Figure_3.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
