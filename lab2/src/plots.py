import matplotlib.pyplot as plt

from .data import LAB, VARIANT


def measurements(energy, signal, sigma):
    fig, ax = plt.subplots(layout="constrained")
    ax.errorbar(energy, signal, yerr=2 * sigma, fmt=".", color="0.5",
                capsize=2, label=r"Измерения $\pm 2\sigma_i$")
    ax.set(xlabel=VARIANT.x_label, ylabel=VARIANT.y_label)
    return fig, ax


def save(fig, filename):
    folder = LAB.parent / "lab2_report"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / filename, metadata={"CreationDate": None})
    plt.close(fig)


def profiles(results):
    fig, axes = plt.subplots(2, 1, sharex=True, layout="constrained")
    labels = [r"$\Phi$, каналы$^2$", r"$\Phi_w$, безразм."]
    for ax, (name, result), label in zip(axes, results.items(), labels):
        grid, values, index, _ = result
        ax.semilogy(grid, values, label=name + " МНК")
        ax.plot(grid[index], values[index], "o", label="Минимум")
        ax.set_ylabel(label)
        ax.legend()
    axes[-1].set_xlabel(r"Энергия насыщения $E_s$, МэВ")
    save(fig, "profiles.pdf")
