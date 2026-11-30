from src.data import load_data
from src.plots import measurements, save


def main():
    energy, signal, sigma = load_data()
    print(f"Число измерений: {energy.size}")
    print(f"E: {energy.min():g}–{energy.max():g} МэВ")
    print(f"σ: {sigma.min():.4f}–{sigma.max():.4f} канала")
    fig, ax = measurements(energy, signal, sigma)
    ax.legend()
    save(fig, "calibration.pdf")


if __name__ == "__main__":
    main()
