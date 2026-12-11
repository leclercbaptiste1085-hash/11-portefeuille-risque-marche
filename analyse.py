"""Portefeuille d'actions du CAC 40 : diversification, frontière efficiente, VaR et backtest.

Premier lancement : télécharge 10 ans de cours (Yahoo Finance) et les fige dans donnees/cours.csv.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ICI = Path(__file__).parent
DONNEES, SORTIES = ICI / "donnees", ICI / "sorties"
SORTIES.mkdir(exist_ok=True)
BLEU, VERT, GRIS, ROUGE = "#1F5A8C", "#2E8B57", "#9AA5B1", "firebrick"
plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

TITRES = {"AI.PA": "Air Liquide", "MC.PA": "LVMH", "TTE.PA": "TotalEnergies", "SAN.PA": "Sanofi",
          "BNP.PA": "BNP Paribas", "SU.PA": "Schneider", "AIR.PA": "Airbus", "OR.PA": "L'Oréal",
          "DG.PA": "Vinci", "CAP.PA": "Capgemini"}
INDICE, JOURS = "^FCHI", 252
NIVEAU = 0.99  # VaR à 99 %, comme en réglementation bancaire


def charger():
    f = DONNEES / "cours.csv"
    if not f.exists():
        import yfinance as yf
        DONNEES.mkdir(exist_ok=True)
        yf.download(list(TITRES) + [INDICE], start="2016-01-01", end="2026-12-01",
                    auto_adjust=True, progress=False)["Close"].to_csv(f)
    return pd.read_csv(f, index_col=0, parse_dates=True).ffill().dropna()


def min_variance(cov):
    """Portefeuille de variance minimale (formule fermée : w = Σ⁻¹1 / 1'Σ⁻¹1), ventes à découvert permises."""
    inv = np.linalg.inv(cov)
    w = inv @ np.ones(len(cov))
    return w / w.sum()


def var_historique(r, niveau=NIVEAU):
    return -np.quantile(r, 1 - niveau)


def var_normale(r, niveau=NIVEAU):
    z = {0.99: 2.326, 0.95: 1.645}[niveau]
    return -(r.mean() - z * r.std())


def es_historique(r, niveau=NIVEAU):
    """Expected Shortfall : perte moyenne au-delà de la VaR (mesure retenue par Bâle depuis la FRTB)."""
    return -r[r <= -var_historique(r, niveau)].mean()


def kupiec(n_exceptions, n_jours, p=1 - NIVEAU):
    """Test de Kupiec (1995) : le nombre d'exceptions est-il compatible avec 1 % ? Statistique LR ~ khi-deux(1)."""
    x, n = n_exceptions, n_jours
    phat = x / n
    if x == 0:
        return -2 * n * np.log(1 - p)
    lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p) - (n - x) * np.log(1 - phat) - x * np.log(phat))
    return lr


def max_drawdown(valeur):
    return (valeur / valeur.cummax() - 1).min()


if __name__ == "__main__":
    cours = charger()
    r = np.log(cours / cours.shift(1)).dropna()
    actions = r[list(TITRES)]
    mu, cov = actions.mean() * JOURS, actions.cov() * JOURS

    # 1. Corrélations
    corr = actions.corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="Blues", vmin=0, vmax=1)
    noms = [TITRES[t] for t in corr.columns]
    ax.set_xticks(range(10), noms, rotation=60, ha="right"); ax.set_yticks(range(10), noms)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if corr.iloc[i, j] > 0.6 else "black")
    ax.set_title("Corrélations des rendements journaliers, 2016-2026")
    fig.colorbar(im, shrink=0.7); fig.tight_layout(); fig.savefig(SORTIES / "1_correlations.png", dpi=300); plt.close(fig)

    # 2. Frontière efficiente par simulation de 20 000 portefeuilles sans vente à découvert
    rng = np.random.default_rng(42)
    W = rng.dirichlet(np.ones(10), 20_000)
    rend = W @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov.values, W))
    w_eq = np.ones(10) / 10
    w_mv = min_variance(cov.values)
    sharpe = rend / vol  # ponytail: taux sans risque pris à 0, quasi nul sur 2016-2021
    w_sharpe = W[sharpe.argmax()]
    pts = {"Équipondéré": w_eq, "Variance minimale": w_mv, "Meilleur Sharpe (simulé)": w_sharpe}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(vol, rend, c=sharpe, cmap="Blues", s=2)
    for (lib, w), c in zip(pts.items(), [GRIS, VERT, ROUGE]):
        ax.scatter(np.sqrt(w @ cov.values @ w), w @ mu.values, color=c, s=60, label=lib, edgecolor="black")
    for t in TITRES:
        ax.annotate(TITRES[t], (np.sqrt(cov.loc[t, t]), mu[t]), fontsize=7, color="dimgray")
        ax.scatter(np.sqrt(cov.loc[t, t]), mu[t], color="dimgray", s=10)
    ax.set(xlabel="Volatilité annuelle", ylabel="Rendement annuel (log)", title="Frontière efficiente : 20 000 portefeuilles simulés")
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, 0))
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(SORTIES / "2_frontiere.png", dpi=300); plt.close(fig)

    # 3. VaR du portefeuille équipondéré : historique vs normale, et backtest sur fenêtre glissante d'un an
    rp = actions @ w_eq
    var_glissante = rp.rolling(JOURS).quantile(1 - NIVEAU).shift(1) * -1  # VaR calculée la veille
    test = pd.DataFrame({"r": rp, "var": var_glissante}).dropna()
    exceptions = test["r"] < -test["var"]
    n_exc, n = int(exceptions.sum()), len(test)
    lr = kupiec(n_exc, n)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(test.index, test["r"] * 100, color=GRIS, lw=0.5, label="Rendement du jour")
    ax.plot(test.index, -test["var"] * 100, color=BLEU, lw=1.2, label="−VaR 99 % historique (1 an glissant)")
    ax.scatter(test.index[exceptions], test["r"][exceptions] * 100, color=ROUGE, s=8, label=f"{n_exc} exceptions")
    ax.set(ylabel="%", title=f"Backtest de la VaR : {n_exc} exceptions pour {n * (1 - NIVEAU):.0f} attendues")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); fig.tight_layout(); fig.savefig(SORTIES / "3_backtest_var.png", dpi=300); plt.close(fig)

    # 4. Valeur de 100 € investis et pertes maximales
    valeurs = pd.DataFrame({lib: np.exp((actions @ w).cumsum()) * 100 for lib, w in pts.items()})
    valeurs["CAC 40 (hors dividendes)"] = np.exp(r[INDICE].cumsum()) * 100
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for col, c in zip(valeurs, [GRIS, VERT, ROUGE, BLEU]):
        ax.plot(valeurs.index, valeurs[col], color=c, lw=1.2, label=f"{col} (perte max. {max_drawdown(valeurs[col]):.0%})")
    ax.set(ylabel="Valeur de 100 €", title="Valeur de 100 € investis en janvier 2016")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(SORTIES / "4_performance.png", dpi=300); plt.close(fig)

    # Contrôles
    assert abs(w_mv.sum() - 1) < 1e-12
    assert np.sqrt(w_mv @ cov.values @ w_mv) <= vol.min() + 1e-9, "la variance minimale doit battre toute simulation"
    assert es_historique(rp) >= var_historique(rp), "l'ES est toujours au-delà de la VaR"
    assert abs(kupiec(10, 1000)) < 1e-9, "10 exceptions sur 1000 jours = exactement 1 % : LR nulle"

    vol_moy = np.sqrt(np.diag(cov)).mean()
    print(f"Période {actions.index[0].date()} -> {actions.index[-1].date()}, {len(actions)} jours")
    print(f"Corrélation moyenne {corr.values[np.triu_indices(10, 1)].mean():.2f} ; volatilité moyenne d'un titre {vol_moy:.1%} ; "
          f"portefeuille équipondéré {np.sqrt(w_eq @ cov.values @ w_eq):.1%}")
    for lib, w in pts.items():
        print(f"{lib}: rendement {w @ mu.values:.1%}, volatilité {np.sqrt(w @ cov.values @ w):.1%}, "
              f"poids max {TITRES[list(TITRES)[w.argmax()]]} {w.max():.0%}, perte max {max_drawdown(valeurs[lib]):.0%}")
    print(f"VaR 99 % 1 jour équipondéré : historique {var_historique(rp):.2%}, normale {var_normale(rp):.2%}, ES {es_historique(rp):.2%}")
    print(f"Backtest : {n_exc} exceptions sur {n} jours ({n_exc/n:.2%}), Kupiec LR = {lr:.2f} (seuil 3,84 à 95 %)")
    print("Poids variance minimale :", {TITRES[t]: round(x, 3) for t, x in zip(TITRES, w_mv)})
