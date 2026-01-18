import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

np.random.seed(None)

def symulacja_wedrowki(N, M, p):
    losowania = np.random.rand(M, N)
    kroki = np.where(losowania < p, 1, -1)
    start = np.zeros((M, 1))
    trasy = np.cumsum(kroki, axis=1)
    trasy = np.hstack((start, trasy))
    return trasy

N = np.random.randint(800, 1200)
M = np.random.randint(800, 1200)
p_values = [0.4, 0.5, 0.8]

plt.figure(figsize=(16, 12))

for i, p in enumerate(p_values):
    trasy = symulacja_wedrowki(N, M, p)
    pozycje_koncowe = trasy[:, -1]
    
    srednia_koncowa = np.mean(pozycje_koncowe)
    odchylenie_std = np.std(pozycje_koncowe, ddof=1)
    blad_std_sredniej = odchylenie_std / np.sqrt(M)
    ci_margin = 1.96 * blad_std_sredniej 
    
    print(f"p = {p}")
    print(f"Mean: {srednia_koncowa:.4f}")
    print(f"95% CI: [{srednia_koncowa - ci_margin:.4f}, {srednia_koncowa + ci_margin:.4f}]")
    print("-" * 20)

    plt.subplot(3, 3, i + 1)
    for k in range(10):
        plt.plot(trasy[k, :], alpha=0.6, linewidth=1)
    plt.title(f'Trajektorie (p={p}, N={N})')
    plt.ylabel('Pozycja X')
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 3, i + 4)
    plt.hist(pozycje_koncowe, bins=30, density=True, alpha=0.7, color='orange', edgecolor='black')
    
    mu_teor = N * (2*p - 1)
    var_teor = N * 4 * p * (1 - p)
    sigma_teor = np.sqrt(var_teor)
    x = np.linspace(min(pozycje_koncowe), max(pozycje_koncowe), 100)
    plt.plot(x, stats.norm.pdf(x, mu_teor, sigma_teor), 'r--', linewidth=2)
    plt.title(f'Histogram końcowy (p={p})')
    plt.xlabel('$X_N$')
    plt.grid(True, alpha=0.3)

srednie = []
bledy = []
p_range = np.linspace(0.1, 0.9, 9)

for p in p_range:
    trasy = symulacja_wedrowki(N, M, p)
    koniec = trasy[:, -1]
    srednie.append(np.mean(koniec))
    bledy.append(1.96 * (np.std(koniec, ddof=1) / np.sqrt(M)))

plt.subplot(3, 1, 3)
plt.errorbar(p_range, srednie, yerr=bledy, fmt='-o', capsize=5, color='green', label='Symulacja')
plt.plot(p_range, [N*(2*p-1) for p in p_range], 'r--', alpha=0.5, label='Teoria: $N(2p-1)$')
plt.title(f'Średnia pozycja końcowa w zależności od p (z 95% CI)')
plt.xlabel('Prawdopodobieństwo ruchu w górę (p)')
plt.ylabel('Średnia pozycja $E[X_N]$')
plt.legend()
plt.grid(True)
plt.axhline(0, color='black', linestyle='--')

plt.tight_layout()
plt.show()