import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import expon, cauchy, norm

np.random.seed(None)

M = np.random.randint(5000, 15000)
N = np.random.randint(50, 150)
lambda_param = 1.0

data_expon = expon.rvs(scale=1/lambda_param, size=(M, N))
means_expon = np.mean(data_expon, axis=1)

mu_expon = expon.mean(scale=1/lambda_param)
sigma_expon = expon.std(scale=1/lambda_param)
sigma_mean_expon = sigma_expon / np.sqrt(N)

x_expon = np.linspace(0, 10, 1000)
pdf_expon = expon.pdf(x_expon, scale=1/lambda_param)

x_norm = np.linspace(mu_expon - 4*sigma_mean_expon, mu_expon + 4*sigma_mean_expon, 1000)
pdf_norm = norm.pdf(x_norm, loc=mu_expon, scale=sigma_mean_expon)

data_cauchy = cauchy.rvs(loc=0, scale=1, size=(M, N))
means_cauchy = np.mean(data_cauchy, axis=1)

x_cauchy = np.linspace(-10, 10, 1000)
pdf_cauchy = cauchy.pdf(x_cauchy, loc=0, scale=1)

plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.hist(data_expon.flatten(), bins=50, density=True, alpha=0.6, color='blue', label='Dane symulacyjne')
plt.plot(x_expon, pdf_expon, 'r-', lw=2, label='Teoretyczne PDF')
plt.title(f'Rozkład zmiennych (Wykładniczy)\nM={M}, N={N}')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 2)
plt.hist(means_expon, bins=50, density=True, alpha=0.6, color='green', label='Średnie z prób')
plt.plot(x_norm, pdf_norm, 'k--', lw=2, label='Teoretyczne PDF')
plt.title('Rozkład średnich (CTG działa)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 3)
plt.hist(data_cauchy.flatten(), bins=100, range=(-10, 10), density=True, alpha=0.6, color='orange', label='Dane symulacyjne')
plt.plot(x_cauchy, pdf_cauchy, 'r-', lw=2, label='Teoretyczne PDF')
plt.title(f'Rozkład zmiennych (Cauchy)\nM={M}, N={N}')
plt.xlim(-10, 10)
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(2, 2, 4)
plt.hist(means_cauchy, bins=100, range=(-10, 10), density=True, alpha=0.6, color='purple', label='Średnie z prób')
plt.plot(x_cauchy, pdf_cauchy, 'r--', lw=2, label='Teoretyczne PDF')
plt.title('Rozkład średnich (CTG nie działa)')
plt.xlim(-10, 10)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()