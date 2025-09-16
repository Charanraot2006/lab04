import pandas as pd
import numpy as np
from scipy import stats

# -----------------------------
# Load Data
# -----------------------------
t_test_data = pd.DataFrame({
    "Employee": range(1, 11),
    "Salary": [52000, 48000, 50500, 53500, 51000, 49500, 54000, 50000, 52500, 51500]
})

z_test_data = pd.DataFrame({
    "Employee": range(1, 31),
    "Salary": [
        51000, 52000, 49500, 50500, 50000, 51500, 49000, 52500, 53000, 50000,
        51000, 49500, 50500, 50000, 51500, 49000, 52500, 53000, 50000, 51000,
        52000, 49500, 50500, 50000, 51500, 49000, 52500, 53000, 50000, 51000
    ]
})

# -----------------------------
# T-TEST (Population std unknown)
# -----------------------------
mu = 50000
alpha = 0.05

sample_mean = np.mean(t_test_data["Salary"])
sample_std = np.std(t_test_data["Salary"], ddof=1)
n = len(t_test_data)

t_statistic, p_value_two_tailed = stats.ttest_1samp(t_test_data["Salary"], mu)

# One-tailed test (less than 50000)
p_value_one_tailed = p_value_two_tailed / \
    2 if t_statistic < 0 else 1 - (p_value_two_tailed / 2)

print("T-TEST RESULTS")
print(
    f"Sample Mean = {sample_mean:.2f}, Sample Std = {sample_std:.2f}, n = {n}")
print(f"T-statistic = {t_statistic:.4f}")
print(f"Two-tailed p-value = {p_value_two_tailed:.4f}")
print("Reject H0" if p_value_two_tailed < alpha else "Fail to reject H0")
print(f"One-tailed p-value (mean < 50000) = {p_value_one_tailed:.4f}")
print("Reject H0" if p_value_one_tailed < alpha else "Fail to reject H0")
print("-"*50)

# -----------------------------
# Z-TEST (Population std known)
# -----------------------------
sigma = 2500
n2 = len(z_test_data)
sample_mean2 = np.mean(z_test_data["Salary"])
z_statistic = (sample_mean2 - mu) / (sigma / np.sqrt(n2))

# Two-tailed p-value
p_value_two_tailed_z = 2 * (1 - stats.norm.cdf(abs(z_statistic)))

# One-tailed p-value (greater than 50000)
p_value_one_tailed_z = 1 - stats.norm.cdf(z_statistic)

print("Z-TEST RESULTS")
print(f"Sample Mean = {sample_mean2:.2f}, Known σ = {sigma}, n = {n2}")
print(f"Z-statistic = {z_statistic:.4f}")
print(f"Two-tailed p-value = {p_value_two_tailed_z:.4f}")
print("Reject H0" if p_value_two_tailed_z < alpha else "Fail to reject H0")
print(f"One-tailed p-value (mean > 50000) = {p_value_one_tailed_z:.4f}")
print("Reject H0" if p_value_one_tailed_z < alpha else "Fail to reject H0")
