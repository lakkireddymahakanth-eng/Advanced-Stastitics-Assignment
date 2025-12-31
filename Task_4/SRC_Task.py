import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import os
import webbrowser

# ==================================================
# TASK 4 – HYPOTHESIS TEST
# ==================================================
print("\n" + "="*60)
print("TASK 4 – HYPOTHESIS TEST (HAMMER WEIGHTS)")
print("="*60)

# --------------------------------------------------
# GIVEN PARAMETERS (DISPLAYED FIRST)
# --------------------------------------------------
xi11 = 848       # historical mean (g)
xi12 = 10.8      # historical standard deviation (g)
xi13 = 1         # question: lower weights
xi14 = np.array([
    870, 877, 810, 751, 859,
    858, 738, 815, 905, 886
])

alpha = 0.05

print("\nGIVEN PARAMETERS")
print("----------------")
print(f"ξ₁₁ (mean)           = {xi11} g")
print(f"ξ₁₂ (std deviation)  = {xi12} g")
print(f"ξ₁₃ (test type)      = {xi13} → lower weights")
print(f"ξ₁₄ (sample)         = {xi14.tolist()}")
print(f"Sample size n        = {len(xi14)}")
print(f"Significance level α = {alpha}")

# --------------------------------------------------
# MODEL ASSUMPTIONS
# --------------------------------------------------
# Hammer weights ~ Normal(μ, σ²)
# σ is known → one-sample Z-test

mu_0 = xi11
sigma = xi12
sample = xi14
n = len(sample)
xbar = np.mean(sample)

# --------------------------------------------------
# HYPOTHESES (ξ₁₃ = 1)
# --------------------------------------------------
# H0: μ = μ0
# H1: μ < μ0

# --------------------------------------------------
# TEST STATISTIC
# --------------------------------------------------
z_stat = (xbar - mu_0) / (sigma / np.sqrt(n))
critical_value = norm.ppf(alpha)
p_value = norm.cdf(z_stat)

reject_H0 = z_stat < critical_value

print("\nTEST RESULTS")
print("------------")
print(f"Sample mean x̄        = {xbar:.4f}")
print(f"Z statistic          = {z_stat:.4f}")
print(f"Critical value       = {critical_value:.4f}")
print(f"P-value              = {p_value:.6f}")
print("Decision             =", "REJECT H₀" if reject_H0 else "FAIL TO REJECT H₀")

# --------------------------------------------------
# CREATE FOLDER
# --------------------------------------------------
TASK_DIR = "Task_4"
os.makedirs(TASK_DIR, exist_ok=True)

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------
x = np.linspace(mu_0 - 4*sigma, mu_0 + 4*sigma, 1000)
sampling_pdf = norm.pdf(x, mu_0, sigma / np.sqrt(n))

plt.figure(figsize=(10, 6))
plt.plot(x, sampling_pdf, linewidth=3,
         label="Sampling distribution under H₀")
plt.axvline(mu_0, color="black", linestyle=":",
            label="μ₀ = 848")
plt.axvline(xbar, color="red", linestyle="--",
            label=f"Sample mean = {xbar:.2f}")

plt.fill_between(
    x, sampling_pdf,
    where=(x <= mu_0 + critical_value * sigma / np.sqrt(n)),
    color="red", alpha=0.3,
    label="Rejection region (α = 0.05)"
)

plt.xlabel("Mean hammer weight (g)")
plt.ylabel("Density")
plt.title("Task 4 – One-Sample Z-Test (Lower Tail)")
plt.legend()
plt.grid(True, alpha=0.3)

plot_path = os.path.join(TASK_DIR, "weight_distribution.png")
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

# --------------------------------------------------
# HTML REPORT
# --------------------------------------------------
html_path = os.path.join(TASK_DIR, "results_task4.html")

with open(html_path, "w", encoding="utf-8") as f:
    f.write(f"""
<!DOCTYPE html>
<html>
<head>
<title>Task 4 Results – Advanced Statistics</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; background: #f9f9f9; }}
h1, h2 {{ color: #2c3e50; }}
img {{ max-width: 100%; border: 1px solid #ccc; margin-top: 20px; }}
ul {{ line-height: 1.6; }}
</style>
</head>
<body>

<h1>Task 4: Hypothesis Test</h1>
<p><strong>Mahakanth Sai Reddy Lakkireddy</strong> | Matriculation: 10249685</p>

<h2>Given Parameters</h2>
<ul>
<li>ξ₁₁ = {xi11} g</li>
<li>ξ₁₂ = {xi12} g</li>
<li>ξ₁₃ = {xi13} (lower weights)</li>
<li>ξ₁₄ = {sample.tolist()}</li>
<li>α = {alpha}</li>
</ul>

<h2>Hypotheses</h2>
<ul>
<li>H₀: μ = {mu_0} g</li>
<li>H₁: μ &lt; {mu_0} g</li>
</ul>

<h2>Test Results</h2>
<ul>
<li>Sample mean = {xbar:.4f} g</li>
<li>Z statistic = {z_stat:.4f}</li>
<li>Critical value = {critical_value:.4f}</li>
<li>P-value = {p_value:.6f}</li>
</ul>

<h2>Decision</h2>
<p><strong>{"Reject H₀" if reject_H0 else "Fail to reject H₀"}</strong></p>

<h2>Conclusion</h2>
<p>
At the 5% significance level, there is
<strong>{"sufficient" if reject_H0 else "insufficient"}</strong>
evidence that the new production system produces
<strong>lower hammer weights</strong>.
</p>

<h2>Visualization</h2>
<img src="weight_distribution.png">

<h2>Tool Justification</h2>
<p>
The normal distribution and critical values were computed using
<strong>scipy.stats.norm</strong>, a trusted scientific computing library.
</p>

</body>
</html>
""")

# --------------------------------------------------
# OPEN REPORT
# --------------------------------------------------
webbrowser.open("file://" + os.path.abspath(html_path))

print("\nSUCCESS!")
print("Task 4 files created:")
print(f"- {html_path}")
print(f"- {plot_path}")
