import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import os
import webbrowser

# ==================================================
# TASK 6 – BAYESIAN ESTIMATION
# ==================================================
print("\n" + "="*60)
print("TASK 6 – BAYESIAN ESTIMATION")
print("="*60)

# --------------------------------------------------
# GIVEN PARAMETERS (DISPLAYED FIRST)
# --------------------------------------------------
xi17 = 1                      # Normal likelihood
sigma = 4.0                   # ξ18 (known std deviation)
mu_0 = 12.0                   # ξ19 (prior mean)
tau2_0 = 25.0                 # ξ20 (prior variance)
data = np.array([14, 9, 11, 10, 15, 13])   # ξ21

n = len(data)
xbar = np.mean(data)

print("\nGIVEN PARAMETERS")
print("----------------")
print(f"ξ₁₇ (model type)      = {xi17} → Normal likelihood")
print(f"Known σ               = {sigma}")
print(f"Prior mean μ₀         = {mu_0}")
print(f"Prior variance τ₀²    = {tau2_0}")
print(f"Observed data         = {data.tolist()}")
print(f"Sample size n         = {n}")
print(f"Sample mean x̄        = {xbar:.4f}")

# --------------------------------------------------
# POSTERIOR DISTRIBUTION
# --------------------------------------------------
# Normal–Normal conjugate model
# Posterior variance:
tau2_n = 1 / (n / sigma**2 + 1 / tau2_0)

# Posterior mean:
mu_n = tau2_n * (n * xbar / sigma**2 + mu_0 / tau2_0)

print("\nPOSTERIOR RESULTS")
print("-----------------")
print(f"Posterior mean μₙ     = {mu_n:.6f}")
print(f"Posterior variance τₙ²= {tau2_n:.6f}")

# --------------------------------------------------
# CREATE FOLDER
# --------------------------------------------------
TASK_DIR = "Task_6"
os.makedirs(TASK_DIR, exist_ok=True)

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------
x = np.linspace(mu_0 - 4*sigma, mu_0 + 4*sigma, 1000)

prior_pdf = norm.pdf(x, mu_0, np.sqrt(tau2_0))
posterior_pdf = norm.pdf(x, mu_n, np.sqrt(tau2_n))
likelihood_pdf = norm.pdf(x, xbar, sigma / np.sqrt(n))

plt.figure(figsize=(10, 6))
plt.plot(x, prior_pdf, linestyle="--", linewidth=2, label="Prior")
plt.plot(x, likelihood_pdf, linestyle=":", linewidth=2, label="Likelihood")
plt.plot(x, posterior_pdf, linewidth=3, label="Posterior")

plt.xlabel("μ")
plt.ylabel("Density")
plt.title("Task 6 – Bayesian Update of Mean Parameter")
plt.legend()
plt.grid(True, alpha=0.3)

plot_path = os.path.join(TASK_DIR, "posterior_distribution.png")
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

# --------------------------------------------------
# HTML REPORT
# --------------------------------------------------
html_path = os.path.join(TASK_DIR, "results_task6.html")

with open(html_path, "w", encoding="utf-8") as f:
    f.write(f"""
<!DOCTYPE html>
<html>
<head>
<title>Task 6 Results – Advanced Statistics</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; background: #f9f9f9; }}
h1, h2 {{ color: #2c3e50; }}
img {{ max-width: 100%; border: 1px solid #ccc; margin-top: 20px; }}
ul {{ line-height: 1.6; }}
</style>
</head>
<body>

<h1>Task 6: Bayesian Estimation</h1>
<p><strong>Mahakanth Sai Reddy Lakkireddy</strong> | Matriculation: 10249685</p>

<h2>Given Parameters</h2>
<ul>
<li>ξ₁₇ = {xi17} (Normal likelihood)</li>
<li>σ = {sigma}</li>
<li>Prior mean μ₀ = {mu_0}</li>
<li>Prior variance τ₀² = {tau2_0}</li>
<li>Observed data = {data.tolist()}</li>
</ul>

<h2>Posterior Distribution</h2>
<p>
Using the conjugate Normal–Normal model, the posterior distribution of μ is:
</p>
<p><strong>μ | data ∼ Normal({mu_n:.4f}, {tau2_n:.4f})</strong></p>

<h2>Interpretation</h2>
<p>
The posterior mean is a weighted average of the prior mean and the sample mean.
The posterior variance is smaller than both the prior variance and the sampling
variance, reflecting reduced uncertainty after observing data.
</p>

<h2>Visualization</h2>
<img src="posterior_distribution.png">

<h2>Tool Justification</h2>
<p>
All probability density functions were computed using
<strong>scipy.stats.norm</strong>, a standard and reliable scientific library.
</p>

</body>
</html>
""")

# --------------------------------------------------
# OPEN REPORT
# --------------------------------------------------
webbrowser.open("file://" + os.path.abspath(html_path))

print("\nSUCCESS!")
print("Task 6 files created:")
print(f"- {html_path}")
print(f"- {plot_path}")
