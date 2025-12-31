import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gamma
import os
import webbrowser

print("Starting Task 3 analysis...")

# --------------------------------------------------
# Personal parameters
# --------------------------------------------------
xi9 = 1
T_sample = np.array([94, 33, 142, 1, 24])
n = len(T_sample)

# --------------------------------------------------
# Model definition (xi9 = 1)
# --------------------------------------------------
# S ~ Gamma(k=5, scale=theta)
# T = S1 + S2 ~ Gamma(k=10, scale=theta)

shape_T = 10

# --------------------------------------------------
# Maximum Likelihood Estimator for theta
# --------------------------------------------------
theta_hat = np.sum(T_sample) / (shape_T * n)

# Expectation of T
E_T = shape_T * theta_hat

print(f"MLE theta = {theta_hat:.6f}")
print(f"Expected total bandwidth E[T] = {E_T:.6f}")

# --------------------------------------------------
# Create folder
# --------------------------------------------------
os.makedirs("Task_3", exist_ok=True)

# --------------------------------------------------
# Plot Gamma density with estimated theta
# --------------------------------------------------
x = np.linspace(0, max(T_sample) * 1.4, 1000)
pdf = gamma.pdf(x, a=shape_T, scale=theta_hat)

plt.figure(figsize=(10, 6))
plt.plot(x, pdf, linewidth=3, label="Gamma PDF of T")
plt.axvline(E_T, color="red", linestyle="--", label=f"E[T] = {E_T:.2f}")
plt.scatter(T_sample, np.zeros_like(T_sample), color="black",
            zorder=5, label="Observed samples")

plt.xlabel("Bandwidth total to failure T (TB)")
plt.ylabel("Density")
plt.title("Gamma Distribution of Dual-Router Bandwidth to Failure")
plt.legend()
plt.grid(True, alpha=0.3)

plot_path = "Task_3/gamma_density.png"
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

# --------------------------------------------------
# HTML report
# --------------------------------------------------
html_path = "Task_3/results_task3.html"

with open(html_path, "w", encoding="utf-8") as f:
    f.write(f"""
<!DOCTYPE html>
<html>
<head>
<title>Task 3 Results – Advanced Statistics</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; background: #f9f9f9; }}
h1, h2 {{ color: #2c3e50; }}
img {{ max-width: 100%; border: 1px solid #ccc; margin-top: 20px; }}
ul {{ line-height: 1.6; }}
</style>
</head>
<body>

<h1>Task 3: Transformed Random Variables</h1>
<p><strong>Mahakanth Sai Reddy Lakkireddy</strong> | Matriculation: 10249685</p>

<h2>Model</h2>
<p>
Since ξ₉ = 1, the bandwidth total to first failure of a single router
follows a Gamma distribution with shape 5 and scale θ.
Two routers in sequence lead to:
</p>
<p><strong>T = S₁ + S₂ ∼ Gamma(shape = 10, scale = θ)</strong></p>

<h2>Sample Data</h2>
<p>T₁,…,Tₙ = {list(T_sample)}</p>

<h2>Maximum Likelihood Estimation</h2>
<ul>
<li>MLE of θ: <strong>{theta_hat:.6f}</strong></li>
<li>Expected total bandwidth E[T] = 10θ = <strong>{E_T:.6f}</strong></li>
</ul>

<h2>Estimated Density</h2>
<img src="gamma_density.png">

<h2>Tool Justification</h2>
<p>
The Gamma density and numerical computations were performed using
<strong>scipy.stats.gamma</strong>, a standard, peer-reviewed scientific
library. The MLE was derived analytically from the likelihood function.
</p>

</body>
</html>
""")

# --------------------------------------------------
# Open HTML report
# --------------------------------------------------
webbrowser.open("file://" + os.path.abspath(html_path))

print("SUCCESS! Task 3 files created in Task_3/")
