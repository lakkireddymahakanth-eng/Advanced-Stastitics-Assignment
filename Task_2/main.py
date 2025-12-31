import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import root_scalar
import os
import webbrowser

print("Starting Task 2 analysis...")

# --------------------------------------------------
# Parameters (from assignment)
# --------------------------------------------------
xi4 = 1
xi5 = 0.56
xi6 = 9
xi7 = 0.43
xi8 = 9

# Normalize so S(0) = 1
weight_sum = xi5 + xi7

# --------------------------------------------------
# Survival function S(y)
# --------------------------------------------------
def S(y):
    if y < 0:
        return 1.0
    return (xi5 * np.exp(-xi6 * y**2) +
            xi7 * np.exp(-xi8 * y**8)) / weight_sum

# --------------------------------------------------
# Density f(y) = -S'(y)
# --------------------------------------------------
def f(y):
    if y <= 0:
        return 0.0
    term1 = xi5 * (2 * xi6 * y) * np.exp(-xi6 * y**2)
    term2 = xi7 * (8 * xi8 * y**7) * np.exp(-xi8 * y**8)
    return (term1 + term2) / weight_sum

# --------------------------------------------------
# Probability between 2 and 4 hours
# --------------------------------------------------
prob_2_4 = S(2) - S(4)

# --------------------------------------------------
# Mean and variance
# --------------------------------------------------
mean, _ = quad(S, 0, np.inf)
temp, _ = quad(lambda y: y * S(y), 0, np.inf)
E_Y2 = 2 * temp
variance = E_Y2 - mean**2

# --------------------------------------------------
# Quartiles
# --------------------------------------------------
def quantile(q):
    return root_scalar(lambda y: S(y) - (1 - q), bracket=[0, 5]).root

q1 = quantile(0.25)
median = quantile(0.50)
q3 = quantile(0.75)

# --------------------------------------------------
# Probability per minute (0–300 minutes)
# --------------------------------------------------
num_minutes = 301
prob_per_minute = np.zeros(num_minutes)

for m in range(num_minutes):
    prob_per_minute[m] = S(m / 60) - S((m + 1) / 60)

# --------------------------------------------------
# Create folder (ABSOLUTE SAFE)
# --------------------------------------------------
TASK_DIR = os.path.abspath("Task_2")
os.makedirs(TASK_DIR, exist_ok=True)

# --------------------------------------------------
# PDF plot (UNCHANGED CONTENT)
# --------------------------------------------------
y_vals = np.linspace(0, 1.5, 2000)
pdf_vals = np.vectorize(f)(y_vals)

plt.figure(figsize=(10, 6))
plt.plot(y_vals, pdf_vals, linewidth=3)
plt.axvline(mean, linestyle="--", label=f"Mean = {mean:.4f}")
plt.axvline(q1, linestyle="--", label=f"Q1 = {q1:.4f}")
plt.axvline(median, linestyle="--", label=f"Median = {median:.4f}")
plt.axvline(q3, linestyle="--", label=f"Q3 = {q3:.4f}")
plt.xlabel("Time (hours)")
plt.ylabel("Density")
plt.title("Waiting Time PDF")
plt.legend()
plt.grid(True)

pdf_path = os.path.join(TASK_DIR, "pdf_plot.png")
plt.savefig(pdf_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"PDF image created: {pdf_path}")

# --------------------------------------------------
# Histogram plot (UNCHANGED CONTENT)
# --------------------------------------------------
plt.figure(figsize=(12, 6))
plt.bar(np.arange(num_minutes), prob_per_minute, width=1.0)
plt.xlabel("Minute")
plt.ylabel("Probability")
plt.title("Probability of Hearing the Owl in Each Minute (0–300)")
plt.grid(True, axis="y")

hist_path = os.path.join(TASK_DIR, "minute_histogram.png")
plt.savefig(hist_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Histogram image created: {hist_path}")

# --------------------------------------------------
# HTML report (UNCHANGED CONTENT)
# --------------------------------------------------
html_path = os.path.join(TASK_DIR, "results_task2.html")

with open(html_path, "w", encoding="utf-8") as f:
    f.write(f"""
<!DOCTYPE html>
<html>
<head>
<title>Task 2 Results – Advanced Statistics</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; }}
h1, h2 {{ color: #2c3e50; }}
img {{ max-width: 100%; border: 1px solid #ccc; margin-top: 15px; }}
</style>
</head>
<body>

<h1>Task 2 – Basic Probabilities and Visualizations (2)</h1>
<p><strong>Mahakanth Sai Reddy Lakkireddy</strong> | Matriculation: 10249685</p>

<h2>Parameters</h2>
<p>ξ₄ = 1, ξ₅ = 0.56, ξ₆ = 9, ξ₇ = 0.43, ξ₈ = 9</p>

<h2>Numerical Results</h2>
<ul>
<li>P(2 ≤ Y ≤ 4) = {prob_2_4:.10f}</li>
<li>Mean = {mean:.6f}</li>
<li>Variance = {variance:.6f}</li>
<li>Q1 = {q1:.6f}, Median = {median:.6f}, Q3 = {q3:.6f}</li>
</ul>

<h2>Probability Density Function</h2>
<img src="pdf_plot.png">

<h2>Probability per Minute</h2>
<img src="minute_histogram.png">

<p><em>Computed using SciPy (trusted scientific library). Normalization ensures S(0) = 1.</em></p>

</body>
</html>
""")

# --------------------------------------------------
# Open HTML
# --------------------------------------------------
webbrowser.open("file://" + html_path)

print("\nSUCCESS! Task 2 files created correctly in:")
print(TASK_DIR)
