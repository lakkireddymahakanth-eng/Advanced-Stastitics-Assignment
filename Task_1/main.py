"""
task1_poisson_final.py
Standalone script for Task 1 - Poisson(λ = 74)
Generates 'results/task1_results.html' with embedded graph
Automatically opens it in the browser and includes a reopen link.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson
import io
import base64
import os
import webbrowser

print("Starting Task 1 analysis...")

lambda_param = 74
expectation = lambda_param
print(f"Expectation: {expectation}")

# Median
k_search = np.arange(lambda_param - 30, lambda_param + 30)
cdf = poisson.cdf(k_search, lambda_param)
median = int(k_search[cdf >= 0.5][0])
print(f"Median: {median}")

# Range P >= 0.005
sd = np.sqrt(lambda_param)
k_min = max(0, int(lambda_param - 7 * sd))
k_max = int(lambda_param + 7 * sd + 30)
k_all = np.arange(k_min, k_max + 1)
pmf_all = poisson.pmf(k_all, lambda_param)
mask = pmf_all >= 0.005
k_values = k_all[mask]
pmf_values = pmf_all[mask]

print(f"Range: k = {k_values.min()} to {k_values.max()} ({len(k_values)} points)")
print(f"Min probability: {pmf_values.min():.6f}")
print(f"P(k={k_values.min()-1}): {poisson.pmf(k_values.min()-1, lambda_param):.10f}")
print(f"P(k={k_values.max()+1}): {poisson.pmf(k_values.max()+1, lambda_param):.10f}")

# Plot
plt.figure(figsize=(13, 7))
plt.bar(k_values, pmf_values, width=0.9,
        color='skyblue', edgecolor='darkblue', alpha=0.85)
plt.axvline(expectation, color='red', linestyle='--',
            linewidth=2.5, label=f'Expectation = {expectation}')
plt.axvline(median, color='green', linestyle='--',
            linewidth=2.5, label=f'Median = {median}')
plt.title('Poisson Distribution: Meteorites Falling into Ocean (λ = 74)', fontsize=16)
plt.xlabel('Number of Meteorites (k)', fontsize=14)
plt.ylabel('Probability P(K = k)', fontsize=14)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

text = ("Y-axis: Probability (0 to ~0.046)\n"
        "X-axis: Integer k\n"
        "Only k with P ≥ 0.005 shown\n"
        "Tool: SciPy (exact formula)")
plt.text(0.02, 0.98, text, transform=plt.gca().transAxes,
         fontsize=11, verticalalignment='top',
         bbox=dict(boxstyle="round,pad=0.8",
                   facecolor="wheat", alpha=0.9))
plt.tight_layout()

# --------------------------------------------------
# CREATE RESULTS FOLDER
# --------------------------------------------------
os.makedirs("results", exist_ok=True)

# --------------------------------------------------
# SAVE IMAGE FILE (NEW – LIKE OTHER TASKS)
# --------------------------------------------------
image_path = os.path.join("results", "task1_poisson.png")
plt.savefig(image_path, dpi=300, bbox_inches='tight')

# --------------------------------------------------
# EMBED IMAGE INTO HTML (UNCHANGED)
# --------------------------------------------------
buf = io.BytesIO()
plt.savefig(buf, format='png', dpi=300, bbox_inches='tight')
buf.seek(0)
img_base64 = base64.b64encode(buf.read()).decode('utf-8')
plt.close()
print("Graph embedded successfully.")

# --------------------------------------------------
# GENERATE HTML
# --------------------------------------------------
html_filename = "task1_results.html"
filepath = os.path.abspath(os.path.join("results", html_filename))

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Task 1 Results - Poisson (λ = 74)</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f8f9fa; }}
        .container {{ max-width: 1100px; margin: auto; background: white; padding: 30px;
        border-radius: 12px; box-shadow: 0 6px 25px rgba(0,0,0,0.1); }}
        h1, h2 {{ color: #2c3e50; }}
        .stats {{ background: #e3f2fd; padding: 20px; border-radius: 10px; }}
        img {{ max-width: 100%; border: 3px solid #3498db; border-radius: 10px; }}
        pre {{ background: #f1f1f1; padding: 15px; border-radius: 8px; }}
        a.button {{ display: inline-block; margin-top: 20px; padding: 12px 24px;
        background: #3498db; color: white; text-decoration: none;
        border-radius: 8px; font-weight: bold; }}
        a.button:hover {{ background: #2980b9; }}
    </style>
</head>
<body>
<div class="container">
    <h1>Advanced Statistics - Task 1</h1>
    <p><strong>Mahakanth Sai Reddy Lakkireddy</strong> | Matriculation: 10249685</p>
    <p><strong>Parameter:</strong> ξ₁ = 1 → Poisson distribution with λ = 74</p>

    <h2>Numerical Results</h2>
    <div class="stats">
        <p><strong>Expectation:</strong> {expectation}</p>
        <p><strong>Median:</strong> {median}</p>
        <p><strong>Displayed range:</strong>
        k = {k_values.min()} to {k_values.max()} ({len(k_values)} values)</p>
        <p><strong>Lowest probability shown:</strong>
        {pmf_values.min():.6f} (≥ 0.005)</p>
    </div>

    <h2>Visualization</h2>
    <p>All k with P(K=k) ≥ 0.5% are shown.
    Red line = expectation, green line = median.</p>
    <img src="data:image/png;base64,{img_base64}" alt="Poisson Graph">

    <h2>Proof of Stopping Criterion</h2>
    <pre>
P(k = {k_values.min()-1}) = {poisson.pmf(k_values.min()-1, lambda_param):.10f} < 0.005
P(k = {k_values.max()+1}) = {poisson.pmf(k_values.max()+1, lambda_param):.10f} < 0.005

All {len(k_values)} displayed probabilities ≥ 0.005.
    </pre>

    <h2>Tool Justification</h2>
    <p>Uses <strong>scipy.stats.poisson</strong> implementing the exact formula:</p>
    <p style="background:#f0f0f0;padding:10px;border-radius:5px;">
    P(K = k) = e<sup>-λ</sup> × λ<sup>k</sup> / k!
    </p>
    <p>SciPy is trusted and mathematically accurate.</p>

    <hr style="margin: 40px 0;">
    <p style="text-align: center;">
        <a href="{html_filename}" class="button" target="_blank">
        Open / Refresh this report again</a>
    </p>
    <p style="text-align: center; color: #7f8c8d; font-size: 0.9em;">
        If the page doesn't load properly, click the button above or manually open:<br>
        results/{html_filename}
    </p>
</div>
</body>
</html>"""

with open(os.path.join("results", html_filename), "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"\nSUCCESS! Report created: {filepath}")
print(f"Image file created: {image_path}")

# --------------------------------------------------
# OPEN IN BROWSER
# --------------------------------------------------
try:
    webbrowser.open('file://' + filepath)
except:
    pass

print("\nTask 1 completed successfully.\n")
