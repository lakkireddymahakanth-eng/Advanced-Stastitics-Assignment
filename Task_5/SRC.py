import numpy as np
import matplotlib.pyplot as plt
import os
import webbrowser

# ==================================================
# TASK 5 – REGULARIZED REGRESSION
# ==================================================
print("\n" + "="*60)
print("TASK 5 – REGULARIZED REGRESSION")
print("="*60)

# --------------------------------------------------
# GIVEN PARAMETERS (DISPLAYED FIRST)
# --------------------------------------------------
xi15 = 0   # polynomial degree selector
degree = 12 if xi15 == 0 else 10

xi16 = np.array([
    (3, 3772672.48), (-12, 87887229648078.92), (-2, 66542.94),
    (-13, 219747038977043.2), (-1, 44.83), (12, 73671438407410.88),
    (-5, 2721915668.39), (16, 2347542697507089),
    (7, 109383799668.78), (20, 34384647254329796),
    (18, 9939033314810632), (8, 553933748285.73),
    (14, 494441270400012.25), (-7, 137171350649.92),
    (4, 131363388.82), (10, 8605972095057.61),
    (-15, 1264307564253433), (1, -13.55),
    (2, 26630.56), (0, 0), (-6, 22274504322.49),
    (-3, 6732863.35), (-17, 5434043134735949),
    (19, 19670719303051876), (15, 1105582765494020.4),
    (11, 26033703779565.56)
])

lambda_ridge = 1e-6   # ridge penalty

print("\nGIVEN PARAMETERS")
print("----------------")
print(f"ξ₁₅ (model type)     = {xi15}")
print(f"Polynomial degree    = {degree}")
print(f"Number of data points= {len(xi16)}")
print(f"Ridge penalty λ      = {lambda_ridge}")

# --------------------------------------------------
# PREPARE DATA
# --------------------------------------------------
x = xi16[:, 0]
y = xi16[:, 1]

# Design matrix (Vandermonde)
X = np.vander(x, degree + 1, increasing=True)

# --------------------------------------------------
# ORDINARY LEAST SQUARES (OLS)
# --------------------------------------------------
beta_ols = np.linalg.inv(X.T @ X) @ X.T @ y

# --------------------------------------------------
# RIDGE REGRESSION
# --------------------------------------------------
beta_ridge = np.linalg.inv(
    X.T @ X + lambda_ridge * np.eye(X.shape[1])
) @ X.T @ y

print("\nOLS coefficients:")
print(beta_ols)

print("\nRidge coefficients:")
print(beta_ridge)

# --------------------------------------------------
# CREATE FOLDER
# --------------------------------------------------
TASK_DIR = "Task_5"
os.makedirs(TASK_DIR, exist_ok=True)

# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------
x_plot = np.linspace(min(x), max(x), 1000)

X_plot = np.vander(x_plot, degree + 1, increasing=True)
y_ols_plot = X_plot @ beta_ols
y_ridge_plot = X_plot @ beta_ridge

plt.figure(figsize=(11, 7))
plt.scatter(x, y, color="black", label="Data points", zorder=5)
plt.plot(x_plot, y_ols_plot, color="red", linewidth=2,
         label="OLS fit")
plt.plot(x_plot, y_ridge_plot, color="blue", linewidth=2,
         label="Ridge fit")

plt.xlabel("x")
plt.ylabel("y")
plt.title("Task 5 – Polynomial Regression (Degree 12)")
plt.legend()
plt.grid(True, alpha=0.3)

plot_path = os.path.join(TASK_DIR, "fitted_curves.png")
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close()

# --------------------------------------------------
# HTML REPORT
# --------------------------------------------------
html_path = os.path.join(TASK_DIR, "results_task5.html")

with open(html_path, "w", encoding="utf-8") as f:
    f.write(f"""
<!DOCTYPE html>
<html>
<head>
<title>Task 5 Results – Advanced Statistics</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 40px; background: #f9f9f9; }}
h1, h2 {{ color: #2c3e50; }}
img {{ max-width: 100%; border: 1px solid #ccc; margin-top: 20px; }}
ul {{ line-height: 1.6; }}
</style>
</head>
<body>

<h1>Task 5: Regularized Regression</h1>
<p><strong>Mahakanth Sai Reddy Lakkireddy</strong> | Matriculation: 10249685</p>

<h2>Given Parameters</h2>
<ul>
<li>ξ₁₅ = {xi15} → polynomial degree {degree}</li>
<li>Number of data points = {len(x)}</li>
<li>Ridge penalty λ = {lambda_ridge}</li>
</ul>

<h2>Methodology</h2>
<p>
The model is a polynomial regression of degree {degree}.
Ordinary Least Squares (OLS) minimizes the squared residuals.
Ridge regression adds an ℓ²-penalty λ‖β‖² to stabilize the solution.
</p>

<h2>Qualities of the Solutions</h2>
<ul>
<li><strong>OLS:</strong> Exact fit but highly sensitive to numerical instability</li>
<li><strong>Ridge:</strong> Slight bias but significantly reduced variance</li>
</ul>

<h2>Visualization</h2>
<img src="fitted_curves.png">

<h2>Tool Justification</h2>
<p>
Linear algebra computations were performed using <strong>NumPy</strong>,
a standard and reliable scientific computing library.
</p>

</body>
</html>
""")

# --------------------------------------------------
# OPEN REPORT
# --------------------------------------------------
webbrowser.open("file://" + os.path.abspath(html_path))

print("\nSUCCESS!")
print("Task 5 files created:")
print(f"- {html_path}")
print(f"- {plot_path}")
