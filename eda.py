"""
Exploratory Data Analysis for the Smart Lender loan dataset.
Generates count plots, distribution plots, and bar charts saved to
static/images/ for use in the Flask app's insights page.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
IMG_DIR = "static/images"

df = pd.read_csv("data/loan_data.csv")

# 1. Count plot - Loan Status distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Loan_Status", data=df, hue="Loan_Status", palette=["#c0392b", "#1e8449"], legend=False)
plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status (Y = Approved, N = Rejected)")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/loan_status_count.png", dpi=120)
plt.close()

# 2. Count plot - Gender vs Loan Status
plt.figure(figsize=(6, 4))
sns.countplot(x="Gender", hue="Loan_Status", data=df)
plt.title("Loan Status by Gender")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/gender_vs_status.png", dpi=120)
plt.close()

# 3. Count plot - Credit History vs Loan Status (key driver)
plt.figure(figsize=(6, 4))
sns.countplot(x="Credit_History", hue="Loan_Status", data=df)
plt.title("Loan Status by Credit History")
plt.xlabel("Credit History (1 = Good, 0 = Poor/None)")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/credit_history_vs_status.png", dpi=120)
plt.close()

# 4. Count plot - Property Area vs Loan Status
plt.figure(figsize=(6, 4))
sns.countplot(x="Property_Area", hue="Loan_Status", data=df)
plt.title("Loan Status by Property Area")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/property_area_vs_status.png", dpi=120)
plt.close()

# 5. Distribution plot - Applicant Income
plt.figure(figsize=(6, 4))
sns.histplot(df["ApplicantIncome"], kde=True, color="#2874a6")
plt.title("Applicant Income Distribution")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/applicant_income_dist.png", dpi=120)
plt.close()

# 6. Distribution plot - Loan Amount
plt.figure(figsize=(6, 4))
sns.histplot(df["LoanAmount"].dropna(), kde=True, color="#b9770e")
plt.title("Loan Amount Distribution")
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/loan_amount_dist.png", dpi=120)
plt.close()

# 7. Bar chart - Approval rate by Education
approval_by_edu = df.groupby("Education")["Loan_Status"].apply(lambda s: (s == "Y").mean())
plt.figure(figsize=(6, 4))
approval_by_edu.plot(kind="bar", color=["#2874a6", "#b9770e"])
plt.title("Approval Rate by Education")
plt.ylabel("Approval Rate")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/approval_rate_by_education.png", dpi=120)
plt.close()

# 8. Bar chart - Approval rate by Property Area
approval_by_area = df.groupby("Property_Area")["Loan_Status"].apply(lambda s: (s == "Y").mean())
plt.figure(figsize=(6, 4))
approval_by_area.plot(kind="bar", color=["#1e8449", "#c0392b", "#7d3c98"])
plt.title("Approval Rate by Property Area")
plt.ylabel("Approval Rate")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{IMG_DIR}/approval_rate_by_area.png", dpi=120)
plt.close()

print("EDA complete. Plots saved to", IMG_DIR)
