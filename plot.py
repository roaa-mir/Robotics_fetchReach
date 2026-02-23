import pandas as pd
import matplotlib.pyplot as plt

# Load CSV
df = pd.read_csv("results/comparison.csv")

# 🔎 Print columns once (debug)
print("CSV Columns:", df.columns.tolist())

# If there's an unnamed index column, drop it
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# Rename columns to standard names (safe)
df.columns = ["Model", "Success Rate", "Mean Reward", "Std Reward"]

# ---------------------------
# Plot 1: Success Rate
# ---------------------------
plt.figure()
plt.bar(df["Model"], df["Success Rate"])
plt.ylim(0, 1.05)
plt.ylabel("Success Rate")
plt.title("Success Rate Comparison")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("results/success_rate.png", dpi=200)
plt.show()

# ---------------------------
# Plot 2: Mean Reward ± Std
# ---------------------------
plt.figure()
plt.bar(
    df["Model"],
    df["Mean Reward"],
    yerr=df["Std Reward"],
    capsize=5
)
plt.ylabel("Mean Reward (higher is better)")
plt.title("Mean Reward Comparison")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("results/mean_reward.png", dpi=200)
plt.show()
