"""
Reliability analysis of the False Belief task.

Computes:
1. Item-level accuracy and floor/ceiling checks
2. Cronbach's alpha (overall and per condition)
3. Average inter-item correlations
4. Inter-item correlation heatmaps
5. Item-total correlations (item diagnosticity)
6. Spearman-Brown projected alpha for equal item counts
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data/processed/fb_local")
RAW_PATH = os.path.join(os.path.dirname(__file__), "../../data/raw/fb.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "reliability_figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("Loading data...")

raw = pd.read_csv(RAW_PATH)
# Build passage -> item_id mapping using the passage text
passage_to_item = dict(zip(raw["passage"], raw["item_id"]))
passage_to_base_item = dict(zip(raw["passage"], raw["item"]))

csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "fb-*.csv")))
print(f"  Found {len(csv_files)} checkpoint files")

dfs = []
for f in csv_files:
    df = pd.read_csv(f)
    # Extract step from filename for Pythia files that have NaN step
    basename = os.path.basename(f)
    if "pythia" in basename and df["step"].isna().all():
        # e.g. fb-pythia-12b-step95000.csv or fb-pythia-12b-main.csv
        parts = basename.replace(".csv", "").split("-")
        step_part = parts[-1]
        if step_part == "main":
            df["step"] = 143000
        elif step_part.startswith("step"):
            df["step"] = int(step_part.replace("step", ""))
        else:
            df["step"] = -1
    dfs.append(df)
df_all = pd.concat(dfs, ignore_index=True)
print(f"  Total rows: {len(df_all):,}")

# Fill NaN stage for Pythia
df_all["stage"] = df_all["stage"].fillna("main")

# Create checkpoint identifier
df_all["checkpoint"] = (
    df_all["model_shorthand"].astype(str) + "__" +
    df_all["stage"].astype(str) + "__" +
    df_all["step"].astype(str)
)

# Score correctness
df_all["correct"] = np.where(
    df_all["condition"] == "False Belief",
    (df_all["log_odds"] > 0).astype(int),
    (df_all["log_odds"] <= 0).astype(int),
)

# Map item_id from raw data
df_all["item_id"] = df_all["passage"].map(passage_to_item)
df_all["base_item"] = df_all["passage"].map(passage_to_base_item)

n_checkpoints = df_all["checkpoint"].nunique()
n_items = df_all["item_id"].nunique()
print(f"  {n_checkpoints} checkpoints × {n_items} items")

# ---------------------------------------------------------------------------
# Helper: Cronbach's alpha
# ---------------------------------------------------------------------------
def cronbach_alpha(item_scores):
    """
    Compute Cronbach's alpha from a (subjects × items) matrix.
    """
    k = item_scores.shape[1]
    if k < 2:
        return np.nan
    item_vars = item_scores.var(axis=0, ddof=1)
    total_var = item_scores.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    alpha = (k / (k - 1)) * (1 - item_vars.sum() / total_var)
    return alpha


def mean_inter_item_corr(item_scores):
    """Average pairwise Pearson correlation between items."""
    corr = np.corrcoef(item_scores.T)
    # Upper triangle excluding diagonal
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    r_vals = corr[mask]
    r_vals = r_vals[~np.isnan(r_vals)]
    return r_vals.mean() if len(r_vals) > 0 else np.nan


def alpha_from_rbar(r_bar, k):
    """Compute Cronbach's alpha from mean inter-item correlation and item count.
    This is the Spearman-Brown projection: alpha_k = k*r / (1 + (k-1)*r)."""
    if r_bar <= 0 or np.isnan(r_bar):
        return np.nan
    return (k * r_bar) / (1 + (k - 1) * r_bar)


# ---------------------------------------------------------------------------
# 2. Build checkpoint × item matrix
# ---------------------------------------------------------------------------
print("\nBuilding checkpoint × item matrix...")

pivot = df_all.pivot_table(
    index="checkpoint", columns="item_id", values="correct", aggfunc="first"
)
print(f"  Matrix shape: {pivot.shape}")

# Also build condition-specific matrices
conditions = {
    "False Belief": df_all[df_all["condition"] == "False Belief"],
    "True Belief": df_all[df_all["condition"] == "True Belief"],
}
condition_pivots = {}
for cond, cdf in conditions.items():
    cp = cdf.pivot_table(
        index="checkpoint", columns="item_id", values="correct", aggfunc="first"
    )
    condition_pivots[cond] = cp

# Build sub-condition matrices
sub_conditions = {}
for cond in ["False Belief", "True Belief"]:
    for cue in ["Explicit", "Implicit"]:
        label = f"{cond} / {cue}"
        mask = (df_all["condition"] == cond) & (df_all["knowledge_cue"] == cue)
        sub_df = df_all[mask]
        sub_conditions[label] = sub_df.pivot_table(
            index="checkpoint", columns="item_id", values="correct", aggfunc="first"
        )

# ---------------------------------------------------------------------------
# 3. Item-level accuracy & floor/ceiling check
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ITEM-LEVEL ACCURACY")
print("=" * 70)

item_acc = pivot.mean(axis=0)
print(f"\nOverall accuracy across all items: {item_acc.mean():.3f}")
print(f"  SD of item accuracies: {item_acc.std():.3f}")
print(f"  Min item accuracy: {item_acc.min():.3f}")
print(f"  Max item accuracy: {item_acc.max():.3f}")
print(f"  Items below 0.20 (floor): {(item_acc < 0.20).sum()}")
print(f"  Items above 0.80 (ceiling): {(item_acc > 0.80).sum()}")
print(f"  Items between 0.40-0.60 (near chance): {((item_acc >= 0.40) & (item_acc <= 0.60)).sum()}")

# Per condition
for cond, cp in condition_pivots.items():
    acc = cp.mean(axis=0)
    print(f"\n  {cond}:")
    print(f"    Mean accuracy: {acc.mean():.3f} (SD={acc.std():.3f})")
    print(f"    Range: [{acc.min():.3f}, {acc.max():.3f}]")
    print(f"    Items below 0.20: {(acc < 0.20).sum()}")
    print(f"    Items above 0.80: {(acc > 0.80).sum()}")
    print(f"    Items near chance [0.40, 0.60]: {((acc >= 0.40) & (acc <= 0.60)).sum()}")

# Figure: item accuracy distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].hist(item_acc, bins=20, edgecolor="black", alpha=0.7)
axes[0].axvline(0.5, color="red", linestyle="--", label="Chance")
axes[0].set_xlabel("Item accuracy (across all checkpoints)")
axes[0].set_ylabel("Count")
axes[0].set_title("All items (N=192)")
axes[0].legend()

for i, (cond, cp) in enumerate(condition_pivots.items()):
    acc = cp.mean(axis=0)
    axes[i + 1].hist(acc, bins=15, edgecolor="black", alpha=0.7)
    axes[i + 1].axvline(0.5, color="red", linestyle="--", label="Chance")
    axes[i + 1].set_xlabel("Item accuracy")
    axes[i + 1].set_title(f"{cond} (N={len(acc)})")
    axes[i + 1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "item_accuracy_distributions.png"), dpi=150)
plt.close()
print("\nSaved: item_accuracy_distributions.png")

# ---------------------------------------------------------------------------
# 4. Cronbach's alpha & average inter-item correlation
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("CRONBACH'S ALPHA & MEAN INTER-ITEM CORRELATION")
print("=" * 70)

results_table = []

# Overall
mat = pivot.dropna(axis=1).values
alpha_all = cronbach_alpha(mat)
r_bar_all = mean_inter_item_corr(mat)
k_all = mat.shape[1]
print(f"\nOverall (k={k_all}):")
print(f"  Cronbach's alpha: {alpha_all:.4f}")
print(f"  Mean inter-item r: {r_bar_all:.4f}")
results_table.append({
    "Condition": "Overall", "k": k_all,
    "Alpha": alpha_all, "Mean r": r_bar_all,
})

# Per condition
for cond, cp in condition_pivots.items():
    mat_c = cp.dropna(axis=1).values
    alpha_c = cronbach_alpha(mat_c)
    r_bar_c = mean_inter_item_corr(mat_c)
    k_c = mat_c.shape[1]
    print(f"\n{cond} (k={k_c}):")
    print(f"  Cronbach's alpha: {alpha_c:.4f}")
    print(f"  Mean inter-item r: {r_bar_c:.4f}")
    results_table.append({
        "Condition": cond, "k": k_c,
        "Alpha": alpha_c, "Mean r": r_bar_c,
    })

# Per sub-condition
for label, sp in sub_conditions.items():
    mat_s = sp.dropna(axis=1).values
    alpha_s = cronbach_alpha(mat_s)
    r_bar_s = mean_inter_item_corr(mat_s)
    k_s = mat_s.shape[1]
    print(f"\n{label} (k={k_s}):")
    print(f"  Cronbach's alpha: {alpha_s:.4f}")
    print(f"  Mean inter-item r: {r_bar_s:.4f}")
    results_table.append({
        "Condition": label, "k": k_s,
        "Alpha": alpha_s, "Mean r": r_bar_s,
    })

# ---------------------------------------------------------------------------
# 5. Spearman-Brown projection
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SPEARMAN-BROWN PROJECTED ALPHA")
print("=" * 70)

# Project all conditions to the same number of items using Spearman-Brown
# Given mean inter-item r, alpha at any k = k*r / (1 + (k-1)*r)
for k_target in [24, 48, 96]:
    col = f"Alpha at k={k_target}"
    print(f"\nProjected alpha at k={k_target}:")
    for r in results_table:
        r_bar = r["Mean r"]
        projected = alpha_from_rbar(r_bar, k_target)
        r[col] = projected
        print(f"  {r['Condition']}: r_bar={r_bar:.4f}, "
              f"actual alpha(k={r['k']})={r['Alpha']:.4f} -> "
              f"projected alpha(k={k_target})={projected:.4f}")

# ---------------------------------------------------------------------------
# 6. Item-total correlations (item diagnosticity)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ITEM-TOTAL CORRELATIONS")
print("=" * 70)


def item_total_correlations(item_matrix):
    """Compute corrected item-total correlations (each item correlated
    with the sum of all other items)."""
    total = item_matrix.sum(axis=1)
    itcs = []
    for j in range(item_matrix.shape[1]):
        corrected_total = total - item_matrix[:, j]
        # Skip items with zero variance
        if item_matrix[:, j].std() == 0 or corrected_total.std() == 0:
            itcs.append(np.nan)
        else:
            r, _ = stats.pearsonr(item_matrix[:, j], corrected_total)
            itcs.append(r)
    return np.array(itcs)


# Overall
mat_full = pivot.dropna(axis=1)
item_ids_full = mat_full.columns.tolist()
itc_all = item_total_correlations(mat_full.values)

print(f"\nOverall item-total correlations:")
print(f"  Mean: {np.nanmean(itc_all):.4f}")
print(f"  SD: {np.nanstd(itc_all):.4f}")
print(f"  Min: {np.nanmin(itc_all):.4f}")
print(f"  Max: {np.nanmax(itc_all):.4f}")
print(f"  Items with r < 0.10 (poor): {np.sum(itc_all < 0.10)}")
print(f"  Items with r < 0.20 (weak): {np.sum(itc_all < 0.20)}")
print(f"  Items with r < 0 (negative): {np.sum(itc_all < 0)}")

# Identify worst and best items
itc_df = pd.DataFrame({
    "item_id": item_ids_full,
    "item_total_r": itc_all,
    "accuracy": mat_full.mean(axis=0).values,
}).sort_values("item_total_r")

print("\nWorst 10 items (lowest item-total correlation):")
print(itc_df.head(10).to_string(index=False))

print("\nBest 10 items (highest item-total correlation):")
print(itc_df.tail(10).to_string(index=False))

# Per condition
for cond, cp in condition_pivots.items():
    mat_c = cp.dropna(axis=1)
    itc_c = item_total_correlations(mat_c.values)
    print(f"\n{cond} item-total correlations:")
    print(f"  Mean: {np.nanmean(itc_c):.4f}, SD: {np.nanstd(itc_c):.4f}")
    print(f"  Items with r < 0.10: {np.sum(itc_c < 0.10)}")
    print(f"  Items with r < 0: {np.sum(itc_c < 0)}")

# Figure: item-total correlation distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].hist(itc_all[~np.isnan(itc_all)], bins=25, edgecolor="black", alpha=0.7)
axes[0].axvline(0.2, color="red", linestyle="--", label="r=0.2 threshold")
axes[0].set_xlabel("Item-total correlation")
axes[0].set_ylabel("Count")
axes[0].set_title("All items")
axes[0].legend()

for i, (cond, cp) in enumerate(condition_pivots.items()):
    mat_c = cp.dropna(axis=1).values
    itc_c = item_total_correlations(mat_c)
    axes[i + 1].hist(itc_c[~np.isnan(itc_c)], bins=20, edgecolor="black", alpha=0.7)
    axes[i + 1].axvline(0.2, color="red", linestyle="--", label="r=0.2 threshold")
    axes[i + 1].set_xlabel("Item-total correlation")
    axes[i + 1].set_title(cond)
    axes[i + 1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "item_total_correlations.png"), dpi=150)
plt.close()
print("\nSaved: item_total_correlations.png")

# Figure: item-total correlation vs item accuracy
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#1f77b4" if "fb" in iid else "#ff7f0e" for iid in item_ids_full]
ax.scatter(itc_df["accuracy"], itc_df["item_total_r"], alpha=0.6, c=colors)
ax.axhline(0.2, color="red", linestyle="--", alpha=0.5, label="r=0.2")
ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5, label="Chance")
ax.set_xlabel("Item accuracy")
ax.set_ylabel("Item-total correlation")
ax.set_title("Item diagnosticity vs. difficulty")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "itc_vs_accuracy.png"), dpi=150)
plt.close()
print("Saved: itc_vs_accuracy.png")

# ---------------------------------------------------------------------------
# 7. Inter-item correlation heatmaps
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("INTER-ITEM CORRELATION HEATMAPS")
print("=" * 70)

# Parse item structure for sorting
def parse_item_id(iid):
    """Parse e.g. '7_fb_1_s_e_ex' into components."""
    parts = iid.split("_")
    return {
        "base_item": int(parts[0]),
        "condition": parts[1],  # fb or tb
        "variant": parts[2],
        "first_mention": parts[3],
        "recent_mention": parts[4],
        "knowledge_cue": parts[5],
    }

# For each condition, compute and plot inter-item correlations
for cond_label, cp in condition_pivots.items():
    mat_c = cp.dropna(axis=1)
    items = mat_c.columns.tolist()

    # Sort items by base_item, then other features
    parsed = [parse_item_id(i) for i in items]
    sort_keys = [(p["base_item"], p["first_mention"], p["recent_mention"],
                  p["knowledge_cue"]) for p in parsed]
    sort_idx = np.argsort([str(k) for k in sort_keys])
    items_sorted = [items[i] for i in sort_idx]
    mat_sorted = mat_c[items_sorted].values

    corr_matrix = np.corrcoef(mat_sorted.T)

    # Shortened labels: just base_item + mention pattern + cue
    short_labels = []
    for iid in items_sorted:
        p = parse_item_id(iid)
        short_labels.append(f"{p['base_item']}_{p['first_mention']}{p['recent_mention']}_{p['knowledge_cue']}")

    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title(f"Inter-item correlations: {cond_label} (k={len(items)})")

    # Add gridlines every 8 items (each base_item has 8 variants per condition)
    for pos in np.arange(7.5, len(items), 8):
        ax.axhline(pos, color="black", linewidth=0.5, alpha=0.3)
        ax.axvline(pos, color="black", linewidth=0.5, alpha=0.3)

    # Label with base item numbers at block centers
    base_items_unique = sorted(set(p["base_item"] for p in parsed))
    tick_positions = [i * 8 + 3.5 for i in range(len(base_items_unique))]
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([f"Item {b}" for b in base_items_unique], rotation=45)
    ax.set_yticks(tick_positions)
    ax.set_yticklabels([f"Item {b}" for b in base_items_unique])

    plt.tight_layout()
    fname = f"interitem_corr_{cond_label.replace(' ', '_').lower()}.png"
    plt.savefig(os.path.join(OUT_DIR, fname), dpi=150)
    plt.close()
    print(f"Saved: {fname}")

    # Print within-item vs between-item correlations
    n = len(items)
    within_rs = []
    between_rs = []
    for i in range(n):
        for j in range(i + 1, n):
            p_i = parse_item_id(items_sorted[i])
            p_j = parse_item_id(items_sorted[j])
            r = corr_matrix[i, j]
            if np.isnan(r):
                continue
            if p_i["base_item"] == p_j["base_item"]:
                within_rs.append(r)
            else:
                between_rs.append(r)

    print(f"  {cond_label}:")
    print(f"    Within-item mean r: {np.mean(within_rs):.4f} "
          f"(n={len(within_rs)} pairs)")
    print(f"    Between-item mean r: {np.mean(between_rs):.4f} "
          f"(n={len(between_rs)} pairs)")

# Also do the overall heatmap grouped by condition
print("\nFull inter-item correlation heatmap (all 192 items)...")
mat_all = pivot.dropna(axis=1)
all_items = mat_all.columns.tolist()

# Sort: FB items first, then TB items, each sorted by base_item
fb_items = sorted([i for i in all_items if "_fb_" in i],
                  key=lambda x: parse_item_id(x)["base_item"])
tb_items = sorted([i for i in all_items if "_tb_" in i],
                  key=lambda x: parse_item_id(x)["base_item"])
all_sorted = fb_items + tb_items
mat_sorted_all = mat_all[all_sorted].values
corr_all = np.corrcoef(mat_sorted_all.T)

fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(corr_all, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, label="Pearson r")
ax.set_title(f"Inter-item correlations: All items (k={len(all_sorted)})")
# Mark FB/TB boundary
n_fb = len(fb_items)
ax.axhline(n_fb - 0.5, color="black", linewidth=2)
ax.axvline(n_fb - 0.5, color="black", linewidth=2)
ax.text(n_fb / 2, -3, "False Belief", ha="center", fontsize=10, fontweight="bold")
ax.text(n_fb + len(tb_items) / 2, -3, "True Belief", ha="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "interitem_corr_all.png"), dpi=150)
plt.close()
print("Saved: interitem_corr_all.png")

# ---------------------------------------------------------------------------
# 8. Reliability by model family
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("RELIABILITY BY MODEL FAMILY")
print("=" * 70)

# Extract model family from checkpoint
df_all["model_family"] = df_all["model_shorthand"].apply(
    lambda x: "Pythia" if "pythia" in str(x).lower() else "OLMo 2"
)

for family in df_all["model_family"].unique():
    fam_df = df_all[df_all["model_family"] == family]
    fam_pivot = fam_df.pivot_table(
        index="checkpoint", columns="item_id", values="correct", aggfunc="first"
    ).dropna(axis=1)
    mat_f = fam_pivot.values
    alpha_f = cronbach_alpha(mat_f)
    r_bar_f = mean_inter_item_corr(mat_f)
    print(f"\n{family} (n_checkpoints={mat_f.shape[0]}, k={mat_f.shape[1]}):")
    print(f"  Alpha: {alpha_f:.4f}")
    print(f"  Mean inter-item r: {r_bar_f:.4f}")

# ---------------------------------------------------------------------------
# 9. Reliability at different training stages
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("RELIABILITY AT DIFFERENT TRAINING STAGES")
print("=" * 70)

# Split checkpoints into early/mid/late training by tokens seen
df_all["tokens_numeric"] = pd.to_numeric(
    df_all["tokens_seen"].str.replace("B", ""), errors="coerce"
)
tertiles = df_all["tokens_numeric"].quantile([0.33, 0.67])
t1, t2 = tertiles.iloc[0], tertiles.iloc[1]

stages = {
    f"Early (< {t1:.0f}B tokens)": df_all[df_all["tokens_numeric"] < t1],
    f"Mid ({t1:.0f}-{t2:.0f}B tokens)": df_all[
        (df_all["tokens_numeric"] >= t1) & (df_all["tokens_numeric"] < t2)
    ],
    f"Late (>= {t2:.0f}B tokens)": df_all[df_all["tokens_numeric"] >= t2],
}

for stage_label, stage_df in stages.items():
    sp = stage_df.pivot_table(
        index="checkpoint", columns="item_id", values="correct", aggfunc="first"
    ).dropna(axis=1)
    if sp.shape[0] < 3 or sp.shape[1] < 3:
        print(f"\n{stage_label}: Too few data points")
        continue
    mat_s = sp.values
    alpha_s = cronbach_alpha(mat_s)
    r_bar_s = mean_inter_item_corr(mat_s)
    acc_s = mat_s.mean()
    print(f"\n{stage_label} (n={mat_s.shape[0]}, k={mat_s.shape[1]}):")
    print(f"  Mean accuracy: {acc_s:.4f}")
    print(f"  Alpha: {alpha_s:.4f}")
    print(f"  Mean inter-item r: {r_bar_s:.4f}")

# ---------------------------------------------------------------------------
# 10. Summary table
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SUMMARY TABLE")
print("=" * 70)

summary_df = pd.DataFrame(results_table)
print(summary_df.to_string(index=False))

# Save summary
summary_df.to_csv(os.path.join(OUT_DIR, "reliability_summary.csv"), index=False)
print(f"\nSaved: reliability_summary.csv")

print("\n" + "=" * 70)
print("DONE. Figures saved to:", OUT_DIR)
print("=" * 70)
