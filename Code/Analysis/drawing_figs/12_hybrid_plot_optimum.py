import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
from matplotlib.ticker import FormatStrFormatter

matplotlib.use('TkAgg')

full_csv_path = '../Lu2025_evaluation/results_hybrid/results_Lu2025.csv'
fewshot_csv_path = '../Lu2025_evaluation/results_hybrid/results_Lu2025_fewshot.csv'

full_csv_path = '../Lu2025_evaluation/results_hybrid/proof_Lu2025.csv'
fewshot_csv_path = '../Lu2025_evaluation/results_hybrid/proof_Lu2025_fewshot.csv'

nnfull_csv_path = '../Lu2025_evaluation/results_hybrid/proof_NN_Lu2025.csv'
nnfewshot_csv_path = '../Lu2025_evaluation/results_hybrid/proof_NN_Lu2025_fewshot.csv'

from matplotlib import rcParams
from matplotlib.font_manager import FontProperties

# 设置全局字体为 Cambria
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18
# rcParams['text.usetex'] = True
# ------------ 统一解析 MSE/NLL，稳健无错误 ----------------
def parse_list_field(x):
    # 1. 直接是 list/tuple/ndarray → 转 Python list
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)

    # 2. 转成字符串
    s = str(x).strip()

    # 3. 去掉前后括号
    s = s.replace("[", "").replace("]", "")

    # 4. 将逗号替换为空格，然后 split
    parts = s.replace(",", " ").split()

    # 5. 转 float list
    return [float(v) for v in parts]


# --------------- 预处理：同时处理 MSE + NLL ------------------
def preprocess(df):
    df["MSE"] = df["MSE"].apply(parse_list_field)
    df["tab_MSE"] = df["MSE"].apply(lambda x: x[0])
    df["psy_MSE"] = df["MSE"].apply(lambda x: x[1])
    df["hybrid_MSE"] = df["MSE"].apply(lambda x: x[2])

    df["MSE_x"] = df["tab_MSE"] - df["psy_MSE"]
    df["MSE_y"] = df.apply(
        lambda row: min(row["tab_MSE"], row["psy_MSE"]) - row["hybrid_MSE"],
        axis=1
    )
    if False:
        df["hybrid_MSE"] = df.apply(
            lambda row: (row["tab_MSE"] * row["psy_MSE"] - row["Cov"]*row["Cov"]) / max(1e-5, (row["tab_MSE"] + row["psy_MSE"] - 2*row["Cov"])),
            axis=1
        )
    else:
        df["hybrid_MSE"] = df.apply(
            lambda row: (
                min(row["tab_MSE"], row["psy_MSE"])
                if row["Cov"] >= min(row["tab_MSE"], row["psy_MSE"])
                else (row["tab_MSE"] * row["psy_MSE"] - row["Cov"] ** 2)
                     / max(1e-5, (row["tab_MSE"] + row["psy_MSE"] - 2 * row["Cov"]))
            ),
            axis=1
        )

    df["MSE_y2"] = df.apply(
        lambda row: min(row["tab_MSE"], row["psy_MSE"]) - row["hybrid_MSE"],
        axis=1
    )


    return df


# ------------------ 读取 & 预处理 ----------------
full_df = preprocess(pd.read_csv(full_csv_path))
fewshot_df = preprocess(pd.read_csv(fewshot_csv_path))

nn_full_df = preprocess(pd.read_csv(nnfull_csv_path))
nn_fewshot_df = preprocess(pd.read_csv(nnfewshot_csv_path))

full_df["type"] = "Full training"
fewshot_df["type"] = "Fewshot training"

nn_full_df["type"] = "Full training"
nn_fewshot_df["type"] = "Fewshot training"

plot_df = pd.concat([full_df, fewshot_df])

nn_plot_df = pd.concat([nn_full_df, nn_fewshot_df])


# ------------------- 绘制两个子图 -------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# ----- 左图：MSE -----
sns.scatterplot(
    ax=axes[0],
    data=plot_df,
    x="MSE_x",
    y="MSE_y",
    hue="type",
    s=60,
    alpha=0.7
)
axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)
axes[0].axvline(0, color="gray", linestyle="--", linewidth=1)
axes[0].set_title("Confidence-based", pad=20)
axes[0].set_xlabel(r"$MSE_{Tab} - MSE_{Psy}$")
axes[0].set_ylabel(r"$ \min (MSE_{Psy}, MSE_{Tab}) - MSE_{Hybrid}$")
axes[0].get_legend().remove()


sns.scatterplot(
    ax=axes[1],
    data=nn_plot_df,
    x="MSE_x",
    y="MSE_y",
    hue="type",
    s=60,
    alpha=0.7
)
axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
axes[1].axvline(0, color="gray", linestyle="--", linewidth=1)
axes[1].set_title("NN-based", pad=20)
axes[1].set_xlabel(r"$MSE_{Tab} - MSE_{Psy}$")
axes[1].set_ylabel("")


# ----- 右图：NLL -----
sns.scatterplot(
    ax=axes[2],
    data=plot_df,
    x="MSE_x",
    y="MSE_y2",
    hue="type",
    s=60,
    alpha=0.7
)
axes[2].axhline(0, color="gray", linestyle="--", linewidth=1)
axes[2].axvline(0, color="gray", linestyle="--", linewidth=1)
axes[2].set_title("Optimum", pad=20)
axes[2].set_xlabel("$MSE_{Tab} - MSE_{Psy}$")
axes[2].set_ylabel("")
axes[2].get_legend().remove()

axes[1].legend(frameon=False, title=None, loc='lower right', fontsize=14, bbox_to_anchor=(1.0, 0.1),)

ymin, ymax = axes[0].get_ylim()
y_neg = np.linspace(ymin, 0, 100)
axes[0].plot(y_neg, y_neg, color="red", linestyle="--", linewidth=2)   # y = x
axes[0].plot(-y_neg, y_neg, color="red", linestyle="--", linewidth=2)  # y = -x

ymin, ymax = axes[1].get_ylim()
y_neg = np.linspace(ymin, 0, 100)
axes[1].plot(y_neg, y_neg, color="red", linestyle="--", linewidth=2)   # y = x
axes[1].plot(-y_neg, y_neg, color="red", linestyle="--", linewidth=2)  # y = -x

ymin, ymax = axes[2].get_ylim()
y_neg = np.linspace(ymin, 0, 100)
# axes[2].plot(y_neg, y_neg, color="red", linestyle="--", linewidth=2)   # y = x
# axes[2].plot(-y_neg, y_neg, color="red", linestyle="--", linewidth=2)  # y = -x

for ax in axes:
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    ax.yaxis.get_offset_text().set_size(14)

xmin = axes[1].get_xlim()[0]
xmax = max(ax.get_xlim()[1] for ax in axes)

# 统一所有子图的 xlim
for ax in axes:
    ax.set_xlim(xmin, xmax)

plt.tight_layout()
plt.savefig('./figs/12_hybrid_optimum.pdf', bbox_inches='tight', pad_inches=0)
plt.show()
