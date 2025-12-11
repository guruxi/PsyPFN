import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')

full_csv_path = '../Lu2025_evaluation/results_hybrid/NN_results_Lu2025.csv'
fewshot_csv_path = '../Lu2025_evaluation/results_hybrid/NN_results_Lu2025_fewshot.csv'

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

    # ----- 同样解析 NLL -----
    df["NLL"] = df["NLL"].apply(parse_list_field)
    df["tab_NLL"] = df["NLL"].apply(lambda x: x[0])
    df["psy_NLL"] = df["NLL"].apply(lambda x: x[1])
    df["hybrid_NLL"] = df["NLL"].apply(lambda x: x[2])

    df["NLL_x"] = df["tab_NLL"] - df["psy_NLL"]
    df["NLL_y"] = df.apply(
        lambda row: min(row["tab_NLL"], row["psy_NLL"]) - row["hybrid_NLL"],
        axis=1
    )

    return df


# ------------------ 读取 & 预处理 ----------------
full_df = preprocess(pd.read_csv(full_csv_path))
fewshot_df = preprocess(pd.read_csv(fewshot_csv_path))

full_df["type"] = "Full training"
fewshot_df["type"] = "Fewshot training"

plot_df = pd.concat([full_df, fewshot_df])



# ------------------- 绘制两个子图 -------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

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
axes[0].set_title("MSE Comparison", pad=20)
axes[0].set_xlabel(r"$MSE_{Tab} - MSE_{Psy}$")
axes[0].set_ylabel(r"$ \min (MSE_{Psy}, MSE_{Tab}) - MSE_{Hybrid}$")
axes[0].get_legend().remove()

# ----- 右图：NLL -----
sns.scatterplot(
    ax=axes[1],
    data=plot_df,
    x="NLL_x",
    y="NLL_y",
    hue="type",
    s=60,
    alpha=0.7
)
axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
axes[1].axvline(0, color="gray", linestyle="--", linewidth=1)
axes[1].set_title("NLL Comparison", pad=20)
axes[1].set_xlabel(r"$NLL_{Tab} - NLL_{Psy}$")
axes[1].set_ylabel(r"$ \min (NLL_{Psy}, NLL_{Tab}) - NLL_{Hybrid}$")

axes[1].legend(frameon=False, title=None, loc='upper right', fontsize=14)


ymin, ymax = axes[0].get_ylim()
y_neg = np.linspace(ymin, 0, 100)
axes[0].plot(y_neg, y_neg, color="red", linestyle="--", linewidth=2)   # y = x
axes[0].plot(-y_neg, y_neg, color="red", linestyle="--", linewidth=2)  # y = -x

ymin, ymax = axes[1].get_ylim()
y_neg = np.linspace(ymin, 0, 100)
axes[1].plot(y_neg, y_neg, color="red", linestyle="--", linewidth=2)   # y = x
axes[1].plot(-y_neg, y_neg, color="red", linestyle="--", linewidth=2)  # y = -x

# axes[0].set_aspect('equal', adjustable='box')
# axes[1].set_aspect('equal', adjustable='box')

# 合并 legend（右边子图的 legend）
# handles, labels = axes[1].get_legend_handles_labels()
# fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)

plt.tight_layout()
plt.savefig('./figs/12_NN_hybrid.pdf')
plt.show()
