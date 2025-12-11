import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns
import matplotlib
matplotlib.use('TkAgg')

# 设置全局字体
rcParams['font.family'] = 'Cambria'
rcParams['font.size'] = 18

def parse_list_field(x):
    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)
    s = str(x).strip().replace("[","").replace("]","")
    parts = s.replace(","," ").split()
    return [float(v) for v in parts]

def preprocess(df):
    df["MSE"] = df["MSE"].apply(parse_list_field)
    df["tab_MSE"] = df["MSE"].apply(lambda x: x[0])
    df["psy_MSE"] = df["MSE"].apply(lambda x: x[1])
    df["hybrid_MSE"] = df["MSE"].apply(lambda x: x[2])
    return df

# ------------------ 读取 & 预处理 ----------------
full_csv_path = '../Lu2025_evaluation/results_hybrid/proof_Lu2025.csv'
fewshot_csv_path = '../Lu2025_evaluation/results_hybrid/proof_Lu2025_fewshot.csv'

full_df = preprocess(pd.read_csv(full_csv_path))
fewshot_df = preprocess(pd.read_csv(fewshot_csv_path))

full_df["type"] = "Full training"
fewshot_df["type"] = "Fewshot training"

plot_df = pd.concat([full_df, fewshot_df])

# ------------------- 绘图 -------------------
show_bar = False
show_curve = not show_bar
show_C_bar = False
if show_curve:
    plt.figure(figsize=(7,7))
    # 横轴: min(psy_MSE, tab_MSE)
    # plot_df['min_MSE'] = plot_df[['psy_MSE','tab_MSE']].min(axis=1)
    plot_df['diff_MSE'] = plot_df['tab_MSE'] - plot_df['psy_MSE']
    plot_df['diff_MSE_C'] = plot_df[['tab_MSE', 'psy_MSE']].min(axis=1) - plot_df['Cov']

    total = len(plot_df)

    if False:
        min_diff = plot_df['diff_MSE'].abs().min()
        print(f"Minimum diff_MSE: {min_diff}")

        tolerance = 1e-4
        num_small = (plot_df['diff_MSE'].abs() < tolerance).sum()
        prop_small = num_small / total

        print(f"Proportion of |diff_MSE| < {tolerance}: {prop_small:.4f}")


    # 纵轴: C (Cov)
    sns.scatterplot(
        data=plot_df,
        x='diff_MSE',
        y='diff_MSE_C',
        hue='type',
        s=60,
        alpha=0.7
    )

    # y=x 参考线
    lims = [min(plot_df['diff_MSE'].min(), plot_df['diff_MSE_C'].min()),
            max(plot_df['diff_MSE'].max(), plot_df['diff_MSE_C'].max())]
    # plt.plot(lims, lims, 'r--', linewidth=2)

    plt.xlabel(r"$\min(MSE_{Psy}, MSE_{Tab})$")
    plt.ylabel("C (Cov)")

    plt.legend(frameon=False, title=None)
    plt.tight_layout()
    plt.savefig('./figs/12_proof_scatter.pdf')
    plt.show()

else:
    plot_df['diff_MSE_C'] = plot_df[['tab_MSE','psy_MSE']].min(axis=1) - plot_df['Cov']

    plt.figure(figsize=(8,6))

    # 绘制柱状图
    sns.histplot(
        plot_df['diff_MSE_C'],
        bins=50,         # 可以调整 bin 数量
        kde=False,
        color='skyblue'
    )

    plt.xlabel(r"$\min(A, B) - C$", fontsize=18)
    plt.ylabel("Frequency", fontsize=18)
    # plt.title("Histogram of min(MSE) - Cov")

    prop_gt0 = (plot_df['diff_MSE_C'] > 0).mean()  # 大于0的比例
    prop_text = f"{prop_gt0*100:.1f}% of data > 0"

    ymax = plt.gca().get_ylim()[1]
    xmax = plt.gca().get_xlim()[1]
    plt.text(xmax * 0.45, ymax * 0.8, prop_text, fontsize=24, color='red', fontweight='bold')

    plt.axvline(0, color='red', linestyle='--', linewidth=2)  # 用红线标出0

    plt.tight_layout()


    plt.savefig('./figs/12_proof_bar.pdf')
    plt.show()
