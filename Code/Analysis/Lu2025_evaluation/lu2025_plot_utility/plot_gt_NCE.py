import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
import matplotlib.colors as mcolors

plt.rcParams['font.family'] = 'Cambria'

def original_plot():
    cpal = sns.color_palette("ch:s=0,rot=-.2", n_colors=10)
    dfbin = pd.read_csv('gt_NCE.csv')

    fontsize = 16
    labelsize = 12
    lw=3
    fig,axes = plt.subplots(2,1, figsize=(4,6))
    ax = axes[0]
    sns.lineplot(x='p', y='NCE', data=dfbin, hue='x1',alpha=0.8, lw=3, ax=axes[0], legend="full", ci=68, palette=cpal[:8])
    ax.set_ylabel(r'NCE', fontsize=fontsize)
    ax.set_xlabel(r'$p$', fontsize=fontsize)
    ax.legend(fontsize='small', shadow=False, frameon=False, title=r'$D$')
    #ax.set_title('', fontsize=fontsize)
    ax = axes[1]
    sns.lineplot(x='lp', y='lNCE', data=dfbin, hue='x1',alpha=0.8, lw=3, ax=axes[1], legend="full", ci=68, palette=cpal[:8])
    ax.plot([-3, 3], [-3, 3], color='gray', ls='--')
    ax.set_ylabel(r'$\lambda_{NCE}$', fontsize=fontsize)
    ax.set_xlabel(r'$\lambda_{p}$', fontsize=fontsize)
    ax.legend().set_visible(False)
    for ax in fig.axes:
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.tick_params(labelsize=labelsize)

    axes[0].legend(fontsize='medium', shadow=False, frameon=False, title=r'$x_1$', loc=(1,0), title_fontsize='medium')
    plt.tight_layout()
    plt.show()

change_length = True

def new_plot_fixed(csv_path='gt_NCE.csv',
                   ratio=None,            # 如果文件包含 ratio 列，可以传入需要的 ratio 值，否则为 None（不筛选）
                   is_norm=True,          # 同前：决定 y 轴标签和 ylim
                   smooth=True,           # 是否对点数多的组使用 spline 平滑
                   s_spline=0.001,        # spline 平滑参数 s
                   fontsize=16,
                   labelsize=12,
                   save_path=None):       # 如果提供路径则保存 pdf/png
    """
    目标：将原 new_plot 的输出改为与 print_all_subject 风格一致：
      - 按 HA (x1) 分色
      - 计算每个 (HA, p) 的均值与标准误
      - 点数多时用 UnivariateSpline 平滑并绘制 se 带；点少时画 errorbar
      - baseline y=x，去掉 top/right 边框，统一 legend 放右下
    """
    # --- 载入数据 ---
    df = pd.read_csv(csv_path)

    # --- 尝试自动识别列名（兼容不同命名） ---
    p_col_candidates = ['pHA', 'p', 'prob', 'p_hA', 'prob_A']
    y_col_candidates = ['NCE', 'UA', 'nce', 'ua', 'value']
    ha_col_candidates = ['HA', 'x1', 'D', 'HA_value', 'h', 'x']

    def pick_col(cands):
        for c in cands:
            if c in df.columns:
                return c
        return None

    p_col = pick_col(p_col_candidates)
    y_col = pick_col(y_col_candidates)
    ha_col = pick_col(ha_col_candidates)
    ratio_col = 'ratio' if 'ratio' in df.columns else None

    if p_col is None or y_col is None or ha_col is None:
        raise ValueError(f"无法识别必要列，请确保 CSV 包含其中列名之一：p_col candidates={p_col_candidates}, y_col candidates={y_col_candidates}, ha_col candidates={ha_col_candidates}. 当前列：{list(df.columns)}")

    # 可选筛选 ratio
    if ratio is not None and ratio_col is not None:
        df = df[df[ratio_col] == ratio]

    # --- 准备绘图分组 ---
    # 将 HA 当做分组键（尽量转换为数值以便排序；失败则按字符串排序）
    try:
        df[ha_col] = pd.to_numeric(df[ha_col])
        numeric_ha = True
    except Exception:
        numeric_ha = False

    unique_HA = sorted(df[ha_col].unique(), key=float if numeric_ha else str)
    n = len(unique_HA)

    # 构造颜色映射（与 print_all_subject 保持一致的配色思路）
    cmap = mcolors.LinearSegmentedColormap.from_list("RedPurpleDeep", ["#ffe6eb", "#b266ff", "#4b0082"])
    gamma = 1.8
    values = np.linspace(0, 1, n) ** gamma
    palette = {ha: cmap(v) for ha, v in zip(unique_HA, values)}

    # --- 画布与主轴 ---
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))

    if change_length:
        fig = plt.figure(figsize=(14, 5))

        # 原始比例：6:5
        orig_w, orig_h = 6, 5
        orig_ratio = orig_w / orig_h  # 1.2

        # 新比例：14:5
        new_w, new_h = 14, 5
        new_ratio = new_w / new_h  # 2.8

        # axes 所占宽度比例（保持原图宽高比）
        axes_width_ratio = orig_ratio / new_ratio  # = 1.2 / 2.8 ≈ 0.4286

        # 居中：左右留白相同
        left = (1 - axes_width_ratio) / 2  # ≈ 0.2857
        bottom, height = 0.1, 0.8

        ax = fig.add_axes([left, bottom, axes_width_ratio, height])

    # 遍历每个 HA，计算每个 p 的均值和标准误
    for HA in unique_HA:
        df_HA = df[df[ha_col] == HA]
        if df_HA.empty:
            continue

        p_unique = np.sort(df_HA[p_col].unique())
        mean_vals = []
        se_vals = []
        p_list = []
        for p in p_unique:
            y_vals = df_HA[df_HA[p_col] == p][y_col].values
            if len(y_vals) == 0:
                continue
            mean = np.mean(y_vals)
            if len(y_vals) > 1:
                se = np.std(y_vals, ddof=1) / np.sqrt(len(y_vals))
            else:
                se = 0.0
            p_list.append(p)
            mean_vals.append(mean)
            se_vals.append(se)

        if len(p_list) == 0:
            continue

        p_arr = np.array(p_list)
        mean_arr = np.array(mean_vals)
        se_arr = np.array(se_vals)

        # 平滑（当点数 > 3 且 smooth=True）
        label = (f'{int(HA)}' if numeric_ha else str(HA))
        color = palette[HA]
        if smooth and len(p_arr) > 3:
            # x 必须严格单调
            sort_idx = np.argsort(p_arr)
            x_sorted = p_arr[sort_idx]
            y_sorted = mean_arr[sort_idx]
            # 主曲线 spline（s 可调）
            spline = UnivariateSpline(x_sorted, y_sorted, s=s_spline)
            x_smooth = np.linspace(x_sorted.min(), x_sorted.max(), 200)
            y_smooth = spline(x_smooth)
            # 对 se 做平滑拟合以便填带（用 s=0 精确通过点）
            try:
                se_spline = UnivariateSpline(x_sorted, se_arr[sort_idx], s=0)
                se_smooth = np.abs(se_spline(x_smooth))
            except Exception:
                # 回退到线性插值
                se_smooth = np.interp(x_smooth, x_sorted, se_arr[sort_idx])
            ax.plot(x_smooth, y_smooth, color=color, linewidth=2, label=label)
            ax.fill_between(x_smooth, y_smooth - se_smooth, y_smooth + se_smooth, color=color, alpha=0.2)
        else:
            # 少点：直接 errorbar
            ax.errorbar(p_arr, mean_arr, yerr=se_arr, fmt='o-', color=color, label=label, linewidth=2, capsize=3)

    # baseline, limits, labels, 美化
    ax.plot([0, 1], [0, 1], '--', color='gray', alpha=0.6)
    ax.set_xlim(0, 1)
    if is_norm:
        ax.set_ylim(0, 1)
    ax.set_xlabel('pHA', fontsize=fontsize)
    ax.set_ylabel('NCE' if is_norm else 'UA', fontsize=fontsize)
    ax.tick_params(labelsize=labelsize)

    if not change_length:
        ax.set_title('(a) Ground Truth', fontsize=18, fontweight='bold', y=1.05)
    else:
        # 放置 (a) 在整个 figure 左侧
        fig.text(
            0.02, 0.97, "a",
            fontsize=20, fontweight="bold",
            ha="left", va="center"
        )

        fig.text(
            0.98, 0.97, " ",
            fontsize=20, fontweight="bold",
            ha="left", va="center"
        )

        # 放置 Ground Truth 在 axes 中间
        ax.set_title(
            "Ground Truth",
            fontsize=20,
            fontweight="bold",
            x=0.5,  # 中间
            y=1.05  # 和原来一样
        )

    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    # 合并图例（去重）并放到右下外侧（为此预留右侧空间）
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.tight_layout()
    # 留出右侧空间并把 legend 放在右下（figure coords）
    # plt.tight_layout(rect=[0, 0, 0.83, 1])
    if not change_length:
        fig.legend(list(by_label.values()), list(by_label.keys()),
                  title='HA value', frameon=False, fontsize=12, title_fontsize=12,
                  loc='upper left', bbox_to_anchor=(0.15, 0.9))
    else:
        fig.legend(list(by_label.values()), list(by_label.keys()),
                  title='HA value', frameon=False, fontsize=14, title_fontsize=14,
                  loc='upper left', bbox_to_anchor=(0.3, 0.95))

    # 可保存
    if save_path is not None:
        plt.savefig(save_path + '/gt.pdf', bbox_inches='tight', dpi=600)
        plt.show()
        plt.close(fig)
    else:
        plt.show()

if __name__ == '__main__':
    # original_plot()
    save_path = './utility_curve/gt'
    new_plot_fixed(save_path=save_path)