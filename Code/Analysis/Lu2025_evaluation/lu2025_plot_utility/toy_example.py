import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline

# ---------------------------
# 概率加权函数（Prelec）
# ---------------------------
def prob_weight(p, gamma=0.61):
    """典型 CPT 概率权重函数"""
    p = np.clip(p, 1e-6, 1-1e-6)
    return np.exp(-(-np.log(p))**gamma)

# ---------------------------
# CPT 效用函数
# ---------------------------
def cpt_utility(x, alpha=0.8):
    return x ** alpha

# ---------------------------
# softmax choice 函数
# ---------------------------
def softmax_choice(uA, uB, lambd=0.05):
    """返回选择 A 的概率"""
    return 1 / (1 + np.exp(-lambd * (uA - uB)))

# ---------------------------
# 数据生成函数（支持多个 pHA）
# ---------------------------
def generate_cpt_data(HA_list, HB_array, pHA_list_list=None, alpha=0.8, gamma=0.61, lambd=0.05):
    sim_data = {}
    for i, HA in enumerate(HA_list):
        if pHA_list_list is not None:
            pHA_list = pHA_list_list[i]
        else:
            pHA_list = np.round(np.linspace(0.2, 1.0, 6), 2)

        for pHA in pHA_list:
            uA = prob_weight(pHA, gamma) * cpt_utility(HA, alpha)
            uB = cpt_utility(HB_array, alpha)  # 假设 B 是确定选项，pB=1
            P_A = softmax_choice(uA, uB, lambd=lambd)

            sim_data[(HA, pHA)] = {
                'HB_array': HB_array.copy(),
                'P_A_array': P_A.copy()
            }

    return sim_data

# ---------------------------
# 拟合 uHA 函数
# ---------------------------
def fit_uHA(HB_array, P_A_array, initial_guess=None):
    """
    拟合单个 uHA 参数：
    P(choose A) = 1 / (1 + exp(-b*(uHA - HB)))
    """

    HB = np.asarray(HB_array)
    P_A = np.clip(P_A_array, 1e-6, 1-1e-6)

    if initial_guess is None:
        uHA_init = np.mean(HB)
        b_init = 0.1
    else:
        uHA_init, b_init = initial_guess

    def model_func(HB, b, uHA):
        return 1 / (1 + np.exp(-b * (uHA - HB)))

    try:
        popt, _ = curve_fit(
            f=model_func,
            xdata=HB,
            ydata=P_A,
            p0=[b_init, uHA_init],
            bounds=([0.001, -np.inf], [10.0, np.inf]),
            maxfev=5000,
            method='trf'
        )
        b_fit, uHA_fit = popt
        return uHA_fit, b_fit
    except:
        return np.nan, np.nan

# ---------------------------
# 主程序
# ---------------------------
if __name__ == "__main__":
    # 参数设置
    HA_list = [25, 50, 75, 100]
    HB_array = np.linspace(10, 150, 20)
    alpha = 0.8
    gamma = 0.61
    lambd = 0.28
    is_norm = True

    verbose = False

    # 每个 HA 对应 pHA 序列
    pHA_list_list = [np.round(np.linspace(0.0, 1.0, 20), 2) for _ in HA_list]

    # 生成数据
    print("Generating CPT data...")
    data = generate_cpt_data(HA_list, HB_array, pHA_list_list, alpha=alpha, gamma=gamma, lambd=lambd)
    if verbose:
        print(data)
    # 拟合结果存储
    results = {ha: {'pHA': [], 'uHA': []} for ha in HA_list}

    print("Fitting uHA for each condition...")
    for (HA, pHA), dat in data.items():
        uHA_fit, b_fit = fit_uHA(dat['HB_array'], dat['P_A_array'])
        if not np.isnan(uHA_fit):
            results[HA]['pHA'].append(pHA)
            results[HA]['uHA'].append(uHA_fit)
        else:
            print(f"Warning: Failed to fit uHA for HA={HA}, pHA={pHA}")

    # 绘图
    plt.figure(figsize=(9, 6))
    for HA in HA_list:
        pHA_vals = np.array(results[HA]['pHA'])
        uHA_vals = np.array(results[HA]['uHA'])
        idx = np.argsort(pHA_vals)
        pHA_vals = pHA_vals[idx]
        uHA_vals = uHA_vals[idx]

        if is_norm:
            # 归一化：uHA 曲线到 0~1 范围
            min_val = uHA_vals.min()
            uHA_vals_norm = uHA_vals / HA
            y_label = "Normalized uHA"
        else:
            uHA_vals_norm = uHA_vals
            ref_vals = pHA_vals * HA
            y_label = "Fitted uHA (Absolute)"

        # 拟合平滑曲线
        if len(pHA_vals) > 2:
            spline = UnivariateSpline(pHA_vals, uHA_vals_norm, s=0.001)
            pHA_smooth = np.linspace(pHA_vals.min(), pHA_vals.max(), 100)
            plt.plot(pHA_smooth, spline(pHA_smooth), label=f'Fitted (HA={HA})')
        else:
            plt.plot(pHA_vals, uHA_vals_norm, 'o-', label=f'Fitted (HA={HA})')

        # 添加参考线
        if not is_norm:
            plt.plot(pHA_vals, ref_vals, '--', color='gray', alpha=0.7, label=f'Reference (HA={HA})')

    if is_norm:
        # 全局参考线 y=x
        plt.plot([0, 1], [0, 1], '--', color='gray', alpha=0.7, label='Reference y=x')
        plt.ylim(-0.2, 1)  # y 轴固定在 0-1 范围

    plt.xlabel("pHA (Objective Probability)")
    plt.ylabel(y_label)
    plt.title("Subjective Utility vs. Probability (CPT Simulation)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()