import math
import random
import warnings
from typing import Dict, Any, List
import numpy as np
from abc import ABC, abstractmethod

from scipy.stats import truncnorm

import warnings
warnings.filterwarnings("ignore")

# --- 基类 ---
class DecisionModel(ABC):
    def __init__(self, parameters: Dict[str, Any] = None):
        self.parameters = parameters or {}
        self.u_lamda_ = 1
        self.u_alpha = 1
        self.w_gamma = 1
        self.w_delta_0 = 1
        self.has_additional_params = False
        self.additional_params = {}

    @abstractmethod
    def utility(self, option: Dict[str, List[float]]) -> float:
        pass

    def set_params(self, params):
        u_lamda_, u_alpha, w_gamma, w_delta_0 = params
        self.u_lamda_ = u_lamda_
        self.u_alpha = u_alpha
        self.w_gamma = w_gamma
        self.w_delta_0 = w_delta_0

    def set_additional_params(self, params):
        num_additional_params = len(params)
        keys = list(params.keys())
        for i in range(num_additional_params):
            self.additional_params[keys[i]] = params[keys[i]]


    def evaluate(self, option_a: Dict[str, List[float]], option_b: Dict[str, List[float]]) -> Dict[str, float]:
        ua = self.utility(option_a)
        ub = self.utility(option_b)
        return {"U(A)": ua, "U(B)": ub}

# --- 通用函数 ---
def cal_u_pt(x, lambda_=1.0, alpha=1.0):
    return np.sign(x) * (lambda_**(1*(x < 0))) * np.abs(x)**alpha

'''
def log_odds(p, gamma=1.0, delta_0=1.0):
    p_ = np.clip(p, 1e-9, 1 - 1e-9)  # 避免 log(0) 和 log(1)
    return gamma * np.log(p_ / (1 - p_)) + np.log(delta_0 * 10)

def cal_w_(p, gamma=1.0, delta_0=1.0):
    l_wp = log_odds(p, gamma, delta_0)
    return 1 / (1 + np.exp(-l_wp))
'''

def cal_w(p, gamma=1.0, delta_0=1.0):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    numerator = delta_0 * (p ** gamma)
    denominator = numerator + ((1 - p) ** gamma)
    return numerator / denominator


def cal_w_v(p, x, tau=1.0, theta=1.0, beta=1.0, sigma=1.0):
    x1, x2, y1, y2 = x

    # 计算最大正收益和最小负收益
    x_pos = max(max(x1, x2), 1e-12)  # x 的最大正收益
    y_pos = max(max(y1, y2), 1e-12)  # y 的最大正收益
    x_neg = min(min(x1, x2), -1e-12)  # x 的最小负收益
    y_neg = min(min(y1, y2), -1e-12)  # y 的最小负收益

    # 确定 x 的符号
    if x1 >= 0:
        # 对于正收益
        t = 1 - tau * abs(x1 / max(x_pos, y_pos))
        b = 1 + beta * abs(x1 / max(x_pos, y_pos))
    else:
        # 对于负收益
        t = 1 - theta * abs(x1 / min(x_neg, y_neg))
        b = 1 - sigma * abs(x1 / min(x_neg, y_neg))

    # 处理边界情况：避免 ln(0) 和 ln(1)
    if p == 0 or p == 1:
        return p  # 直接返回概率本身

    # 计算概率权重
    tmp = np.clip(-b * (-np.log(p)) ** t, -500, 500)
    w_v = np.exp(tmp)

    return w_v


def cal_w_lbw_plus(p, tau=1.0, delta=1.0):
    numerator = delta * (p ** tau)
    denominator = numerator + ((1 - p) ** tau)
    return numerator / denominator

def cal_w_lbw_minus(p, mu=1.0, theta=1.0):
    numerator = mu * (p ** theta)
    denominator = numerator + ((1 - p) ** theta)
    return numerator / denominator


def cal_w_k(p, tau=1.0):
    return (p ** tau) / (p ** tau + (1 - p) ** tau)


class SimulatedSubject:
    def __init__(self):
        self.u_lamda_ = 1.0
        self.u_alpha = 1.0
        self.w_gamma = 1.0
        self.w_delta_0 = 1.0
        self.decision_model = None
        self.T = 1.0
        self.subj_id = None

        self.additional_params = {}
        # self.heuristic_models = ['PriorityHeuristic']


    def sample(self, mean, lower, upper, std, size=1):
        a, b = (lower - mean) / std, (upper - mean) / std
        sample_nums = truncnorm.rvs(a, b, loc=mean, scale=std, size=size)
        if len(sample_nums) == 1:
            sample_nums = sample_nums[0]
        return sample_nums

    def set_params(self, sampling_range=1.0):
        self.u_lamda_ = self.sample(mean=2, lower=0, upper=10, std=1*sampling_range)
        self.u_alpha = self.sample(mean=0.9, lower=0, upper=4, std=0.2*sampling_range)
        self.w_gamma = self.sample(mean=0.8, lower=0, upper=4, std=0.5*sampling_range)
        self.w_delta_0 = self.sample(mean=0, lower=-4, upper=4, std=0.5*sampling_range)
        self.T = self.sample(mean=1, lower=0.1, upper=5, std=0.5*sampling_range)


    def set_fitted_params(self, dist):
        self.u_lamda_ = self.sample(mean=dist['u_lamda_'][0], lower=dist['u_lamda_'][2], upper=dist['u_lamda_'][3], std=dist['u_lamda_'][1])
        self.u_alpha = self.sample(mean=dist['u_alpha'][0], lower=dist['u_alpha'][2], upper=dist['u_alpha'][3], std=dist['u_alpha'][1])
        self.w_gamma = self.sample(mean=dist['w_gamma'][0], lower=dist['w_gamma'][2], upper=dist['w_gamma'][3], std=dist['w_gamma'][1])
        self.w_delta_0 = np.exp(self.sample(mean=dist['w_delta_0'][0], lower=dist['w_delta_0'][2], upper=dist['w_delta_0'][3], std=dist['w_delta_0'][1]))
        self.w_delta_0 = np.exp(self.sample(mean=dist['T'][0], lower=dist['T'][2], upper=dist['T'][3], std=dist['T'][1]))

        if '0_extra' in dist.keys():
            extra_params_0 = self.sample(mean=dist['0_extra'][0], lower=dist['0_extra'][2], upper=dist['0_extra'][3], std=dist['0_extra'][1])
            if '1_extra' in dist.keys():
                extra_params_1 = self.sample(mean=dist['1_extra'][0], lower=dist['1_extra'][2],
                                             upper=dist['1_extra'][3], std=dist['1_extra'][1])

        if self.decision_model.has_additional_params:
            keys = self.decision_model.additional_params.keys()
            keys = list(keys)

            self.additional_params = {keys[0]: extra_params_0}
            if len(keys) != 1:
                self.additional_params[keys[1]] = extra_params_1

            self.decision_model.set_additional_params(self.additional_params)

        self.decision_model.set_params([self.u_lamda_, self.u_alpha, self.w_gamma, self.w_delta_0])


    def set_decision_model(self, model: DecisionModel):
        self.decision_model = model
        self.decision_model.set_params([self.u_lamda_, self.u_alpha, self.w_gamma, self.w_delta_0])
        self.decision_model.set_additional_params(self.additional_params)


    def get_params(self):
        if self.decision_model.has_additional_params:
            return ([self.u_lamda_, self.u_alpha, self.w_gamma, self.w_delta_0, self.T, self.decision_model.__class__.__name__, self.subj_id]
                    + list(self.decision_model.additional_params.values()))
        else:
            return [self.u_lamda_, self.u_alpha, self.w_gamma, self.w_delta_0, self.T, self.decision_model.__class__.__name__, self.subj_id]


    def get_lottery_dict(self, Ha, pHa, La, Hb, pHb, Lb, is_option_a):
        if is_option_a:
            payoffs = [Ha, La]
            probabilities = [pHa, 1 - pHa]
            benchmarks = [Hb, Lb]
            benchmark_probabilities = [pHb, 1 - pHb]
        else:
            payoffs = [Hb, Lb]
            probabilities = [pHb, 1 - pHb]
            benchmarks = [Ha, La]
            benchmark_probabilities = [pHa, 1 - pHa]
        return {
            "payoffs": payoffs,
            "probabilities": probabilities,
            "benchmarks": benchmarks,
            "benchmark_probabilities": benchmark_probabilities
        }

    def get_utility(self, data_col):
        Ha, pHa, La, Hb, pHb, Lb = data_col
        option_A = self.get_lottery_dict(Ha, pHa, La, Hb, pHb, Lb, is_option_a=True)
        option_B = self.get_lottery_dict(Ha, pHa, La, Hb, pHb, Lb, is_option_a=False)

        UA = self.decision_model.utility(option_A)
        UB = self.decision_model.utility(option_B)

        return UA, UB

    def get_choice(self, UA, UB):
        diff = UB - UA
        p = 1 / (1 + np.exp(-np.exp(self.T) * diff))
        return 1 if np.random.uniform() < p else 0

    def get_pipeline(self, option_A, option_B, params):
        self.u_lamda_ = params[0]
        self.u_alpha = params[1]
        self.w_gamma = params[2]
        self.w_delta_0 = params[3]
        self.T = params[4]
        self.decision_model.set_params([self.u_lamda_, self.u_alpha, self.w_gamma, self.w_delta_0])

        self.decision_model.set_additional_params(self.additional_params)

        if self.decision_model.has_additional_params:
            keys = self.decision_model.additional_params.keys()
            keys = list(keys)

            self.additional_params = {keys[0]: params[5]}
            if len(keys) != 1:
                self.additional_params[keys[1]] = params[6]

            self.decision_model.set_additional_params(self.additional_params)

        UA = self.decision_model.utility(option_A)
        UB = self.decision_model.utility(option_B)

        diff = UB - UA

        # diff = UA-UB
        T = np.clip(-np.exp(self.T) * diff, -500, 500)
        p = 1 / (1 + np.exp(T))

        # print(option_A)
        # print(f'u_alpha:{self.u_alpha}, UA: {UA}, UB: {UB}, diff: {diff}, p: {p}')
        # Heuristic Model Noise
        # if self.decision_model.__class__.__name__ in self.heuristic_models:
        #    p = self.u_lamda_ * p + (1 - self.u_lamda_) * 0.5

        return p


""" Elite 1 with cal_u and cal_w_p"""
class CumulativeProspectTheoryPrelecModel(DecisionModel):
    def __init__(self):
        super().__init__()
        self.has_additional_params = True
        self.additional_params = {
            'tau': 1.0,
            'theta': 1.0,
        }

    def utility(self, option):
        tau = self.additional_params['tau']
        theta = self.additional_params['theta']

        p1, p2 = option["probabilities"]
        x1, x2 = option["payoffs"]

        u_x1 = cal_u_pt(x1, lambda_=self.u_lamda_, alpha=self.u_alpha)
        u_x2 = cal_u_pt(x2, lambda_=self.u_lamda_, alpha=self.u_alpha)

        if 0 <= x2 <= x1:
            # Prelec's weighting for positive probabilities
            w_p1 = np.exp(-( self.w_gamma * (-np.log(p1))**tau))
            return w_p1 * u_x1 + (1 - w_p1) * u_x2
        elif x2 < 0 < x1:
            # Prelec's weighting for positive and negative probabilities
            w_p1 = np.exp(-( self.w_gamma * (-np.log(p1))**tau))
            w_p2 = np.exp(-( self.w_delta_0 * (-np.log(p2))**theta))
            return w_p1 * u_x1 + w_p2 * u_x2
        else:
            # Prelec's weighting for negative probabilities

            w_p2 = np.exp(-( self.w_delta_0 * (-np.log(max(p2, 1e-12)))**theta))
            return (1 - w_p2) * u_x1 + w_p2 * u_x2


""" Elite 2 with cal_u and cal_w_lbw"""
class CumulativeProspectTheoryLBWModel(DecisionModel):
    def __init__(self):
        super().__init__()
        self.has_additional_params = True
        self.additional_params = {
            'mu': 1.0,
            'theta': 1.0,
        }

    def utility(self, option):
        p1, p2 = option["probabilities"]
        x1, x2 = option["payoffs"]

        p1 = np.clip(p1, 1e-8, 1 - 1e-8)
        p2 = np.clip(p2, 1e-8, 1 - 1e-8)

        tau = self.w_gamma
        delta = self.w_delta_0
        mu = self.additional_params['mu']
        theta = self.additional_params['theta']

        u_x1 = cal_u_pt(x1, lambda_=self.u_lamda_, alpha=self.u_alpha)
        u_x2 = cal_u_pt(x2, lambda_=self.u_lamda_, alpha=self.u_alpha)

        if 0 <= x2 <= x1:
            w_lbw_plus_p1 = cal_w_lbw_plus(p1, tau, delta)
            utility = w_lbw_plus_p1 * u_x1 + (1 - w_lbw_plus_p1) * u_x2
        elif x2 < 0 < x1:
            w_lbw_plus_p1 = cal_w_lbw_plus(p1, tau, delta)
            w_lbw_minus_p2 = cal_w_lbw_minus(p2, mu, theta)
            utility = w_lbw_plus_p1 * u_x1 + w_lbw_minus_p2 * u_x2
        else:
            w_lbw_minus_p2 = cal_w_lbw_minus(p2, mu, theta)
            utility = (1 - w_lbw_minus_p2) * u_x1 + w_lbw_minus_p2 * u_x2


        return utility


""" Elite 3"""
class TransferOfAttentionExchangeModel(DecisionModel):
    def __init__(self):
        super().__init__()
        self.has_additional_params = True
        self.additional_params = {
            'tau': 1.0,
            'kappa': 1.0,
        }

    def utility(self, option):
        tau = self.additional_params["tau"]
        kappa = self.additional_params["kappa"]

        p1, p2 = option["probabilities"]
        x1, x2 = option["payoffs"]

        u_x1 = cal_u_pt(x1, lambda_=self.u_lamda_, alpha=self.u_alpha)
        u_x2 = cal_u_pt(x2, lambda_=self.u_lamda_, alpha=self.u_alpha)

        numerator = (p1**tau - (kappa / 3) * p2**tau) * u_x1 + (p2**tau + (kappa / 3) * p1**tau) * u_x2
        denominator = p1**tau + p2**tau

        return numerator / denominator if denominator != 0 else 0.0


""" Elite 4"""
class OddsBasedSubjectiveWeightedUtility(DecisionModel):
    def utility(self, option):
        weights = [cal_w_k(p, tau=self.w_gamma) for p in option["probabilities"]]
        numerator = sum(wi * cal_u_pt(x, lambda_=self.u_lamda_, alpha=self.u_alpha) for wi, x in zip(weights, option["payoffs"]))
        denominator = sum(weights)
        return numerator / denominator if denominator != 0 else 0.0


""" Elite 5, with cal_u and cal_w_v"""
class VentureTheoryModel(DecisionModel):
    def __init__(self):
        super().__init__()
        self.has_additional_params = True
        self.additional_params = {
            'beta': 1.0,
            'sigma': 1.0,
        }

    def utility(self, option):
        payoffs = option["payoffs"]
        benchmarks = option.get("benchmarks", [])  # 需要提供基准收益 y_j
        probs = option["probabilities"]
        benchmark_probs = option.get("benchmark_probabilities", [])  # 需要提供基准概率 q_j

        x1, x2 = payoffs
        y1, y2 = benchmarks
        p1, p2 = probs
        q1, q2 = benchmark_probs

        tau = self.w_gamma
        theta = self.w_delta_0
        beta = self.additional_params["beta"]
        sigma = self.additional_params["sigma"]

        u_x1 = cal_u_pt(x1, lambda_=self.u_lamda_, alpha=self.u_alpha)
        u_x2 = cal_u_pt(x2, lambda_=self.u_lamda_, alpha=self.u_alpha)

        w_p1 = cal_w_v(p1, [x1, x2, y1, y2], tau=tau, theta=theta, beta=beta, sigma=sigma)
        w_p2 = cal_w_v(p2, [x1, x2, y1, y2], tau=tau, theta=theta, beta=beta, sigma=sigma)

        total_utility = u_x1 * w_p1 + u_x2 * w_p2

        return total_utility


""" Elite 6"""
class SubjectiveExpectedUtilityModel(DecisionModel):
    def utility(self, option):
        return sum(cal_w(p, gamma=self.w_gamma, delta_0=self.w_delta_0) * cal_u_pt(x, lambda_=self.u_lamda_, alpha=self.u_alpha) for p, x in zip(option["probabilities"], option["payoffs"]))


""" Elite 7 u_p"""
class DualSystemsExpectedUtilityModel(DecisionModel):
    def __init__(self):
        super().__init__()
        self.has_additional_params = True
        self.additional_params = {
            'mu': 0.5,
            'kappa': 1.0,
        }

    def utility(self, option):
        mu = self.additional_params["mu"]
        kappa = self.additional_params["kappa"]

        probabilities = option["probabilities"]
        payoffs = option["payoffs"]

        # 预期效用部分
        expected_utility = sum(p * cal_u_pt(x, lambda_=1, alpha=self.u_alpha) for p, x in zip(probabilities, payoffs))

        # 双系统调整部分
        adjusted_utilities = [
            (mu + (1 - mu) * p) * cal_u_pt(x, lambda_=1, alpha=self.u_alpha)
            for p, x in zip(probabilities, payoffs)
        ]
        dual_systems_utility = kappa * sum(adjusted_utilities)

        return expected_utility + dual_systems_utility


""" Elite 8"""
class ProspectiveReferenceTheoryModel(DecisionModel):
    def __init__(self):
        super().__init__()
        self.has_additional_params = True
        self.additional_params = {
            'mu': 0.5,
        }
    def utility(self, option):
        mu = self.additional_params["mu"]

        probabilities = option["probabilities"]
        payoffs = option["payoffs"]

        total_utility = 0.0
        for p, x in zip(probabilities, payoffs):
            # 权重调整
            adjusted_weight = (1 - mu) * p + (mu / 2)
            # 效用函数
            u_x = cal_u_pt(x, lambda_=self.u_lamda_, alpha=self.u_alpha)
            total_utility += adjusted_weight * u_x

        return total_utility


""" Elite 9"""
class CumulativeProspectTheoryModel(DecisionModel):
    def utility(self, option):
        probabilities = option["probabilities"]
        payoffs = option["payoffs"]

        # 假设选项只有两个结果
        p1, p2 = probabilities
        x1, x2 = payoffs

        # 效用函数
        u_x1 = cal_u_pt(x1, lambda_=self.u_lamda_, alpha=self.u_alpha)
        u_x2 = cal_u_pt(x2, lambda_=self.u_lamda_, alpha=self.u_alpha)

        #print(f'payoffs: {payoffs}, probabilities: {probabilities}, u_x1: {u_x1}, u_x2: {u_x2}, alpha: {self.u_alpha}, gamma: {self.w_gamma}, delta_0: {self.w_delta_0}')

        if 0 <= x2:
            # 情况 1：0 ≤ x2 ≤ x1
            w_p1 = cal_w(p1, gamma=self.w_gamma, delta_0=self.w_delta_0)
            return w_p1 * u_x1 + (1 - w_p1) * u_x2
        elif x2 < 0:
            # 情况 2：x2 < 0 < x1
            w_p1 = cal_w(p1, gamma=self.w_gamma, delta_0=self.w_delta_0)
            w_p2 = cal_w(p2, gamma=self.w_gamma, delta_0=self.w_delta_0)
            return w_p1 * u_x1 + w_p2 * u_x2
        else:
            # 情况 3：x2 ≤ x1 ≤ 0
            w_p2 = cal_w(p2, gamma=self.w_gamma, delta_0=self.w_delta_0)
            return (1 - w_p2) * u_x1 + w_p2 * u_x2


""" Elite 10"""
class ProspectTheoryModel(DecisionModel):
    def utility(self, option):

        probabilities = option["probabilities"]
        payoffs = option["payoffs"]

        # 假设选项只有两个结果
        p1, p2 = probabilities
        x1, x2 = payoffs

        # 效用函数
        u_x1 = cal_u_pt(x1, lambda_=self.u_lamda_, alpha=self.u_alpha)
        u_x2 = cal_u_pt(x2, lambda_=self.u_lamda_, alpha=self.u_alpha)

        if x1 > 0:
            # 正收益部分
            w_p1 = cal_w(p1, gamma=self.w_gamma, delta_0=self.w_delta_0)
            return w_p1 * (u_x1 - u_x2) + u_x2
        else:
            # 负收益部分
            w_p2 = cal_w(p2, gamma=self.w_gamma, delta_0=self.w_delta_0)
            return u_x1 + w_p2 * (u_x2 - u_x1)


"""
# Elite 13
class CPTwithVarNorm(DecisionModel):
    def utility(self, option):
        payoffs = option["payoffs"]
        benchmarks = option.get("benchmarks", [])  # 需要提供基准收益 y_j
        probs = option["probabilities"]
        benchmark_probs = option.get("benchmark_probabilities", [])  # 需要提供基准概率 q_j

        # gamble A
        mu_A = sum(p * x for p, x in zip(probs, payoffs))
        var_A = abs(sum(p * (x ** 2) for p, x in zip(probs, payoffs)) - mu_A ** 2)

        # gamble B
        mu_B = sum(q * y for q, y in zip(benchmark_probs, benchmarks))
        var_B = abs(sum(q * (y ** 2) for q, y in zip(benchmark_probs, benchmarks)) - mu_B ** 2)

        sigma = math.sqrt(var_A + var_B)

        return sum(
            cal_w(p, gamma=self.w_gamma, delta_0=self.w_delta_0) * cal_u_pt(x, lambda_=self.u_lamda_, alpha=self.u_alpha)
            for p, x in zip(option["probabilities"], option["payoffs"])) / (sigma + 1e-8)


# Elite 14
class CPTwithValueNorm(DecisionModel):
    def utility(self, option):
        payoffs = option["payoffs"]
        benchmarks = option.get("benchmarks", [])  # 需要提供基准收益 y_j

        # ---- 1. 计算主观价值 ----
        v_A = [cal_u_pt(x, lambda_=self.u_lamda_, alpha=self.u_alpha) for x in payoffs]
        v_B = [cal_u_pt(y, lambda_=self.u_lamda_, alpha=self.u_alpha) for y in benchmarks]

        # ---- 2. 全局范围 ----
        all_values = v_A + v_B
        denom = (max(all_values) - min(all_values)) if all_values else 1e-9  # 防除零


        return sum(
            cal_w(p, gamma=self.w_gamma, delta_0=self.w_delta_0) * cal_u_pt(x, lambda_=self.u_lamda_, alpha=self.u_alpha)
            for p, x in zip(option["probabilities"], option["payoffs"])) / max(denom, 1e-12)
"""


# Deleted Model



'''
""" Elite 12"""
class SimilarityWithExpectedUtilityEvaluation(DecisionModel):
    def utility(self, option):
        probs = option["probabilities"]
        payoffs = option["payoffs"]
        benchmarks = option.get("benchmarks", [])  # 需要提供基准收益 y_j
        benchmark_probs = option.get("benchmark_probabilities", [])  # 需要提供基准概率 q_j
        alpha = self.parameters.get("alpha", 0.5)
        a_hat = self.parameters.get("a_hat", 0.1)
        a_bar = self.parameters.get("a_bar", 0.2)

        expected_utility_X = sum(p * cal_u(x, lambda_=self.u_lamda_, alpha=self.u_alpha) for p, x in zip(probs, payoffs))
        expected_utility_Y = sum(q * cal_u(y, lambda_=self.u_lamda_, alpha=self.u_alpha) for q, y in zip(benchmark_probs, benchmarks))

        term1 = int(expected_utility_X - expected_utility_Y > alpha)
        term2 = -int(expected_utility_Y - expected_utility_X > alpha)

        # Direct comparison of payoffs and probabilities
        x1, x2 = payoffs
        y1, y2 = benchmarks
        p1, p2 = probs
        q1, q2 = benchmark_probs

        term3 = math.copysign(1, x2 - y2)
        term4 = int(x2 == y2) * math.copysign(1, q2 - p2)
        term5 = int(x1 >= y1) * int(p1 >= q1) - int(x1 <= y1) * int(p1 <= q1)
        term6 = math.copysign(1, int(x2 - y2 >= alpha) - int(y2 - x2 >= alpha))
        term7 = int(abs(x2 - y2) < alpha) * math.copysign(1, q2 - p2) * int(abs(q2 - p2) >= a_bar / 2)
        term8 = int(x1 - y1 > -a_hat) * int(p1 - q1 > -a_bar / 2)
        term9 = -int(x1 - y1 < a_hat) * int(p1 - q1 < a_bar / 2)

        return (term1 + term2 + term3 + term4 + term5 + term6 + term7 + term8 + term9) * 4

""" Elite 11"""
class PriorityHeuristic(DecisionModel):
    def utility(self, option):
        payoffs = option["payoffs"]
        benchmarks = option.get("benchmarks", [])  # 需要提供基准收益 y_j
        probs = option["probabilities"]
        benchmark_probs = option.get("benchmark_probabilities", [])  # 需要提供基准概率 q_j

        x1, x2 = payoffs
        y1, y2 = benchmarks
        p1, p2 = probs
        q1, q2 = benchmark_probs

        # First term: Compare the second payoff difference
        term1 = math.copysign(1, x2 - y2) * int(abs(x2 - y2) > max(x1, y1) / 10) * 4

        # Second term: Compare the first probability difference
        term2 = math.copysign(1, p1 - q1) * int(abs(p1 - q1) > 0.1) * 2

        # Third term: Compare the first payoff difference
        term3 = math.copysign(1, x1 - y1)

        return term1 + term2 + term3

'''
