# -*- coding: utf-8 -*-
"""
Created on Thu Apr 11 13:22:22 2024

@author: dinos
"""

from random import sample
import random


import numpy as np
import pandas as pd

pH_set=[.1,.2,.3,.4,.5,.6,.7,.8,.9,]

more_pH = True
if more_pH:
    pH_set.extend([.05, .15, .25, .35, .45, .55, .65, .75, .85, .95])

tmp=[-7,-6,-5,-4,-3,-2,2,3,4,5,6,7,8]

def round10(x):
    """四舍五入到10的倍数并限制在0-500"""
    return int(min(max(round(x / 10) * 10, 0), 800))

def LotteryA():
    # 决定 pHA
    pHA = sample(pH_set, 1)[0]

    LA = 0
    r = np.random.rand()

    if r < 0.6:  # 50%
        HA = round10(np.random.uniform(10, 100))
    elif r < 0.8:  # 30%
        HA = round10(np.random.uniform(10, 400))
    else:  # 20%
        HA = round10(np.random.uniform(10, 800))

    EVA = round(LA * (1 - pHA) + HA * pHA)

    # 投注次数和形状
    p = np.random.uniform(0,1)
    if p <= 0.6:
        LotNumA = 1
        LotShapeA = '-'
    elif p <= 0.8:
        temp2 = sample(tmp,1)[0]
        LotNumA = abs(temp2)
        LotShapeA = 2 if temp2>0 else 3
    else:
        LotNumA = sample([3,5,7,9],1)[0]
        LotShapeA = 1

    return [EVA, HA, pHA, LA, LotNumA, LotShapeA]

def LotteryB(EVA, HA, num_B=5):
    notdone = True
    max_dev = max(20, EVA/1.5)

    EV_max = min(EVA + np.random.uniform(0, max_dev), HA)
    EV_min = max(0.1,EVA - np.random.uniform(0, max_dev))
    EVBs = np.linspace(EV_max, EV_min, num_B)
    EVBs = np.round(EVBs).astype(int)

    B_list = []
    for EVB in EVBs:
        pHB = 1
        HB = LB = EVB  # 这里简化为单点分布
        # 投注次数和形状
        p = np.random.uniform(0,1)
        if p <= 0.5:
            LotNumB = 1
            LotShapeB = '-'
        elif p <= 0.75:
            temp2 = sample(tmp,1)[0]
            LotNumB = abs(temp2)
            LotShapeB = 2 if temp2>0 else 3
        else:
            LotNumB = sample([3,5,7,9],1)[0]
            LotShapeB = 1
        B_list.append([HB, pHB, LB, LotNumB, LotShapeB])


    return B_list



def ProblemGeneration_Lu(data_range=None):
    A = LotteryA()
    num_B = np.random.randint(10, 20)  # 5–15 个 B
    B_list = LotteryB(A[0], A[1], num_B=num_B)

    gambles = []
    for B in B_list:
        Corr = np.random.choice([-1,0,1],p=[.1,.8,.1])
        Amb = np.random.choice([0,1],p=[.8,.2])
        gambles.append(np.array(A[1:] + B + [Corr] + [Amb]))

    return gambles


# 测试
if __name__ == "__main__":
    gambles = ProblemGeneration_Lu()





