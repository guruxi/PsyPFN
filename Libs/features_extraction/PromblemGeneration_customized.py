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
    return int(min(max(round(x / 10) * 10, 0), 500))

def LotteryA(data_range):
    # 决定 pHA
    if np.random.uniform(0,1)<.25:
        pHA = 1
    else:
        pHA = sample(pH_set, 1)[0]

    if pHA == 1:
        # 确定性收益
        HA = LA = round10(np.random.uniform(10, 500))
    else:
        # 概率型：LA = 0
        LA = 0
        HA = round10(np.random.uniform(10, 500))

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

def LotteryB(EVA, pHA, data_range):
    notdone = True
    max_dev = 25

    while notdone:
        # 先选 pHB，避免和 pHA 都为1
        if np.random.uniform(0, 1) < .25:
            pHB = 1
        else:
            pHB = sample(pH_set, 1)[0]

        if pHA == 1 and pHB == 1:
            continue

        if pHB == 1:
            HB = LB = round10(np.random.uniform(10, 500))
        elif pHB == 0:
            LB = round10(np.random.uniform(0, 500))
            HB = LB
        else:
            LB = 0
            HB = round10(np.random.uniform(10, 500))

        EVB = round(LB*(1-pHB) + HB*pHB)

        if abs(EVB - EVA) <= max_dev:
            notdone = False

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

    return [HB, pHB, LB, LotNumB, LotShapeB]


def round10_to_50(x):
    return round(x * 10 / 50) * 50

def ProblemGeneration_customized(data_range):
    notDone = True
    while notDone:
        A = LotteryA(data_range)
        B = LotteryB(A[0], A[2], data_range)
        Corr = np.random.choice([-1,0,1],p=[.1,.8,.1])
        Amb = np.random.choice([0,1],p=[.8,.2])
        ###get rid of these generations
        identical = (A==B and Amb==0)
        B1p = (Amb==1 and B[1]==1)
        noVar = (Corr==1 and any(x=='-' for x in [A[5],B[4]]))
        if (identical+B1p+noVar) == 0:
            notDone = False
    # print(A[1:4], end=' ')
    # print(B[:3])
    return np.array(A[1:]+B+[Corr]+[Amb])

'''
n=100
dataSet=pd.DataFrame(np.array([ProblemGeneration(1) for i in range(n)]))

dataSet.columns=['HA','pHA','LA','LotNumA','LotShapeA',
                 'HB','pHB','LB','LotNumB','LotShapeB',
                 'Corr','Amb']

'''




