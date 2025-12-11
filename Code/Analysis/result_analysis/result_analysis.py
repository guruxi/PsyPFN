import pandas as pd

data_path = '../all_results/baseline_2_1_tabpfn_nobeast.csv'

# data_path = '../all_results/baseline_3_1_tabpfn_hab22_nobeast.csv'

data_path = '../all_results/baseline_3_2_tabpfn_syn_advanced_nobeast.csv'

# data_path = '../all_results/baseline_3_3_tabpfn_moe_naive_syn_advanced_2_nobeast_PosAndNeg2.csv'

data_path = '../Lu2025_evaluation/lu2025_results/Lu2025_2.3_ML_xgboost_all_beastgb.csv'
"""
in Psy2025:
PsyPFN
   subsample_rate       MSE       NLL
0             0.1  0.237216  1.405685
1             0.2  0.182872  0.655726
2             0.3  0.162395  0.534747
3             0.4  0.151926  0.490681
4             0.5  0.147118  0.469507
5             0.6  0.139998  0.446740
6             0.7  0.136326  0.436741
7             0.8  0.133937  0.429315
8             0.9  0.131780  0.416873
9             1.0  0.129703  0.409190
PsyPFN-HAB22:
   subsample_rate       MSE       NLL
0             0.1  0.226257  1.380552
1             0.2  0.177332  0.641523
2             0.3  0.162719  0.537790
3             0.4  0.153642  0.496507
4             0.5  0.149263  0.477176
5             0.6  0.144441  0.461807
6             0.7  0.141166  0.450459
7             0.8  0.138916  0.443540
8             0.9  0.136149  0.432025
9             1.0  0.134500  0.426331
"""
data_path = '../Psy2025_evaluation/analysis/results/human_study_2.1_kfold.csv'

"""
Pachur17
PsyPFN
   subsample_rate       MSE       NLL
0            0.09  0.258705  0.769714
1            0.18  0.229167  0.663486
2            0.27  0.213070  0.620243
3            0.36  0.205525  0.601789
4            0.45  0.198198  0.582785
5            0.54  0.195627  0.575942
6            0.63  0.193161  0.569091
7            0.72  0.190410  0.561110
8            0.81  0.188024  0.555316
9            0.90  0.186709  0.551942
PsyPFN-HAB22:
   subsample_rate       MSE       NLL
0            0.09  0.241288  0.705737
1            0.18  0.232036  0.657448
2            0.27  0.223902  0.639180
3            0.36  0.217446  0.623891
4            0.45  0.209297  0.605714
5            0.54  0.206556  0.598556
6            0.63  0.203185  0.590897
7            0.72  0.200399  0.584091
8            0.81  0.198852  0.580448
9            0.90  0.196741  0.575150
PsyPFN

"""
data_path = '../all_results/baseline_3_2_tabpfn_syn_advanced_nobeast.csv'
# data_path = '../all_results/baseline_3_1_tabpfn_hab22_nobeast.csv'
data_path = '../all_results/baseline_3_1_tabpfn_hab22_larger_nobeast.csv'

df = pd.read_csv(data_path)

# df = df[~df["subj"].str.startswith("Stewart15_1C_uniform")]

test_ml = False
test_pachur17 = True
if test_pachur17:
    df = df[df["subj"].str.startswith("Pachur17")]

if test_ml:
    result = (
        df[["MSE", "NLL"]]
          .mean()
          .reset_index()
    )

    print(result)
else:
    result = (
        df.groupby("subsample_rate")[["MSE", "NLL"]]
          .mean()
          .reset_index()
    )

    print(result)

"""
subset_data <- HAB22[grepl("^Ere", HAB22$dataset), ]
mean_choice <- aggregate(choice ~ dataset + subject, data = subset_data, FUN = mean)
mean_choice
library(ggplot2)

ggplot(mean_choice, aes(x = choice)) +
  geom_histogram(binwidth = 0.01, fill = "skyblue", color = "black") +
  scale_x_continuous(limits = c(0, 1)) +  # 横轴固定 0-1
  labs(
    x = "每个 subject 的平均 choice",
    y = "subject 数量",
    title = "Subject 平均 choice 分布 (0-1 横轴)"
  ) +
  theme_minimal()
  
2.1
   subsample_rate       MSE       NLL
0            0.09  0.230116  0.893113
1            0.18  0.193460  0.599678
2            0.27  0.177437  0.537191
3            0.36  0.170194  0.514131
4            0.45  0.163839  0.495469
5            0.54  0.159680  0.483689
6            0.63  0.157305  0.476878
7            0.72  0.154293  0.469058
8            0.81  0.153115  0.465634
9            0.90  0.150989  0.460006
Pachur17:
   subsample_rate       MSE       NLL
0            0.09  0.259793  0.773467
1            0.18  0.229848  0.659662
2            0.27  0.215754  0.624806
3            0.36  0.207725  0.605760
4            0.45  0.199876  0.587032
5            0.54  0.197598  0.581284
6            0.63  0.196002  0.578261
7            0.72  0.191980  0.567047
8            0.81  0.189340  0.559816
9            0.90  0.187994  0.557081

2.2
                             model_name       MSE       NLL
0                      CPTwithValueNorm  0.162464  0.514614
1                        CPTwithVarNorm  0.174756  0.574949
2      CumulativeProspectTheoryLBWModel  0.180672  0.603759
3         CumulativeProspectTheoryModel  0.180276  0.585251
4   CumulativeProspectTheoryPrelecModel  0.175724  0.588276
5       DualSystemsExpectedUtilityModel  0.185929  0.604160
6    OddsBasedSubjectiveWeightedUtility  0.164951  0.535625
7                   ProspectTheoryModel  0.181891  0.587297
8       ProspectiveReferenceTheoryModel  0.196464  0.598613
9        SubjectiveExpectedUtilityModel  0.176300  0.566809
10     TransferOfAttentionExchangeModel  0.178254  0.569450
11                   VentureTheoryModel  0.198465  0.646884



3.1 
Pachur17:
   subsample_rate       MSE       NLL
0            0.09  0.223280  0.665090
1            0.18  0.209837  0.607477
2            0.27  0.200959  0.586541
3            0.36  0.197024  0.576153
4            0.45  0.192620  0.566502
5            0.54  0.191717  0.563798
6            0.63  0.188763  0.556649
7            0.72  0.187675  0.553804
8            0.81  0.186653  0.550970
9            0.90  0.185633  0.548434

3.2
   subsample_rate       MSE       NLL
0            0.09  0.217165  0.860167
1            0.18  0.184465  0.576884
2            0.27  0.171861  0.522995
3            0.36  0.165041  0.500554
4            0.45  0.160864  0.488396
5            0.54  0.157751  0.479160
6            0.63  0.155644  0.472967
7            0.72  0.153596  0.466984
8            0.81  0.152548  0.463912
9            0.90  0.151214  0.460438
Pachur17:
   subsample_rate       MSE       NLL
0            0.09  0.237985  0.716417
1            0.18  0.214858  0.626499
2            0.27  0.201744  0.592855
3            0.36  0.196722  0.579396
4            0.45  0.191165  0.565165
5            0.54  0.188524  0.557426
6            0.63  0.187631  0.554485
7            0.72  0.184663  0.546245
8            0.81  0.183051  0.542219
9            0.90  0.182030  0.539516

3.3 
   subsample_rate       MSE       NLL
0            0.09  0.216631  0.860216
1            0.18  0.184157  0.577472
2            0.27  0.171073  0.522102
3            0.36  0.164181  0.499605
4            0.45  0.159768  0.486114
5            0.54  0.156448  0.476064
6            0.63  0.154386  0.469541
7            0.72  0.152443  0.463749
8            0.81  0.151323  0.460254
9            0.90  0.149960  0.456496



"""