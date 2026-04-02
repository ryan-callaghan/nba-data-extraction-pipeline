# Week 4 Baseline Evaluation Summary

```text
         model_name   candidate_name      split   C solver  accuracy  roc_auc  log_loss  brier_score  precision   recall       f1  ece_10_bin hidden_layer_sizes  alpha  learning_rate_init  n_estimators  max_depth  min_samples_leaf
logistic_regression       logreg_c03       test 0.3  lbfgs  0.587907 0.628438  0.677266     0.241419   0.583414 0.614837 0.598714    0.060892                NaN    NaN                 NaN           NaN        NaN               NaN
logistic_regression       logreg_c03 validation 0.3  lbfgs  0.594368 0.637461  0.671857     0.238497   0.592577 0.604044 0.598256    0.051677                NaN    NaN                 NaN           NaN        NaN               NaN
                mlp       mlp_128_64       test NaN    NaN  0.589736 0.630441  0.681513     0.242804   0.573449 0.700610 0.630683    0.064659          (128, 64) 0.0005              0.0005           NaN        NaN               NaN
                mlp       mlp_128_64 validation NaN    NaN  0.597739 0.635647  0.669909     0.237161   0.596026 0.606654 0.601293    0.024034          (128, 64) 0.0005              0.0005           NaN        NaN               NaN
      random_forest rf_depth18_leaf3       test NaN    NaN  0.585874 0.624737  0.671775     0.239387   0.577880 0.637195 0.606090    0.034293                NaN    NaN                 NaN         400.0       18.0               3.0
      random_forest rf_depth18_leaf3 validation NaN    NaN  0.596325 0.636305  0.665396     0.236401   0.592023 0.619700 0.605546    0.023312                NaN    NaN                 NaN         400.0       18.0               3.0
```