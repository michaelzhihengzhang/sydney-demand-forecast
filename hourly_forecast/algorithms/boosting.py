"""Fixed CPU configurations for the hourly regression comparison."""

from sklearn.ensemble import HistGradientBoostingRegressor


def histgb():
    return HistGradientBoostingRegressor(
        max_iter=90, max_leaf_nodes=15, min_samples_leaf=35,
        learning_rate=0.08, l2_regularization=2, early_stopping=False, random_state=42,
    )


def xgboost():
    from xgboost import XGBRegressor

    return XGBRegressor(
        objective="reg:squarederror", tree_method="hist", grow_policy="lossguide",
        n_estimators=90, max_leaves=15, max_depth=0, min_child_weight=35,
        learning_rate=0.08, reg_lambda=2, n_jobs=1, random_state=42,
    )


def lightgbm():
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        objective="regression", n_estimators=90, num_leaves=15, min_child_samples=35,
        learning_rate=0.08, reg_lambda=2, n_jobs=1, random_state=42,
        force_col_wise=True, verbosity=-1,
    )
