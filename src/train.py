import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from features import add_oof_contact_rate, build_all_features
from metrics import compute_ndcg_at_10


def norm_zscore(df: pd.DataFrame, col: str) -> pd.Series:
    grp = df.groupby("search_id", sort=False)[col]
    return (df[col] - grp.transform("mean")) / (grp.transform("std").fillna(0.0) + 1e-6)


def main():
    data_dir = Path("data")
    models_dir = Path("models")
    reports_dir = Path("reports")
    sub_dir = Path("submissions")

    for d in (models_dir, reports_dir, sub_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("1. Загрузка данных...")
    train_raw = pd.read_csv(data_dir / "train.csv.gz")
    test_raw = pd.read_csv(data_dir / "test.csv.gz")

    print("2. Генерация признаков (v2 FE + символьный TF-IDF)...")
    train_fe, test_fe = build_all_features(train_raw, test_raw)

    # Временное разбиение: последний день train -> валидация
    val_day = train_fe["day"].max()
    tr_df = train_fe[train_fe["day"] < val_day].copy()
    va_df = train_fe[train_fe["day"] == val_day].copy()

    baseline_ndcg = compute_ndcg_at_10(va_df, score_col="pctr")
    print(f"Baseline (pctr) Val NDCG@10: {baseline_ndcg:.6f}")

    # Оставляем только выдачи с target > 0 и сортируем по search_id
    tr_valid = tr_df.groupby("search_id")["target"].max()
    tr_df = tr_df[tr_df["search_id"].isin(tr_valid[tr_valid > 0].index)].sort_values("search_id").reset_index(drop=True)

    va_valid = va_df.groupby("search_id")["target"].max()
    va_eval = va_df[va_df["search_id"].isin(va_valid[va_valid > 0].index)].sort_values("search_id").reset_index(drop=True)

    # Out-of-Fold конверсия в контакт (target == 3)
    tr_df, [va_eval] = add_oof_contact_rate(tr_df, [va_eval])

    ignore_cols = {"search_id", "item_id", "target", "day", "query", "title"}
    features = [c for c in tr_df.columns if c not in ignore_cols]
    cat_cols = [c for c in ["category", "location_id"] if c in features]

    for c in cat_cols:
        tr_df[c] = tr_df[c].astype(object).fillna("missing").astype(str).astype("category")
        cat_dtype = tr_df[c].dtype
        va_eval[c] = va_eval[c].astype(object).fillna("missing").astype(str).astype(cat_dtype)

    tr_groups = tr_df.groupby("search_id", sort=False).size().values
    va_groups = va_eval.groupby("search_id", sort=False).size().values

    print(f"3. Валидация 3 моделей на {len(features)} признаках...")

    # --- Модель 1: LightGBM (lambdarank) ---
    dtrain = lgb.Dataset(tr_df[features], label=tr_df["target"], group=tr_groups, categorical_feature=cat_cols)
    dval = lgb.Dataset(va_eval[features], label=va_eval["target"], group=va_groups, categorical_feature=cat_cols, reference=dtrain)

    lgb_params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "ndcg_eval_at": [10],
        "lambdarank_truncation_level": 10,
        "label_gain": [0, 1, 2, 3],
        "learning_rate": 0.03,
        "num_leaves": 47,
        "max_depth": 7,
        "min_data_in_leaf": 100,
        "cat_smooth": 40.0,
        "lambda_l1": 1.0,
        "lambda_l2": 5.0,
        "feature_fraction": 0.7,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    lgb_val_model = lgb.train(
        lgb_params, dtrain, num_boost_round=2500, valid_sets=[dval],
        callbacks=[lgb.early_stopping(100), lgb.log_evaluation(250)]
    )
    va_eval["score_lgb"] = lgb_val_model.predict(va_eval[features])
    lgb_ndcg = compute_ndcg_at_10(va_eval, score_col="score_lgb")

    # --- Модель 2: XGBRanker (rank:ndcg) ---
    xgb1_params = dict(
        learning_rate=0.04,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        objective="rank:ndcg",
        ndcg_exp_gain=False,
        eval_metric="ndcg@10",
        enable_categorical=True,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
    xgb1_val_model = xgb.XGBRanker(n_estimators=1500, early_stopping_rounds=80, **xgb1_params)
    xgb1_val_model.fit(
        tr_df[features], tr_df["target"], group=tr_groups,
        eval_set=[(va_eval[features], va_eval["target"])], eval_group=[va_groups], verbose=250
    )
    va_eval["score_xgb1"] = xgb1_val_model.predict(va_eval[features])
    xgb1_ndcg = compute_ndcg_at_10(va_eval, score_col="score_xgb1")

    # --- Модель 3: XGBRanker (rank:pairwise) ---
    xgb2_params = dict(
        learning_rate=0.04,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=10.0,
        objective="rank:pairwise",
        eval_metric="ndcg@10",
        enable_categorical=True,
        tree_method="hist",
        random_state=100,
        n_jobs=-1,
    )
    xgb2_val_model = xgb.XGBRanker(n_estimators=1200, early_stopping_rounds=80, **xgb2_params)
    xgb2_val_model.fit(
        tr_df[features], tr_df["target"], group=tr_groups,
        eval_set=[(va_eval[features], va_eval["target"])], eval_group=[va_groups], verbose=250
    )
    va_eval["score_xgb2"] = xgb2_val_model.predict(va_eval[features])
    xgb2_ndcg = compute_ndcg_at_10(va_eval, score_col="score_xgb2")

    # Подбор весов Z-score ансамбля на валидации
    for col in ["score_lgb", "score_xgb1", "score_xgb2"]:
        va_eval[f"{col}_z"] = norm_zscore(va_eval, col)

    best_ens_ndcg = -1.0
    best_weights = (0.3, 0.5, 0.2)
    for w_lgb in np.linspace(0.0, 1.0, 11):
        for w_x1 in np.linspace(0.0, 1.0 - w_lgb, int(round((1.0 - w_lgb) * 10)) + 1):
            w_x2 = max(0.0, round(1.0 - w_lgb - w_x1, 2))
            va_eval["score_ens"] = (
                w_lgb * va_eval["score_lgb_z"]
                + w_x1 * va_eval["score_xgb1_z"]
                + w_x2 * va_eval["score_xgb2_z"]
            )
            sc = compute_ndcg_at_10(va_eval, score_col="score_ens")
            if sc > best_ens_ndcg:
                best_ens_ndcg = sc
                best_weights = (round(float(w_lgb), 2), round(float(w_x1), 2), round(float(w_x2), 2))

    w_lgb, w_x1, w_x2 = best_weights
    print(f"\nИтог валидации -> LGBM: {lgb_ndcg:.6f} | XGB_ndcg: {xgb1_ndcg:.6f} | XGB_pair: {xgb2_ndcg:.6f}")
    print(f"Ensemble Z-score {best_weights} Val NDCG@10: {best_ens_ndcg:.6f} (+{best_ens_ndcg - baseline_ndcg:.6f})")

    # Сохраняем отчет и важность признаков
    imp = pd.DataFrame({"feature": features, "gain": lgb_val_model.feature_importance(importance_type="gain")})
    imp.sort_values("gain", ascending=False).to_csv(reports_dir / "feature_importance.csv", index=False)

    with open(reports_dir / "validation.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "val_day": int(val_day),
                "baseline_pctr": round(baseline_ndcg, 6),
                "lgbm_ndcg10": round(lgb_ndcg, 6),
                "xgb_ndcg_ndcg10": round(xgb1_ndcg, 6),
                "xgb_pair_ndcg10": round(xgb2_ndcg, 6),
                "ensemble_ndcg10": round(best_ens_ndcg, 6),
                "ensemble_weights": {"lgb": w_lgb, "xgb_ndcg": w_x1, "xgb_pair": w_x2},
            },
            f,
            indent=2,
        )

    print("4. Дообучение финального ансамбля на 100% данных train (включая val_day)...")
    full_valid = train_fe.groupby("search_id")["target"].max()
    full_tr = train_fe[train_fe["search_id"].isin(full_valid[full_valid > 0].index)].sort_values("search_id").reset_index(drop=True)
    full_tr, [test_fe] = add_oof_contact_rate(full_tr, [test_fe])

    for c in cat_cols:
        full_tr[c] = full_tr[c].astype(object).fillna("missing").astype(str).astype("category")
        cat_dtype = full_tr[c].dtype
        test_fe[c] = test_fe[c].astype(object).fillna("missing").astype(str).astype(cat_dtype)

    full_groups = full_tr.groupby("search_id", sort=False).size().values

    lgb_rounds = max(100, int(lgb_val_model.best_iteration * 1.15))
    xgb1_rounds = max(100, int(xgb1_val_model.best_iteration * 1.15))
    xgb2_rounds = max(100, int(xgb2_val_model.best_iteration * 1.15))

    dtrain_full = lgb.Dataset(full_tr[features], label=full_tr["target"], group=full_groups, categorical_feature=cat_cols)
    lgb_final = lgb.train(lgb_params, dtrain_full, num_boost_round=lgb_rounds)
    lgb_final.save_model(str(models_dir / "lgbm_final.txt"))

    xgb1_final = xgb.XGBRanker(n_estimators=xgb1_rounds, **xgb1_params)
    xgb1_final.fit(full_tr[features], full_tr["target"], group=full_groups)
    xgb1_final.save_model(str(models_dir / "xgb_ndcg_final.json"))

    xgb2_final = xgb.XGBRanker(n_estimators=xgb2_rounds, **xgb2_params)
    xgb2_final.fit(full_tr[features], full_tr["target"], group=full_groups)
    xgb2_final.save_model(str(models_dir / "xgb_pair_final.json"))

    print("5. Формирование финального прогноза на test...")
    test_fe["score_lgb"] = lgb_final.predict(test_fe[features])
    test_fe["score_xgb1"] = xgb1_final.predict(test_fe[features])
    test_fe["score_xgb2"] = xgb2_final.predict(test_fe[features])

    test_fe["score"] = (
        w_lgb * norm_zscore(test_fe, "score_lgb")
        + w_x1 * norm_zscore(test_fe, "score_xgb1")
        + w_x2 * norm_zscore(test_fe, "score_xgb2")
    )

    sub = pd.read_csv(data_dir / "sample_submission.csv")[["search_id", "item_id"]]
    sub = sub.merge(test_fe[["search_id", "item_id", "score"]], on=["search_id", "item_id"], how="left")
    sub.to_csv(sub_dir / "submission.csv", index=False)
    print("Готово! Финальный сабмит сохранен в submissions/submission.csv")


if __name__ == "__main__":
    main()
