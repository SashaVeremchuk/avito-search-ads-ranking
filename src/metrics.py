import numpy as np
import pandas as pd


def compute_ndcg_at_10(df: pd.DataFrame, score_col: str = "score") -> float:
    """
    Вычисляет средний NDCG@10 по выдачам (search_id), где есть хотя бы один target > 0.
    При равных значениях score выше ставится объявление с лексикографически меньшим item_id.
    """
    required_cols = {"search_id", "item_id", "target", score_col}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Отсутствуют обязательные колонки: {missing}")

    valid_searches = df.groupby("search_id")["target"].max()
    valid_ids = valid_searches[valid_searches > 0].index
    sub = df[df["search_id"].isin(valid_ids)].copy()

    if sub.empty:
        return 0.0

    sub["item_id_str"] = sub["item_id"].astype(str)
    sub = sub.sort_values(
        by=["search_id", score_col, "item_id_str"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    sub["rank"] = sub.groupby("search_id", sort=False).cumcount() + 1
    top10 = sub[sub["rank"] <= 10].copy()
    top10["dcg_term"] = top10["target"] / np.log2(top10["rank"] + 1)
    dcg = top10.groupby("search_id")["dcg_term"].sum()

    ideal = sub.sort_values(by=["search_id", "target"], ascending=[True, False], kind="mergesort")
    ideal["rank"] = ideal.groupby("search_id", sort=False).cumcount() + 1
    ideal_top10 = ideal[ideal["rank"] <= 10].copy()
    ideal_top10["idcg_term"] = ideal_top10["target"] / np.log2(ideal_top10["rank"] + 1)
    idcg = ideal_top10.groupby("search_id")["idcg_term"].sum()

    return float((dcg / idcg).mean())
