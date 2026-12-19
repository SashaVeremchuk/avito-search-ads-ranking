import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold


def _add_row_and_search_features(df: pd.DataFrame) -> pd.DataFrame:
    """Генерирует признаки уровня строки и агрегации внутри поисковой выдачи (search_id)."""
    df = df.copy()
    eps = 1e-6

    # 1. Базовые нелинейные преобразования
    p = df["pctr"].clip(eps, 1.0 - eps)
    df["logit_pctr"] = np.log(p / (1.0 - p))
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    df["log_age"] = np.log1p(df["item_age_days"].clip(lower=0))

    # 2. Групповые признаки внутри поисковой выдачи (search_id)
    grp = df.groupby("search_id", sort=False)
    df["search_size"] = grp["item_id"].transform("count")

    for col in ["pctr", "price", "item_age_days"]:
        df[f"{col}_rank_pct"] = grp[col].rank(pct=True, ascending=(col != "pctr"))
        mean_val = grp[col].transform("mean")
        std_val = grp[col].transform("std").fillna(0.0)
        max_val = grp[col].transform("max")

        df[f"{col}_diff_mean"] = df[col] - mean_val
        df[f"{col}_ratio_max"] = df[col] / (max_val + eps)
        df[f"{col}_zscore"] = (df[col] - mean_val) / (std_val + eps)

    df["pctr_diff_max"] = df["pctr"] - grp["pctr"].transform("max")
    min_price = grp["price"].transform("min")
    df["price_diff_min"] = df["price"] - min_price
    df["price_ratio_min"] = df["price"] / (min_price + eps)

    # 3. Поведенческие признаки пользователя за 7 дней
    df["user_views_ratio_logcat"] = df["user_logcat_views_7d"] / (df["user_views_7d"] + 1.0)
    df["user_views_ratio_item"] = df["user_item_views_7d"] / (df["user_views_7d"] + 1.0)
    df["has_viewed_item_7d"] = (df["user_item_views_7d"] > 0).astype(np.float32)

    df["pctr_x_has_viewed"] = df["pctr"] * df["has_viewed_item_7d"]
    df["pctr_div_price_rank"] = df["pctr"] / (df["price_rank_pct"] + 0.05)

    # 4. Базовые текстовые признаки (query и title)
    q = df["query"].fillna("").astype(str).str.lower()
    t = df["title"].fillna("").astype(str).str.lower()

    df["query_len"] = q.str.len()
    df["title_len"] = t.str.len()
    df["title_missing"] = df["title"].isna().astype(np.float32)
    df["title_has_hidden"] = t.str.contains(r"\[скрыто\]", regex=True).astype(np.float32)

    q_words = q.str.split()
    t_words = t.str.split()
    df["query_word_count"] = q_words.str.len()
    df["title_word_count"] = t_words.str.len()

    overlap = [
        len(set(qw) & set(tw)) / (len(set(qw)) + eps)
        for qw, tw in zip(q_words, t_words)
    ]
    df["query_title_word_overlap"] = np.array(overlap, dtype=np.float32)

    return df


def build_all_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Полный пайплайн генерации признаков для train и test без утечки целевой переменной."""
    eps = 1e-6
    train_fe = _add_row_and_search_features(train)
    test_fe = _add_row_and_search_features(test)

    # 5. Рыночные, частотные и TF-IDF признаки на объединенных признаках (без target)
    full_df = pd.concat([train_fe, test_fe], ignore_index=True)

    cat_loc_grp = full_df.groupby(["category", "location_id"], sort=False)
    full_df["price_vs_cat_loc_median"] = full_df["price"] / (cat_loc_grp["price"].transform("median") + eps)
    full_df["price_vs_cat_median"] = full_df["price"] / (full_df.groupby("category", sort=False)["price"].transform("median") + eps)
    full_df["age_vs_cat_median"] = full_df["item_age_days"] / (full_df.groupby("category", sort=False)["item_age_days"].transform("median") + eps)

    q_norm = full_df["query"].fillna("").astype(str).str.lower().str.strip()
    t_norm = full_df["title"].fillna("").astype(str).str.lower().str.strip()
    full_df["q_norm"] = q_norm

    q_grp = full_df.groupby("q_norm", sort=False)
    full_df["query_freq"] = q_grp["search_id"].transform("count")
    full_df["price_vs_query_median"] = full_df["price"] / (q_grp["price"].transform("median") + eps)
    full_df["pctr_vs_query_mean"] = full_df["pctr"] / (q_grp["pctr"].transform("mean") + eps)
    full_df["item_freq"] = full_df.groupby("item_id", sort=False)["search_id"].transform("count")

    # Оптимизированный символьный TF-IDF (обучается только на уникальных текстах)
    unique_texts = pd.unique(pd.concat([q_norm, t_norm], ignore_index=True))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), max_features=20000, dtype=np.float32)
    vec.fit(unique_texts)

    q_mat = vec.transform(q_norm)
    t_mat = vec.transform(t_norm)
    full_df["tfidf_char_sim"] = np.asarray(q_mat.multiply(t_mat).sum(axis=1)).ravel().astype(np.float32)

    full_df.drop(columns=["q_norm"], inplace=True)
    train_out = full_df.iloc[: len(train_fe)].copy()
    test_out = full_df.iloc[len(train_fe) :].copy()

    return train_out, test_out


def add_oof_contact_rate(
    tr_df: pd.DataFrame, other_dfs: list[pd.DataFrame], prior: float = 50.0
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Добавляет сглаженную Out-of-Fold конверсию в контакт (target == 3) по категории."""
    tr_df = tr_df.copy()
    is_contact = (tr_df["target"] == 3).astype(np.float32)
    global_rate = float(is_contact.mean())

    tr_df["cat_contact_rate"] = np.nan
    gkf = GroupKFold(n_splits=5)
    for tr_idx, oof_idx in gkf.split(tr_df, groups=tr_df["search_id"]):
        sub = tr_df.iloc[tr_idx]
        stats = is_contact.iloc[tr_idx].groupby(sub["category"], observed=False).agg(["sum", "count"])
        smooth = (stats["sum"] + prior * global_rate) / (stats["count"] + prior)
        tr_df.loc[tr_df.index[oof_idx], "cat_contact_rate"] = (
            tr_df.iloc[oof_idx]["category"].map(smooth).astype(float)
        )

    tr_df["expected_contact_value"] = tr_df["pctr"] * tr_df["cat_contact_rate"]

    full_stats = is_contact.groupby(tr_df["category"], observed=False).agg(["sum", "count"])
    full_smooth = (full_stats["sum"] + prior * global_rate) / (full_stats["count"] + prior)

    updated_others = []
    for df in other_dfs:
        d = df.copy()
        d["cat_contact_rate"] = d["category"].map(full_smooth).astype(float).fillna(global_rate)
        d["expected_contact_value"] = d["pctr"] * d["cat_contact_rate"]
        updated_others.append(d)

    return tr_df, updated_others
