import numpy as np
import pandas as pd
from src.metrics import compute_ndcg_at_10


def test_perfect_and_tiebreak_ranking():
    df = pd.DataFrame({
        "search_id": [1, 1, 1, 2, 2, 3, 3],
        "item_id": ["b", "a", "c", "x", "y", "z", "w"],
        "target": [0, 3, 1, 1, 3, 0, 0],
        # В выдаче 1 у 'a' и 'b' одинаковый скор: 'a' должна встать выше по item_id
        # Выдача 3 не имеет target > 0 и должна игнорироваться
        "score": [0.5, 0.5, 0.1, 0.9, 0.2, 0.8, 0.7],
    })

    # Выдача 1: порядок a (3), b (0), c (1) -> DCG = 3/log2(2) + 0 + 1/log2(4) = 3.5
    # IDCG для выдачи 1: порядок a (3), c (1), b (0) -> IDCG = 3/log2(2) + 1/log2(3)
    dcg1 = 3.0 / np.log2(2) + 1.0 / np.log2(4)
    idcg1 = 3.0 / np.log2(2) + 1.0 / np.log2(3)
    ndcg1 = dcg1 / idcg1

    # Выдача 2: порядок x (1), y (3) -> DCG = 1/log2(2) + 3/log2(3)
    # IDCG для выдачи 2: порядок y (3), x (1) -> IDCG = 3/log2(2) + 1/log2(3)
    dcg2 = 1.0 / np.log2(2) + 3.0 / np.log2(3)
    idcg2 = 3.0 / np.log2(2) + 1.0 / np.log2(3)
    ndcg2 = dcg2 / idcg2

    expected = (ndcg1 + ndcg2) / 2.0
    actual = compute_ndcg_at_10(df)
    assert np.isclose(actual, expected, atol=1e-7)
