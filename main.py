from src.cache import compute_dataset_hash, is_cache_valid, load_cache, save_cache
from src.data_loader import load_data, preprocess
from src.eda import run_eda
from src.evaluation import compare_models, evaluate
from src.models import train_isolation_forest, train_lof

DATASET_PATH = "dataset/creditcard.csv"


def main() -> None:
    df = load_data(DATASET_PATH)
    run_eda(df)

    X, y = preprocess(df)
    contamination = float(y.mean())

    dataset_hash = compute_dataset_hash(DATASET_PATH)

    if is_cache_valid(dataset_hash):
        print("\n[Cache] Dataset inalterado, carregando resultados do cache...")
        cache = load_cache()
        y_pred_if, scores_if = cache["y_pred_if"], cache["scores_if"]
        y_pred_lof, scores_lof = cache["y_pred_lof"], cache["scores_lof"]
    else:
        print("\n[Cache] Dataset modificado ou cache inexistente, treinando modelos...")
        y_pred_if, scores_if = train_isolation_forest(X, contamination)
        y_pred_lof, scores_lof = train_lof(X, contamination)
        save_cache(dataset_hash, {
            "y_pred_if": y_pred_if,
            "scores_if": scores_if,
            "y_pred_lof": y_pred_lof,
            "scores_lof": scores_lof,
        })

    result_if = evaluate(y, y_pred_if, scores_if, "Isolation Forest")
    result_lof = evaluate(y, y_pred_lof, scores_lof, "Local Outlier Factor")

    compare_models([result_if, result_lof])


if __name__ == "__main__":
    main()
