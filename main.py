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

    y_pred_if, scores_if = train_isolation_forest(X, contamination)
    result_if = evaluate(y, y_pred_if, scores_if, "Isolation Forest")

    y_pred_lof, scores_lof = train_lof(X, contamination)
    result_lof = evaluate(y, y_pred_lof, scores_lof, "Local Outlier Factor")

    compare_models([result_if, result_lof])


if __name__ == "__main__":
    main()
