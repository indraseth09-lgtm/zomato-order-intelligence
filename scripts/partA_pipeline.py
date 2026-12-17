import pandas as pd

from src.cleaning import (
    clean_orders,
    split_train_test,
    flag_outliers,
    save_train_test,
    impute_train_test,
)

from src.analysis import (
    build_data_quality_assessment,
    perform_hypothesis_tests,
    generate_partA_eda_report,
)


def main():
    print("Starting Part A pipeline...")

    # 1. Load and clean raw orders.
    raw = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    cleaned = clean_orders(raw)

    # 2. Split cleaned data into training and test sets.
    train, test = split_train_test(cleaned)

    # 3. Flag outliers using training-derived IQR fences.
    train, test = flag_outliers(train, test)

    # 4. Save datasets before imputation.
    save_train_test(train, test)

    # 5. Impute using training-derived statistics.
    impute_train_test(train, test)

    # 6. Generate Part A audit and analysis outputs.
    build_data_quality_assessment()
    perform_hypothesis_tests()
    generate_partA_eda_report()

    print("\nALL PART A PIPELINE STEPS COMPLETED.")


if __name__ == "__main__":
    main()