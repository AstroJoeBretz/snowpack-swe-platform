import pandas as pd
from sklearn.metrics import root_mean_squared_error as rmse

from ml.formulas import pistocchi_density, sturm_density, jonas_density
from ml.prepare import load_coordinates, load_data, load_demo_sites, prepare_data


# Each method and the column holding its predicted density.
METHODS = {
    "Mean guess": "pred_mean",
    "Pistocchi": "pred_pistocchi",
    "Sturm": "pred_sturm",
    "Jonas": "pred_jonas",
}

# Alabi et al. (2026), test rows where every method gives an answer: (density RMSE g/cm^3, SWE RMSE cm).
PAPER_SCORES = {
    "Mean guess": (0.089, 10.0),
    "Pistocchi": (0.096, 9.6),
    "Sturm": (0.080, 9.6),
    "Jonas": (0.066, 6.2),
}


def add_predictions(df_test: pd.DataFrame, mean_density: float) -> pd.DataFrame:
    """Return a copy of df_test with one predicted-density column per method"""
    df = df_test.copy()
    df["pred_mean"] = mean_density
    df["pred_pistocchi"] = [pistocchi_density(int(dowy)) for dowy in df["Pistochi_DOWY"]]
    df["pred_sturm"] = [sturm_density(sd, dowy, sc) for sd, dowy, sc in zip(df["Snow_Depth"], df["Sturm_DOWY"], df["Snow_Class"])]
    df["pred_jonas"] = [jonas_density(sd, mo, ele) for sd, mo, ele in zip(df["Snow_Depth"], df["Date"].dt.month, df["Elevation"])]
    return df


def keep_common_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows where every method gives a prediction, so all methods are graded on the same rows"""
    return df.dropna(subset=list(METHODS.values()))


def score_methods(df: pd.DataFrame, methods: dict[str, str] = METHODS) -> pd.DataFrame:
    """Return one row per method: density RMSE, SWE RMSE, and the share of SWE predictions within 10% of the truth.

    Predicted SWE is snow depth times predicted density, in cm.
    methods maps each method's name to the column holding its predicted density.
    """
    scores = []
    for method, column in methods.items():
        swe_pred = df["Snow_Depth"] * df[column]
        scores.append(
            {
                "Method": method,
                "Density RMSE": rmse(df["Snow_Density"], df[column]),
                "SWE RMSE (cm)": rmse(df["SWE"], swe_pred),
                "SWE within 10%": ((swe_pred - df["SWE"]).abs() <= 0.1 * df["SWE"]).mean(),
            }
        )
    return pd.DataFrame(scores)


def main():
    data_raw = load_data()
    df_train, df_tune, df_test = prepare_data(data_raw, load_coordinates(), load_demo_sites())
    print(f"Rows - raw: {len(data_raw):,}, used: {len(df_train) + len(df_tune) + len(df_test):,}")
    print(f"Row count - train : tune : test = {len(df_train):,} : {len(df_tune):,} : {len(df_test):,}")
    print(f"Site count - train : tune : test = {df_train['Site'].nunique()} : {df_tune['Site'].nunique()} : {df_test['Site'].nunique()}")

    # The mean guess comes from training stations only, so no test answer leaks into it.
    mean_density = df_train["Snow_Density"].mean()
    df_predictions = add_predictions(df_test, mean_density)
    df_common = keep_common_rows(df_predictions)
    print(f"Common test rows: {len(df_common):,} of {len(df_predictions):,} ({len(df_common) / len(df_predictions):.1%})")

    scores = score_methods(df_common)
    scores["Density RMSE (paper)"] = scores["Method"].map(lambda m: PAPER_SCORES[m][0])
    scores["SWE RMSE (paper)"] = scores["Method"].map(lambda m: PAPER_SCORES[m][1])
    columns = ["Method", "Density RMSE", "Density RMSE (paper)", "SWE RMSE (cm)", "SWE RMSE (paper)", "SWE within 10%"]
    print()
    print(scores[columns].to_string(index=False, formatters={
        "Density RMSE": "{:.3f}".format,
        "Density RMSE (paper)": "{:.3f}".format,
        "SWE RMSE (cm)": "{:.1f}".format,
        "SWE RMSE (paper)": "{:.1f}".format,
        "SWE within 10%": "{:.0%}".format,
    }))


if __name__ == "__main__":
    main()
