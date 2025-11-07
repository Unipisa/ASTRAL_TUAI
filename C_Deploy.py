import os
import glob
import pickle
import pandas as pd
import numpy as np
from datetime import timedelta
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats

try:
    from config import INFERENCE_START, INFERENCE_END, threshold, MIN_ANOMALY_LENGTH, model_name
except ImportError as e:
    raise ImportError(f"Critical error: failed to import from 'config'. Details: {e}")

from functions import (
    tag_non_continuous_datetimes,
    split_dataframe_by_datetime_gaps,
)

def median_and_mad_from_df(df, target):
    """
    Computes basic statistical measures (median, MAD, mean, std, min, max, correlation with target) 
    for all numerical columns in a DataFrame.

    Parameters:
        df (pd.DataFrame): Input DataFrame containing numerical columns.
        target (str): Column name for which correlation is computed.

    Returns:
        pd.DataFrame: Summary table with computed statistics per numerical column.
    """
    print("Computing statistical summary...")
    numerical_cols = df.select_dtypes(include=np.number).columns
    summary_data = {
        'Median': df[numerical_cols].median(),
        'MAD': stats.median_abs_deviation(df[numerical_cols].values, scale=1, nan_policy='omit'),
        'Mean': df[numerical_cols].mean(),
        'Std': df[numerical_cols].std(),
        'Max': df[numerical_cols].max(),
        'Min': df[numerical_cols].min(),
        'corr': df[numerical_cols].corr()[target],
    }
    return pd.DataFrame(summary_data)

def find_latest_preprocessed_file(directory=os.path.join("data", "preprocessed")):
    """
    Finds the most recently modified .parquet file in the specified directory.

    Parameters:
        directory (str): Path to the directory containing preprocessed files.

    Returns:
        str: Path to the latest .parquet file.

    Raises:
        FileNotFoundError: If no .parquet files are found.
    """
    files = glob.glob(os.path.join(directory, "*.parquet"))
    if not files:
        raise FileNotFoundError("No preprocessed .parquet files found.")
    return max(files, key=os.path.getmtime)

def get_corresponding_blacklist(parquet_path):
    """
    Retrieves the blacklist CSV file corresponding to a given preprocessed parquet file.

    Parameters:
        parquet_path (str): Path to the preprocessed parquet file.

    Returns:
        str: Path to the corresponding blacklist CSV file.

    Raises:
        FileNotFoundError: If the expected blacklist CSV file does not exist.
    """
    base_name = os.path.basename(parquet_path)
    date_part = base_name.replace("preprocessed_", "").replace(".parquet", "")
    blacklist_name = f"blacklist_{date_part}.csv"
    blacklist_path = os.path.join(os.path.dirname(parquet_path), blacklist_name)
    if not os.path.exists(blacklist_path):
        raise FileNotFoundError(f"Expected blacklist file not found: {blacklist_path}")
    return blacklist_path

def load_preprocessed_data(file_path):
    """
    Loads preprocessed data from a .parquet file, parses the index as datetime, and removes the 'continuous_tag' column.

    Parameters:
        file_path (str): Path to the .parquet file.

    Returns:
        pd.DataFrame: Cleaned DataFrame with timezone-naive datetime index.
    """
    df = pd.read_parquet(file_path)
    df.index = pd.to_datetime(df.index, errors="coerce")
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    return df.drop(columns=['continuous_tag'], errors='ignore')

def load_blacklist(csv_path):
    """
    Loads blacklist timestamps from a CSV file and converts them to timezone-naive datetime.

    Parameters:
        csv_path (str): Path to the blacklist CSV file.

    Returns:
        pd.Series: Series of datetime objects representing excluded timestamps.

    Raises:
        ValueError: If 'Timestamp' column is missing in the CSV.
    """
    df = pd.read_csv(csv_path, parse_dates=['Timestamp'])
    if 'Timestamp' not in df.columns:
        raise ValueError("Blacklist CSV must contain a 'Timestamp' column.")
    timestamps = pd.to_datetime(df['Timestamp'], utc=True).dt.tz_convert(None)
    return timestamps

def load_model_bundle(model_dir="models"):
    """
    Loads a model from a .sav file in the specified directory.
    If the model specified in the config is not found, it loads the most recently modified model instead.

    Parameters:
        model_dir (str): Directory containing model files.

    Returns:
        object: Deserialized model object from .sav file.

    Raises:
        FileNotFoundError: If no model files are found in the directory.
    """
    model_filename = f"{model_name}.sav"
    model_path = os.path.join(model_dir, model_filename)

    if os.path.exists(model_path):
        print(f"[INFO] Loading model specified in config: {model_filename}")
        with open(model_path, "rb") as f:
            return pickle.load(f)
    else:
        print(f"[WARNING] Model '{model_filename}' not found. Loading most recent available model...")
        files = [f for f in os.listdir(model_dir) if f.endswith(".sav")]
        if not files:
            raise FileNotFoundError("No model files found in the 'models' directory.")
        latest = max(files, key=lambda f: os.path.getmtime(os.path.join(model_dir, f)))
        print(f"[INFO] Fallback loading: latest model = {latest}")
        with open(os.path.join(model_dir, latest), "rb") as f:
            return pickle.load(f)

def filter_excluded_dates(df, exclusion_dates):
    """
    Filters out rows from the DataFrame based on exclusion dates.

    Parameters:
        df (pd.DataFrame): Input DataFrame with a datetime index.
        exclusion_dates (iterable): List or Series of datetime objects to exclude.

    Returns:
        pd.DataFrame: Filtered DataFrame without the excluded dates.
    """
    return df[~df.index.isin(exclusion_dates)]

def analyze_anomalies_corr(df, anomalies, target_column, train_corr,
                           inference_start, inference_end, error_series,
                           train_stats_summary, base_output_dir, threshold, target, y_pred):
    """
    Analyze correlation changes during detected anomalies and generate visual/statistical reports.

    For each anomaly period, the function:
    - Computes correlation differences between the anomaly block and training data
    - Saves CSVs comparing statistics (median, MAD, etc.) between anomaly and train
    - Generates correlation difference heatmaps
    - Plots target signal with anomaly/warning highlighting and model output
    - Plots error signal with threshold bands
    - Generates control charts for all numeric features using training MAD/median

    Parameters:
        df (pd.DataFrame): Full dataset with datetime index and numeric features.
        anomalies (list of tuples): List of (start, end) timestamps defining anomaly intervals.
        target_column (str): Name of the target column being analyzed.
        train_corr (pd.Series): Correlation of each feature with the target in the training set.
        inference_start (datetime): Start time of inference window (not directly used in this function).
        inference_end (datetime): End time of inference window (not directly used in this function).
        error_series (pd.Series): Series representing model error over time (indexed by datetime).
        train_stats_summary (dict or DataFrame): Training statistics including 'Median' and 'MAD'.
        base_output_dir (str): Root directory where all anomaly analysis results will be saved.

    Returns:
        None. Outputs are saved as CSVs and image files in the specified output directory.
    """
    os.makedirs(base_output_dir, exist_ok=True)

    median_series = pd.Series(train_stats_summary["Median"])
    mad_series = pd.Series(train_stats_summary["MAD"])

    for i, (start, end) in enumerate(anomalies, start=1):
        anomaly_dir = os.path.join(base_output_dir, f"A_{i}")
        os.makedirs(anomaly_dir, exist_ok=True)

        block = df[(df.index >= start) & (df.index <= end)].copy()
        if block.empty:
            print(f"A_{i}: empty block.")
            continue

        try:
            stats = median_and_mad_from_df(block, target_column)
            anomaly_corr = stats["corr"]
        except Exception as e:
            print(f"A_{i}: correlation calculation failed – {e}")
            continue

        corr_diff = (train_corr - anomaly_corr).fillna(0.0).sort_values(ascending=False)

        # ===== SAVE STATISTICS CSV (TRAIN vs ANOMALY) =====
        try:
            anomaly_stats_df = stats.copy()
            anomaly_stats_df.columns = [f"{col}_anomaly" for col in anomaly_stats_df.columns]

            train_stats_df = pd.DataFrame(train_stats_summary)
            corr_diff_df = corr_diff.to_frame(name="corr_diff")

            # Combine data
            combined = pd.concat([train_stats_df, anomaly_stats_df, corr_diff_df], axis=1)
            combined.index.name = "Feature"

            # Add temporal info (same for all rows in the file)
            combined["anomaly_start"] = start
            combined["anomaly_end"] = end

            csv_filename = f"corr_diff_for_target_{target_column}.csv"
            csv_path = os.path.join(anomaly_dir, csv_filename)
            combined.to_csv(csv_path)

            print(f"A_{i}: saved")
        except Exception as e:
            print(f"A_{i}: failed to save statistics CSV – {e}")

        # Heatmap
        plt.figure(figsize=(4, len(corr_diff) * 0.4))
        sns.heatmap(
            corr_diff.to_frame(name="|Delta corr|"),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            linewidths=0.5,
            cbar=False
        )
        plt.title("Correlation difference")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(os.path.join(anomaly_dir, f"A_{i}_corr.png"))
        plt.close()

        # Plot target + error
        warning_start = start - timedelta(hours=1)
        warning_end = end + timedelta(hours=1)
        df_window = df[(df.index >= warning_start) & (df.index <= warning_end)].copy()
        error_window = error_series[(error_series.index >= warning_start) & (error_series.index <= warning_end)]

        # Setup subplot layout with custom height ratios
        fig = plt.figure(figsize=(12, 6))
        gs = GridSpec(2, 1, height_ratios=[3.5, 1.5], hspace=0.25)
        axs = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=fig.axes[0])]

        axs[0].axvspan(warning_start, warning_end, color="lightgray", alpha=0.5, label="Warning period")
        axs[0].axvspan(start, end, color="red", alpha=0.5, label="Anomaly")

        normal_part = df_window[(df_window.index < start) | (df_window.index > end)]

        axs[0].plot(normal_part.index, normal_part[target_column], color="black", label="Target (normal)")

        model_output_window = y_pred[(y_pred.index >= warning_start) & (y_pred.index <= warning_end)]
        axs[0].plot(
            model_output_window.index,
            model_output_window,
            color="green",
            linestyle="--",
            label=f"Model output ({target_column})"
        )

        im9_column_name = "IM9 [MW]"
        if im9_column_name in df_window.columns:
            axs[0].plot(df_window.index, df_window[im9_column_name], color="orange", linestyle=":", label="IM9 [MW]")

        axs[0].set_title(f"A_{i} - Target signal - {target}")
        axs[0].legend()

        axs[1].plot(error_window.index, error_window, color="red", label=f"Error")
        axs[1].axhline(threshold, color="gray", linestyle="--")
        axs[1].axhline(-threshold, color="gray", linestyle="--")
        axs[1].set_ylabel("Error")
        axs[1].set_title(f"Error - threshold > {threshold} [°C]")
        axs[1].legend()

        plt.xlabel("Timestamp")
        fig.subplots_adjust(top=0.95, bottom=0.1, hspace=0.25)
        plt.savefig(os.path.join(anomaly_dir, f"A_{i}_signal.png"))
        plt.close()

        # CONTROL CHARTS
        cc_dir = os.path.join(anomaly_dir, "CC")
        os.makedirs(cc_dir, exist_ok=True)

        working_block = df[(df.index >= warning_start) & (df.index <= warning_end)]
        numeric_cols = working_block.select_dtypes(include=np.number).columns

        for col in numeric_cols:
            if col not in mad_series or col not in median_series:
                continue

            center = median_series[col]
            mad = mad_series[col]

            if pd.isna(center) or pd.isna(mad) or mad == 0:
                continue

            ucl = center + mad
            lcl = center - mad

            plt.figure(figsize=(10, 3))
            plt.plot(working_block.index, working_block[col], label=col, color="black")
            plt.axhline(ucl, color="red", linestyle="--", label="UCL (Median + 1×MAD)")
            plt.axhline(lcl, color="blue", linestyle="--", label="LCL (Median - 1×MAD)")
            plt.axhline(center, color="gray", linestyle=":", label="Median")
            plt.fill_between(working_block.index, lcl, ucl, color="gray", alpha=0.1)
            plt.title(f"A_{i} – Control Chart: {col}")
            plt.ylabel(col)
            plt.xlabel("Timestamp")
            plt.xticks(rotation=30)
            plt.legend()
            plt.tight_layout()

            safe_col_name = col.replace("[", "").replace("]", "").replace("/", "_").replace("\\", "_").replace(" ", "_")
            chart_path = os.path.join(cc_dir, f"{safe_col_name}_cc.png")

            plt.savefig(chart_path)
            plt.close()

def run_inference():
    """
    Run the full inference pipeline:
    - Load latest preprocessed data and corresponding blacklist
    - Load model bundle (model, features, target, training dates)
    - Filter data for inference period and remove blacklisted timestamps
    - Run inference on selected features
    - Compute prediction error
    - Detect anomalous periods based on error threshold and continuity rules

    Returns:
        tuple:
            error_series (pd.Series): Prediction error per timestamp.
            y_true (pd.Series): Ground truth target values (filtered).
            y_pred (pd.Series): Model predictions.
            anomalies (list of tuples): List of (start, end) timestamps for detected anomalies.
            extended_intervals (list of tuples): Same as anomalies but padded with 1h before/after.
            df (pd.DataFrame): Filtered dataframe used in inference.
            bundle (dict): Loaded model bundle.
            target_column (str): Name of the target variable.
            y_true_original (pd.Series): Ground truth target values (before filtering).
    """
    print("\n=== STEP 1: Loading preprocessed data and blacklist ===")
    parquet_path = find_latest_preprocessed_file()
    blacklist_path = get_corresponding_blacklist(parquet_path)

    df = load_preprocessed_data(parquet_path)
    exclusion_dates = load_blacklist(blacklist_path)

    print("\n=== STEP 2: Loading model and parameters ===")
    bundle = load_model_bundle()

    if "model" not in bundle or "features" not in bundle or "target" not in bundle:
        raise KeyError("Missing required keys in model bundle. Required: 'model', 'features', 'target'.")

    model = bundle["model"]
    features = bundle["features"]
    target_column = bundle["target"]

    training_start = pd.to_datetime(bundle.get("training_start_date"))
    training_end = pd.to_datetime(bundle.get("training_end_date"))

    inference_start = pd.to_datetime(INFERENCE_START)
    inference_end = pd.to_datetime(INFERENCE_END)

    if (inference_start <= training_end) and (inference_end >= training_start):
        print("WARNING: Inference period overlaps with training period.")
        print(f"  Training:  {training_start.date()} -> {training_end.date()}")
        print(f"  Inference: {inference_start.date()} -> {inference_end.date()}")

    print("\n=== STEP 3: Filtering data ===")
    df = df[(df.index >= inference_start) & (df.index <= inference_end)]
    if df.empty:
        raise ValueError("No data available in parquet for the selected inference period.")
    df_original = df.copy()
    df = filter_excluded_dates(df, exclusion_dates)
    if df.empty:
        raise ValueError("All data in inference window excluded by blacklist.")

    print("\n=== STEP 4: Running inference and computing error ===")
    X = df[features]
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in the data.")

    y_true_original = df_original[target_column]
    y_true = df[target_column]
    y_pred = pd.Series(model.predict(X), index=df.index, name="y_pred")

    error = y_pred - y_true.values
    error_series = pd.Series(error, index=df.index, name="prediction_error")

    print(f"Inference completed on {len(df)} samples.")

    out_of_threshold = error_series[error_series.abs() > threshold]
    if out_of_threshold.empty:
        print("No errors above threshold.")
        return

    tags = tag_non_continuous_datetimes(out_of_threshold.index, num_continuous=MIN_ANOMALY_LENGTH)
    continuous_outliers = out_of_threshold[tags]
    if continuous_outliers.empty:
        print("No continuous error sequence above threshold found.")
        return

    anomaly_blocks = split_dataframe_by_datetime_gaps(continuous_outliers, freq='min')
    anomalies = [(block.index[0], block.index[-1]) for block in anomaly_blocks if not block.empty]
    anomalies = [
        (start, end)
        for start, end in anomalies
        if not ((exclusion_dates >= start) & (exclusion_dates <= end) & (exclusion_dates != pd.Timestamp(0))).any()
    ]
    extended_intervals = [(start - timedelta(hours=1), end + timedelta(hours=1)) for start, end in anomalies]

    print(f"Identified {len(anomalies)} anomalies.")
    return error_series, y_true, y_pred, anomalies, extended_intervals, df, bundle, target_column, y_true_original

if __name__ == "__main__":
    print("=== Starting inference process ===")
    result = run_inference()
    if result is not None:
        error_series, y_true, y_pred, anomalies, extended_intervals, df, bundle, target_column, y_true_original = result

        period_str = f"{INFERENCE_START}_{INFERENCE_END}".replace(":", "-")
        target = bundle.get("target")
        base_output_dir = os.path.join(f"Anomaly_{target}_{threshold}", period_str)
        os.makedirs(base_output_dir, exist_ok=True)

        print("\n=== STEP 5: Generating overview plot ===")

        fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

        ax[0].plot(y_true.index, y_pred, label="Model output", color="royalblue", linewidth=2)
        ax[0].plot(y_true_original.index, y_true_original, label="Ground truth", color="black", linewidth=2)
        ax[0].set_ylabel("Temperature [°C]")
        ax[0].set_title("Model Prediction vs Ground Truth")
        ax[0].legend(loc="lower right")
        ax[0].grid(True, linestyle="--", alpha=0.3)

        ax[1].plot(error_series.index, error_series, label="Error", color="firebrick", linewidth=1.5)
        ax[1].axhline(threshold, color="gray", linestyle="--", linewidth=1)
        ax[1].axhline(-threshold, color="gray", linestyle="--", linewidth=1)
        ax[1].set_ylabel("Error [°C]")
        ax[1].set_title(f"Error and Anomaly for Threshold > {threshold} [°C]")
        ax[1].legend(loc="lower right")
        ax[1].grid(True, linestyle="--", alpha=0.3)

        for start, end in anomalies:
            for axis in ax:
                axis.axvspan(start, end, color="violet", alpha=0.25)

        plt.xlabel("Timestamp")
        plt.xticks(rotation=25)
        plt.tight_layout()

        overview_path = os.path.join(base_output_dir, "overview.png")
        plt.savefig(overview_path)
        print(f"[INFO] Overview plot saved to: {overview_path}")

        train_stats_summary = bundle.get("train_stats_summary")
        if train_stats_summary is None or "corr" not in train_stats_summary:
            print("[INFO] No training correlation found.")
        else:
            print("\n=== STEP 6: Anomaly analysis ===")
            train_corr = pd.Series(train_stats_summary["corr"])

            analyze_anomalies_corr(
                df, anomalies, target_column, train_corr,
                pd.to_datetime(INFERENCE_START),
                pd.to_datetime(INFERENCE_END),
                error_series,
                train_stats_summary,
                base_output_dir,
                threshold,
                target,
                y_pred
            )
            print("\n=== Inference process completed ===")