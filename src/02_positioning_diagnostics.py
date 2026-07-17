"""
Project: Ecommerce Customer Positioning Analytics
File: 02_positioning_diagnostics.py
Purpose:
Evaluate whether the customer-positioning feature matrix is statistically,
structurally, and operationally suitable for PCA and factor analysis.

Author: Abdoulaye Diop
"""

# =============================================================================
# PART 1: IMPORTS
# =============================================================================

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from datetime import timedelta
import json
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from scipy import stats
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

from factor_analyzer.factor_analyzer import (
    calculate_bartlett_sphericity,
    calculate_kmo,
)

from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")


# =============================================================================
# PART 2: PROJECT CONFIGURATION
# =============================================================================

PROJECT_NAME = "Ecommerce Customer Positioning Analytics"
SCRIPT_NAME = "02_positioning_diagnostics.py"
AUTHOR = "Abdoulaye Diop"

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

MODELING_DATA_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_modeling_dataset.csv"
)

SCALED_FEATURES_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_scaled_features.csv"
)

RESULT_FOLDERS = {
    "dataset_overview": RESULTS_DIR / "src02_01_dataset_overview",
    "data_quality": RESULTS_DIR / "src02_02_data_quality",
    "descriptive_statistics": RESULTS_DIR / "src02_03_descriptive_statistics",
    "correlation_analysis": RESULTS_DIR / "src02_04_correlation_analysis",
    "sampling_adequacy": RESULTS_DIR / "src02_05_sampling_adequacy",
    "multicollinearity": RESULTS_DIR / "src02_06_multicollinearity",
    "distribution_analysis": RESULTS_DIR / "src02_07_distribution_analysis",
    "outlier_analysis": RESULTS_DIR / "src02_08_outlier_analysis",
    "feature_screening": RESULTS_DIR / "src02_09_feature_screening",
    "readiness_assessment": RESULTS_DIR / "src02_10_readiness_assessment",
    "runtime": RESULTS_DIR / "src02_11_runtime",
}

FIGURE_FOLDERS = {
    "dataset_overview": FIGURES_DIR / "src02_01_dataset_overview",
    "data_quality": FIGURES_DIR / "src02_02_data_quality",
    "descriptive_statistics": FIGURES_DIR / "src02_03_descriptive_statistics",
    "correlation_analysis": FIGURES_DIR / "src02_04_correlation_analysis",
    "sampling_adequacy": FIGURES_DIR / "src02_05_sampling_adequacy",
    "multicollinearity": FIGURES_DIR / "src02_06_multicollinearity",
    "distribution_analysis": FIGURES_DIR / "src02_07_distribution_analysis",
    "outlier_analysis": FIGURES_DIR / "src02_08_outlier_analysis",
    "feature_screening": FIGURES_DIR / "src02_09_feature_screening",
    "readiness_assessment": FIGURES_DIR / "src02_10_readiness_assessment",
}

DIAGNOSTICS_DASHBOARD_PATH = (
    FIGURE_FOLDERS["readiness_assessment"]
    / "customer_positioning_diagnostics_dashboard.html"
)

PCA_READY_FEATURES_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_pca_ready_features.csv"
)

MAX_VIF_FEATURES = 60
HIGH_CORRELATION_THRESHOLD = 0.90
LOW_CORRELATION_THRESHOLD = 0.20
LOW_VARIANCE_THRESHOLD = 0.01
OUTLIER_Z_THRESHOLD = 3.0
MAX_NORMALITY_SAMPLE = 5_000


# =============================================================================
# PART 3: GENERAL HELPER FUNCTIONS
# =============================================================================

def print_section(title: str) -> None:
    """Print a standardized console section heading."""

    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def print_subsection(title: str) -> None:
    """Print a standardized subsection heading."""

    print("\n" + title)
    print("-" * len(title))


def print_metric(label: str, value) -> None:
    """Print one aligned metric."""

    print(f"{label:<52}: {value}")


def print_purpose(purpose: str) -> None:
    """Print the purpose of an analytical step."""

    print("\nPurpose:")
    print(purpose)


def create_project_folders() -> None:
    """Create all required results and figures folders."""

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for folder in RESULT_FOLDERS.values():
        folder.mkdir(parents=True, exist_ok=True)

    for folder in FIGURE_FOLDERS.values():
        folder.mkdir(parents=True, exist_ok=True)


def run_timed_step(
    step_name: str,
    runtime_summary: dict[str, float],
    function,
    *args,
    **kwargs,
):
    """Execute a function and record its runtime."""

    start_time = perf_counter()

    result = function(*args, **kwargs)

    elapsed_time = perf_counter() - start_time
    runtime_summary[step_name] = elapsed_time

    print(
        f"\nSection Runtime: "
        f"{timedelta(seconds=round(elapsed_time))}"
    )

    return result


def save_json(data: dict, output_path: Path) -> None:
    """Save a dictionary as formatted JSON."""

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, default=str)


def round_numeric_columns(
    dataframe: pd.DataFrame,
    decimals: int = 4,
) -> pd.DataFrame:
    """Round only numerical columns."""

    output = dataframe.copy()

    numeric_columns = output.select_dtypes(
        include=[np.number]
    ).columns

    output[numeric_columns] = output[numeric_columns].round(decimals)

    return output


def display_dataframe(
    dataframe: pd.DataFrame,
    rows: int = 10,
) -> None:
    """Print a readable dataframe preview."""

    preview = round_numeric_columns(
        dataframe.head(rows),
        decimals=4,
    )

    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        240,
        "display.max_colwidth",
        45,
    ):
        print(preview.to_string(index=False))


def clean_feature_name(feature_name: str) -> str:
    """Convert a technical feature name into a readable label."""

    return (
        str(feature_name)
        .replace("_", " ")
        .replace("Pct", "%")
        .replace("Avg", "Average")
        .replace("USD", "USD")
        .strip()
    )


def quality_status(
    value: float,
    good_threshold: float,
    warning_threshold: float,
    higher_is_better: bool = True,
) -> str:
    """Assign a qualitative status to a metric."""

    if higher_is_better:
        if value >= good_threshold:
            return "Good"
        if value >= warning_threshold:
            return "Acceptable"
        return "Needs Attention"

    if value <= good_threshold:
        return "Good"
    if value <= warning_threshold:
        return "Acceptable"

    return "Needs Attention"


def safe_numeric_dataframe(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Convert all columns to finite numerical values."""

    output = dataframe.copy()

    output = output.apply(
        pd.to_numeric,
        errors="coerce",
    )

    output = output.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    for column in output.columns:
        median_value = output[column].median()

        if pd.isna(median_value):
            median_value = 0.0

        output[column] = output[column].fillna(
            median_value
        )

    return output


def save_plotly_figure(
    figure: go.Figure,
    output_path: Path,
) -> None:
    """Save a Plotly figure as a standalone HTML file."""

    figure.write_html(
        output_path,
        include_plotlyjs="cdn",
        full_html=True,
    )


# =============================================================================
# PART 4: LOAD PREPARED DATA
# =============================================================================

def load_prepared_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the modeling dataset and the standardized feature matrix created by
    01_data_preparation.py.
    """

    print_section("STEP 1: LOAD PREPARED POSITIONING DATA")

    print_purpose(
        "Load the customer-level modeling dataset and standardized positioning "
        "features created by the data-preparation script."
    )

    required_files = [
        MODELING_DATA_PATH,
        SCALED_FEATURES_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}\n\n"
                "Run the following script first:\n"
                "python src/01_data_preparation.py"
            )

    modeling_df = pd.read_csv(
        MODELING_DATA_PATH,
        low_memory=False,
    )

    scaled_df = pd.read_csv(
        SCALED_FEATURES_PATH,
        low_memory=False,
    )

    if "Customer_ID" not in modeling_df.columns:
        raise ValueError(
            "Customer_ID is missing from the modeling dataset."
        )

    if "Customer_ID" not in scaled_df.columns:
        raise ValueError(
            "Customer_ID is missing from the scaled feature dataset."
        )

    print_metric(
        "Modeling Dataset Rows",
        f"{modeling_df.shape[0]:,}",
    )
    print_metric(
        "Modeling Dataset Columns",
        f"{modeling_df.shape[1]:,}",
    )
    print_metric(
        "Scaled Dataset Rows",
        f"{scaled_df.shape[0]:,}",
    )
    print_metric(
        "Scaled Feature Count",
        f"{scaled_df.shape[1] - 1:,}",
    )
    print_metric(
        "Unique Customers",
        f"{scaled_df['Customer_ID'].nunique():,}",
    )

    return modeling_df, scaled_df


# =============================================================================
# PART 5: DATASET OVERVIEW
# =============================================================================

def analyze_dataset_overview(
    modeling_df: pd.DataFrame,
    scaled_df: pd.DataFrame,
) -> dict:
    """Create structural and coverage summaries for the prepared datasets."""

    print_section("STEP 2: DATASET OVERVIEW")

    print_purpose(
        "Confirm that the prepared data contains enough observations and features "
        "for reliable multivariate analysis."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    observation_count = len(scaled_df)
    feature_count = len(feature_columns)

    observations_per_feature = (
        observation_count / feature_count
        if feature_count > 0
        else 0
    )

    dataset_summary = pd.DataFrame(
        [
            {
                "Dataset": "Customer Positioning Modeling Dataset",
                "Rows": modeling_df.shape[0],
                "Columns": modeling_df.shape[1],
                "Numeric_Columns": modeling_df.select_dtypes(
                    include=[np.number]
                ).shape[1],
                "Categorical_Columns": modeling_df.select_dtypes(
                    exclude=[np.number]
                ).shape[1],
                "Missing_Values": int(
                    modeling_df.isna().sum().sum()
                ),
                "Duplicate_Rows": int(
                    modeling_df.duplicated().sum()
                ),
                "Duplicate_Customers": int(
                    modeling_df["Customer_ID"]
                    .duplicated()
                    .sum()
                ),
            },
            {
                "Dataset": "Standardized Positioning Feature Matrix",
                "Rows": scaled_df.shape[0],
                "Columns": scaled_df.shape[1],
                "Numeric_Columns": scaled_df.select_dtypes(
                    include=[np.number]
                ).shape[1],
                "Categorical_Columns": scaled_df.select_dtypes(
                    exclude=[np.number]
                ).shape[1],
                "Missing_Values": int(
                    scaled_df.isna().sum().sum()
                ),
                "Duplicate_Rows": int(
                    scaled_df.duplicated().sum()
                ),
                "Duplicate_Customers": int(
                    scaled_df["Customer_ID"]
                    .duplicated()
                    .sum()
                ),
            },
        ]
    )

    sample_adequacy_summary = pd.DataFrame(
        [
            {
                "Observations": observation_count,
                "Features": feature_count,
                "Observations_Per_Feature": observations_per_feature,
                "Minimum_Recommended_Ratio": 5,
                "Preferred_Ratio": 10,
                "Ratio_Status": quality_status(
                    observations_per_feature,
                    good_threshold=10,
                    warning_threshold=5,
                    higher_is_better=True,
                ),
            }
        ]
    )

    dataset_summary.to_csv(
        RESULT_FOLDERS["dataset_overview"]
        / "dataset_overview.csv",
        index=False,
    )

    sample_adequacy_summary.to_csv(
        RESULT_FOLDERS["dataset_overview"]
        / "observation_to_feature_ratio.csv",
        index=False,
    )

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            name="Rows",
            x=dataset_summary["Dataset"],
            y=dataset_summary["Rows"],
            text=dataset_summary["Rows"],
            textposition="outside",
        )
    )

    figure.add_trace(
        go.Bar(
            name="Columns",
            x=dataset_summary["Dataset"],
            y=dataset_summary["Columns"],
            text=dataset_summary["Columns"],
            textposition="outside",
        )
    )

    figure.update_layout(
        title="Prepared Dataset Structure",
        title_x=0.5,
        barmode="group",
        height=620,
        xaxis_title="Dataset",
        yaxis_title="Count",
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=120,
            b=120,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["dataset_overview"]
        / "prepared_dataset_structure.html",
    )

    print_metric(
        "Observations",
        f"{observation_count:,}",
    )
    print_metric(
        "Positioning Features",
        f"{feature_count:,}",
    )
    print_metric(
        "Observations per Feature",
        f"{observations_per_feature:,.2f}",
    )
    print_metric(
        "Observation-to-Feature Status",
        sample_adequacy_summary.iloc[0]["Ratio_Status"],
    )

    print_subsection("Dataset Summary")
    display_dataframe(dataset_summary)

    return {
        "dataset_summary": dataset_summary,
        "sample_adequacy_summary": sample_adequacy_summary,
        "observation_count": observation_count,
        "feature_count": feature_count,
        "observations_per_feature": observations_per_feature,
    }


# =============================================================================
# PART 6: DATA QUALITY ASSESSMENT
# =============================================================================

def analyze_data_quality(
    scaled_df: pd.DataFrame,
) -> dict:
    """Evaluate missingness, duplicates, infinite values, and feature uniqueness."""

    print_section("STEP 3: DATA QUALITY ASSESSMENT")

    print_purpose(
        "Identify missing values, duplicate records, infinite values, constant "
        "variables, and low-cardinality features before PCA."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    numeric_df = scaled_df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    quality_records = []

    for feature in feature_columns:
        series = numeric_df[feature]

        quality_records.append(
            {
                "Feature": feature,
                "Missing_Values": int(series.isna().sum()),
                "Missing_Pct": float(
                    series.isna().mean() * 100
                ),
                "Infinite_Values": int(
                    np.isinf(series.dropna()).sum()
                ),
                "Unique_Values": int(
                    series.nunique(dropna=True)
                ),
                "Variance": float(
                    series.var(ddof=1)
                    if series.notna().sum() > 1
                    else 0
                ),
                "Constant_Feature": bool(
                    series.nunique(dropna=True) <= 1
                ),
                "Low_Variance_Feature": bool(
                    series.var(ddof=1) < LOW_VARIANCE_THRESHOLD
                    if series.notna().sum() > 1
                    else True
                ),
            }
        )

    quality_df = pd.DataFrame(quality_records)

    quality_summary = {
        "total_features": len(feature_columns),
        "total_missing_values": int(
            numeric_df.isna().sum().sum()
        ),
        "total_infinite_values": int(
            np.isinf(
                numeric_df.to_numpy(dtype=float)
            ).sum()
        ),
        "duplicate_rows": int(
            scaled_df.duplicated().sum()
        ),
        "duplicate_customers": int(
            scaled_df["Customer_ID"].duplicated().sum()
        ),
        "constant_features": int(
            quality_df["Constant_Feature"].sum()
        ),
        "low_variance_features": int(
            quality_df["Low_Variance_Feature"].sum()
        ),
    }

    quality_df.to_csv(
        RESULT_FOLDERS["data_quality"]
        / "feature_data_quality.csv",
        index=False,
    )

    save_json(
        quality_summary,
        RESULT_FOLDERS["data_quality"]
        / "data_quality_summary.json",
    )

    quality_plot = quality_df.copy()

    quality_plot["Feature_Label"] = quality_plot[
        "Feature"
    ].map(clean_feature_name)

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            name="Missing Values",
            x=quality_plot["Feature_Label"],
            y=quality_plot["Missing_Values"],
        )
    )

    figure.add_trace(
        go.Bar(
            name="Infinite Values",
            x=quality_plot["Feature_Label"],
            y=quality_plot["Infinite_Values"],
        )
    )

    figure.update_layout(
        title="Feature-Level Data Quality",
        title_x=0.5,
        barmode="group",
        height=720,
        xaxis_title="Feature",
        yaxis_title="Problematic Values",
        xaxis_tickangle=-55,
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=120,
            b=240,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["data_quality"]
        / "feature_data_quality.html",
    )

    print_metric(
        "Total Missing Values",
        f"{quality_summary['total_missing_values']:,}",
    )
    print_metric(
        "Total Infinite Values",
        f"{quality_summary['total_infinite_values']:,}",
    )
    print_metric(
        "Duplicate Rows",
        f"{quality_summary['duplicate_rows']:,}",
    )
    print_metric(
        "Duplicate Customers",
        f"{quality_summary['duplicate_customers']:,}",
    )
    print_metric(
        "Constant Features",
        f"{quality_summary['constant_features']:,}",
    )
    print_metric(
        "Low-Variance Features",
        f"{quality_summary['low_variance_features']:,}",
    )

    return {
        "feature_quality": quality_df,
        "quality_summary": quality_summary,
    }


# =============================================================================
# PART 7: DESCRIPTIVE STATISTICS
# =============================================================================

def analyze_descriptive_statistics(
    scaled_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate descriptive statistics for every positioning feature."""

    print_section("STEP 4: DESCRIPTIVE STATISTICS")

    print_purpose(
        "Describe the center, spread, range, skewness, and kurtosis of each "
        "standardized positioning feature."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    numeric_df = safe_numeric_dataframe(
        scaled_df[feature_columns]
    )

    descriptive_df = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Count": numeric_df.count().values,
            "Mean": numeric_df.mean().values,
            "Std_Dev": numeric_df.std(ddof=1).values,
            "Minimum": numeric_df.min().values,
            "Q1": numeric_df.quantile(0.25).values,
            "Median": numeric_df.median().values,
            "Q3": numeric_df.quantile(0.75).values,
            "Maximum": numeric_df.max().values,
            "Skewness": numeric_df.skew().values,
            "Kurtosis": numeric_df.kurtosis().values,
        }
    )

    descriptive_df["Absolute_Skewness"] = (
        descriptive_df["Skewness"].abs()
    )

    descriptive_df["Distribution_Status"] = pd.cut(
        descriptive_df["Absolute_Skewness"],
        bins=[-np.inf, 0.5, 1.0, np.inf],
        labels=[
            "Approximately Symmetric",
            "Moderately Skewed",
            "Highly Skewed",
        ],
    ).astype(str)

    round_numeric_columns(
        descriptive_df,
        decimals=6,
    ).to_csv(
        RESULT_FOLDERS["descriptive_statistics"]
        / "feature_descriptive_statistics.csv",
        index=False,
    )

    distribution_counts = (
        descriptive_df["Distribution_Status"]
        .value_counts()
        .rename_axis("Distribution_Status")
        .reset_index(name="Feature_Count")
    )

    figure = px.bar(
        distribution_counts,
        x="Distribution_Status",
        y="Feature_Count",
        color="Distribution_Status",
        text="Feature_Count",
        title="Feature Distribution Shape Summary",
    )

    figure.update_traces(
        textposition="outside",
    )

    figure.update_layout(
        title_x=0.5,
        height=600,
        showlegend=True,
        xaxis_title="Distribution Classification",
        yaxis_title="Number of Features",
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(t=120),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["descriptive_statistics"]
        / "feature_distribution_shape_summary.html",
    )

    print_metric(
        "Approximately Symmetric Features",
        int(
            (
                descriptive_df["Distribution_Status"]
                == "Approximately Symmetric"
            ).sum()
        ),
    )
    print_metric(
        "Moderately Skewed Features",
        int(
            (
                descriptive_df["Distribution_Status"]
                == "Moderately Skewed"
            ).sum()
        ),
    )
    print_metric(
        "Highly Skewed Features",
        int(
            (
                descriptive_df["Distribution_Status"]
                == "Highly Skewed"
            ).sum()
        ),
    )

    print_subsection("Most Highly Skewed Features")

    display_dataframe(
        descriptive_df.sort_values(
            "Absolute_Skewness",
            ascending=False,
        ),
        rows=15,
    )

    return descriptive_df


# =============================================================================
# PART 8: CORRELATION ANALYSIS
# =============================================================================

def analyze_correlations(
    scaled_df: pd.DataFrame,
) -> dict:
    """Assess correlation structure and identify redundant feature pairs."""

    print_section("STEP 5: CORRELATION ANALYSIS")

    print_purpose(
        "Determine whether the positioning variables share enough relationships "
        "for PCA while identifying highly redundant features."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    numeric_df = safe_numeric_dataframe(
        scaled_df[feature_columns]
    )

    correlation_matrix = numeric_df.corr(
        method="pearson"
    )

    correlation_matrix.to_csv(
        RESULT_FOLDERS["correlation_analysis"]
        / "pearson_correlation_matrix.csv"
    )

    pair_records = []

    for first_index, first_feature in enumerate(feature_columns):
        for second_index in range(
            first_index + 1,
            len(feature_columns),
        ):
            second_feature = feature_columns[second_index]

            correlation_value = correlation_matrix.loc[
                first_feature,
                second_feature,
            ]

            pair_records.append(
                {
                    "Feature_1": first_feature,
                    "Feature_2": second_feature,
                    "Correlation": correlation_value,
                    "Absolute_Correlation": abs(
                        correlation_value
                    ),
                }
            )

    correlation_pairs = pd.DataFrame(pair_records)

    correlation_pairs["Relationship_Strength"] = pd.cut(
        correlation_pairs["Absolute_Correlation"],
        bins=[
            -np.inf,
            0.20,
            0.40,
            0.60,
            0.80,
            np.inf,
        ],
        labels=[
            "Very Weak",
            "Weak",
            "Moderate",
            "Strong",
            "Very Strong",
        ],
    ).astype(str)

    correlation_pairs = correlation_pairs.sort_values(
        "Absolute_Correlation",
        ascending=False,
    )

    correlation_pairs.to_csv(
        RESULT_FOLDERS["correlation_analysis"]
        / "feature_correlation_pairs.csv",
        index=False,
    )

    high_correlation_pairs = correlation_pairs[
        correlation_pairs["Absolute_Correlation"]
        >= HIGH_CORRELATION_THRESHOLD
    ].copy()

    high_correlation_pairs.to_csv(
        RESULT_FOLDERS["correlation_analysis"]
        / "high_correlation_pairs.csv",
        index=False,
    )

    upper_triangle = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1,
        ).astype(bool)
    )

    average_absolute_correlation = float(
        upper_triangle.abs().stack().mean()
    )

    meaningful_relationship_rate = float(
        (
            correlation_pairs["Absolute_Correlation"]
            >= LOW_CORRELATION_THRESHOLD
        ).mean()
        * 100
    )

    clustering_distance = pdist(
        correlation_matrix,
        metric="euclidean",
    )

    linkage_matrix = linkage(
        clustering_distance,
        method="ward",
    )

    ordered_indices = leaves_list(
        linkage_matrix
    )

    ordered_features = [
        feature_columns[index]
        for index in ordered_indices
    ]

    ordered_matrix = correlation_matrix.loc[
        ordered_features,
        ordered_features,
    ]

    readable_labels = [
        clean_feature_name(feature)
        for feature in ordered_features
    ]

    figure = go.Figure(
        data=go.Heatmap(
            z=ordered_matrix.values,
            x=readable_labels,
            y=readable_labels,
            zmin=-1,
            zmax=1,
            colorbar=dict(
                title="Correlation",
            ),
            hovertemplate=(
                "Feature X: %{x}<br>"
                "Feature Y: %{y}<br>"
                "Correlation: %{z:.3f}"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        title="Hierarchically Ordered Positioning Correlation Matrix",
        title_x=0.5,
        height=1_050,
        xaxis_tickangle=-55,
        xaxis_title="Positioning Feature",
        yaxis_title="Positioning Feature",
        margin=dict(
            t=100,
            b=280,
            l=280,
            r=80,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["correlation_analysis"]
        / "positioning_correlation_heatmap.html",
    )

    relationship_counts = (
        correlation_pairs["Relationship_Strength"]
        .value_counts()
        .reindex(
            [
                "Very Weak",
                "Weak",
                "Moderate",
                "Strong",
                "Very Strong",
            ],
            fill_value=0,
        )
        .rename_axis("Relationship_Strength")
        .reset_index(name="Feature_Pairs")
    )

    figure_strength = px.bar(
        relationship_counts,
        x="Relationship_Strength",
        y="Feature_Pairs",
        color="Relationship_Strength",
        text="Feature_Pairs",
        title="Correlation Strength Distribution",
        category_orders={
            "Relationship_Strength": [
                "Very Weak",
                "Weak",
                "Moderate",
                "Strong",
                "Very Strong",
            ]
        },
    )

    figure_strength.update_traces(
        textposition="outside",
    )

    figure_strength.update_layout(
        title_x=0.5,
        height=600,
        xaxis_title="Correlation Strength",
        yaxis_title="Number of Feature Pairs",
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(t=120),
    )

    save_plotly_figure(
        figure_strength,
        FIGURE_FOLDERS["correlation_analysis"]
        / "correlation_strength_distribution.html",
    )

    print_metric(
        "Average Absolute Correlation",
        f"{average_absolute_correlation:.4f}",
    )
    print_metric(
        f"Relationships ≥ {LOW_CORRELATION_THRESHOLD:.2f}",
        f"{meaningful_relationship_rate:.2f}%",
    )
    print_metric(
        f"Highly Correlated Pairs ≥ {HIGH_CORRELATION_THRESHOLD:.2f}",
        f"{len(high_correlation_pairs):,}",
    )

    print_subsection("Strongest Feature Relationships")
    display_dataframe(correlation_pairs, rows=20)

    return {
        "correlation_matrix": correlation_matrix,
        "correlation_pairs": correlation_pairs,
        "high_correlation_pairs": high_correlation_pairs,
        "average_absolute_correlation": average_absolute_correlation,
        "meaningful_relationship_rate": meaningful_relationship_rate,
    }


# =============================================================================
# PART 9: KMO AND BARTLETT TESTS
# =============================================================================

def analyze_sampling_adequacy(
    scaled_df: pd.DataFrame,
) -> dict:
    """Perform KMO and Bartlett's test of sphericity."""

    print_section("STEP 6: KMO AND BARTLETT SAMPLING ADEQUACY")

    print_purpose(
        "Evaluate whether the feature correlations are sufficiently compact and "
        "statistically different from an identity matrix for factor extraction."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    numeric_df = safe_numeric_dataframe(
        scaled_df[feature_columns]
    )

    nonconstant_columns = [
        column
        for column in numeric_df.columns
        if numeric_df[column].nunique() > 1
    ]

    numeric_df = numeric_df[
        nonconstant_columns
    ].copy()

    if numeric_df.shape[1] < 2:
        raise ValueError(
            "At least 2 nonconstant features are required for "
            "KMO and Bartlett diagnostics."
        )

    try:
        kmo_per_feature, overall_kmo = calculate_kmo(
            numeric_df
        )
    except Exception as error:
        raise RuntimeError(
            "KMO calculation failed. Review constant or perfectly "
            f"correlated features. Original error: {error}"
        ) from error

    try:
        bartlett_chi_square, bartlett_p_value = (
            calculate_bartlett_sphericity(
                numeric_df
            )
        )
    except Exception as error:
        raise RuntimeError(
            "Bartlett's test failed. Review the feature matrix. "
            f"Original error: {error}"
        ) from error

    kmo_df = pd.DataFrame(
        {
            "Feature": nonconstant_columns,
            "KMO": kmo_per_feature,
        }
    )

    kmo_df["KMO_Interpretation"] = pd.cut(
        kmo_df["KMO"],
        bins=[
            -np.inf,
            0.50,
            0.60,
            0.70,
            0.80,
            0.90,
            np.inf,
        ],
        labels=[
            "Unacceptable",
            "Poor",
            "Mediocre",
            "Middling",
            "Meritorious",
            "Marvelous",
        ],
    ).astype(str)

    kmo_df = kmo_df.sort_values(
        "KMO",
        ascending=True,
    )

    kmo_df.to_csv(
        RESULT_FOLDERS["sampling_adequacy"]
        / "feature_kmo_scores.csv",
        index=False,
    )

    overall_kmo_status = quality_status(
        overall_kmo,
        good_threshold=0.70,
        warning_threshold=0.50,
        higher_is_better=True,
    )

    bartlett_status = (
        "Significant"
        if bartlett_p_value < 0.05
        else "Not Significant"
    )

    sampling_summary = {
        "overall_kmo": float(overall_kmo),
        "overall_kmo_status": overall_kmo_status,
        "bartlett_chi_square": float(
            bartlett_chi_square
        ),
        "bartlett_p_value": float(
            bartlett_p_value
        ),
        "bartlett_status": bartlett_status,
        "features_below_kmo_0_50": int(
            (kmo_df["KMO"] < 0.50).sum()
        ),
        "features_above_kmo_0_70": int(
            (kmo_df["KMO"] >= 0.70).sum()
        ),
    }

    save_json(
        sampling_summary,
        RESULT_FOLDERS["sampling_adequacy"]
        / "sampling_adequacy_summary.json",
    )

    kmo_plot_df = kmo_df.copy()

    kmo_plot_df["Feature_Label"] = kmo_plot_df[
        "Feature"
    ].map(clean_feature_name)

    figure = px.bar(
        kmo_plot_df,
        x="KMO",
        y="Feature_Label",
        color="KMO_Interpretation",
        text="KMO",
        orientation="h",
        title="Feature-Level Kaiser-Meyer-Olkin Scores",
        category_orders={
            "KMO_Interpretation": [
                "Unacceptable",
                "Poor",
                "Mediocre",
                "Middling",
                "Meritorious",
                "Marvelous",
            ]
        },
    )

    figure.add_vline(
        x=0.50,
        line_dash="dash",
        annotation_text="Minimum acceptable KMO",
        annotation_position="top",
    )

    figure.add_vline(
        x=0.70,
        line_dash="dot",
        annotation_text="Preferred KMO",
        annotation_position="bottom",
    )

    figure.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside",
    )

    figure.update_layout(
        title_x=0.5,
        height=max(
            750,
            len(kmo_plot_df) * 26,
        ),
        xaxis_title="KMO Score",
        yaxis_title="Feature",
        legend=dict(
            orientation="h",
            y=1.10,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
            l=300,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["sampling_adequacy"]
        / "feature_kmo_scores.html",
    )

    test_summary_df = pd.DataFrame(
        [
            {
                "Diagnostic": "Overall KMO",
                "Value": overall_kmo,
                "Threshold": "≥ 0.50 minimum; ≥ 0.70 preferred",
                "Status": overall_kmo_status,
            },
            {
                "Diagnostic": "Bartlett Chi-Square",
                "Value": bartlett_chi_square,
                "Threshold": "Large relative to degrees of freedom",
                "Status": bartlett_status,
            },
            {
                "Diagnostic": "Bartlett P-Value",
                "Value": bartlett_p_value,
                "Threshold": "< 0.05",
                "Status": bartlett_status,
            },
        ]
    )

    test_summary_df.to_csv(
        RESULT_FOLDERS["sampling_adequacy"]
        / "kmo_bartlett_summary.csv",
        index=False,
    )

    print_metric(
        "Overall KMO",
        f"{overall_kmo:.4f}",
    )
    print_metric(
        "Overall KMO Status",
        overall_kmo_status,
    )
    print_metric(
        "Bartlett Chi-Square",
        f"{bartlett_chi_square:,.4f}",
    )
    print_metric(
        "Bartlett P-Value",
        f"{bartlett_p_value:.10f}",
    )
    print_metric(
        "Bartlett Test Status",
        bartlett_status,
    )
    print_metric(
        "Features with KMO Below 0.50",
        int((kmo_df["KMO"] < 0.50).sum()),
    )

    print_subsection("Lowest Feature-Level KMO Scores")
    display_dataframe(kmo_df, rows=15)

    return {
        "kmo_scores": kmo_df,
        "overall_kmo": float(overall_kmo),
        "overall_kmo_status": overall_kmo_status,
        "bartlett_chi_square": float(
            bartlett_chi_square
        ),
        "bartlett_p_value": float(
            bartlett_p_value
        ),
        "bartlett_status": bartlett_status,
    }


# =============================================================================
# PART 10: MULTICOLLINEARITY ANALYSIS
# =============================================================================

def calculate_feature_vif(
    numeric_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate VIF values with numerical safeguards."""

    clean_df = safe_numeric_dataframe(
        numeric_df
    )

    clean_df = clean_df.loc[
        :,
        clean_df.nunique() > 1,
    ]

    if clean_df.shape[1] > MAX_VIF_FEATURES:
        print(
            f"\nVIF feature limit applied: "
            f"{clean_df.shape[1]} features reduced to "
            f"{MAX_VIF_FEATURES}."
        )

        feature_variances = clean_df.var().sort_values(
            ascending=False
        )

        selected_columns = feature_variances.head(
            MAX_VIF_FEATURES
        ).index.tolist()

        clean_df = clean_df[selected_columns]

    scaler = StandardScaler()
    standardized_array = scaler.fit_transform(
        clean_df
    )

    vif_records = []

    for feature_index, feature_name in enumerate(
        clean_df.columns
    ):
        try:
            vif_value = variance_inflation_factor(
                standardized_array,
                feature_index,
            )
        except Exception:
            vif_value = np.inf

        vif_records.append(
            {
                "Feature": feature_name,
                "VIF": float(vif_value),
            }
        )

    vif_df = pd.DataFrame(vif_records)

    vif_df["VIF_Status"] = pd.cut(
        vif_df["VIF"],
        bins=[
            -np.inf,
            5,
            10,
            np.inf,
        ],
        labels=[
            "Acceptable",
            "Moderate Multicollinearity",
            "High Multicollinearity",
        ],
    ).astype(str)

    return vif_df.sort_values(
        "VIF",
        ascending=False,
    )


def analyze_multicollinearity(
    scaled_df: pd.DataFrame,
    correlation_results: dict,
) -> dict:
    """Analyze VIF and correlation-based redundancy."""

    print_section("STEP 7: MULTICOLLINEARITY ANALYSIS")

    print_purpose(
        "Measure redundant information among the positioning variables and "
        "identify features that may dominate PCA because they capture nearly "
        "identical behavior."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    numeric_df = safe_numeric_dataframe(
        scaled_df[feature_columns]
    )

    vif_df = calculate_feature_vif(
        numeric_df
    )

    vif_df.to_csv(
        RESULT_FOLDERS["multicollinearity"]
        / "variance_inflation_factors.csv",
        index=False,
    )

    high_vif_features = vif_df[
        vif_df["VIF"] > 10
    ].copy()

    moderate_vif_features = vif_df[
        (vif_df["VIF"] > 5)
        & (vif_df["VIF"] <= 10)
    ].copy()

    multicollinearity_summary = {
        "features_evaluated": int(len(vif_df)),
        "maximum_vif": float(
            vif_df["VIF"].replace(
                np.inf,
                np.nan,
            ).max()
        ),
        "median_vif": float(
            vif_df["VIF"].replace(
                np.inf,
                np.nan,
            ).median()
        ),
        "high_vif_features": int(
            len(high_vif_features)
        ),
        "moderate_vif_features": int(
            len(moderate_vif_features)
        ),
        "high_correlation_pairs": int(
            len(
                correlation_results[
                    "high_correlation_pairs"
                ]
            )
        ),
    }

    save_json(
        multicollinearity_summary,
        RESULT_FOLDERS["multicollinearity"]
        / "multicollinearity_summary.json",
    )

    plot_df = vif_df.copy()

    plot_df["VIF_Display"] = plot_df["VIF"].replace(
        np.inf,
        np.nan,
    )

    finite_max = plot_df["VIF_Display"].max()

    if pd.isna(finite_max):
        finite_max = 20

    plot_df["VIF_Display"] = plot_df[
        "VIF_Display"
    ].fillna(
        max(finite_max * 1.10, 20)
    )

    plot_df["Feature_Label"] = plot_df[
        "Feature"
    ].map(clean_feature_name)

    figure = px.bar(
        plot_df.sort_values(
            "VIF_Display",
            ascending=True,
        ),
        x="VIF_Display",
        y="Feature_Label",
        color="VIF_Status",
        orientation="h",
        title="Variance Inflation Factor by Positioning Feature",
        labels={
            "VIF_Display": "Variance Inflation Factor",
            "Feature_Label": "Feature",
        },
    )

    figure.add_vline(
        x=5,
        line_dash="dot",
        annotation_text="Moderate threshold",
        annotation_position="top",
    )

    figure.add_vline(
        x=10,
        line_dash="dash",
        annotation_text="High threshold",
        annotation_position="bottom",
    )

    figure.update_layout(
        title_x=0.5,
        height=max(
            750,
            len(plot_df) * 25,
        ),
        legend=dict(
            orientation="h",
            y=1.10,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
            l=300,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["multicollinearity"]
        / "variance_inflation_factor_analysis.html",
    )

    print_metric(
        "Features Evaluated",
        f"{len(vif_df):,}",
    )
    print_metric(
        "High VIF Features",
        f"{len(high_vif_features):,}",
    )
    print_metric(
        "Moderate VIF Features",
        f"{len(moderate_vif_features):,}",
    )
    print_metric(
        "High-Correlation Feature Pairs",
        f"{multicollinearity_summary['high_correlation_pairs']:,}",
    )

    print_subsection("Highest Variance Inflation Factors")
    display_dataframe(vif_df, rows=20)

    return {
        "vif_scores": vif_df,
        "high_vif_features": high_vif_features,
        "moderate_vif_features": moderate_vif_features,
        "summary": multicollinearity_summary,
    }


# =============================================================================
# PART 11: DISTRIBUTION AND NORMALITY ANALYSIS
# =============================================================================

def analyze_distributions(
    scaled_df: pd.DataFrame,
) -> dict:
    """
    Evaluate skewness, kurtosis, and normality for each positioning feature.

    This diagnostic identifies variables with extreme distribution shapes that
    may disproportionately influence PCA or factor analysis.
    """

    print_section("STEP 8: DISTRIBUTION AND NORMALITY ANALYSIS")

    print_purpose(
        "Assess whether extreme skewness, kurtosis, or unusual distribution "
        "shapes may distort the covariance structure used by PCA and factor "
        "analysis."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    numeric_df = safe_numeric_dataframe(
        scaled_df[feature_columns]
    )

    if len(numeric_df) > MAX_NORMALITY_SAMPLE:
        normality_sample = numeric_df.sample(
            n=MAX_NORMALITY_SAMPLE,
            random_state=RANDOM_STATE,
        )
    else:
        normality_sample = numeric_df.copy()

    distribution_records = []

    for feature in feature_columns:
        feature_values = numeric_df[feature]
        sampled_values = normality_sample[feature]

        skewness = float(
            stats.skew(
                feature_values,
                bias=False,
                nan_policy="omit",
            )
        )

        kurtosis = float(
            stats.kurtosis(
                feature_values,
                fisher=True,
                bias=False,
                nan_policy="omit",
            )
        )

        try:
            normality_statistic, normality_p_value = stats.normaltest(
                sampled_values
            )
        except Exception:
            normality_statistic = np.nan
            normality_p_value = np.nan

        distribution_records.append(
            {
                "Feature": feature,
                "Skewness": skewness,
                "Absolute_Skewness": abs(skewness),
                "Excess_Kurtosis": kurtosis,
                "Absolute_Kurtosis": abs(kurtosis),
                "Normality_Statistic": normality_statistic,
                "Normality_P_Value": normality_p_value,
                "Normally_Distributed_At_0_05": bool(
                    normality_p_value >= 0.05
                    if not pd.isna(normality_p_value)
                    else False
                ),
            }
        )

    distribution_df = pd.DataFrame(
        distribution_records
    )

    distribution_df["Skewness_Status"] = pd.cut(
        distribution_df["Absolute_Skewness"],
        bins=[
            -np.inf,
            0.50,
            1.00,
            np.inf,
        ],
        labels=[
            "Low Skewness",
            "Moderate Skewness",
            "High Skewness",
        ],
    ).astype(str)

    distribution_df["Kurtosis_Status"] = pd.cut(
        distribution_df["Absolute_Kurtosis"],
        bins=[
            -np.inf,
            1.00,
            3.00,
            np.inf,
        ],
        labels=[
            "Low Kurtosis",
            "Moderate Kurtosis",
            "High Kurtosis",
        ],
    ).astype(str)

    distribution_df["Distribution_Risk"] = np.select(
        [
            (
                distribution_df["Absolute_Skewness"] > 1.00
            )
            | (
                distribution_df["Absolute_Kurtosis"] > 3.00
            ),
            (
                distribution_df["Absolute_Skewness"] > 0.50
            )
            | (
                distribution_df["Absolute_Kurtosis"] > 1.00
            ),
        ],
        [
            "High",
            "Moderate",
        ],
        default="Low",
    )

    distribution_df = distribution_df.sort_values(
        [
            "Distribution_Risk",
            "Absolute_Skewness",
            "Absolute_Kurtosis",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    )

    distribution_df.to_csv(
        RESULT_FOLDERS["distribution_analysis"]
        / "feature_distribution_diagnostics.csv",
        index=False,
    )

    skewed_features = distribution_df[
        distribution_df["Absolute_Skewness"] > 1.00
    ].copy()

    skewed_features.to_csv(
        RESULT_FOLDERS["distribution_analysis"]
        / "highly_skewed_features.csv",
        index=False,
    )

    high_kurtosis_features = distribution_df[
        distribution_df["Absolute_Kurtosis"] > 3.00
    ].copy()

    high_kurtosis_features.to_csv(
        RESULT_FOLDERS["distribution_analysis"]
        / "high_kurtosis_features.csv",
        index=False,
    )

    non_normal_features = distribution_df[
        distribution_df["Normality_P_Value"] < 0.05
    ].copy()

    non_normal_features.to_csv(
        RESULT_FOLDERS["distribution_analysis"]
        / "non_normal_features.csv",
        index=False,
    )

    distribution_summary = {
        "features_evaluated": int(
            len(distribution_df)
        ),
        "highly_skewed_features": int(
            len(skewed_features)
        ),
        "high_kurtosis_features": int(
            len(high_kurtosis_features)
        ),
        "normally_distributed_features": int(
            distribution_df[
                "Normally_Distributed_At_0_05"
            ].sum()
        ),
        "non_normal_features": int(
            len(non_normal_features)
        ),
        "high_distribution_risk_features": int(
            (
                distribution_df["Distribution_Risk"]
                == "High"
            ).sum()
        ),
        "moderate_distribution_risk_features": int(
            (
                distribution_df["Distribution_Risk"]
                == "Moderate"
            ).sum()
        ),
        "normality_sample_size": int(
            len(normality_sample)
        ),
    }

    save_json(
        distribution_summary,
        RESULT_FOLDERS["distribution_analysis"]
        / "distribution_summary.json",
    )

    plot_df = distribution_df.copy()

    plot_df["Feature_Label"] = plot_df[
        "Feature"
    ].map(clean_feature_name)

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            name="Skewness",
            x=plot_df["Feature_Label"],
            y=plot_df["Skewness"],
            hovertemplate=(
                "Feature: %{x}<br>"
                "Skewness: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Bar(
            name="Excess Kurtosis",
            x=plot_df["Feature_Label"],
            y=plot_df["Excess_Kurtosis"],
            hovertemplate=(
                "Feature: %{x}<br>"
                "Excess Kurtosis: %{y:.4f}"
                "<extra></extra>"
            ),
        )
    )

    figure.add_hline(
        y=1.00,
        line_dash="dot",
        annotation_text="Skewness review threshold",
        annotation_position="top left",
    )

    figure.add_hline(
        y=-1.00,
        line_dash="dot",
    )

    figure.update_layout(
        title="Feature Distribution Diagnostics",
        title_x=0.5,
        barmode="group",
        height=760,
        xaxis_title="Positioning Feature",
        yaxis_title="Diagnostic Value",
        xaxis_tickangle=-55,
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
            b=250,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["distribution_analysis"]
        / "feature_distribution_diagnostics.html",
    )

    risk_counts = (
        distribution_df["Distribution_Risk"]
        .value_counts()
        .reindex(
            [
                "Low",
                "Moderate",
                "High",
            ],
            fill_value=0,
        )
        .rename_axis("Distribution_Risk")
        .reset_index(name="Feature_Count")
    )

    risk_figure = px.bar(
        risk_counts,
        x="Distribution_Risk",
        y="Feature_Count",
        color="Distribution_Risk",
        text="Feature_Count",
        title="Distribution Risk Classification",
        category_orders={
            "Distribution_Risk": [
                "Low",
                "Moderate",
                "High",
            ]
        },
    )

    risk_figure.update_traces(
        textposition="outside",
    )

    risk_figure.update_layout(
        title_x=0.5,
        height=600,
        xaxis_title="Distribution Risk",
        yaxis_title="Number of Features",
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=120,
        ),
    )

    save_plotly_figure(
        risk_figure,
        FIGURE_FOLDERS["distribution_analysis"]
        / "distribution_risk_classification.html",
    )

    print_metric(
        "Features Evaluated",
        f"{len(distribution_df):,}",
    )
    print_metric(
        "Highly Skewed Features",
        f"{len(skewed_features):,}",
    )
    print_metric(
        "High-Kurtosis Features",
        f"{len(high_kurtosis_features):,}",
    )
    print_metric(
        "Normally Distributed Features",
        f"{distribution_summary['normally_distributed_features']:,}",
    )
    print_metric(
        "High Distribution-Risk Features",
        f"{distribution_summary['high_distribution_risk_features']:,}",
    )

    print_subsection(
        "Features with the Highest Distribution Risk"
    )

    display_dataframe(
        distribution_df.sort_values(
            [
                "Absolute_Skewness",
                "Absolute_Kurtosis",
            ],
            ascending=False,
        ),
        rows=20,
    )

    return {
        "distribution_diagnostics": distribution_df,
        "highly_skewed_features": skewed_features,
        "high_kurtosis_features": high_kurtosis_features,
        "non_normal_features": non_normal_features,
        "summary": distribution_summary,
    }


# =============================================================================
# PART 12: OUTLIER ANALYSIS
# =============================================================================

def analyze_outliers(
    scaled_df: pd.DataFrame,
) -> dict:
    """
    Detect feature-level and customer-level outliers using standardized scores
    and the interquartile range method.
    """

    print_section("STEP 9: OUTLIER ANALYSIS")

    print_purpose(
        "Identify extreme customer observations that may disproportionately "
        "influence principal components, factor loadings, and perceptual maps."
    )

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    numeric_df = safe_numeric_dataframe(
        scaled_df[feature_columns]
    )

    z_score_array = np.abs(
        stats.zscore(
            numeric_df,
            axis=0,
            nan_policy="omit",
        )
    )

    z_score_df = pd.DataFrame(
        z_score_array,
        columns=feature_columns,
        index=numeric_df.index,
    )

    z_score_df = z_score_df.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0.0)

    feature_outlier_records = []

    for feature in feature_columns:
        series = numeric_df[feature]

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        iqr_outlier_mask = (
            (series < lower_bound)
            | (series > upper_bound)
        )

        z_outlier_mask = (
            z_score_df[feature]
            > OUTLIER_Z_THRESHOLD
        )

        feature_outlier_records.append(
            {
                "Feature": feature,
                "IQR_Lower_Bound": lower_bound,
                "IQR_Upper_Bound": upper_bound,
                "IQR_Outlier_Count": int(
                    iqr_outlier_mask.sum()
                ),
                "IQR_Outlier_Pct": float(
                    iqr_outlier_mask.mean() * 100
                ),
                "Z_Score_Outlier_Count": int(
                    z_outlier_mask.sum()
                ),
                "Z_Score_Outlier_Pct": float(
                    z_outlier_mask.mean() * 100
                ),
                "Maximum_Absolute_Z_Score": float(
                    z_score_df[feature].max()
                ),
            }
        )

    feature_outlier_df = pd.DataFrame(
        feature_outlier_records
    )

    feature_outlier_df["Outlier_Risk"] = np.select(
        [
            feature_outlier_df[
                "Z_Score_Outlier_Pct"
            ] > 5.00,
            feature_outlier_df[
                "Z_Score_Outlier_Pct"
            ] > 1.00,
        ],
        [
            "High",
            "Moderate",
        ],
        default="Low",
    )

    feature_outlier_df = feature_outlier_df.sort_values(
        "Z_Score_Outlier_Pct",
        ascending=False,
    )

    feature_outlier_df.to_csv(
        RESULT_FOLDERS["outlier_analysis"]
        / "feature_outlier_diagnostics.csv",
        index=False,
    )

    customer_outlier_df = pd.DataFrame(
        {
            "Customer_ID": scaled_df[
                "Customer_ID"
            ].values,
            "Outlier_Feature_Count": (
                z_score_df
                > OUTLIER_Z_THRESHOLD
            ).sum(axis=1).values,
            "Maximum_Absolute_Z_Score": (
                z_score_df.max(axis=1).values
            ),
            "Average_Absolute_Z_Score": (
                z_score_df.mean(axis=1).values
            ),
        }
    )

    customer_outlier_df[
        "Customer_Outlier_Flag"
    ] = (
        customer_outlier_df[
            "Outlier_Feature_Count"
        ] > 0
    )

    customer_outlier_df[
        "Severe_Outlier_Flag"
    ] = (
        customer_outlier_df[
            "Outlier_Feature_Count"
        ] >= 3
    ) | (
        customer_outlier_df[
            "Maximum_Absolute_Z_Score"
        ] >= 5
    )

    customer_outlier_df[
        "Customer_Outlier_Status"
    ] = np.select(
        [
            customer_outlier_df[
                "Severe_Outlier_Flag"
            ],
            customer_outlier_df[
                "Customer_Outlier_Flag"
            ],
        ],
        [
            "Severe Outlier",
            "Moderate Outlier",
        ],
        default="Within Expected Range",
    )

    customer_outlier_df = customer_outlier_df.sort_values(
        [
            "Outlier_Feature_Count",
            "Maximum_Absolute_Z_Score",
        ],
        ascending=False,
    )

    customer_outlier_df.to_csv(
        RESULT_FOLDERS["outlier_analysis"]
        / "customer_outlier_diagnostics.csv",
        index=False,
    )

    total_outlier_customers = int(
        customer_outlier_df[
            "Customer_Outlier_Flag"
        ].sum()
    )

    severe_outlier_customers = int(
        customer_outlier_df[
            "Severe_Outlier_Flag"
        ].sum()
    )

    outlier_customer_rate = float(
        customer_outlier_df[
            "Customer_Outlier_Flag"
        ].mean()
        * 100
    )

    severe_outlier_rate = float(
        customer_outlier_df[
            "Severe_Outlier_Flag"
        ].mean()
        * 100
    )

    outlier_summary = {
        "customers_evaluated": int(
            len(customer_outlier_df)
        ),
        "features_evaluated": int(
            len(feature_outlier_df)
        ),
        "customers_with_outliers": total_outlier_customers,
        "customer_outlier_rate_pct": outlier_customer_rate,
        "severe_outlier_customers": severe_outlier_customers,
        "severe_outlier_rate_pct": severe_outlier_rate,
        "features_with_more_than_5_pct_outliers": int(
            (
                feature_outlier_df[
                    "Z_Score_Outlier_Pct"
                ] > 5.00
            ).sum()
        ),
        "maximum_detected_z_score": float(
            customer_outlier_df[
                "Maximum_Absolute_Z_Score"
            ].max()
        ),
    }

    save_json(
        outlier_summary,
        RESULT_FOLDERS["outlier_analysis"]
        / "outlier_summary.json",
    )

    plot_df = feature_outlier_df.copy()

    plot_df["Feature_Label"] = plot_df[
        "Feature"
    ].map(clean_feature_name)

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            name="Z-Score Outlier %",
            x=plot_df["Feature_Label"],
            y=plot_df["Z_Score_Outlier_Pct"],
            hovertemplate=(
                "Feature: %{x}<br>"
                "Z-Score Outlier Rate: %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    figure.add_trace(
        go.Bar(
            name="IQR Outlier %",
            x=plot_df["Feature_Label"],
            y=plot_df["IQR_Outlier_Pct"],
            hovertemplate=(
                "Feature: %{x}<br>"
                "IQR Outlier Rate: %{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        title="Feature-Level Outlier Rates",
        title_x=0.5,
        barmode="group",
        height=760,
        xaxis_title="Positioning Feature",
        yaxis_title="Outlier Rate (%)",
        xaxis_tickangle=-55,
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
            b=250,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["outlier_analysis"]
        / "feature_outlier_rates.html",
    )

    status_counts = (
        customer_outlier_df[
            "Customer_Outlier_Status"
        ]
        .value_counts()
        .reindex(
            [
                "Within Expected Range",
                "Moderate Outlier",
                "Severe Outlier",
            ],
            fill_value=0,
        )
        .rename_axis("Customer_Outlier_Status")
        .reset_index(name="Customer_Count")
    )

    status_figure = px.bar(
        status_counts,
        x="Customer_Outlier_Status",
        y="Customer_Count",
        color="Customer_Outlier_Status",
        text="Customer_Count",
        title="Customer Outlier Classification",
        category_orders={
            "Customer_Outlier_Status": [
                "Within Expected Range",
                "Moderate Outlier",
                "Severe Outlier",
            ]
        },
    )

    status_figure.update_traces(
        textposition="outside",
    )

    status_figure.update_layout(
        title_x=0.5,
        height=600,
        xaxis_title="Customer Outlier Status",
        yaxis_title="Customer Count",
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=120,
        ),
    )

    save_plotly_figure(
        status_figure,
        FIGURE_FOLDERS["outlier_analysis"]
        / "customer_outlier_classification.html",
    )

    print_metric(
        "Customers Evaluated",
        f"{len(customer_outlier_df):,}",
    )
    print_metric(
        "Customers with At Least One Outlier",
        f"{total_outlier_customers:,}",
    )
    print_metric(
        "Customer Outlier Rate",
        f"{outlier_customer_rate:.2f}%",
    )
    print_metric(
        "Severe Outlier Customers",
        f"{severe_outlier_customers:,}",
    )
    print_metric(
        "Severe Outlier Rate",
        f"{severe_outlier_rate:.2f}%",
    )

    print_subsection(
        "Features with the Highest Outlier Rates"
    )

    display_dataframe(
        feature_outlier_df,
        rows=20,
    )

    print_subsection(
        "Customers with the Most Extreme Observations"
    )

    display_dataframe(
        customer_outlier_df,
        rows=20,
    )

    return {
        "feature_outlier_diagnostics": feature_outlier_df,
        "customer_outlier_diagnostics": customer_outlier_df,
        "summary": outlier_summary,
    }


# =============================================================================
# PART 13: FEATURE SCREENING AND PCA-READY DATASET
# =============================================================================

def select_redundant_features(
    correlation_results: dict,
    vif_results: dict,
    quality_results: dict,
    sampling_results: dict,
    distribution_results: dict,
) -> pd.DataFrame:
    """
    Build a feature screening table and recommend whether each feature should
    be retained, reviewed, transformed, or excluded.
    """

    correlation_pairs = correlation_results[
        "correlation_pairs"
    ]

    vif_df = vif_results[
        "vif_scores"
    ].copy()

    quality_df = quality_results[
        "feature_quality"
    ].copy()

    kmo_df = sampling_results[
        "kmo_scores"
    ].copy()

    distribution_df = distribution_results[
        "distribution_diagnostics"
    ].copy()

    all_features = sorted(
        quality_df["Feature"].unique().tolist()
    )

    screening_records = []

    for feature in all_features:
        quality_row = quality_df[
            quality_df["Feature"] == feature
        ]

        vif_row = vif_df[
            vif_df["Feature"] == feature
        ]

        kmo_row = kmo_df[
            kmo_df["Feature"] == feature
        ]

        distribution_row = distribution_df[
            distribution_df["Feature"] == feature
        ]

        related_pairs = correlation_pairs[
            (
                correlation_pairs["Feature_1"]
                == feature
            )
            | (
                correlation_pairs["Feature_2"]
                == feature
            )
        ]

        strongest_absolute_correlation = (
            float(
                related_pairs[
                    "Absolute_Correlation"
                ].max()
            )
            if not related_pairs.empty
            else 0.0
        )

        high_correlation_relationships = int(
            (
                related_pairs[
                    "Absolute_Correlation"
                ]
                >= HIGH_CORRELATION_THRESHOLD
            ).sum()
        )

        constant_feature = bool(
            quality_row[
                "Constant_Feature"
            ].iloc[0]
        )

        low_variance_feature = bool(
            quality_row[
                "Low_Variance_Feature"
            ].iloc[0]
        )

        missing_pct = float(
            quality_row[
                "Missing_Pct"
            ].iloc[0]
        )

        vif_value = (
            float(vif_row["VIF"].iloc[0])
            if not vif_row.empty
            else np.nan
        )

        kmo_value = (
            float(kmo_row["KMO"].iloc[0])
            if not kmo_row.empty
            else np.nan
        )

        absolute_skewness = (
            float(
                distribution_row[
                    "Absolute_Skewness"
                ].iloc[0]
            )
            if not distribution_row.empty
            else np.nan
        )

        absolute_kurtosis = (
            float(
                distribution_row[
                    "Absolute_Kurtosis"
                ].iloc[0]
            )
            if not distribution_row.empty
            else np.nan
        )

        reasons = []
        risk_score = 0

        if constant_feature:
            reasons.append("Constant feature")
            risk_score += 100

        if low_variance_feature:
            reasons.append("Low variance")
            risk_score += 30

        if missing_pct > 20:
            reasons.append("High missingness")
            risk_score += 30
        elif missing_pct > 5:
            reasons.append("Moderate missingness")
            risk_score += 10

        if not pd.isna(vif_value):
            if np.isinf(vif_value) or vif_value > 10:
                reasons.append("High multicollinearity")
                risk_score += 30
            elif vif_value > 5:
                reasons.append("Moderate multicollinearity")
                risk_score += 15

        if not pd.isna(kmo_value):
            if kmo_value < 0.50:
                reasons.append("KMO below 0.50")
                risk_score += 30
            elif kmo_value < 0.60:
                reasons.append("Weak KMO")
                risk_score += 15

        if strongest_absolute_correlation >= 0.95:
            reasons.append(
                "Near-duplicate correlation"
            )
            risk_score += 30
        elif strongest_absolute_correlation >= 0.90:
            reasons.append(
                "Very high correlation"
            )
            risk_score += 15

        if not pd.isna(absolute_skewness):
            if absolute_skewness > 2:
                reasons.append(
                    "Extreme skewness"
                )
                risk_score += 20
            elif absolute_skewness > 1:
                reasons.append(
                    "High skewness"
                )
                risk_score += 10

        if not pd.isna(absolute_kurtosis):
            if absolute_kurtosis > 5:
                reasons.append(
                    "Extreme kurtosis"
                )
                risk_score += 20
            elif absolute_kurtosis > 3:
                reasons.append(
                    "High kurtosis"
                )
                risk_score += 10

        if constant_feature:
            recommendation = "Exclude"
        elif low_variance_feature:
            recommendation = "Exclude"
        elif risk_score >= 60:
            recommendation = "Exclude"
        elif risk_score >= 30:
            recommendation = "Review"
        elif (
            not pd.isna(absolute_skewness)
            and absolute_skewness > 1
        ):
            recommendation = "Transform or Winsorize"
        else:
            recommendation = "Retain"

        screening_records.append(
            {
                "Feature": feature,
                "Missing_Pct": missing_pct,
                "Constant_Feature": constant_feature,
                "Low_Variance_Feature": low_variance_feature,
                "VIF": vif_value,
                "KMO": kmo_value,
                "Strongest_Absolute_Correlation": (
                    strongest_absolute_correlation
                ),
                "High_Correlation_Relationships": (
                    high_correlation_relationships
                ),
                "Absolute_Skewness": absolute_skewness,
                "Absolute_Kurtosis": absolute_kurtosis,
                "Screening_Risk_Score": risk_score,
                "Recommendation": recommendation,
                "Screening_Reasons": (
                    "; ".join(reasons)
                    if reasons
                    else "No material concerns"
                ),
            }
        )

    feature_screening_df = pd.DataFrame(
        screening_records
    )

    recommendation_order = {
        "Exclude": 1,
        "Review": 2,
        "Transform or Winsorize": 3,
        "Retain": 4,
    }

    feature_screening_df[
        "Recommendation_Order"
    ] = feature_screening_df[
        "Recommendation"
    ].map(
        recommendation_order
    )

    feature_screening_df = (
        feature_screening_df
        .sort_values(
            [
                "Recommendation_Order",
                "Screening_Risk_Score",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop(
            columns=[
                "Recommendation_Order"
            ]
        )
    )

    return feature_screening_df


def remove_redundant_features(
    scaled_df: pd.DataFrame,
    feature_screening_df: pd.DataFrame,
    correlation_results: dict,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    Produce a conservative PCA-ready matrix.

    The routine removes constant or low-variance features and resolves nearly
    duplicated pairs with absolute correlations of at least 0.95. Features
    marked only for review are retained so that potentially meaningful business
    dimensions are not discarded automatically.
    """

    feature_columns = [
        column
        for column in scaled_df.columns
        if column != "Customer_ID"
    ]

    automatic_exclusions = feature_screening_df[
        feature_screening_df["Recommendation"]
        == "Exclude"
    ]["Feature"].tolist()

    retained_features = [
        feature
        for feature in feature_columns
        if feature not in automatic_exclusions
    ]

    correlation_pairs = correlation_results[
        "correlation_pairs"
    ].copy()

    near_duplicate_pairs = correlation_pairs[
        correlation_pairs[
            "Absolute_Correlation"
        ] >= 0.95
    ].copy()

    redundant_exclusions = []

    risk_lookup = (
        feature_screening_df
        .set_index("Feature")[
            "Screening_Risk_Score"
        ]
        .to_dict()
    )

    for _, row in near_duplicate_pairs.iterrows():
        feature_1 = row["Feature_1"]
        feature_2 = row["Feature_2"]

        if (
            feature_1 not in retained_features
            or feature_2 not in retained_features
        ):
            continue

        feature_1_risk = risk_lookup.get(
            feature_1,
            0,
        )

        feature_2_risk = risk_lookup.get(
            feature_2,
            0,
        )

        if feature_1_risk > feature_2_risk:
            feature_to_remove = feature_1
        elif feature_2_risk > feature_1_risk:
            feature_to_remove = feature_2
        else:
            feature_to_remove = sorted(
                [
                    feature_1,
                    feature_2,
                ]
            )[1]

        if feature_to_remove in retained_features:
            retained_features.remove(
                feature_to_remove
            )
            redundant_exclusions.append(
                feature_to_remove
            )

    excluded_features = sorted(
        set(
            automatic_exclusions
            + redundant_exclusions
        )
    )

    pca_ready_df = scaled_df[
        [
            "Customer_ID",
            *retained_features,
        ]
    ].copy()

    pca_ready_df = pca_ready_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    for feature in retained_features:
        median_value = pca_ready_df[
            feature
        ].median()

        if pd.isna(median_value):
            median_value = 0.0

        pca_ready_df[feature] = (
            pca_ready_df[feature]
            .fillna(median_value)
        )

    return (
        pca_ready_df,
        retained_features,
        excluded_features,
    )


def analyze_feature_screening(
    scaled_df: pd.DataFrame,
    quality_results: dict,
    correlation_results: dict,
    sampling_results: dict,
    vif_results: dict,
    distribution_results: dict,
) -> dict:
    """
    Screen features and create the final PCA-ready customer positioning matrix.
    """

    print_section("STEP 10: FEATURE SCREENING AND PCA-READY MATRIX")

    print_purpose(
        "Combine data quality, correlation, KMO, multicollinearity, and "
        "distribution diagnostics into a transparent feature-retention "
        "framework for PCA."
    )

    feature_screening_df = select_redundant_features(
        correlation_results=correlation_results,
        vif_results=vif_results,
        quality_results=quality_results,
        sampling_results=sampling_results,
        distribution_results=distribution_results,
    )

    (
        pca_ready_df,
        retained_features,
        excluded_features,
    ) = remove_redundant_features(
        scaled_df=scaled_df,
        feature_screening_df=feature_screening_df,
        correlation_results=correlation_results,
    )

    feature_screening_df[
        "Final_PCA_Status"
    ] = np.where(
        feature_screening_df[
            "Feature"
        ].isin(retained_features),
        "Retained",
        "Excluded",
    )

    feature_screening_df.to_csv(
        RESULT_FOLDERS["feature_screening"]
        / "feature_screening_recommendations.csv",
        index=False,
    )

    pca_ready_df.to_csv(
        PCA_READY_FEATURES_PATH,
        index=False,
    )

    retained_feature_df = pd.DataFrame(
        {
            "Feature": retained_features,
            "PCA_Status": "Retained",
        }
    )

    retained_feature_df.to_csv(
        RESULT_FOLDERS["feature_screening"]
        / "retained_pca_features.csv",
        index=False,
    )

    excluded_feature_df = (
        feature_screening_df[
            feature_screening_df[
                "Feature"
            ].isin(excluded_features)
        ][
            [
                "Feature",
                "Recommendation",
                "Screening_Risk_Score",
                "Screening_Reasons",
            ]
        ]
        .copy()
    )

    excluded_feature_df[
        "PCA_Status"
    ] = "Excluded"

    excluded_feature_df.to_csv(
        RESULT_FOLDERS["feature_screening"]
        / "excluded_pca_features.csv",
        index=False,
    )

    screening_summary = {
        "original_feature_count": int(
            scaled_df.shape[1] - 1
        ),
        "retained_feature_count": int(
            len(retained_features)
        ),
        "excluded_feature_count": int(
            len(excluded_features)
        ),
        "retention_rate_pct": float(
            len(retained_features)
            / max(
                scaled_df.shape[1] - 1,
                1,
            )
            * 100
        ),
        "features_marked_retain": int(
            (
                feature_screening_df[
                    "Recommendation"
                ]
                == "Retain"
            ).sum()
        ),
        "features_marked_review": int(
            (
                feature_screening_df[
                    "Recommendation"
                ]
                == "Review"
            ).sum()
        ),
        "features_marked_transform": int(
            (
                feature_screening_df[
                    "Recommendation"
                ]
                == "Transform or Winsorize"
            ).sum()
        ),
        "features_marked_exclude": int(
            (
                feature_screening_df[
                    "Recommendation"
                ]
                == "Exclude"
            ).sum()
        ),
        "pca_ready_output": str(
            PCA_READY_FEATURES_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    }

    save_json(
        screening_summary,
        RESULT_FOLDERS["feature_screening"]
        / "feature_screening_summary.json",
    )

    recommendation_counts = (
        feature_screening_df[
            "Recommendation"
        ]
        .value_counts()
        .reindex(
            [
                "Retain",
                "Transform or Winsorize",
                "Review",
                "Exclude",
            ],
            fill_value=0,
        )
        .rename_axis("Recommendation")
        .reset_index(name="Feature_Count")
    )

    figure = px.bar(
        recommendation_counts,
        x="Recommendation",
        y="Feature_Count",
        color="Recommendation",
        text="Feature_Count",
        title="Feature Screening Recommendations",
        category_orders={
            "Recommendation": [
                "Retain",
                "Transform or Winsorize",
                "Review",
                "Exclude",
            ]
        },
    )

    figure.update_traces(
        textposition="outside",
    )

    figure.update_layout(
        title_x=0.5,
        height=620,
        xaxis_title="Feature Recommendation",
        yaxis_title="Feature Count",
        legend=dict(
            orientation="h",
            y=1.13,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=120,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["feature_screening"]
        / "feature_screening_recommendations.html",
    )

    risk_plot_df = (
        feature_screening_df
        .sort_values(
            "Screening_Risk_Score",
            ascending=True,
        )
        .copy()
    )

    risk_plot_df[
        "Feature_Label"
    ] = risk_plot_df[
        "Feature"
    ].map(
        clean_feature_name
    )

    risk_figure = px.bar(
        risk_plot_df,
        x="Screening_Risk_Score",
        y="Feature_Label",
        color="Final_PCA_Status",
        orientation="h",
        title="Feature Screening Risk Score",
        hover_data=[
            "Recommendation",
            "Screening_Reasons",
        ],
    )

    risk_figure.update_layout(
        title_x=0.5,
        height=max(
            760,
            len(risk_plot_df) * 28,
        ),
        xaxis_title="Screening Risk Score",
        yaxis_title="Feature",
        legend=dict(
            orientation="h",
            y=1.10,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
            l=300,
        ),
    )

    save_plotly_figure(
        risk_figure,
        FIGURE_FOLDERS["feature_screening"]
        / "feature_screening_risk_scores.html",
    )

    print_metric(
        "Original Features",
        f"{screening_summary['original_feature_count']:,}",
    )
    print_metric(
        "Retained PCA Features",
        f"{screening_summary['retained_feature_count']:,}",
    )
    print_metric(
        "Excluded PCA Features",
        f"{screening_summary['excluded_feature_count']:,}",
    )
    print_metric(
        "Feature Retention Rate",
        f"{screening_summary['retention_rate_pct']:.2f}%",
    )
    print_metric(
        "PCA-Ready Dataset",
        screening_summary[
            "pca_ready_output"
        ],
    )

    print_subsection(
        "Feature Screening Recommendations"
    )

    display_dataframe(
        feature_screening_df,
        rows=30,
    )

    return {
        "feature_screening": feature_screening_df,
        "pca_ready_dataset": pca_ready_df,
        "retained_features": retained_features,
        "excluded_features": excluded_features,
        "summary": screening_summary,
    }


# =============================================================================
# PART 14: PCA AND FACTOR ANALYSIS READINESS ASSESSMENT
# =============================================================================

def build_readiness_scorecard(
    dataset_results: dict,
    quality_results: dict,
    correlation_results: dict,
    sampling_results: dict,
    vif_results: dict,
    distribution_results: dict,
    outlier_results: dict,
    screening_results: dict,
) -> tuple[pd.DataFrame, dict]:
    """
    Create a weighted readiness scorecard for PCA and factor analysis.
    """

    print_section("STEP 11: PCA AND FACTOR ANALYSIS READINESS ASSESSMENT")

    print_purpose(
        "Translate the technical diagnostics into an executive-ready scorecard "
        "that explains whether the customer-positioning feature matrix is ready "
        "for PCA and factor extraction."
    )

    quality_summary = quality_results[
        "quality_summary"
    ]

    distribution_summary = distribution_results[
        "summary"
    ]

    outlier_summary = outlier_results[
        "summary"
    ]

    screening_summary = screening_results[
        "summary"
    ]

    observations_per_feature = dataset_results[
        "observations_per_feature"
    ]

    overall_kmo = sampling_results[
        "overall_kmo"
    ]

    bartlett_p_value = sampling_results[
        "bartlett_p_value"
    ]

    meaningful_relationship_rate = (
        correlation_results[
            "meaningful_relationship_rate"
        ]
    )

    high_correlation_pairs = len(
        correlation_results[
            "high_correlation_pairs"
        ]
    )

    high_vif_features = len(
        vif_results[
            "high_vif_features"
        ]
    )

    retained_feature_count = screening_summary[
        "retained_feature_count"
    ]

    original_feature_count = screening_summary[
        "original_feature_count"
    ]

    checks = []

    def add_check(
        diagnostic: str,
        actual_value,
        target: str,
        passed: bool,
        weight: float,
        interpretation: str,
    ) -> None:
        checks.append(
            {
                "Diagnostic": diagnostic,
                "Actual_Value": actual_value,
                "Target": target,
                "Passed": passed,
                "Weight": weight,
                "Weighted_Score": (
                    weight
                    if passed
                    else 0.0
                ),
                "Interpretation": interpretation,
            }
        )

    add_check(
        diagnostic="Observation-to-Feature Ratio",
        actual_value=round(
            observations_per_feature,
            4,
        ),
        target="At least 5 observations per feature",
        passed=observations_per_feature >= 5,
        weight=15,
        interpretation=(
            "Measures whether the dataset contains enough customer "
            "observations relative to the number of analytical features."
        ),
    )

    add_check(
        diagnostic="Overall KMO",
        actual_value=round(
            overall_kmo,
            4,
        ),
        target="At least 0.50; 0.70 preferred",
        passed=overall_kmo >= 0.50,
        weight=20,
        interpretation=(
            "Evaluates whether the partial correlations are compact enough "
            "for reliable component or factor extraction."
        ),
    )

    add_check(
        diagnostic="Bartlett Test",
        actual_value=round(
            bartlett_p_value,
            10,
        ),
        target="P-value below 0.05",
        passed=bartlett_p_value < 0.05,
        weight=15,
        interpretation=(
            "Tests whether the correlation matrix differs significantly "
            "from an identity matrix."
        ),
    )

    add_check(
        diagnostic="Meaningful Correlation Coverage",
        actual_value=round(
            meaningful_relationship_rate,
            2,
        ),
        target="At least 20% of feature pairs above |0.20|",
        passed=meaningful_relationship_rate >= 20,
        weight=10,
        interpretation=(
            "Confirms that enough variables share meaningful relationships "
            "for dimensionality reduction."
        ),
    )

    add_check(
        diagnostic="Missing Values",
        actual_value=quality_summary[
            "total_missing_values"
        ],
        target="No unresolved missing values",
        passed=quality_summary[
            "total_missing_values"
        ] == 0,
        weight=10,
        interpretation=(
            "Confirms that the analytical matrix has no unresolved missing "
            "values before model fitting."
        ),
    )

    add_check(
        diagnostic="Constant Features",
        actual_value=quality_summary[
            "constant_features"
        ],
        target="No constant features",
        passed=quality_summary[
            "constant_features"
        ] == 0,
        weight=5,
        interpretation=(
            "Constant variables contain no analytical information and can "
            "create singularity problems."
        ),
    )

    add_check(
        diagnostic="Extreme Multicollinearity",
        actual_value=high_vif_features,
        target="No more than 20% of features with VIF above 10",
        passed=(
            high_vif_features
            / max(
                original_feature_count,
                1,
            )
            <= 0.20
        ),
        weight=10,
        interpretation=(
            "Checks whether excessive redundancy could cause individual "
            "features to dominate the component structure."
        ),
    )

    add_check(
        diagnostic="High-Correlation Pairs",
        actual_value=high_correlation_pairs,
        target="No unresolved near-duplicate feature pairs",
        passed=(
            high_correlation_pairs == 0
            or screening_summary[
                "excluded_feature_count"
            ] > 0
        ),
        weight=5,
        interpretation=(
            "Confirms that near-duplicate relationships have been identified "
            "and addressed through screening."
        ),
    )

    add_check(
        diagnostic="Distribution Risk",
        actual_value=distribution_summary[
            "high_distribution_risk_features"
        ],
        target="No more than 25% high-risk distributions",
        passed=(
            distribution_summary[
                "high_distribution_risk_features"
            ]
            / max(
                original_feature_count,
                1,
            )
            <= 0.25
        ),
        weight=5,
        interpretation=(
            "Assesses whether extreme skewness and kurtosis remain limited "
            "across the feature matrix."
        ),
    )

    add_check(
        diagnostic="Severe Customer Outliers",
        actual_value=round(
            outlier_summary[
                "severe_outlier_rate_pct"
            ],
            2,
        ),
        target="Severe outlier rate below 5%",
        passed=outlier_summary[
            "severe_outlier_rate_pct"
        ] < 5,
        weight=3,
        interpretation=(
            "Measures whether extreme customer records could destabilize "
            "the component solution."
        ),
    )

    add_check(
        diagnostic="Retained Feature Count",
        actual_value=retained_feature_count,
        target="At least 3 usable features",
        passed=retained_feature_count >= 3,
        weight=2,
        interpretation=(
            "Ensures that enough dimensions remain for meaningful PCA and "
            "factor analysis."
        ),
    )

    readiness_scorecard = pd.DataFrame(
        checks
    )

    total_weight = readiness_scorecard[
        "Weight"
    ].sum()

    readiness_score = float(
        readiness_scorecard[
            "Weighted_Score"
        ].sum()
        / total_weight
        * 100
    )

    failed_checks = readiness_scorecard[
        ~readiness_scorecard[
            "Passed"
        ]
    ].copy()

    if readiness_score >= 85:
        readiness_status = "Ready"
        recommendation = (
            "Proceed with PCA and factor analysis using the screened "
            "PCA-ready feature matrix."
        )
    elif readiness_score >= 70:
        readiness_status = "Conditionally Ready"
        recommendation = (
            "Proceed with PCA, but review failed diagnostics and compare "
            "results with transformed or winsorized features."
        )
    elif readiness_score >= 55:
        readiness_status = "Needs Remediation"
        recommendation = (
            "Address failed diagnostics before treating PCA or factor "
            "analysis results as decision-ready."
        )
    else:
        readiness_status = "Not Ready"
        recommendation = (
            "Do not proceed with production interpretation until major data "
            "quality and structural issues are corrected."
        )

    readiness_summary = {
        "readiness_score_pct": readiness_score,
        "readiness_status": readiness_status,
        "passed_checks": int(
            readiness_scorecard[
                "Passed"
            ].sum()
        ),
        "failed_checks": int(
            (
                ~readiness_scorecard[
                    "Passed"
                ]
            ).sum()
        ),
        "total_checks": int(
            len(readiness_scorecard)
        ),
        "retained_feature_count": int(
            retained_feature_count
        ),
        "recommendation": recommendation,
    }

    readiness_scorecard.to_csv(
        RESULT_FOLDERS[
            "readiness_assessment"
        ]
        / "pca_readiness_scorecard.csv",
        index=False,
    )

    failed_checks.to_csv(
        RESULT_FOLDERS[
            "readiness_assessment"
        ]
        / "failed_readiness_checks.csv",
        index=False,
    )

    save_json(
        readiness_summary,
        RESULT_FOLDERS[
            "readiness_assessment"
        ]
        / "pca_readiness_summary.json",
    )

    gauge_figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=readiness_score,
            number={
                "suffix": "%",
                "valueformat": ".1f",
            },
            title={
                "text": (
                    "PCA and Factor Analysis "
                    "Readiness Score"
                )
            },
            gauge={
                "axis": {
                    "range": [
                        0,
                        100,
                    ]
                },
                "bar": {
                    "thickness": 0.30,
                },
                "steps": [
                    {
                        "range": [
                            0,
                            55,
                        ],
                    },
                    {
                        "range": [
                            55,
                            70,
                        ],
                    },
                    {
                        "range": [
                            70,
                            85,
                        ],
                    },
                    {
                        "range": [
                            85,
                            100,
                        ],
                    },
                ],
                "threshold": {
                    "line": {
                        "width": 4,
                    },
                    "thickness": 0.75,
                    "value": 85,
                },
            },
        )
    )

    gauge_figure.update_layout(
        height=540,
        margin=dict(
            t=90,
            b=40,
            l=80,
            r=80,
        ),
    )

    save_plotly_figure(
        gauge_figure,
        FIGURE_FOLDERS[
            "readiness_assessment"
        ]
        / "pca_readiness_gauge.html",
    )

    scorecard_plot = readiness_scorecard.copy()

    scorecard_plot["Status"] = np.where(
        scorecard_plot["Passed"],
        "Passed",
        "Failed",
    )

    scorecard_figure = px.bar(
        scorecard_plot,
        x="Weighted_Score",
        y="Diagnostic",
        color="Status",
        orientation="h",
        text="Weighted_Score",
        title="Weighted PCA Readiness Diagnostics",
        hover_data=[
            "Actual_Value",
            "Target",
            "Interpretation",
        ],
    )

    scorecard_figure.update_layout(
        title_x=0.5,
        height=760,
        xaxis_title="Weighted Score",
        yaxis_title="Diagnostic",
        legend=dict(
            orientation="h",
            y=1.10,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
            l=260,
        ),
    )

    save_plotly_figure(
        scorecard_figure,
        FIGURE_FOLDERS[
            "readiness_assessment"
        ]
        / "weighted_readiness_diagnostics.html",
    )

    print_metric(
        "PCA Readiness Score",
        f"{readiness_score:.2f}%",
    )
    print_metric(
        "Readiness Status",
        readiness_status,
    )
    print_metric(
        "Passed Diagnostic Checks",
        readiness_summary[
            "passed_checks"
        ],
    )
    print_metric(
        "Failed Diagnostic Checks",
        readiness_summary[
            "failed_checks"
        ],
    )
    print_metric(
        "Retained PCA Features",
        retained_feature_count,
    )
    print_metric(
        "Executive Recommendation",
        recommendation,
    )

    print_subsection(
        "Readiness Scorecard"
    )

    display_dataframe(
        readiness_scorecard,
        rows=len(
            readiness_scorecard
        ),
    )

    return (
        readiness_scorecard,
        readiness_summary,
    )


# =============================================================================
# PART 15: EXECUTIVE DIAGNOSTICS DASHBOARD
# =============================================================================

def dataframe_to_html_table(
    dataframe: pd.DataFrame,
    max_rows: int = 15,
) -> str:
    """Convert a dataframe into a clean HTML table."""

    if dataframe is None or dataframe.empty:
        return (
            "<p class='empty-message'>"
            "No records were identified."
            "</p>"
        )

    table_df = dataframe.head(
        max_rows
    ).copy()

    numeric_columns = table_df.select_dtypes(
        include=[np.number]
    ).columns

    table_df[numeric_columns] = table_df[
        numeric_columns
    ].round(4)

    return table_df.to_html(
        index=False,
        classes="analytics-table",
        border=0,
        escape=True,
    )


def create_executive_dashboard(
    dataset_results: dict,
    quality_results: dict,
    correlation_results: dict,
    sampling_results: dict,
    vif_results: dict,
    distribution_results: dict,
    outlier_results: dict,
    screening_results: dict,
    readiness_scorecard: pd.DataFrame,
    readiness_summary: dict,
) -> None:
    """
    Create one standalone HTML dashboard summarizing all diagnostic findings.
    """

    print_section("STEP 12: CREATE EXECUTIVE DIAGNOSTICS DASHBOARD")

    print_purpose(
        "Combine data quality, correlation structure, sampling adequacy, "
        "multicollinearity, distribution risk, outliers, feature screening, "
        "and PCA readiness into one executive-facing HTML dashboard."
    )

    quality_summary = quality_results[
        "quality_summary"
    ]

    distribution_summary = distribution_results[
        "summary"
    ]

    outlier_summary = outlier_results[
        "summary"
    ]

    screening_summary = screening_results[
        "summary"
    ]

    strongest_correlations = (
        correlation_results[
            "correlation_pairs"
        ][
            [
                "Feature_1",
                "Feature_2",
                "Correlation",
                "Relationship_Strength",
            ]
        ]
        .head(10)
    )

    lowest_kmo = sampling_results[
        "kmo_scores"
    ][
        [
            "Feature",
            "KMO",
            "KMO_Interpretation",
        ]
    ].head(10)

    highest_vif = vif_results[
        "vif_scores"
    ][
        [
            "Feature",
            "VIF",
            "VIF_Status",
        ]
    ].head(10)

    highest_outliers = outlier_results[
        "feature_outlier_diagnostics"
    ][
        [
            "Feature",
            "Z_Score_Outlier_Pct",
            "IQR_Outlier_Pct",
            "Outlier_Risk",
        ]
    ].head(10)

    screening_table = screening_results[
        "feature_screening"
    ][
        [
            "Feature",
            "Recommendation",
            "Final_PCA_Status",
            "Screening_Risk_Score",
            "Screening_Reasons",
        ]
    ].head(20)

    failed_checks = readiness_scorecard[
        ~readiness_scorecard[
            "Passed"
        ]
    ][
        [
            "Diagnostic",
            "Actual_Value",
            "Target",
            "Interpretation",
        ]
    ].copy()

    readiness_status_class = (
        readiness_summary[
            "readiness_status"
        ]
        .lower()
        .replace(
            " ",
            "-",
        )
    )

    dashboard_html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta
        name="viewport"
        content="width=device-width, initial-scale=1.0"
    >
    <title>{PROJECT_NAME} - Positioning Diagnostics</title>

    <style>
        * {{
            box-sizing: border-box;
        }}

        body {{
            margin: 0;
            font-family:
                Arial,
                Helvetica,
                sans-serif;
            background: #f4f6f8;
            color: #1f2933;
            line-height: 1.6;
        }}

        .hero {{
            padding: 54px 7%;
            background:
                linear-gradient(
                    135deg,
                    #0f172a,
                    #1e3a5f
                );
            color: white;
        }}

        .hero h1 {{
            margin: 0 0 12px 0;
            font-size: 38px;
        }}

        .hero p {{
            margin: 0;
            max-width: 980px;
            font-size: 18px;
            opacity: 0.92;
        }}

        .container {{
            width: 92%;
            max-width: 1500px;
            margin: 34px auto 60px auto;
        }}

        .section {{
            background: white;
            border-radius: 14px;
            padding: 28px;
            margin-bottom: 28px;
            box-shadow:
                0 8px 25px
                rgba(15, 23, 42, 0.08);
        }}

        .section h2 {{
            margin-top: 0;
            color: #17324d;
            border-bottom: 2px solid #e5e7eb;
            padding-bottom: 12px;
        }}

        .kpi-grid {{
            display: grid;
            grid-template-columns:
                repeat(
                    auto-fit,
                    minmax(210px, 1fr)
                );
            gap: 18px;
        }}

        .kpi-card {{
            background: #f8fafc;
            border-left: 5px solid #1e3a5f;
            border-radius: 10px;
            padding: 20px;
        }}

        .kpi-label {{
            font-size: 14px;
            color: #52606d;
            margin-bottom: 8px;
        }}

        .kpi-value {{
            font-size: 28px;
            font-weight: 700;
            color: #102a43;
        }}

        .status-card {{
            border-radius: 14px;
            padding: 26px;
            margin-bottom: 24px;
        }}

        .status-card.ready {{
            background: #eaf8ef;
            border: 1px solid #7acb91;
        }}

        .status-card.conditionally-ready {{
            background: #fff7df;
            border: 1px solid #e1b94f;
        }}

        .status-card.needs-remediation {{
            background: #fff0e5;
            border: 1px solid #e79455;
        }}

        .status-card.not-ready {{
            background: #fdecec;
            border: 1px solid #d46a6a;
        }}

        .status-score {{
            font-size: 44px;
            font-weight: 700;
            margin: 0;
        }}

        .status-title {{
            font-size: 24px;
            font-weight: 700;
            margin: 5px 0 12px 0;
        }}

        .analytics-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }}

        .analytics-table th {{
            text-align: left;
            padding: 12px;
            background: #17324d;
            color: white;
            position: sticky;
            top: 0;
        }}

        .analytics-table td {{
            padding: 11px 12px;
            border-bottom: 1px solid #e5e7eb;
            vertical-align: top;
        }}

        .analytics-table tr:nth-child(even) {{
            background: #f8fafc;
        }}

        .table-wrapper {{
            overflow-x: auto;
            max-height: 620px;
            overflow-y: auto;
        }}

        .two-column {{
            display: grid;
            grid-template-columns:
                repeat(
                    auto-fit,
                    minmax(480px, 1fr)
                );
            gap: 24px;
        }}

        .insight-box {{
            border-left: 5px solid #2673a8;
            background: #eef6fb;
            padding: 18px 22px;
            border-radius: 8px;
        }}

        .warning-box {{
            border-left: 5px solid #d4932b;
            background: #fff8e7;
            padding: 18px 22px;
            border-radius: 8px;
        }}

        .empty-message {{
            color: #52606d;
            font-style: italic;
        }}

        .footer {{
            text-align: center;
            color: #52606d;
            padding: 22px;
            font-size: 14px;
        }}

        @media (
            max-width: 700px
        ) {{
            .hero h1 {{
                font-size: 29px;
            }}

            .two-column {{
                grid-template-columns: 1fr;
            }}

            .container {{
                width: 96%;
            }}
        }}
    </style>
</head>

<body>

    <div class="hero">
        <h1>{PROJECT_NAME}</h1>
        <p>
            Enterprise diagnostic assessment of the statistical,
            structural, and operational readiness of customer-positioning
            features for principal component analysis, factor analysis,
            perceptual mapping, and strategic customer positioning.
        </p>
    </div>

    <div class="container">

        <div class="status-card {readiness_status_class}">
            <p class="status-score">
                {readiness_summary['readiness_score_pct']:.1f}%
            </p>

            <p class="status-title">
                {readiness_summary['readiness_status']}
            </p>

            <p>
                {readiness_summary['recommendation']}
            </p>
        </div>

        <div class="section">
            <h2>Executive KPI Overview</h2>

            <div class="kpi-grid">

                <div class="kpi-card">
                    <div class="kpi-label">
                        Customer Observations
                    </div>
                    <div class="kpi-value">
                        {dataset_results['observation_count']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Original Features
                    </div>
                    <div class="kpi-value">
                        {screening_summary['original_feature_count']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Retained PCA Features
                    </div>
                    <div class="kpi-value">
                        {screening_summary['retained_feature_count']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Feature Retention Rate
                    </div>
                    <div class="kpi-value">
                        {screening_summary['retention_rate_pct']:.1f}%
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Overall KMO
                    </div>
                    <div class="kpi-value">
                        {sampling_results['overall_kmo']:.3f}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Bartlett P-Value
                    </div>
                    <div class="kpi-value">
                        {sampling_results['bartlett_p_value']:.4g}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Meaningful Correlations
                    </div>
                    <div class="kpi-value">
                        {correlation_results['meaningful_relationship_rate']:.1f}%
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Severe Outlier Rate
                    </div>
                    <div class="kpi-value">
                        {outlier_summary['severe_outlier_rate_pct']:.2f}%
                    </div>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>Data Quality and Structural Assessment</h2>

            <div class="two-column">

                <div class="insight-box">
                    <h3>Data Quality</h3>
                    <p>
                        Missing values:
                        <strong>
                            {quality_summary['total_missing_values']:,}
                        </strong>
                    </p>
                    <p>
                        Infinite values:
                        <strong>
                            {quality_summary['total_infinite_values']:,}
                        </strong>
                    </p>
                    <p>
                        Constant features:
                        <strong>
                            {quality_summary['constant_features']:,}
                        </strong>
                    </p>
                    <p>
                        Low-variance features:
                        <strong>
                            {quality_summary['low_variance_features']:,}
                        </strong>
                    </p>
                </div>

                <div class="insight-box">
                    <h3>Distribution and Outlier Risk</h3>
                    <p>
                        Highly skewed features:
                        <strong>
                            {distribution_summary['highly_skewed_features']:,}
                        </strong>
                    </p>
                    <p>
                        High-kurtosis features:
                        <strong>
                            {distribution_summary['high_kurtosis_features']:,}
                        </strong>
                    </p>
                    <p>
                        Customers with outliers:
                        <strong>
                            {outlier_summary['customers_with_outliers']:,}
                        </strong>
                    </p>
                    <p>
                        Severe outlier customers:
                        <strong>
                            {outlier_summary['severe_outlier_customers']:,}
                        </strong>
                    </p>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>Failed Readiness Checks</h2>

            <div class="warning-box">
                <p>
                    Failed checks should be reviewed before interpreting
                    principal components as stable strategic dimensions.
                    A conditionally ready result does not prevent PCA, but
                    it requires sensitivity analysis and transparent
                    documentation.
                </p>
            </div>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    failed_checks,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Strongest Positioning Relationships</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    strongest_correlations,
                    max_rows=10,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Sampling Adequacy and Multicollinearity</h2>

            <div class="two-column">

                <div>
                    <h3>Lowest Feature-Level KMO Scores</h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            lowest_kmo,
                            max_rows=10,
                        )}
                    </div>
                </div>

                <div>
                    <h3>Highest Variance Inflation Factors</h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            highest_vif,
                            max_rows=10,
                        )}
                    </div>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>Highest Feature Outlier Rates</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    highest_outliers,
                    max_rows=10,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Feature Screening Decisions</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    screening_table,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Readiness Scorecard</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    readiness_scorecard,
                    max_rows=30,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Analytical Recommendation</h2>

            <div class="insight-box">
                <p>
                    The screened feature matrix contains
                    <strong>
                        {screening_summary['retained_feature_count']:,}
                    </strong>
                    retained positioning dimensions from
                    <strong>
                        {screening_summary['original_feature_count']:,}
                    </strong>
                    original features.
                </p>

                <p>
                    The next analytical step should use:
                    <strong>
                        data/processed/customer_positioning_pca_ready_features.csv
                    </strong>
                </p>

                <p>
                    This file is the governed input for principal component
                    analysis and factor analysis.
                </p>
            </div>
        </div>

    </div>

    <div class="footer">
        Prepared by {AUTHOR} |
        {PROJECT_NAME} |
        Script: {SCRIPT_NAME}
    </div>

</body>
</html>
"""

    DIAGNOSTICS_DASHBOARD_PATH.write_text(
        dashboard_html,
        encoding="utf-8",
    )

    print_metric(
        "Executive Dashboard",
        str(
            DIAGNOSTICS_DASHBOARD_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    )


# =============================================================================
# PART 16: EXECUTIVE CONSOLE SUMMARY
# =============================================================================

def print_executive_diagnostics_summary(
    dataset_results: dict,
    quality_results: dict,
    correlation_results: dict,
    sampling_results: dict,
    vif_results: dict,
    distribution_results: dict,
    outlier_results: dict,
    screening_results: dict,
    readiness_summary: dict,
) -> None:
    """Print a concise executive summary of all diagnostics."""

    print_section("EXECUTIVE POSITIONING DIAGNOSTICS SUMMARY")

    quality_summary = quality_results[
        "quality_summary"
    ]

    distribution_summary = distribution_results[
        "summary"
    ]

    outlier_summary = outlier_results[
        "summary"
    ]

    screening_summary = screening_results[
        "summary"
    ]

    print_metric(
        "Customers Evaluated",
        f"{dataset_results['observation_count']:,}",
    )
    print_metric(
        "Original Positioning Features",
        f"{screening_summary['original_feature_count']:,}",
    )
    print_metric(
        "Retained PCA Features",
        f"{screening_summary['retained_feature_count']:,}",
    )
    print_metric(
        "Excluded PCA Features",
        f"{screening_summary['excluded_feature_count']:,}",
    )
    print_metric(
        "Feature Retention Rate",
        f"{screening_summary['retention_rate_pct']:.2f}%",
    )
    print_metric(
        "Observations per Feature",
        f"{dataset_results['observations_per_feature']:.2f}",
    )
    print_metric(
        "Overall KMO",
        f"{sampling_results['overall_kmo']:.4f}",
    )
    print_metric(
        "Bartlett P-Value",
        f"{sampling_results['bartlett_p_value']:.10f}",
    )
    print_metric(
        "Meaningful Correlation Rate",
        (
            f"{correlation_results['meaningful_relationship_rate']:.2f}%"
        ),
    )
    print_metric(
        "High-Correlation Pairs",
        f"{len(correlation_results['high_correlation_pairs']):,}",
    )
    print_metric(
        "High VIF Features",
        f"{len(vif_results['high_vif_features']):,}",
    )
    print_metric(
        "Missing Values",
        f"{quality_summary['total_missing_values']:,}",
    )
    print_metric(
        "Constant Features",
        f"{quality_summary['constant_features']:,}",
    )
    print_metric(
        "Highly Skewed Features",
        f"{distribution_summary['highly_skewed_features']:,}",
    )
    print_metric(
        "Severe Customer Outlier Rate",
        f"{outlier_summary['severe_outlier_rate_pct']:.2f}%",
    )
    print_metric(
        "PCA Readiness Score",
        f"{readiness_summary['readiness_score_pct']:.2f}%",
    )
    print_metric(
        "PCA Readiness Status",
        readiness_summary[
            "readiness_status"
        ],
    )
    print_metric(
        "Executive Recommendation",
        readiness_summary[
            "recommendation"
        ],
    )


# =============================================================================
# PART 17: RUNTIME SUMMARY
# =============================================================================

def save_runtime_summary(
    runtime_summary: dict[str, float],
    total_runtime_seconds: float,
) -> pd.DataFrame:
    """Save section-level and total runtime statistics."""

    runtime_records = []

    for step_name, elapsed_seconds in runtime_summary.items():
        runtime_records.append(
            {
                "Step": step_name,
                "Runtime_Seconds": elapsed_seconds,
                "Runtime_Minutes": (
                    elapsed_seconds / 60
                ),
                "Runtime_Formatted": str(
                    timedelta(
                        seconds=round(
                            elapsed_seconds
                        )
                    )
                ),
            }
        )

    runtime_records.append(
        {
            "Step": "TOTAL SCRIPT RUNTIME",
            "Runtime_Seconds": total_runtime_seconds,
            "Runtime_Minutes": (
                total_runtime_seconds / 60
            ),
            "Runtime_Formatted": str(
                timedelta(
                    seconds=round(
                        total_runtime_seconds
                    )
                )
            ),
        }
    )

    runtime_df = pd.DataFrame(
        runtime_records
    )

    runtime_df.to_csv(
        RESULT_FOLDERS["runtime"]
        / "src02_runtime.csv",
        index=False,
    )

    return runtime_df


# =============================================================================
# PART 18: MAIN EXECUTION WORKFLOW
# =============================================================================

def main() -> None:
    """
    Execute the complete positioning diagnostics workflow.

    Execution order:
        1. Load prepared data
        2. Assess dataset structure
        3. Evaluate data quality
        4. Generate descriptive statistics
        5. Analyze correlations
        6. Calculate KMO and Bartlett diagnostics
        7. Evaluate multicollinearity
        8. Analyze distributions
        9. Detect outliers
        10. Screen features
        11. Build PCA readiness scorecard
        12. Create executive dashboard
        13. Save runtime summary
    """

    script_start_time = perf_counter()
    runtime_summary: dict[str, float] = {}

    print_section(
        f"{PROJECT_NAME.upper()} - POSITIONING DIAGNOSTICS"
    )

    print_metric(
        "Project",
        PROJECT_NAME,
    )
    print_metric(
        "Script",
        SCRIPT_NAME,
    )
    print_metric(
        "Author",
        AUTHOR,
    )
    print_metric(
        "Random State",
        RANDOM_STATE,
    )

    try:
        create_project_folders()

        modeling_df, scaled_df = run_timed_step(
            "01_load_prepared_data",
            runtime_summary,
            load_prepared_data,
        )

        dataset_results = run_timed_step(
            "02_dataset_overview",
            runtime_summary,
            analyze_dataset_overview,
            modeling_df,
            scaled_df,
        )

        quality_results = run_timed_step(
            "03_data_quality",
            runtime_summary,
            analyze_data_quality,
            scaled_df,
        )

        run_timed_step(
            "04_descriptive_statistics",
            runtime_summary,
            analyze_descriptive_statistics,
            scaled_df,
        )

        correlation_results = run_timed_step(
            "05_correlation_analysis",
            runtime_summary,
            analyze_correlations,
            scaled_df,
        )

        sampling_results = run_timed_step(
            "06_sampling_adequacy",
            runtime_summary,
            analyze_sampling_adequacy,
            scaled_df,
        )

        vif_results = run_timed_step(
            "07_multicollinearity",
            runtime_summary,
            analyze_multicollinearity,
            scaled_df,
            correlation_results,
        )

        distribution_results = run_timed_step(
            "08_distribution_analysis",
            runtime_summary,
            analyze_distributions,
            scaled_df,
        )

        outlier_results = run_timed_step(
            "09_outlier_analysis",
            runtime_summary,
            analyze_outliers,
            scaled_df,
        )

        screening_results = run_timed_step(
            "10_feature_screening",
            runtime_summary,
            analyze_feature_screening,
            scaled_df,
            quality_results,
            correlation_results,
            sampling_results,
            vif_results,
            distribution_results,
        )

        readiness_scorecard, readiness_summary = (
            run_timed_step(
                "11_readiness_assessment",
                runtime_summary,
                build_readiness_scorecard,
                dataset_results,
                quality_results,
                correlation_results,
                sampling_results,
                vif_results,
                distribution_results,
                outlier_results,
                screening_results,
            )
        )

        run_timed_step(
            "12_executive_dashboard",
            runtime_summary,
            create_executive_dashboard,
            dataset_results,
            quality_results,
            correlation_results,
            sampling_results,
            vif_results,
            distribution_results,
            outlier_results,
            screening_results,
            readiness_scorecard,
            readiness_summary,
        )

        print_executive_diagnostics_summary(
            dataset_results=dataset_results,
            quality_results=quality_results,
            correlation_results=correlation_results,
            sampling_results=sampling_results,
            vif_results=vif_results,
            distribution_results=distribution_results,
            outlier_results=outlier_results,
            screening_results=screening_results,
            readiness_summary=readiness_summary,
        )

        total_runtime_seconds = (
            perf_counter()
            - script_start_time
        )

        runtime_df = save_runtime_summary(
            runtime_summary=runtime_summary,
            total_runtime_seconds=total_runtime_seconds,
        )

        print_section("RUNTIME SUMMARY")

        display_dataframe(
            runtime_df,
            rows=len(runtime_df),
        )

        print_section("PROCESS COMPLETED")

        print_metric(
            "Status",
            "SUCCESS",
        )
        print_metric(
            "PCA-Ready Dataset",
            str(
                PCA_READY_FEATURES_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
        )
        print_metric(
            "Diagnostics Dashboard",
            str(
                DIAGNOSTICS_DASHBOARD_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
        )
        print_metric(
            "Total Runtime",
            str(
                timedelta(
                    seconds=round(
                        total_runtime_seconds
                    )
                )
            ),
        )

        print("\nNext Script:\n")
        print(
            "python src/03_pca_factor_analysis.py"
        )

    except Exception as error:
        total_runtime_seconds = (
            perf_counter()
            - script_start_time
        )

        if runtime_summary:
            save_runtime_summary(
                runtime_summary=runtime_summary,
                total_runtime_seconds=total_runtime_seconds,
            )

        print_section("PROCESS FAILED")

        print_metric(
            "Status",
            "FAILED",
        )
        print_metric(
            "Script",
            SCRIPT_NAME,
        )
        print_metric(
            "Error Type",
            type(error).__name__,
        )
        print_metric(
            "Error Message",
            str(error),
        )
        print_metric(
            "Runtime Before Failure",
            str(
                timedelta(
                    seconds=round(
                        total_runtime_seconds
                    )
                )
            ),
        )

        raise


# =============================================================================
# PART 19: SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()

