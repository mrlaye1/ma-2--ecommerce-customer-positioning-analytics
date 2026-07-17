"""
Project: Ecommerce Customer Positioning Analytics
File: 03_pca_factor_analysis.py
Purpose:
Perform principal component analysis and exploratory factor analysis on the
screened customer-positioning feature matrix, determine the appropriate number
of latent dimensions, generate customer component and factor scores, evaluate
solution quality, and create executive-ready analytical outputs.

Author: Abdoulaye Diop
"""

# =============================================================================
# PART 1: IMPORTS
# =============================================================================

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from time import perf_counter
import json
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go



from factor_analyzer import FactorAnalyzer
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import factor_analyzer.factor_analyzer as factor_analyzer_module

from factor_analyzer import FactorAnalyzer
from sklearn.utils.validation import check_array as sklearn_check_array

warnings.filterwarnings("ignore")

# =============================================================================
# PART 1A: FACTOR-ANALYZER / SCIKIT-LEARN COMPATIBILITY PATCH
# =============================================================================

def factor_analyzer_check_array_compatibility(
    *args,
    **kwargs,
):
    """
    Translate factor-analyzer's legacy force_all_finite argument into the
    ensure_all_finite argument required by newer scikit-learn releases.
    """

    if "force_all_finite" in kwargs:
        legacy_value = kwargs.pop(
            "force_all_finite"
        )

        if "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = (
                legacy_value
            )

    return sklearn_check_array(
        *args,
        **kwargs,
    )


# factor-analyzer imports check_array directly into its own module.
# Therefore, that module-level reference must be replaced explicitly.
factor_analyzer_module.check_array = (
    factor_analyzer_check_array_compatibility
)

# =============================================================================
# PART 2: PROJECT CONFIGURATION
# =============================================================================

PROJECT_NAME = "Ecommerce Customer Positioning Analytics"
SCRIPT_NAME = "03_pca_factor_analysis.py"
AUTHOR = "Abdoulaye Diop"

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

PCA_READY_FEATURES_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_pca_ready_features.csv"
)

MODELING_DATA_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_modeling_dataset.csv"
)

PCA_SCORES_OUTPUT_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_pca_scores.csv"
)

FACTOR_SCORES_OUTPUT_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_factor_scores.csv"
)

LATENT_DIMENSION_OUTPUT_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_latent_dimensions.csv"
)

RESULT_FOLDERS = {
    "dataset_overview": RESULTS_DIR / "src03_01_dataset_overview",
    "pca_selection": RESULTS_DIR / "src03_02_pca_component_selection",
    "pca_model": RESULTS_DIR / "src03_03_pca_model",
    "pca_loadings": RESULTS_DIR / "src03_04_pca_loadings",
    "pca_scores": RESULTS_DIR / "src03_05_pca_scores",
    "factor_selection": RESULTS_DIR / "src03_06_factor_selection",
    "factor_model": RESULTS_DIR / "src03_07_factor_model",
    "factor_loadings": RESULTS_DIR / "src03_08_factor_loadings",
    "factor_scores": RESULTS_DIR / "src03_09_factor_scores",
    "solution_comparison": RESULTS_DIR / "src03_10_solution_comparison",
    "executive_summary": RESULTS_DIR / "src03_11_executive_summary",
    "runtime": RESULTS_DIR / "src03_12_runtime",
}

FIGURE_FOLDERS = {
    "dataset_overview": FIGURES_DIR / "src03_01_dataset_overview",
    "pca_selection": FIGURES_DIR / "src03_02_pca_component_selection",
    "pca_model": FIGURES_DIR / "src03_03_pca_model",
    "pca_loadings": FIGURES_DIR / "src03_04_pca_loadings",
    "pca_scores": FIGURES_DIR / "src03_05_pca_scores",
    "factor_selection": FIGURES_DIR / "src03_06_factor_selection",
    "factor_model": FIGURES_DIR / "src03_07_factor_model",
    "factor_loadings": FIGURES_DIR / "src03_08_factor_loadings",
    "factor_scores": FIGURES_DIR / "src03_09_factor_scores",
    "solution_comparison": FIGURES_DIR / "src03_10_solution_comparison",
    "executive_summary": FIGURES_DIR / "src03_11_executive_summary",
}

EXECUTIVE_DASHBOARD_PATH = (
    FIGURE_FOLDERS["executive_summary"]
    / "pca_factor_analysis_dashboard.html"
)

PARALLEL_ANALYSIS_ITERATIONS = 100

MIN_COMPONENTS = 2
MAX_COMPONENTS = 10

PCA_CUMULATIVE_VARIANCE_TARGET = 0.80
PCA_MIN_COMPONENT_VARIANCE = 0.05
KAISER_EIGENVALUE_THRESHOLD = 1.0

MIN_FACTOR_COUNT = 2
MAX_FACTOR_COUNT = 8

PRIMARY_LOADING_THRESHOLD = 0.40
STRONG_LOADING_THRESHOLD = 0.60
CROSS_LOADING_THRESHOLD = 0.30
COMMUNALITY_THRESHOLD = 0.30
UNIQUENESS_WARNING_THRESHOLD = 0.70

FACTOR_EXTRACTION_METHOD = "minres"
FACTOR_ROTATION = "varimax"


# =============================================================================
# PART 3: GENERAL HELPER FUNCTIONS
# =============================================================================

def print_section(title: str) -> None:
    """Print a standardized section heading."""

    print("\n" + "=" * 94)
    print(title)
    print("=" * 94)


def print_subsection(title: str) -> None:
    """Print a standardized subsection heading."""

    print("\n" + title)
    print("-" * len(title))


def print_metric(label: str, value) -> None:
    """Print an aligned console metric."""

    print(f"{label:<58}: {value}")


def print_purpose(purpose: str) -> None:
    """Print the purpose of an analytical step."""

    print("\nPurpose:")
    print(purpose)


def create_project_folders() -> None:
    """Create all required project output folders."""

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for folder in RESULT_FOLDERS.values():
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    for folder in FIGURE_FOLDERS.values():
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )


def run_timed_step(
    step_name: str,
    runtime_summary: dict[str, float],
    function,
    *args,
    **kwargs,
):
    """Run one analytical function and record its elapsed time."""

    start_time = perf_counter()

    result = function(
        *args,
        **kwargs,
    )

    elapsed_seconds = (
        perf_counter()
        - start_time
    )

    runtime_summary[step_name] = elapsed_seconds

    print(
        "\nSection Runtime: "
        f"{timedelta(seconds=round(elapsed_seconds))}"
    )

    return result


def save_json(
    data: dict,
    output_path: Path,
) -> None:
    """Save a dictionary as formatted JSON."""

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )


def clean_feature_name(feature_name: str) -> str:
    """Convert technical feature names into readable labels."""

    return (
        str(feature_name)
        .replace("_", " ")
        .replace("Pct", "%")
        .replace("Avg", "Average")
        .replace("Txn", "Transaction")
        .strip()
    )


def safe_numeric_dataframe(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Return a finite numeric dataframe with median imputation."""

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


def round_numeric_columns(
    dataframe: pd.DataFrame,
    decimals: int = 4,
) -> pd.DataFrame:
    """Round only the numerical columns in a dataframe."""

    output = dataframe.copy()

    numeric_columns = output.select_dtypes(
        include=[np.number]
    ).columns

    output[numeric_columns] = output[
        numeric_columns
    ].round(decimals)

    return output


def display_dataframe(
    dataframe: pd.DataFrame,
    rows: int = 15,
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
        260,
        "display.max_colwidth",
        55,
    ):
        print(
            preview.to_string(
                index=False
            )
        )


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


def dataframe_to_html_table(
    dataframe: pd.DataFrame,
    max_rows: int = 20,
) -> str:
    """Convert a dataframe into an HTML table."""

    if dataframe is None or dataframe.empty:
        return (
            "<p class='empty-message'>"
            "No records were identified."
            "</p>"
        )

    table_df = round_numeric_columns(
        dataframe.head(max_rows),
        decimals=4,
    )

    return table_df.to_html(
        index=False,
        border=0,
        classes="analytics-table",
        escape=True,
    )


def normalize_dimension_signs(
    loadings: pd.DataFrame,
    scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Normalize component or factor signs for reproducibility.

    PCA and factor-analysis signs are mathematically arbitrary. This function
    makes the variable with the largest absolute loading positive and applies
    the same sign change to the corresponding customer scores.
    """

    normalized_loadings = loadings.copy()
    normalized_scores = scores.copy()

    for dimension in normalized_loadings.columns:
        absolute_loadings = (
            normalized_loadings[dimension]
            .abs()
        )

        if absolute_loadings.empty:
            continue

        anchor_feature = (
            absolute_loadings.idxmax()
        )

        anchor_loading = (
            normalized_loadings.loc[
                anchor_feature,
                dimension,
            ]
        )

        if anchor_loading < 0:
            normalized_loadings[dimension] *= -1

            if dimension in normalized_scores.columns:
                normalized_scores[dimension] *= -1

    return (
        normalized_loadings,
        normalized_scores,
    )


def standardize_scores(
    scores: pd.DataFrame,
) -> pd.DataFrame:
    """Standardize score columns to a mean of zero and standard deviation one."""

    score_df = scores.copy()

    scaler = StandardScaler()

    score_df.loc[:, :] = scaler.fit_transform(
        score_df
    )

    return score_df


def loading_strength(
    absolute_loading: float,
) -> str:
    """Classify the strength of a component or factor loading."""

    if absolute_loading >= 0.70:
        return "Very Strong"

    if absolute_loading >= 0.50:
        return "Strong"

    if absolute_loading >= 0.30:
        return "Moderate"

    return "Weak"


# =============================================================================
# PART 4: LOAD PCA-READY DATA
# =============================================================================

def load_pca_ready_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the screened customer-positioning matrix created by
    02_positioning_diagnostics.py.
    """

    print_section("STEP 1: LOAD PCA-READY POSITIONING DATA")

    print_purpose(
        "Load the governed customer-positioning feature matrix created after "
        "data-quality, correlation, KMO, multicollinearity, distribution, "
        "outlier, and feature-screening diagnostics."
    )

    if not PCA_READY_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Required file not found: {PCA_READY_FEATURES_PATH}\n\n"
            "Run the following script first:\n"
            "python src/02_positioning_diagnostics.py"
        )

    pca_ready_df = pd.read_csv(
        PCA_READY_FEATURES_PATH,
        low_memory=False,
    )

    if "Customer_ID" not in pca_ready_df.columns:
        raise ValueError(
            "Customer_ID is missing from the PCA-ready feature matrix."
        )

    feature_columns = [
        column
        for column in pca_ready_df.columns
        if column != "Customer_ID"
    ]

    if len(feature_columns) < 3:
        raise ValueError(
            "At least 3 positioning features are required for PCA and "
            "factor analysis."
        )

    numeric_df = safe_numeric_dataframe(
        pca_ready_df[feature_columns]
    )

    zero_variance_columns = [
        column
        for column in numeric_df.columns
        if numeric_df[column].nunique() <= 1
    ]

    if zero_variance_columns:
        numeric_df = numeric_df.drop(
            columns=zero_variance_columns
        )

        pca_ready_df = pca_ready_df.drop(
            columns=zero_variance_columns
        )

        print(
            "\nRemoved zero-variance features:"
        )

        for feature in zero_variance_columns:
            print(
                f"  - {feature}"
            )

    if numeric_df.shape[1] < 3:
        raise ValueError(
            "Fewer than 3 nonconstant positioning features remain."
        )

    dataset_summary = pd.DataFrame(
        [
            {
                "Rows": len(pca_ready_df),
                "Features": numeric_df.shape[1],
                "Unique_Customers": (
                    pca_ready_df[
                        "Customer_ID"
                    ].nunique()
                ),
                "Missing_Values": int(
                    numeric_df.isna().sum().sum()
                ),
                "Infinite_Values": int(
                    np.isinf(
                        numeric_df.to_numpy(
                            dtype=float
                        )
                    ).sum()
                ),
                "Duplicate_Customers": int(
                    pca_ready_df[
                        "Customer_ID"
                    ].duplicated().sum()
                ),
                "Observations_Per_Feature": (
                    len(pca_ready_df)
                    / numeric_df.shape[1]
                ),
            }
        ]
    )

    dataset_summary.to_csv(
        RESULT_FOLDERS["dataset_overview"]
        / "pca_factor_dataset_summary.csv",
        index=False,
    )

    feature_summary = pd.DataFrame(
        {
            "Feature": numeric_df.columns,
            "Mean": numeric_df.mean().values,
            "Standard_Deviation": (
                numeric_df.std(ddof=1).values
            ),
            "Minimum": numeric_df.min().values,
            "Maximum": numeric_df.max().values,
            "Unique_Values": [
                numeric_df[column].nunique()
                for column in numeric_df.columns
            ],
        }
    )

    feature_summary.to_csv(
        RESULT_FOLDERS["dataset_overview"]
        / "pca_factor_feature_summary.csv",
        index=False,
    )

    print_metric(
        "Customer Observations",
        f"{len(pca_ready_df):,}",
    )
    print_metric(
        "Positioning Features",
        f"{numeric_df.shape[1]:,}",
    )
    print_metric(
        "Unique Customers",
        f"{pca_ready_df['Customer_ID'].nunique():,}",
    )
    print_metric(
        "Observations per Feature",
        (
            f"{len(pca_ready_df) / numeric_df.shape[1]:.2f}"
        ),
    )
    print_metric(
        "Missing Values",
        f"{numeric_df.isna().sum().sum():,}",
    )

    print_subsection("PCA-Ready Feature Summary")

    display_dataframe(
        feature_summary,
        rows=30,
    )

    return (
        pca_ready_df,
        numeric_df,
    )


# =============================================================================
# PART 5: STANDARDIZE ANALYTICAL MATRIX
# =============================================================================

def prepare_analysis_matrix(
    pca_ready_df: pd.DataFrame,
    numeric_df: pd.DataFrame,
) -> dict:
    """Standardize the PCA and factor-analysis input matrix."""

    print_section("STEP 2: PREPARE STANDARDIZED ANALYSIS MATRIX")

    print_purpose(
        "Ensure that each positioning feature contributes on a comparable "
        "scale so dimensions with larger numeric ranges do not dominate the "
        "PCA or factor-analysis solution."
    )

    scaler = StandardScaler()

    standardized_array = scaler.fit_transform(
        numeric_df
    )

    standardized_df = pd.DataFrame(
        standardized_array,
        columns=numeric_df.columns,
        index=numeric_df.index,
    )

    standardized_output = pd.concat(
        [
            pca_ready_df[
                ["Customer_ID"]
            ].reset_index(drop=True),
            standardized_df.reset_index(drop=True),
        ],
        axis=1,
    )

    standardized_output.to_csv(
        RESULT_FOLDERS["dataset_overview"]
        / "standardized_analysis_matrix.csv",
        index=False,
    )

    scaling_summary = pd.DataFrame(
        {
            "Feature": numeric_df.columns,
            "Original_Mean": scaler.mean_,
            "Original_Standard_Deviation": scaler.scale_,
            "Scaled_Mean": (
                standardized_df.mean().values
            ),
            "Scaled_Standard_Deviation": (
                standardized_df.std(
                    ddof=0
                ).values
            ),
        }
    )

    scaling_summary.to_csv(
        RESULT_FOLDERS["dataset_overview"]
        / "analysis_scaling_summary.csv",
        index=False,
    )

    print_metric(
        "Standardized Rows",
        f"{standardized_df.shape[0]:,}",
    )
    print_metric(
        "Standardized Features",
        f"{standardized_df.shape[1]:,}",
    )
    print_metric(
        "Maximum Absolute Scaled Mean",
        (
            f"{standardized_df.mean().abs().max():.8f}"
        ),
    )
    print_metric(
        "Average Scaled Standard Deviation",
        (
            f"{standardized_df.std(ddof=0).mean():.4f}"
        ),
    )

    return {
        "standardized_df": standardized_df,
        "standardized_output": standardized_output,
        "scaler": scaler,
        "scaling_summary": scaling_summary,
    }


# =============================================================================
# PART 6: PARALLEL ANALYSIS
# =============================================================================

def perform_parallel_analysis(
    standardized_df: pd.DataFrame,
) -> dict:
    """
    Perform Horn-style parallel analysis using randomly generated normal data.

    Retain dimensions whose observed eigenvalues exceed the corresponding
    percentile of eigenvalues generated from random datasets.
    """

    print_section("STEP 3: PARALLEL ANALYSIS")

    print_purpose(
        "Compare observed eigenvalues with eigenvalues generated from random "
        "datasets to reduce the risk of retaining components caused only by "
        "sampling noise."
    )

    observed_correlation = np.corrcoef(
        standardized_df.to_numpy(),
        rowvar=False,
    )

    observed_eigenvalues = np.linalg.eigvalsh(
        observed_correlation
    )[::-1]

    row_count, feature_count = (
        standardized_df.shape
    )

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    random_eigenvalues = np.zeros(
        (
            PARALLEL_ANALYSIS_ITERATIONS,
            feature_count,
        )
    )

    for iteration in range(
        PARALLEL_ANALYSIS_ITERATIONS
    ):
        random_matrix = rng.normal(
            loc=0.0,
            scale=1.0,
            size=(
                row_count,
                feature_count,
            ),
        )

        random_correlation = np.corrcoef(
            random_matrix,
            rowvar=False,
        )

        iteration_eigenvalues = (
            np.linalg.eigvalsh(
                random_correlation
            )[::-1]
        )

        random_eigenvalues[
            iteration,
            :
        ] = iteration_eigenvalues

    random_mean_eigenvalues = (
        random_eigenvalues.mean(
            axis=0
        )
    )

    random_95th_eigenvalues = np.percentile(
        random_eigenvalues,
        95,
        axis=0,
    )

    retained_by_mean = int(
        (
            observed_eigenvalues
            > random_mean_eigenvalues
        ).sum()
    )

    retained_by_95th = int(
        (
            observed_eigenvalues
            > random_95th_eigenvalues
        ).sum()
    )

    parallel_df = pd.DataFrame(
        {
            "Dimension": np.arange(
                1,
                feature_count + 1,
            ),
            "Observed_Eigenvalue": (
                observed_eigenvalues
            ),
            "Random_Mean_Eigenvalue": (
                random_mean_eigenvalues
            ),
            "Random_95th_Percentile": (
                random_95th_eigenvalues
            ),
        }
    )

    parallel_df[
        "Retain_Using_Random_Mean"
    ] = (
        parallel_df[
            "Observed_Eigenvalue"
        ]
        > parallel_df[
            "Random_Mean_Eigenvalue"
        ]
    )

    parallel_df[
        "Retain_Using_95th_Percentile"
    ] = (
        parallel_df[
            "Observed_Eigenvalue"
        ]
        > parallel_df[
            "Random_95th_Percentile"
        ]
    )

    parallel_df.to_csv(
        RESULT_FOLDERS["pca_selection"]
        / "parallel_analysis_results.csv",
        index=False,
    )

    summary = {
        "iterations": (
            PARALLEL_ANALYSIS_ITERATIONS
        ),
        "retained_using_random_mean": (
            retained_by_mean
        ),
        "retained_using_95th_percentile": (
            retained_by_95th
        ),
        "observed_first_eigenvalue": float(
            observed_eigenvalues[0]
        ),
        "random_95th_first_eigenvalue": float(
            random_95th_eigenvalues[0]
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS["pca_selection"]
        / "parallel_analysis_summary.json",
    )

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=parallel_df["Dimension"],
            y=parallel_df[
                "Observed_Eigenvalue"
            ],
            mode="lines+markers",
            name="Observed Eigenvalues",
        )
    )

    figure.add_trace(
        go.Scatter(
            x=parallel_df["Dimension"],
            y=parallel_df[
                "Random_Mean_Eigenvalue"
            ],
            mode="lines+markers",
            name="Random Mean Eigenvalues",
        )
    )

    figure.add_trace(
        go.Scatter(
            x=parallel_df["Dimension"],
            y=parallel_df[
                "Random_95th_Percentile"
            ],
            mode="lines+markers",
            name="Random 95th Percentile",
        )
    )

    figure.add_hline(
        y=1.0,
        line_dash="dash",
        annotation_text="Kaiser threshold",
        annotation_position="top right",
    )

    figure.update_layout(
        title="Parallel Analysis for Dimension Retention",
        title_x=0.5,
        height=680,
        xaxis_title="Dimension",
        yaxis_title="Eigenvalue",
        xaxis=dict(
            dtick=1
        ),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["pca_selection"]
        / "parallel_analysis.html",
    )

    print_metric(
        "Parallel Analysis Iterations",
        f"{PARALLEL_ANALYSIS_ITERATIONS:,}",
    )
    print_metric(
        "Dimensions Above Random Mean",
        retained_by_mean,
    )
    print_metric(
        "Dimensions Above Random 95th Percentile",
        retained_by_95th,
    )

    print_subsection("Parallel Analysis Results")

    display_dataframe(
        parallel_df,
        rows=feature_count,
    )

    return {
        "parallel_results": parallel_df,
        "summary": summary,
        "retained_by_mean": retained_by_mean,
        "retained_by_95th": retained_by_95th,
        "observed_eigenvalues": (
            observed_eigenvalues
        ),
    }


# =============================================================================
# PART 7: PCA COMPONENT SELECTION
# =============================================================================

def determine_pca_component_count(
    standardized_df: pd.DataFrame,
    parallel_results: dict,
) -> dict:
    """Evaluate multiple criteria and select the final PCA component count."""

    print_section("STEP 4: DETERMINE PCA COMPONENT COUNT")

    print_purpose(
        "Determine the number of principal components using eigenvalues, "
        "cumulative explained variance, individual component contribution, "
        "and parallel analysis."
    )

    maximum_components = min(
        standardized_df.shape[0],
        standardized_df.shape[1],
    )

    full_pca = PCA(
        n_components=maximum_components,
        random_state=RANDOM_STATE,
    )

    full_pca.fit(
        standardized_df
    )

    eigenvalues = (
        full_pca.explained_variance_
    )

    explained_variance_ratio = (
        full_pca.explained_variance_ratio_
    )

    cumulative_variance = np.cumsum(
        explained_variance_ratio
    )

    component_numbers = np.arange(
        1,
        maximum_components + 1,
    )

    selection_df = pd.DataFrame(
        {
            "Component": component_numbers,
            "Eigenvalue": eigenvalues,
            "Explained_Variance_Ratio": (
                explained_variance_ratio
            ),
            "Explained_Variance_Pct": (
                explained_variance_ratio
                * 100
            ),
            "Cumulative_Variance_Ratio": (
                cumulative_variance
            ),
            "Cumulative_Variance_Pct": (
                cumulative_variance
                * 100
            ),
        }
    )

    selection_df[
        "Kaiser_Retain"
    ] = (
        selection_df["Eigenvalue"]
        > KAISER_EIGENVALUE_THRESHOLD
    )

    selection_df[
        "Minimum_Component_Variance_Retain"
    ] = (
        selection_df[
            "Explained_Variance_Ratio"
        ]
        >= PCA_MIN_COMPONENT_VARIANCE
    )

    kaiser_count = int(
        selection_df[
            "Kaiser_Retain"
        ].sum()
    )

    minimum_variance_count = int(
        selection_df[
            "Minimum_Component_Variance_Retain"
        ].sum()
    )

    variance_target_indices = np.where(
        cumulative_variance
        >= PCA_CUMULATIVE_VARIANCE_TARGET
    )[0]

    if len(variance_target_indices) > 0:
        cumulative_variance_count = int(
            variance_target_indices[0] + 1
        )
    else:
        cumulative_variance_count = (
            maximum_components
        )

    parallel_count = max(
        parallel_results[
            "retained_by_95th"
        ],
        1,
    )

    criterion_counts = [
        max(kaiser_count, 1),
        max(cumulative_variance_count, 1),
        max(minimum_variance_count, 1),
        max(parallel_count, 1),
    ]

    median_recommendation = int(
        round(
            float(
                np.median(
                    criterion_counts
                )
            )
        )
    )

    final_component_count = int(
        np.clip(
            median_recommendation,
            MIN_COMPONENTS,
            min(
                MAX_COMPONENTS,
                maximum_components,
            ),
        )
    )

    if (
        cumulative_variance[
            final_component_count - 1
        ]
        < 0.60
    ):
        sixty_percent_indices = np.where(
            cumulative_variance >= 0.60
        )[0]

        if len(sixty_percent_indices) > 0:
            final_component_count = max(
                final_component_count,
                int(
                    sixty_percent_indices[0]
                    + 1
                ),
            )

    final_component_count = min(
        final_component_count,
        maximum_components,
        MAX_COMPONENTS,
    )

    selection_df[
        "Final_Selected"
    ] = (
        selection_df["Component"]
        <= final_component_count
    )

    selection_df.to_csv(
        RESULT_FOLDERS["pca_selection"]
        / "pca_component_selection.csv",
        index=False,
    )

    criteria_df = pd.DataFrame(
        [
            {
                "Selection_Criterion": (
                    "Kaiser Eigenvalue > 1"
                ),
                "Recommended_Components": (
                    kaiser_count
                ),
            },
            {
                "Selection_Criterion": (
                    f"Cumulative Variance ≥ "
                    f"{PCA_CUMULATIVE_VARIANCE_TARGET:.0%}"
                ),
                "Recommended_Components": (
                    cumulative_variance_count
                ),
            },
            {
                "Selection_Criterion": (
                    f"Individual Variance ≥ "
                    f"{PCA_MIN_COMPONENT_VARIANCE:.0%}"
                ),
                "Recommended_Components": (
                    minimum_variance_count
                ),
            },
            {
                "Selection_Criterion": (
                    "Parallel Analysis 95th Percentile"
                ),
                "Recommended_Components": (
                    parallel_count
                ),
            },
            {
                "Selection_Criterion": (
                    "Final Governed Selection"
                ),
                "Recommended_Components": (
                    final_component_count
                ),
            },
        ]
    )

    criteria_df.to_csv(
        RESULT_FOLDERS["pca_selection"]
        / "pca_selection_criteria.csv",
        index=False,
    )

    summary = {
        "maximum_possible_components": (
            maximum_components
        ),
        "kaiser_component_count": (
            kaiser_count
        ),
        "cumulative_variance_component_count": (
            cumulative_variance_count
        ),
        "minimum_variance_component_count": (
            minimum_variance_count
        ),
        "parallel_analysis_component_count": (
            parallel_count
        ),
        "selected_component_count": (
            final_component_count
        ),
        "selected_cumulative_variance_pct": float(
            cumulative_variance[
                final_component_count - 1
            ]
            * 100
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS["pca_selection"]
        / "pca_component_selection_summary.json",
    )

    scree_figure = go.Figure()

    scree_figure.add_trace(
        go.Scatter(
            x=selection_df["Component"],
            y=selection_df["Eigenvalue"],
            mode="lines+markers",
            name="Observed Eigenvalue",
        )
    )

    scree_figure.add_hline(
        y=KAISER_EIGENVALUE_THRESHOLD,
        line_dash="dash",
        annotation_text="Eigenvalue = 1",
        annotation_position="top right",
    )

    scree_figure.add_vline(
        x=final_component_count,
        line_dash="dot",
        annotation_text=(
            f"Selected: {final_component_count}"
        ),
        annotation_position="top",
    )

    scree_figure.update_layout(
        title="PCA Scree Plot",
        title_x=0.5,
        height=650,
        xaxis_title="Principal Component",
        yaxis_title="Eigenvalue",
        xaxis=dict(
            dtick=1
        ),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130
        ),
    )

    save_plotly_figure(
        scree_figure,
        FIGURE_FOLDERS["pca_selection"]
        / "pca_scree_plot.html",
    )

    variance_figure = go.Figure()

    variance_figure.add_trace(
        go.Bar(
            x=selection_df["Component"],
            y=selection_df[
                "Explained_Variance_Pct"
            ],
            name="Individual Variance",
            text=selection_df[
                "Explained_Variance_Pct"
            ].round(2),
            textposition="outside",
        )
    )

    variance_figure.add_trace(
        go.Scatter(
            x=selection_df["Component"],
            y=selection_df[
                "Cumulative_Variance_Pct"
            ],
            mode="lines+markers",
            name="Cumulative Variance",
            yaxis="y2",
        )
    )

    variance_figure.add_hline(
        y=PCA_CUMULATIVE_VARIANCE_TARGET * 100,
        line_dash="dash",
        annotation_text=(
            f"{PCA_CUMULATIVE_VARIANCE_TARGET:.0%} target"
        ),
        annotation_position="top right",
    )

    variance_figure.update_layout(
        title="PCA Explained Variance",
        title_x=0.5,
        height=680,
        xaxis_title="Principal Component",
        yaxis=dict(
            title="Individual Variance (%)"
        ),
        yaxis2=dict(
            title="Cumulative Variance (%)",
            overlaying="y",
            side="right",
            range=[0, 105],
        ),
        xaxis=dict(
            dtick=1
        ),
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130
        ),
    )

    save_plotly_figure(
        variance_figure,
        FIGURE_FOLDERS["pca_selection"]
        / "pca_explained_variance.html",
    )

    print_metric(
        "Kaiser Recommended Components",
        kaiser_count,
    )
    print_metric(
        "Variance Target Components",
        cumulative_variance_count,
    )
    print_metric(
        "Parallel Analysis Components",
        parallel_count,
    )
    print_metric(
        "Final PCA Components",
        final_component_count,
    )
    print_metric(
        "Selected Cumulative Variance",
        (
            f"{summary['selected_cumulative_variance_pct']:.2f}%"
        ),
    )

    print_subsection("PCA Selection Criteria")

    display_dataframe(
        criteria_df,
        rows=len(criteria_df),
    )

    return {
        "selection_table": selection_df,
        "criteria_table": criteria_df,
        "summary": summary,
        "selected_components": (
            final_component_count
        ),
        "full_pca": full_pca,
    }


# =============================================================================
# PART 8: FIT FINAL PCA MODEL
# =============================================================================

def fit_final_pca_model(
    pca_ready_df: pd.DataFrame,
    standardized_df: pd.DataFrame,
    selection_results: dict,
) -> dict:
    """Fit the governed PCA model and create component scores and loadings."""

    print_section("STEP 5: FIT FINAL PCA MODEL")

    print_purpose(
        "Transform correlated positioning variables into a smaller set of "
        "orthogonal principal components that preserve the greatest possible "
        "share of customer variation."
    )

    component_count = selection_results[
        "selected_components"
    ]

    pca_model = PCA(
        n_components=component_count,
        random_state=RANDOM_STATE,
    )

    raw_scores_array = pca_model.fit_transform(
        standardized_df
    )

    component_names = [
        f"PC_{index}"
        for index in range(
            1,
            component_count + 1,
        )
    ]

    pca_scores_df = pd.DataFrame(
        raw_scores_array,
        columns=component_names,
        index=standardized_df.index,
    )

    pca_loadings_df = pd.DataFrame(
        pca_model.components_.T
        * np.sqrt(
            pca_model.explained_variance_
        ),
        index=standardized_df.columns,
        columns=component_names,
    )

    (
        pca_loadings_df,
        pca_scores_df,
    ) = normalize_dimension_signs(
        loadings=pca_loadings_df,
        scores=pca_scores_df,
    )

    pca_scores_standardized_df = (
        standardize_scores(
            pca_scores_df
        )
    )

    pca_scores_output = pd.concat(
        [
            pca_ready_df[
                ["Customer_ID"]
            ].reset_index(drop=True),
            pca_scores_standardized_df.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    pca_scores_output.to_csv(
        PCA_SCORES_OUTPUT_PATH,
        index=False,
    )

    pca_scores_output.to_csv(
        RESULT_FOLDERS["pca_scores"]
        / "customer_pca_scores.csv",
        index=False,
    )

    pca_loadings_df.index.name = "Feature"

    pca_loadings_df.reset_index().to_csv(
        RESULT_FOLDERS["pca_loadings"]
        / "pca_component_loadings.csv",
        index=False,
    )

    explained_variance_df = pd.DataFrame(
        {
            "Component": component_names,
            "Eigenvalue": (
                pca_model.explained_variance_
            ),
            "Explained_Variance_Ratio": (
                pca_model.explained_variance_ratio_
            ),
            "Explained_Variance_Pct": (
                pca_model.explained_variance_ratio_
                * 100
            ),
            "Cumulative_Variance_Pct": (
                np.cumsum(
                    pca_model.explained_variance_ratio_
                )
                * 100
            ),
        }
    )

    explained_variance_df.to_csv(
        RESULT_FOLDERS["pca_model"]
        / "pca_explained_variance.csv",
        index=False,
    )

    reconstructed_array = (
        pca_model.inverse_transform(
            raw_scores_array
        )
    )

    reconstruction_error = float(
        np.mean(
            (
                standardized_df.to_numpy()
                - reconstructed_array
            )
            ** 2
        )
    )

    per_customer_error = np.mean(
        (
            standardized_df.to_numpy()
            - reconstructed_array
        )
        ** 2,
        axis=1,
    )

    reconstruction_df = pd.DataFrame(
        {
            "Customer_ID": (
                pca_ready_df[
                    "Customer_ID"
                ].values
            ),
            "PCA_Reconstruction_Error": (
                per_customer_error
            ),
        }
    )

    reconstruction_df.to_csv(
        RESULT_FOLDERS["pca_scores"]
        / "customer_pca_reconstruction_error.csv",
        index=False,
    )

    pca_summary = {
        "selected_component_count": (
            component_count
        ),
        "cumulative_explained_variance_pct": float(
            explained_variance_df[
                "Cumulative_Variance_Pct"
            ].iloc[-1]
        ),
        "first_component_variance_pct": float(
            explained_variance_df[
                "Explained_Variance_Pct"
            ].iloc[0]
        ),
        "average_component_variance_pct": float(
            explained_variance_df[
                "Explained_Variance_Pct"
            ].mean()
        ),
        "reconstruction_mean_squared_error": (
            reconstruction_error
        ),
        "score_output": str(
            PCA_SCORES_OUTPUT_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    }

    save_json(
        pca_summary,
        RESULT_FOLDERS["pca_model"]
        / "pca_model_summary.json",
    )

    score_summary = (
        pca_scores_output[
            component_names
        ]
        .describe()
        .T
        .reset_index()
        .rename(
            columns={
                "index": "Component"
            }
        )
    )

    score_summary.to_csv(
        RESULT_FOLDERS["pca_scores"]
        / "pca_score_summary.csv",
        index=False,
    )

    print_metric(
        "Final PCA Components",
        component_count,
    )
    print_metric(
        "Cumulative Explained Variance",
        (
            f"{pca_summary['cumulative_explained_variance_pct']:.2f}%"
        ),
    )
    print_metric(
        "First Component Variance",
        (
            f"{pca_summary['first_component_variance_pct']:.2f}%"
        ),
    )
    print_metric(
        "PCA Reconstruction MSE",
        f"{reconstruction_error:.6f}",
    )
    print_metric(
        "PCA Scores Output",
        pca_summary["score_output"],
    )

    return {
        "model": pca_model,
        "scores": pca_scores_output,
        "score_columns": component_names,
        "loadings": pca_loadings_df,
        "explained_variance": (
            explained_variance_df
        ),
        "reconstruction": reconstruction_df,
        "summary": pca_summary,
    }


# =============================================================================
# PART 9: INTERPRET PCA COMPONENT LOADINGS
# =============================================================================

def interpret_pca_loadings(
    pca_results: dict,
) -> dict:
    """Create long-form PCA loading diagnostics and component profiles."""

    print_section("STEP 6: INTERPRET PCA COMPONENT LOADINGS")

    print_purpose(
        "Identify the positioning variables that define each principal "
        "component and create transparent labels for later perceptual mapping."
    )

    loadings_df = pca_results[
        "loadings"
    ]

    long_records = []

    component_profiles = []

    for component in loadings_df.columns:
        component_series = (
            loadings_df[component]
            .sort_values(
                key=lambda series: (
                    series.abs()
                ),
                ascending=False,
            )
        )

        for feature, loading in (
            component_series.items()
        ):
            long_records.append(
                {
                    "Component": component,
                    "Feature": feature,
                    "Loading": loading,
                    "Absolute_Loading": abs(
                        loading
                    ),
                    "Loading_Direction": (
                        "Positive"
                        if loading >= 0
                        else "Negative"
                    ),
                    "Loading_Strength": (
                        loading_strength(
                            abs(loading)
                        )
                    ),
                    "Primary_Loading_Flag": (
                        abs(loading)
                        >= PRIMARY_LOADING_THRESHOLD
                    ),
                    "Strong_Loading_Flag": (
                        abs(loading)
                        >= STRONG_LOADING_THRESHOLD
                    ),
                }
            )

        positive_features = (
            component_series[
                component_series > 0
            ]
            .head(3)
            .index.tolist()
        )

        negative_features = (
            component_series[
                component_series < 0
            ]
            .sort_values()
            .head(3)
            .index.tolist()
        )

        top_absolute_features = (
            component_series
            .abs()
            .head(4)
            .index.tolist()
        )

        profile_label = " / ".join(
            clean_feature_name(feature)
            for feature in top_absolute_features[
                :3
            ]
        )

        component_profiles.append(
            {
                "Component": component,
                "Suggested_Label": (
                    profile_label
                ),
                "Top_Positive_Features": (
                    "; ".join(
                        positive_features
                    )
                ),
                "Top_Negative_Features": (
                    "; ".join(
                        negative_features
                    )
                ),
                "Primary_Loading_Count": int(
                    (
                        component_series.abs()
                        >= PRIMARY_LOADING_THRESHOLD
                    ).sum()
                ),
                "Strong_Loading_Count": int(
                    (
                        component_series.abs()
                        >= STRONG_LOADING_THRESHOLD
                    ).sum()
                ),
            }
        )

    long_loadings_df = pd.DataFrame(
        long_records
    )

    component_profiles_df = pd.DataFrame(
        component_profiles
    )

    long_loadings_df.to_csv(
        RESULT_FOLDERS["pca_loadings"]
        / "pca_loadings_long_format.csv",
        index=False,
    )

    component_profiles_df.to_csv(
        RESULT_FOLDERS["pca_loadings"]
        / "pca_component_profiles.csv",
        index=False,
    )

    top_loadings_df = (
        long_loadings_df
        .sort_values(
            [
                "Component",
                "Absolute_Loading",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .groupby(
            "Component",
            as_index=False,
            group_keys=False,
        )
        .head(8)
    )

    top_loadings_df.to_csv(
        RESULT_FOLDERS["pca_loadings"]
        / "top_pca_loadings.csv",
        index=False,
    )

    heatmap_labels = [
        clean_feature_name(feature)
        for feature in loadings_df.index
    ]

    heatmap_figure = go.Figure(
        data=go.Heatmap(
            z=loadings_df.values,
            x=loadings_df.columns,
            y=heatmap_labels,
            zmid=0,
            colorbar=dict(
                title="Loading"
            ),
            hovertemplate=(
                "Component: %{x}<br>"
                "Feature: %{y}<br>"
                "Loading: %{z:.4f}"
                "<extra></extra>"
            ),
        )
    )

    heatmap_figure.update_layout(
        title="PCA Component Loading Matrix",
        title_x=0.5,
        height=max(
            760,
            len(loadings_df) * 32,
        ),
        xaxis_title="Principal Component",
        yaxis_title="Positioning Feature",
        margin=dict(
            t=100,
            l=300,
        ),
    )

    save_plotly_figure(
        heatmap_figure,
        FIGURE_FOLDERS["pca_loadings"]
        / "pca_loading_heatmap.html",
    )

    top_plot_df = top_loadings_df.copy()

    top_plot_df["Feature_Label"] = (
        top_plot_df["Feature"]
        .map(clean_feature_name)
    )

    top_plot_df[
        "Component_Feature"
    ] = (
        top_plot_df["Component"]
        + " | "
        + top_plot_df["Feature_Label"]
    )

    loading_figure = px.bar(
        top_plot_df.sort_values(
            [
                "Component",
                "Loading",
            ],
            ascending=[
                True,
                True,
            ],
        ),
        x="Loading",
        y="Component_Feature",
        color="Component",
        orientation="h",
        title="Strongest PCA Component Loadings",
        hover_data=[
            "Absolute_Loading",
            "Loading_Strength",
        ],
    )

    loading_figure.update_layout(
        title_x=0.5,
        height=max(
            800,
            len(top_plot_df) * 27,
        ),
        xaxis_title="Component Loading",
        yaxis_title="Component and Feature",
        legend=dict(
            orientation="h",
            y=1.08,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=140,
            l=380,
        ),
    )

    save_plotly_figure(
        loading_figure,
        FIGURE_FOLDERS["pca_loadings"]
        / "top_pca_component_loadings.html",
    )

    print_metric(
        "PCA Components Interpreted",
        f"{len(component_profiles_df):,}",
    )
    print_metric(
        "Primary PCA Loadings",
        (
            f"{long_loadings_df['Primary_Loading_Flag'].sum():,}"
        ),
    )
    print_metric(
        "Strong PCA Loadings",
        (
            f"{long_loadings_df['Strong_Loading_Flag'].sum():,}"
        ),
    )

    print_subsection("PCA Component Profiles")

    display_dataframe(
        component_profiles_df,
        rows=len(component_profiles_df),
    )

    return {
        "long_loadings": long_loadings_df,
        "profiles": component_profiles_df,
        "top_loadings": top_loadings_df,
    }


# =============================================================================
# PART 10: PCA SCORE VISUALIZATION
# =============================================================================

def visualize_pca_scores(
    pca_results: dict,
) -> None:
    """Create customer score visualizations for the first PCA dimensions."""

    print_section("STEP 7: VISUALIZE PCA CUSTOMER SCORES")

    print_purpose(
        "Visualize how customers are positioned across the leading principal "
        "components and identify concentration, separation, and extreme cases."
    )

    pca_scores_df = pca_results[
        "scores"
    ]

    score_columns = pca_results[
        "score_columns"
    ]

    if len(score_columns) >= 2:
        scatter_figure = px.scatter(
            pca_scores_df,
            x=score_columns[0],
            y=score_columns[1],
            hover_data=[
                "Customer_ID"
            ],
            title=(
                "Customer Positioning Across the First "
                "Two Principal Components"
            ),
        )

        scatter_figure.add_hline(
            y=0,
            line_dash="dot",
        )

        scatter_figure.add_vline(
            x=0,
            line_dash="dot",
        )

        scatter_figure.update_layout(
            title_x=0.5,
            height=720,
            xaxis_title=score_columns[0],
            yaxis_title=score_columns[1],
            legend=dict(
                orientation="h",
                y=1.10,
                x=0.5,
                xanchor="center",
                yanchor="bottom",
            ),
            margin=dict(
                t=120
            ),
        )

        save_plotly_figure(
            scatter_figure,
            FIGURE_FOLDERS["pca_scores"]
            / "customer_pca_score_map.html",
        )

    score_long_df = pca_scores_df.melt(
        id_vars=[
            "Customer_ID"
        ],
        value_vars=score_columns,
        var_name="Component",
        value_name="Standardized_Score",
    )

    distribution_figure = px.box(
        score_long_df,
        x="Component",
        y="Standardized_Score",
        color="Component",
        points=False,
        title="PCA Customer Score Distributions",
    )

    distribution_figure.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Principal Component",
        yaxis_title="Standardized Customer Score",
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130
        ),
    )

    save_plotly_figure(
        distribution_figure,
        FIGURE_FOLDERS["pca_scores"]
        / "pca_score_distributions.html",
    )

    print_metric(
        "PCA Score Visualizations",
        (
            "customer_pca_score_map.html and "
            "pca_score_distributions.html"
        ),
    )


# =============================================================================
# PART 11: FACTOR COUNT SELECTION
# =============================================================================

def determine_factor_count(
    standardized_df: pd.DataFrame,
    parallel_results: dict,
    pca_selection_results: dict,
) -> dict:
    """Determine the governed number of exploratory factors."""

    print_section("STEP 8: DETERMINE EXPLORATORY FACTOR COUNT")

    print_purpose(
        "Select an interpretable number of latent positioning factors using "
        "parallel analysis, PCA retention evidence, and feasible model limits."
    )

    feature_count = standardized_df.shape[1]

    parallel_count = max(
        parallel_results[
            "retained_by_95th"
        ],
        1,
    )

    pca_count = pca_selection_results[
        "selected_components"
    ]

    kaiser_count = pca_selection_results[
        "summary"
    ][
        "kaiser_component_count"
    ]

    recommended_values = [
        max(parallel_count, 1),
        max(pca_count, 1),
        max(kaiser_count, 1),
    ]

    median_factor_count = int(
        round(
            float(
                np.median(
                    recommended_values
                )
            )
        )
    )

    maximum_allowed_factors = min(
        MAX_FACTOR_COUNT,
        feature_count - 1,
    )

    selected_factor_count = int(
        np.clip(
            median_factor_count,
            MIN_FACTOR_COUNT,
            maximum_allowed_factors,
        )
    )

    factor_selection_df = pd.DataFrame(
        [
            {
                "Selection_Criterion": (
                    "Parallel Analysis 95th Percentile"
                ),
                "Recommended_Factors": (
                    parallel_count
                ),
            },
            {
                "Selection_Criterion": (
                    "Governed PCA Component Count"
                ),
                "Recommended_Factors": (
                    pca_count
                ),
            },
            {
                "Selection_Criterion": (
                    "Kaiser Eigenvalue Criterion"
                ),
                "Recommended_Factors": (
                    kaiser_count
                ),
            },
            {
                "Selection_Criterion": (
                    "Final Governed Factor Count"
                ),
                "Recommended_Factors": (
                    selected_factor_count
                ),
            },
        ]
    )

    factor_selection_df.to_csv(
        RESULT_FOLDERS["factor_selection"]
        / "factor_count_selection.csv",
        index=False,
    )

    summary = {
        "feature_count": feature_count,
        "parallel_analysis_factors": (
            parallel_count
        ),
        "pca_recommended_factors": (
            pca_count
        ),
        "kaiser_recommended_factors": (
            kaiser_count
        ),
        "selected_factor_count": (
            selected_factor_count
        ),
        "extraction_method": (
            FACTOR_EXTRACTION_METHOD
        ),
        "rotation": FACTOR_ROTATION,
    }

    save_json(
        summary,
        RESULT_FOLDERS["factor_selection"]
        / "factor_selection_summary.json",
    )

    figure = px.bar(
        factor_selection_df,
        x="Selection_Criterion",
        y="Recommended_Factors",
        color="Selection_Criterion",
        text="Recommended_Factors",
        title="Factor Count Selection Criteria",
    )

    figure.update_traces(
        textposition="outside",
    )

    figure.update_layout(
        title_x=0.5,
        height=630,
        xaxis_title="Selection Criterion",
        yaxis_title="Recommended Factors",
        xaxis_tickangle=-25,
        legend=dict(
            orientation="h",
            y=1.15,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=140,
            b=150,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS["factor_selection"]
        / "factor_count_selection.html",
    )

    print_metric(
        "Parallel Analysis Factors",
        parallel_count,
    )
    print_metric(
        "PCA Recommended Dimensions",
        pca_count,
    )
    print_metric(
        "Final Factor Count",
        selected_factor_count,
    )
    print_metric(
        "Factor Extraction Method",
        FACTOR_EXTRACTION_METHOD,
    )
    print_metric(
        "Factor Rotation",
        FACTOR_ROTATION,
    )

    return {
        "selection_table": factor_selection_df,
        "summary": summary,
        "selected_factors": (
            selected_factor_count
        ),
    }


# =============================================================================
# PART 12: FIT EXPLORATORY FACTOR MODEL
# =============================================================================

def fit_factor_model(
    pca_ready_df: pd.DataFrame,
    standardized_df: pd.DataFrame,
    factor_selection_results: dict,
) -> dict:
    """Fit exploratory factor analysis and calculate customer factor scores."""

    print_section("STEP 9: FIT EXPLORATORY FACTOR MODEL")

    print_purpose(
        "Estimate latent customer-positioning constructs that explain shared "
        "variance among the observed positioning indicators."
    )

    factor_count = factor_selection_results[
        "selected_factors"
    ]

    # Reapply the compatibility patch immediately before fitting.
    # This guarantees that factor-analyzer uses the corrected validation function.
    factor_analyzer_module.check_array = (
        factor_analyzer_check_array_compatibility
    )

    factor_model = FactorAnalyzer(
        n_factors=factor_count,
        rotation=FACTOR_ROTATION,
        method=FACTOR_EXTRACTION_METHOD,
        use_smc=True,
    )

    factor_input_array = standardized_df.to_numpy(
        dtype=float,
        copy=True,
    )

    if not np.isfinite(factor_input_array).all():
        raise ValueError(
            "The factor-analysis matrix contains NaN or infinite values."
        )

    factor_model.fit(
        factor_input_array
    )

    factor_names = [
        f"Factor_{index}"
        for index in range(
            1,
            factor_count + 1,
        )
    ]

    factor_loadings_df = pd.DataFrame(
        factor_model.loadings_,
        index=standardized_df.columns,
        columns=factor_names,
    )

    raw_factor_scores = factor_model.transform(
        standardized_df
    )

    factor_scores_df = pd.DataFrame(
        raw_factor_scores,
        columns=factor_names,
        index=standardized_df.index,
    )

    (
        factor_loadings_df,
        factor_scores_df,
    ) = normalize_dimension_signs(
        loadings=factor_loadings_df,
        scores=factor_scores_df,
    )

    factor_scores_standardized_df = (
        standardize_scores(
            factor_scores_df
        )
    )

    factor_scores_output = pd.concat(
        [
            pca_ready_df[
                ["Customer_ID"]
            ].reset_index(drop=True),
            factor_scores_standardized_df.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    factor_scores_output.to_csv(
        FACTOR_SCORES_OUTPUT_PATH,
        index=False,
    )

    factor_scores_output.to_csv(
        RESULT_FOLDERS["factor_scores"]
        / "customer_factor_scores.csv",
        index=False,
    )

    factor_loadings_df.index.name = "Feature"

    factor_loadings_df.reset_index().to_csv(
        RESULT_FOLDERS["factor_loadings"]
        / "factor_loading_matrix.csv",
        index=False,
    )

    communalities = (
        factor_model.get_communalities()
    )

    uniquenesses = (
        factor_model.get_uniquenesses()
    )

    communalities_df = pd.DataFrame(
        {
            "Feature": standardized_df.columns,
            "Communality": communalities,
            "Uniqueness": uniquenesses,
        }
    )

    communalities_df[
        "Communality_Status"
    ] = np.select(
        [
            communalities_df[
                "Communality"
            ] >= 0.50,
            communalities_df[
                "Communality"
            ] >= COMMUNALITY_THRESHOLD,
        ],
        [
            "Strong",
            "Acceptable",
        ],
        default="Weak",
    )

    communalities_df[
        "High_Uniqueness_Flag"
    ] = (
        communalities_df[
            "Uniqueness"
        ]
        > UNIQUENESS_WARNING_THRESHOLD
    )

    communalities_df = (
        communalities_df
        .sort_values(
            "Communality",
            ascending=True,
        )
    )

    communalities_df.to_csv(
        RESULT_FOLDERS["factor_model"]
        / "factor_communalities_uniqueness.csv",
        index=False,
    )

    factor_variance_array = (
        factor_model.get_factor_variance()
    )

    factor_variance_df = pd.DataFrame(
        {
            "Factor": factor_names,
            "Variance": (
                factor_variance_array[0]
            ),
            "Proportional_Variance": (
                factor_variance_array[1]
            ),
            "Proportional_Variance_Pct": (
                factor_variance_array[1]
                * 100
            ),
            "Cumulative_Variance": (
                factor_variance_array[2]
            ),
            "Cumulative_Variance_Pct": (
                factor_variance_array[2]
                * 100
            ),
        }
    )

    factor_variance_df.to_csv(
        RESULT_FOLDERS["factor_model"]
        / "factor_variance_summary.csv",
        index=False,
    )

    model_sufficiency_chi_square = np.nan
    model_sufficiency_p_value = np.nan
    model_sufficiency_df = np.nan

    try:
        (
            model_sufficiency_chi_square,
            model_sufficiency_df,
            model_sufficiency_p_value,
        ) = factor_model.sufficiency(
            standardized_df.shape[0]
        )
    except Exception:
        pass

    reproduced_correlation = (
        factor_loadings_df.to_numpy()
        @ factor_loadings_df.to_numpy().T
    )

    np.fill_diagonal(
        reproduced_correlation,
        1.0,
    )

    observed_correlation = (
        standardized_df.corr().to_numpy()
    )

    residual_correlation = (
        observed_correlation
        - reproduced_correlation
    )

    upper_mask = np.triu(
        np.ones_like(
            residual_correlation,
            dtype=bool,
        ),
        k=1,
    )

    residual_values = (
        residual_correlation[
            upper_mask
        ]
    )

    root_mean_square_residual = float(
        np.sqrt(
            np.mean(
                residual_values ** 2
            )
        )
    )

    large_residual_rate = float(
        (
            np.abs(
                residual_values
            )
            > 0.05
        ).mean()
        * 100
    )

    residual_df = pd.DataFrame(
        residual_correlation,
        index=standardized_df.columns,
        columns=standardized_df.columns,
    )

    residual_df.to_csv(
        RESULT_FOLDERS["factor_model"]
        / "factor_correlation_residuals.csv"
    )

    factor_summary = {
        "selected_factor_count": (
            factor_count
        ),
        "extraction_method": (
            FACTOR_EXTRACTION_METHOD
        ),
        "rotation": FACTOR_ROTATION,
        "cumulative_common_variance_pct": float(
            factor_variance_df[
                "Cumulative_Variance_Pct"
            ].iloc[-1]
        ),
        "average_communality": float(
            communalities_df[
                "Communality"
            ].mean()
        ),
        "minimum_communality": float(
            communalities_df[
                "Communality"
            ].min()
        ),
        "weak_communality_features": int(
            (
                communalities_df[
                    "Communality"
                ]
                < COMMUNALITY_THRESHOLD
            ).sum()
        ),
        "high_uniqueness_features": int(
            communalities_df[
                "High_Uniqueness_Flag"
            ].sum()
        ),
        "root_mean_square_residual": (
            root_mean_square_residual
        ),
        "large_residual_rate_pct": (
            large_residual_rate
        ),
        "model_sufficiency_chi_square": (
            model_sufficiency_chi_square
        ),
        "model_sufficiency_degrees_of_freedom": (
            model_sufficiency_df
        ),
        "model_sufficiency_p_value": (
            model_sufficiency_p_value
        ),
        "factor_score_output": str(
            FACTOR_SCORES_OUTPUT_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    }

    save_json(
        factor_summary,
        RESULT_FOLDERS["factor_model"]
        / "factor_model_summary.json",
    )

    factor_score_summary = (
        factor_scores_output[
            factor_names
        ]
        .describe()
        .T
        .reset_index()
        .rename(
            columns={
                "index": "Factor"
            }
        )
    )

    factor_score_summary.to_csv(
        RESULT_FOLDERS["factor_scores"]
        / "factor_score_summary.csv",
        index=False,
    )

    print_metric(
        "Final Factors",
        factor_count,
    )
    print_metric(
        "Cumulative Common Variance",
        (
            f"{factor_summary['cumulative_common_variance_pct']:.2f}%"
        ),
    )
    print_metric(
        "Average Communality",
        (
            f"{factor_summary['average_communality']:.4f}"
        ),
    )
    print_metric(
        "Weak Communality Features",
        (
            f"{factor_summary['weak_communality_features']:,}"
        ),
    )
    print_metric(
        "Root Mean Square Residual",
        f"{root_mean_square_residual:.4f}",
    )
    print_metric(
        "Factor Scores Output",
        factor_summary[
            "factor_score_output"
        ],
    )

    print_subsection(
        "Lowest Feature Communalities"
    )

    display_dataframe(
        communalities_df,
        rows=20,
    )

    return {
        "model": factor_model,
        "scores": factor_scores_output,
        "score_columns": factor_names,
        "loadings": factor_loadings_df,
        "communalities": communalities_df,
        "factor_variance": factor_variance_df,
        "residual_matrix": residual_df,
        "summary": factor_summary,
    }


# =============================================================================
# PART 13: INTERPRET FACTOR LOADINGS
# =============================================================================

def interpret_factor_loadings(
    factor_results: dict,
) -> dict:
    """Interpret rotated factor loadings and identify cross-loading features."""

    print_section("STEP 10: INTERPRET ROTATED FACTOR LOADINGS")

    print_purpose(
        "Identify the observed customer-positioning variables that define each "
        "latent factor and evaluate whether the rotated solution has a clear, "
        "business-interpretable simple structure."
    )

    loadings_df = factor_results[
        "loadings"
    ]

    long_records = []

    factor_profiles = []

    cross_loading_records = []

    for feature in loadings_df.index:
        feature_loadings = (
            loadings_df.loc[feature]
        )

        absolute_loadings = (
            feature_loadings.abs()
        )

        sorted_absolute = (
            absolute_loadings.sort_values(
                ascending=False
            )
        )

        primary_factor = (
            sorted_absolute.index[0]
        )

        primary_loading = (
            feature_loadings[
                primary_factor
            ]
        )

        secondary_loading = (
            sorted_absolute.iloc[1]
            if len(sorted_absolute) > 1
            else 0.0
        )

        cross_loading_count = int(
            (
                absolute_loadings
                >= CROSS_LOADING_THRESHOLD
            ).sum()
        )

        cross_loading_flag = (
            cross_loading_count >= 2
        )

        cross_loading_records.append(
            {
                "Feature": feature,
                "Primary_Factor": primary_factor,
                "Primary_Loading": primary_loading,
                "Primary_Absolute_Loading": abs(
                    primary_loading
                ),
                "Secondary_Absolute_Loading": (
                    secondary_loading
                ),
                "Loading_Gap": (
                    abs(primary_loading)
                    - secondary_loading
                ),
                "Cross_Loading_Count": (
                    cross_loading_count
                ),
                "Cross_Loading_Flag": (
                    cross_loading_flag
                ),
            }
        )

        for factor in loadings_df.columns:
            loading = loadings_df.loc[
                feature,
                factor,
            ]

            long_records.append(
                {
                    "Factor": factor,
                    "Feature": feature,
                    "Loading": loading,
                    "Absolute_Loading": abs(
                        loading
                    ),
                    "Loading_Direction": (
                        "Positive"
                        if loading >= 0
                        else "Negative"
                    ),
                    "Loading_Strength": (
                        loading_strength(
                            abs(loading)
                        )
                    ),
                    "Primary_Loading_Flag": (
                        factor == primary_factor
                    ),
                    "Cross_Loading_Flag": (
                        cross_loading_flag
                    ),
                }
            )

    long_loadings_df = pd.DataFrame(
        long_records
    )

    cross_loading_df = pd.DataFrame(
        cross_loading_records
    )

    for factor in loadings_df.columns:
        factor_series = (
            loadings_df[factor]
            .sort_values(
                key=lambda series: (
                    series.abs()
                ),
                ascending=False,
            )
        )

        positive_features = (
            factor_series[
                factor_series > 0
            ]
            .head(4)
            .index.tolist()
        )

        negative_features = (
            factor_series[
                factor_series < 0
            ]
            .sort_values()
            .head(4)
            .index.tolist()
        )

        strongest_features = (
            factor_series
            .abs()
            .head(4)
            .index.tolist()
        )

        suggested_label = " / ".join(
            clean_feature_name(feature)
            for feature in strongest_features[
                :3
            ]
        )

        factor_profiles.append(
            {
                "Factor": factor,
                "Suggested_Label": (
                    suggested_label
                ),
                "Top_Positive_Features": (
                    "; ".join(
                        positive_features
                    )
                ),
                "Top_Negative_Features": (
                    "; ".join(
                        negative_features
                    )
                ),
                "Primary_Loading_Count": int(
                    (
                        factor_series.abs()
                        >= PRIMARY_LOADING_THRESHOLD
                    ).sum()
                ),
                "Strong_Loading_Count": int(
                    (
                        factor_series.abs()
                        >= STRONG_LOADING_THRESHOLD
                    ).sum()
                ),
            }
        )

    factor_profiles_df = pd.DataFrame(
        factor_profiles
    )

    long_loadings_df.to_csv(
        RESULT_FOLDERS["factor_loadings"]
        / "factor_loadings_long_format.csv",
        index=False,
    )

    factor_profiles_df.to_csv(
        RESULT_FOLDERS["factor_loadings"]
        / "factor_profiles.csv",
        index=False,
    )

    cross_loading_df.to_csv(
        RESULT_FOLDERS["factor_loadings"]
        / "factor_cross_loading_diagnostics.csv",
        index=False,
    )

    top_factor_loadings = (
        long_loadings_df
        .sort_values(
            [
                "Factor",
                "Absolute_Loading",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .groupby(
            "Factor",
            as_index=False,
            group_keys=False,
        )
        .head(8)
    )

    top_factor_loadings.to_csv(
        RESULT_FOLDERS["factor_loadings"]
        / "top_factor_loadings.csv",
        index=False,
    )

    cross_loading_rate = float(
        cross_loading_df[
            "Cross_Loading_Flag"
        ].mean()
        * 100
    )

    interpretation_summary = {
        "factor_count": int(
            len(factor_profiles_df)
        ),
        "features_evaluated": int(
            len(cross_loading_df)
        ),
        "cross_loading_features": int(
            cross_loading_df[
                "Cross_Loading_Flag"
            ].sum()
        ),
        "cross_loading_rate_pct": (
            cross_loading_rate
        ),
        "features_with_primary_loading_below_0_40": int(
            (
                cross_loading_df[
                    "Primary_Absolute_Loading"
                ]
                < PRIMARY_LOADING_THRESHOLD
            ).sum()
        ),
    }

    save_json(
        interpretation_summary,
        RESULT_FOLDERS["factor_loadings"]
        / "factor_interpretation_summary.json",
    )

    readable_features = [
        clean_feature_name(feature)
        for feature in loadings_df.index
    ]

    heatmap_figure = go.Figure(
        data=go.Heatmap(
            z=loadings_df.values,
            x=loadings_df.columns,
            y=readable_features,
            zmid=0,
            colorbar=dict(
                title="Loading"
            ),
            hovertemplate=(
                "Factor: %{x}<br>"
                "Feature: %{y}<br>"
                "Loading: %{z:.4f}"
                "<extra></extra>"
            ),
        )
    )

    heatmap_figure.update_layout(
        title="Rotated Factor Loading Matrix",
        title_x=0.5,
        height=max(
            760,
            len(loadings_df) * 32,
        ),
        xaxis_title="Latent Factor",
        yaxis_title="Positioning Feature",
        margin=dict(
            t=100,
            l=300,
        ),
    )

    save_plotly_figure(
        heatmap_figure,
        FIGURE_FOLDERS["factor_loadings"]
        / "rotated_factor_loading_heatmap.html",
    )

    top_plot_df = top_factor_loadings.copy()

    top_plot_df["Feature_Label"] = (
        top_plot_df["Feature"]
        .map(clean_feature_name)
    )

    top_plot_df[
        "Factor_Feature"
    ] = (
        top_plot_df["Factor"]
        + " | "
        + top_plot_df["Feature_Label"]
    )

    loading_figure = px.bar(
        top_plot_df.sort_values(
            [
                "Factor",
                "Loading",
            ],
            ascending=[
                True,
                True,
            ],
        ),
        x="Loading",
        y="Factor_Feature",
        color="Factor",
        orientation="h",
        title="Strongest Rotated Factor Loadings",
        hover_data=[
            "Absolute_Loading",
            "Loading_Strength",
            "Cross_Loading_Flag",
        ],
    )

    loading_figure.update_layout(
        title_x=0.5,
        height=max(
            800,
            len(top_plot_df) * 27,
        ),
        xaxis_title="Rotated Factor Loading",
        yaxis_title="Factor and Feature",
        legend=dict(
            orientation="h",
            y=1.08,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=140,
            l=390,
        ),
    )

    save_plotly_figure(
        loading_figure,
        FIGURE_FOLDERS["factor_loadings"]
        / "top_rotated_factor_loadings.html",
    )

    cross_loading_plot = (
        cross_loading_df
        .sort_values(
            "Primary_Absolute_Loading",
            ascending=True,
        )
        .copy()
    )

    cross_loading_plot[
        "Feature_Label"
    ] = cross_loading_plot[
        "Feature"
    ].map(clean_feature_name)

    cross_loading_figure = px.bar(
        cross_loading_plot,
        x="Primary_Absolute_Loading",
        y="Feature_Label",
        color="Cross_Loading_Flag",
        orientation="h",
        title="Primary Factor Loading and Cross-Loading Risk",
        hover_data=[
            "Primary_Factor",
            "Secondary_Absolute_Loading",
            "Loading_Gap",
        ],
    )

    cross_loading_figure.add_vline(
        x=PRIMARY_LOADING_THRESHOLD,
        line_dash="dash",
        annotation_text=(
            "Primary loading threshold"
        ),
        annotation_position="top",
    )

    cross_loading_figure.update_layout(
        title_x=0.5,
        height=max(
            760,
            len(cross_loading_plot) * 29,
        ),
        xaxis_title="Primary Absolute Loading",
        yaxis_title="Positioning Feature",
        legend=dict(
            orientation="h",
            y=1.10,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=135,
            l=300,
        ),
    )

    save_plotly_figure(
        cross_loading_figure,
        FIGURE_FOLDERS["factor_loadings"]
        / "factor_cross_loading_risk.html",
    )

    print_metric(
        "Latent Factors Interpreted",
        f"{len(factor_profiles_df):,}",
    )
    print_metric(
        "Cross-Loading Features",
        (
            f"{interpretation_summary['cross_loading_features']:,}"
        ),
    )
    print_metric(
        "Cross-Loading Rate",
        (
            f"{cross_loading_rate:.2f}%"
        ),
    )
    print_metric(
        "Weak Primary Loading Features",
        (
            f"{interpretation_summary['features_with_primary_loading_below_0_40']:,}"
        ),
    )

    print_subsection("Factor Profiles")

    display_dataframe(
        factor_profiles_df,
        rows=len(factor_profiles_df),
    )

    print_subsection(
        "Highest Cross-Loading Risk"
    )

    display_dataframe(
        cross_loading_df.sort_values(
            [
                "Cross_Loading_Flag",
                "Loading_Gap",
            ],
            ascending=[
                False,
                True,
            ],
        ),
        rows=20,
    )

    return {
        "long_loadings": long_loadings_df,
        "profiles": factor_profiles_df,
        "cross_loadings": cross_loading_df,
        "top_loadings": top_factor_loadings,
        "summary": interpretation_summary,
    }


# =============================================================================
# PART 14: FACTOR SCORE VISUALIZATION
# =============================================================================

def visualize_factor_scores(
    factor_results: dict,
) -> None:
    """Visualize customer factor-score distributions and positioning."""

    print_section("STEP 11: VISUALIZE CUSTOMER FACTOR SCORES")

    print_purpose(
        "Show how customers are distributed across the extracted latent "
        "positioning factors and provide the analytical foundation for "
        "perceptual mapping."
    )

    factor_scores_df = factor_results[
        "scores"
    ]

    factor_columns = factor_results[
        "score_columns"
    ]

    if len(factor_columns) >= 2:
        scatter_figure = px.scatter(
            factor_scores_df,
            x=factor_columns[0],
            y=factor_columns[1],
            hover_data=[
                "Customer_ID"
            ],
            title=(
                "Customer Positioning Across the First "
                "Two Latent Factors"
            ),
        )

        scatter_figure.add_hline(
            y=0,
            line_dash="dot",
        )

        scatter_figure.add_vline(
            x=0,
            line_dash="dot",
        )

        scatter_figure.update_layout(
            title_x=0.5,
            height=720,
            xaxis_title=factor_columns[0],
            yaxis_title=factor_columns[1],
            legend=dict(
                orientation="h",
                y=1.10,
                x=0.5,
                xanchor="center",
                yanchor="bottom",
            ),
            margin=dict(
                t=120
            ),
        )

        save_plotly_figure(
            scatter_figure,
            FIGURE_FOLDERS["factor_scores"]
            / "customer_factor_score_map.html",
        )

    factor_long_df = (
        factor_scores_df.melt(
            id_vars=[
                "Customer_ID"
            ],
            value_vars=factor_columns,
            var_name="Factor",
            value_name="Standardized_Score",
        )
    )

    distribution_figure = px.box(
        factor_long_df,
        x="Factor",
        y="Standardized_Score",
        color="Factor",
        points=False,
        title="Customer Factor Score Distributions",
    )

    distribution_figure.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Latent Factor",
        yaxis_title="Standardized Customer Score",
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130
        ),
    )

    save_plotly_figure(
        distribution_figure,
        FIGURE_FOLDERS["factor_scores"]
        / "factor_score_distributions.html",
    )

    print_metric(
        "Factor Score Visualizations",
        (
            "customer_factor_score_map.html and "
            "factor_score_distributions.html"
        ),
    )


# =============================================================================
# PART 15: COMBINE LATENT DIMENSION SCORES
# =============================================================================

def create_combined_latent_dataset(
    pca_results: dict,
    factor_results: dict,
) -> pd.DataFrame:
    """Combine PCA scores and factor scores into one governed output."""

    print_section("STEP 12: CREATE COMBINED LATENT DIMENSION DATASET")

    print_purpose(
        "Create one customer-level analytical dataset containing both "
        "orthogonal PCA dimensions and interpretable rotated factor scores for "
        "perceptual mapping and customer-positioning analysis."
    )

    pca_scores = pca_results[
        "scores"
    ].copy()

    factor_scores = factor_results[
        "scores"
    ].copy()

    combined_df = pca_scores.merge(
        factor_scores,
        on="Customer_ID",
        how="inner",
        validate="one_to_one",
    )

    combined_df.to_csv(
        LATENT_DIMENSION_OUTPUT_PATH,
        index=False,
    )

    combined_df.to_csv(
        RESULT_FOLDERS["solution_comparison"]
        / "combined_customer_latent_dimensions.csv",
        index=False,
    )

    summary = pd.DataFrame(
        [
            {
                "Customers": len(
                    combined_df
                ),
                "PCA_Dimensions": len(
                    pca_results[
                        "score_columns"
                    ]
                ),
                "Factor_Dimensions": len(
                    factor_results[
                        "score_columns"
                    ]
                ),
                "Total_Latent_Dimensions": (
                    combined_df.shape[1] - 1
                ),
                "Missing_Values": int(
                    combined_df.isna().sum().sum()
                ),
                "Duplicate_Customers": int(
                    combined_df[
                        "Customer_ID"
                    ].duplicated().sum()
                ),
            }
        ]
    )

    summary.to_csv(
        RESULT_FOLDERS["solution_comparison"]
        / "combined_latent_dataset_summary.csv",
        index=False,
    )

    print_metric(
        "Customers in Combined Dataset",
        f"{len(combined_df):,}",
    )
    print_metric(
        "PCA Dimensions",
        (
            f"{len(pca_results['score_columns']):,}"
        ),
    )
    print_metric(
        "Factor Dimensions",
        (
            f"{len(factor_results['score_columns']):,}"
        ),
    )
    print_metric(
        "Combined Output",
        str(
            LATENT_DIMENSION_OUTPUT_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    )

    return combined_df


# =============================================================================
# PART 16: PCA AND FACTOR SOLUTION COMPARISON
# =============================================================================

def compare_dimension_solutions(
    pca_results: dict,
    pca_interpretation: dict,
    factor_results: dict,
    factor_interpretation: dict,
) -> dict:
    """Compare PCA and factor-analysis solutions using governed metrics."""

    print_section("STEP 13: COMPARE PCA AND FACTOR SOLUTIONS")

    print_purpose(
        "Compare dimensional compression, explained variance, interpretability, "
        "shared variance, residual error, and loading clarity to determine how "
        "each solution should be used."
    )

    pca_summary = pca_results[
        "summary"
    ]

    factor_summary = factor_results[
        "summary"
    ]

    factor_interpretation_summary = (
        factor_interpretation[
            "summary"
        ]
    )

    pca_primary_loading_count = int(
        pca_interpretation[
            "long_loadings"
        ][
            "Primary_Loading_Flag"
        ].sum()
    )

    factor_primary_loading_count = int(
        factor_interpretation[
            "long_loadings"
        ][
            "Primary_Loading_Flag"
        ].sum()
    )

    comparison_df = pd.DataFrame(
        [
            {
                "Method": "Principal Component Analysis",
                "Dimensions": (
                    pca_summary[
                        "selected_component_count"
                    ]
                ),
                "Variance_Explained_Pct": (
                    pca_summary[
                        "cumulative_explained_variance_pct"
                    ]
                ),
                "Average_Communality": np.nan,
                "Residual_Error": (
                    pca_summary[
                        "reconstruction_mean_squared_error"
                    ]
                ),
                "Primary_Loading_Count": (
                    pca_primary_loading_count
                ),
                "Cross_Loading_Rate_Pct": np.nan,
                "Primary_Use": (
                    "Compression and orthogonal perceptual mapping"
                ),
            },
            {
                "Method": "Exploratory Factor Analysis",
                "Dimensions": (
                    factor_summary[
                        "selected_factor_count"
                    ]
                ),
                "Variance_Explained_Pct": (
                    factor_summary[
                        "cumulative_common_variance_pct"
                    ]
                ),
                "Average_Communality": (
                    factor_summary[
                        "average_communality"
                    ]
                ),
                "Residual_Error": (
                    factor_summary[
                        "root_mean_square_residual"
                    ]
                ),
                "Primary_Loading_Count": (
                    factor_primary_loading_count
                ),
                "Cross_Loading_Rate_Pct": (
                    factor_interpretation_summary[
                        "cross_loading_rate_pct"
                    ]
                ),
                "Primary_Use": (
                    "Latent construct interpretation and positioning strategy"
                ),
            },
        ]
    )

    comparison_df.to_csv(
        RESULT_FOLDERS["solution_comparison"]
        / "pca_factor_solution_comparison.csv",
        index=False,
    )

    factor_quality_score = 100.0

    factor_quality_score -= min(
        factor_interpretation_summary[
            "cross_loading_rate_pct"
        ],
        30,
    )

    factor_quality_score -= min(
        factor_summary[
            "weak_communality_features"
        ]
        * 5,
        25,
    )

    factor_quality_score -= min(
        factor_summary[
            "root_mean_square_residual"
        ]
        * 100,
        25,
    )

    factor_quality_score = max(
        factor_quality_score,
        0.0,
    )

    pca_quality_score = min(
        pca_summary[
            "cumulative_explained_variance_pct"
        ],
        100,
    )

    recommendation = (
        "Use PCA scores as the primary coordinate system for customer "
        "perceptual mapping because the components are orthogonal. Use rotated "
        "factor scores to interpret the underlying strategic customer "
        "positioning constructs."
    )

    comparison_summary = {
        "pca_quality_score": (
            pca_quality_score
        ),
        "factor_quality_score": (
            factor_quality_score
        ),
        "recommended_mapping_solution": (
            "Principal Component Analysis"
        ),
        "recommended_interpretation_solution": (
            "Exploratory Factor Analysis"
        ),
        "executive_recommendation": (
            recommendation
        ),
    }

    save_json(
        comparison_summary,
        RESULT_FOLDERS["solution_comparison"]
        / "solution_comparison_summary.json",
    )

    dimension_figure = px.bar(
        comparison_df,
        x="Method",
        y="Dimensions",
        color="Method",
        text="Dimensions",
        title="Retained Dimensions by Analytical Method",
    )

    dimension_figure.update_traces(
        textposition="outside",
    )

    dimension_figure.update_layout(
        title_x=0.5,
        height=600,
        xaxis_title="Analytical Method",
        yaxis_title="Retained Dimensions",
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130
        ),
    )

    save_plotly_figure(
        dimension_figure,
        FIGURE_FOLDERS["solution_comparison"]
        / "retained_dimension_comparison.html",
    )

    quality_df = pd.DataFrame(
        [
            {
                "Method": (
                    "Principal Component Analysis"
                ),
                "Solution_Quality_Score": (
                    pca_quality_score
                ),
            },
            {
                "Method": (
                    "Exploratory Factor Analysis"
                ),
                "Solution_Quality_Score": (
                    factor_quality_score
                ),
            },
        ]
    )

    quality_figure = px.bar(
        quality_df,
        x="Method",
        y="Solution_Quality_Score",
        color="Method",
        text="Solution_Quality_Score",
        title="Governed Solution Quality Comparison",
    )

    quality_figure.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
    )

    quality_figure.update_layout(
        title_x=0.5,
        height=600,
        xaxis_title="Analytical Method",
        yaxis_title="Quality Score",
        yaxis_range=[
            0,
            105,
        ],
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130
        ),
    )

    save_plotly_figure(
        quality_figure,
        FIGURE_FOLDERS["solution_comparison"]
        / "solution_quality_comparison.html",
    )

    print_metric(
        "PCA Quality Score",
        f"{pca_quality_score:.2f}",
    )
    print_metric(
        "Factor Quality Score",
        f"{factor_quality_score:.2f}",
    )
    print_metric(
        "Mapping Solution",
        comparison_summary[
            "recommended_mapping_solution"
        ],
    )
    print_metric(
        "Interpretation Solution",
        comparison_summary[
            "recommended_interpretation_solution"
        ],
    )

    print_subsection("PCA and Factor Solution Comparison")

    display_dataframe(
        comparison_df,
        rows=len(comparison_df),
    )

    return {
        "comparison": comparison_df,
        "summary": comparison_summary,
    }


# =============================================================================
# PART 17: EXECUTIVE DASHBOARD
# =============================================================================

def create_executive_dashboard(
    dataset_df: pd.DataFrame,
    parallel_results: dict,
    pca_selection_results: dict,
    pca_results: dict,
    pca_interpretation: dict,
    factor_selection_results: dict,
    factor_results: dict,
    factor_interpretation: dict,
    comparison_results: dict,
) -> None:
    """Create a standalone PCA and factor-analysis executive dashboard."""

    print_section("STEP 14: CREATE PCA AND FACTOR ANALYSIS DASHBOARD")

    print_purpose(
        "Combine dimension selection, explained variance, component loadings, "
        "factor structure, communalities, cross-loading diagnostics, customer "
        "scores, and analytical recommendations into one executive dashboard."
    )

    pca_summary = pca_results[
        "summary"
    ]

    factor_summary = factor_results[
        "summary"
    ]

    comparison_summary = comparison_results[
        "summary"
    ]

    pca_profiles = pca_interpretation[
        "profiles"
    ]

    factor_profiles = factor_interpretation[
        "profiles"
    ]

    top_pca_loadings = pca_interpretation[
        "top_loadings"
    ][
        [
            "Component",
            "Feature",
            "Loading",
            "Loading_Strength",
        ]
    ]

    top_factor_loadings = (
        factor_interpretation[
            "top_loadings"
        ][
            [
                "Factor",
                "Feature",
                "Loading",
                "Loading_Strength",
                "Cross_Loading_Flag",
            ]
        ]
    )

    lowest_communalities = (
        factor_results[
            "communalities"
        ][
            [
                "Feature",
                "Communality",
                "Uniqueness",
                "Communality_Status",
            ]
        ]
        .head(12)
    )

    cross_loading_features = (
        factor_interpretation[
            "cross_loadings"
        ][
            [
                "Feature",
                "Primary_Factor",
                "Primary_Loading",
                "Secondary_Absolute_Loading",
                "Loading_Gap",
                "Cross_Loading_Flag",
            ]
        ]
        .sort_values(
            [
                "Cross_Loading_Flag",
                "Loading_Gap",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .head(15)
    )

    pca_selection_table = (
        pca_selection_results[
            "criteria_table"
        ]
    )

    factor_selection_table = (
        factor_selection_results[
            "selection_table"
        ]
    )

    comparison_table = (
        comparison_results[
            "comparison"
        ]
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

    <title>{PROJECT_NAME} - PCA and Factor Analysis</title>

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
            padding: 58px 7%;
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
            font-size: 39px;
        }}

        .hero p {{
            margin: 0;
            max-width: 1050px;
            font-size: 18px;
            opacity: 0.93;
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

        .recommendation-box {{
            border-left: 5px solid #2c8b57;
            background: #ecf8f0;
            padding: 20px 24px;
            border-radius: 8px;
        }}

        .warning-box {{
            border-left: 5px solid #d4932b;
            background: #fff8e7;
            padding: 18px 22px;
            border-radius: 8px;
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
            overflow-y: auto;
            max-height: 620px;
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
            Enterprise principal component analysis and exploratory factor
            analysis of customer behavior, value, loyalty, engagement,
            price sensitivity, satisfaction, sustainability, innovation,
            profitability, and retention-risk positioning dimensions.
        </p>
    </div>

    <div class="container">

        <div class="section">
            <h2>Executive KPI Overview</h2>

            <div class="kpi-grid">

                <div class="kpi-card">
                    <div class="kpi-label">
                        Customers Evaluated
                    </div>

                    <div class="kpi-value">
                        {len(dataset_df):,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Input Features
                    </div>

                    <div class="kpi-value">
                        {dataset_df.shape[1] - 1:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        PCA Components
                    </div>

                    <div class="kpi-value">
                        {pca_summary['selected_component_count']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        PCA Explained Variance
                    </div>

                    <div class="kpi-value">
                        {pca_summary['cumulative_explained_variance_pct']:.1f}%
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Latent Factors
                    </div>

                    <div class="kpi-value">
                        {factor_summary['selected_factor_count']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Factor Common Variance
                    </div>

                    <div class="kpi-value">
                        {factor_summary['cumulative_common_variance_pct']:.1f}%
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Average Communality
                    </div>

                    <div class="kpi-value">
                        {factor_summary['average_communality']:.3f}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Factor RMS Residual
                    </div>

                    <div class="kpi-value">
                        {factor_summary['root_mean_square_residual']:.3f}
                    </div>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>Analytical Recommendation</h2>

            <div class="recommendation-box">
                <p>
                    <strong>
                        Mapping solution:
                    </strong>
                    {comparison_summary['recommended_mapping_solution']}
                </p>

                <p>
                    <strong>
                        Interpretation solution:
                    </strong>
                    {comparison_summary['recommended_interpretation_solution']}
                </p>

                <p>
                    {comparison_summary['executive_recommendation']}
                </p>
            </div>
        </div>

        <div class="section">
            <h2>Dimension Selection</h2>

            <div class="two-column">

                <div>
                    <h3>PCA Component Selection</h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            pca_selection_table,
                            max_rows=10,
                        )}
                    </div>
                </div>

                <div>
                    <h3>Factor Count Selection</h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            factor_selection_table,
                            max_rows=10,
                        )}
                    </div>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>PCA Component Profiles</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    pca_profiles,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Strongest PCA Loadings</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    top_pca_loadings,
                    max_rows=30,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Latent Factor Profiles</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    factor_profiles,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Strongest Rotated Factor Loadings</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    top_factor_loadings,
                    max_rows=30,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Communality Diagnostics</h2>

            <div class="warning-box">
                <p>
                    Features with communalities below
                    {COMMUNALITY_THRESHOLD:.2f} are weakly represented by
                    the retained factor solution. Features with high
                    uniqueness may require additional latent dimensions or
                    separate strategic interpretation.
                </p>
            </div>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    lowest_communalities,
                    max_rows=15,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Cross-Loading Diagnostics</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    cross_loading_features,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>PCA and Factor Solution Comparison</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    comparison_table,
                    max_rows=10,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Governed Output Files</h2>

            <div class="insight-box">

                <p>
                    <strong>PCA customer scores:</strong><br>
                    data/processed/customer_positioning_pca_scores.csv
                </p>

                <p>
                    <strong>Factor customer scores:</strong><br>
                    data/processed/customer_positioning_factor_scores.csv
                </p>

                <p>
                    <strong>Combined latent dimensions:</strong><br>
                    data/processed/customer_positioning_latent_dimensions.csv
                </p>

                <p>
                    These files provide the governed inputs for perceptual
                    mapping and customer-positioning analysis.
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

    EXECUTIVE_DASHBOARD_PATH.write_text(
        dashboard_html,
        encoding="utf-8",
    )

    print_metric(
        "Executive Dashboard",
        str(
            EXECUTIVE_DASHBOARD_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    )


# =============================================================================
# PART 18: EXECUTIVE CONSOLE SUMMARY
# =============================================================================

def print_executive_summary(
    pca_ready_df: pd.DataFrame,
    parallel_results: dict,
    pca_results: dict,
    factor_results: dict,
    factor_interpretation: dict,
    comparison_results: dict,
) -> None:
    """Print the final PCA and factor-analysis executive assessment."""

    print_section("EXECUTIVE PCA AND FACTOR ANALYSIS SUMMARY")

    pca_summary = pca_results[
        "summary"
    ]

    factor_summary = factor_results[
        "summary"
    ]

    interpretation_summary = (
        factor_interpretation[
            "summary"
        ]
    )

    comparison_summary = (
        comparison_results[
            "summary"
        ]
    )

    print_metric(
        "Customers Evaluated",
        f"{len(pca_ready_df):,}",
    )
    print_metric(
        "Input Positioning Features",
        f"{pca_ready_df.shape[1] - 1:,}",
    )
    print_metric(
        "Parallel Analysis Dimensions",
        (
            parallel_results[
                "retained_by_95th"
            ]
        ),
    )
    print_metric(
        "Selected PCA Components",
        (
            pca_summary[
                "selected_component_count"
            ]
        ),
    )
    print_metric(
        "PCA Cumulative Variance",
        (
            f"{pca_summary['cumulative_explained_variance_pct']:.2f}%"
        ),
    )
    print_metric(
        "PCA Reconstruction MSE",
        (
            f"{pca_summary['reconstruction_mean_squared_error']:.6f}"
        ),
    )
    print_metric(
        "Selected Latent Factors",
        (
            factor_summary[
                "selected_factor_count"
            ]
        ),
    )
    print_metric(
        "Factor Common Variance",
        (
            f"{factor_summary['cumulative_common_variance_pct']:.2f}%"
        ),
    )
    print_metric(
        "Average Feature Communality",
        (
            f"{factor_summary['average_communality']:.4f}"
        ),
    )
    print_metric(
        "Weak Communality Features",
        (
            f"{factor_summary['weak_communality_features']:,}"
        ),
    )
    print_metric(
        "Factor RMS Residual",
        (
            f"{factor_summary['root_mean_square_residual']:.4f}"
        ),
    )
    print_metric(
        "Cross-Loading Rate",
        (
            f"{interpretation_summary['cross_loading_rate_pct']:.2f}%"
        ),
    )
    print_metric(
        "Recommended Mapping Solution",
        (
            comparison_summary[
                "recommended_mapping_solution"
            ]
        ),
    )
    print_metric(
        "Recommended Interpretation Solution",
        (
            comparison_summary[
                "recommended_interpretation_solution"
            ]
        ),
    )
    print_metric(
        "Executive Recommendation",
        (
            comparison_summary[
                "executive_recommendation"
            ]
        ),
    )


# =============================================================================
# PART 19: RUNTIME SUMMARY
# =============================================================================

def save_runtime_summary(
    runtime_summary: dict[str, float],
    total_runtime_seconds: float,
) -> pd.DataFrame:
    """Save section-level and total runtime statistics."""

    runtime_records = []

    for step_name, elapsed_seconds in (
        runtime_summary.items()
    ):
        runtime_records.append(
            {
                "Step": step_name,
                "Runtime_Seconds": (
                    elapsed_seconds
                ),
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
            "Runtime_Seconds": (
                total_runtime_seconds
            ),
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
        / "src03_runtime.csv",
        index=False,
    )

    return runtime_df


# =============================================================================
# PART 20: MAIN EXECUTION WORKFLOW
# =============================================================================

def main() -> None:
    """
    Execute the complete PCA and factor-analysis workflow.

    Execution order:
        1. Load PCA-ready positioning features
        2. Standardize the analytical matrix
        3. Perform parallel analysis
        4. Determine the PCA component count
        5. Fit the final PCA model
        6. Interpret PCA loadings
        7. Visualize PCA customer scores
        8. Determine the exploratory factor count
        9. Fit the exploratory factor model
        10. Interpret rotated factor loadings
        11. Visualize customer factor scores
        12. Create combined latent-dimension data
        13. Compare PCA and factor solutions
        14. Create the executive dashboard
        15. Save runtime results
    """

    script_start_time = perf_counter()

    runtime_summary: dict[
        str,
        float,
    ] = {}

    print_section(
        f"{PROJECT_NAME.upper()} - PCA AND FACTOR ANALYSIS"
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
    print_metric(
        "Parallel Analysis Iterations",
        PARALLEL_ANALYSIS_ITERATIONS,
    )
    print_metric(
        "Factor Extraction Method",
        FACTOR_EXTRACTION_METHOD,
    )
    print_metric(
        "Factor Rotation",
        FACTOR_ROTATION,
    )

    try:
        create_project_folders()

        (
            pca_ready_df,
            numeric_df,
        ) = run_timed_step(
            "01_load_pca_ready_data",
            runtime_summary,
            load_pca_ready_data,
        )

        matrix_results = run_timed_step(
            "02_prepare_analysis_matrix",
            runtime_summary,
            prepare_analysis_matrix,
            pca_ready_df,
            numeric_df,
        )

        standardized_df = matrix_results[
            "standardized_df"
        ]

        parallel_results = run_timed_step(
            "03_parallel_analysis",
            runtime_summary,
            perform_parallel_analysis,
            standardized_df,
        )

        pca_selection_results = (
            run_timed_step(
                "04_pca_component_selection",
                runtime_summary,
                determine_pca_component_count,
                standardized_df,
                parallel_results,
            )
        )

        pca_results = run_timed_step(
            "05_fit_pca_model",
            runtime_summary,
            fit_final_pca_model,
            pca_ready_df,
            standardized_df,
            pca_selection_results,
        )

        pca_interpretation = (
            run_timed_step(
                "06_interpret_pca_loadings",
                runtime_summary,
                interpret_pca_loadings,
                pca_results,
            )
        )

        run_timed_step(
            "07_visualize_pca_scores",
            runtime_summary,
            visualize_pca_scores,
            pca_results,
        )

        factor_selection_results = (
            run_timed_step(
                "08_factor_count_selection",
                runtime_summary,
                determine_factor_count,
                standardized_df,
                parallel_results,
                pca_selection_results,
            )
        )

        factor_results = run_timed_step(
            "09_fit_factor_model",
            runtime_summary,
            fit_factor_model,
            pca_ready_df,
            standardized_df,
            factor_selection_results,
        )

        factor_interpretation = (
            run_timed_step(
                "10_interpret_factor_loadings",
                runtime_summary,
                interpret_factor_loadings,
                factor_results,
            )
        )

        run_timed_step(
            "11_visualize_factor_scores",
            runtime_summary,
            visualize_factor_scores,
            factor_results,
        )

        run_timed_step(
            "12_create_combined_latent_dataset",
            runtime_summary,
            create_combined_latent_dataset,
            pca_results,
            factor_results,
        )

        comparison_results = run_timed_step(
            "13_compare_solutions",
            runtime_summary,
            compare_dimension_solutions,
            pca_results,
            pca_interpretation,
            factor_results,
            factor_interpretation,
        )

        run_timed_step(
            "14_create_executive_dashboard",
            runtime_summary,
            create_executive_dashboard,
            pca_ready_df,
            parallel_results,
            pca_selection_results,
            pca_results,
            pca_interpretation,
            factor_selection_results,
            factor_results,
            factor_interpretation,
            comparison_results,
        )

        print_executive_summary(
            pca_ready_df=pca_ready_df,
            parallel_results=parallel_results,
            pca_results=pca_results,
            factor_results=factor_results,
            factor_interpretation=(
                factor_interpretation
            ),
            comparison_results=(
                comparison_results
            ),
        )

        total_runtime_seconds = (
            perf_counter()
            - script_start_time
        )

        runtime_df = save_runtime_summary(
            runtime_summary=runtime_summary,
            total_runtime_seconds=(
                total_runtime_seconds
            ),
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
            "PCA Scores",
            str(
                PCA_SCORES_OUTPUT_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
        )
        print_metric(
            "Factor Scores",
            str(
                FACTOR_SCORES_OUTPUT_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
        )
        print_metric(
            "Combined Latent Dimensions",
            str(
                LATENT_DIMENSION_OUTPUT_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
        )
        print_metric(
            "Executive Dashboard",
            str(
                EXECUTIVE_DASHBOARD_PATH.relative_to(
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
            "python src/04_perceptual_mapping.py"
        )

    except Exception as error:
        total_runtime_seconds = (
            perf_counter()
            - script_start_time
        )

        if runtime_summary:
            save_runtime_summary(
                runtime_summary=runtime_summary,
                total_runtime_seconds=(
                    total_runtime_seconds
                ),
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
# PART 21: SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()