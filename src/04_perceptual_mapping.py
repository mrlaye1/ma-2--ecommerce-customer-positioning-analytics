"""
Project: Ecommerce Customer Positioning Analytics
File: 04_perceptual_mapping.py
Purpose:
Create enterprise customer perceptual maps using PCA and factor-analysis scores,
interpret customer positions across latent dimensions, identify strategic
quadrants and positioning zones, overlay business performance indicators, and
produce interactive executive-ready visualizations and customer-level outputs.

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

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# =============================================================================
# PART 2: PROJECT CONFIGURATION
# =============================================================================

PROJECT_NAME = "Ecommerce Customer Positioning Analytics"
SCRIPT_NAME = "04_perceptual_mapping.py"
AUTHOR = "Abdoulaye Diop"

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

PCA_SCORES_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_pca_scores.csv"
)

FACTOR_SCORES_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_factor_scores.csv"
)

LATENT_DIMENSIONS_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_latent_dimensions.csv"
)

MODELING_DATA_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_modeling_dataset.csv"
)

PCA_LOADINGS_PATH = (
    RESULTS_DIR
    / "src03_04_pca_loadings"
    / "pca_component_loadings.csv"
)

PCA_PROFILES_PATH = (
    RESULTS_DIR
    / "src03_04_pca_loadings"
    / "pca_component_profiles.csv"
)

FACTOR_LOADINGS_PATH = (
    RESULTS_DIR
    / "src03_08_factor_loadings"
    / "factor_loading_matrix.csv"
)

FACTOR_PROFILES_PATH = (
    RESULTS_DIR
    / "src03_08_factor_loadings"
    / "factor_profiles.csv"
)

CUSTOMER_POSITIONING_OUTPUT_PATH = (
    PROCESSED_DATA_DIR
    / "customer_perceptual_positioning_output.csv"
)

RESULT_FOLDERS = {
    "data_integration": (
        RESULTS_DIR
        / "src04_01_data_integration"
    ),
    "dimension_selection": (
        RESULTS_DIR
        / "src04_02_dimension_selection"
    ),
    "pca_mapping": (
        RESULTS_DIR
        / "src04_03_pca_perceptual_mapping"
    ),
    "factor_mapping": (
        RESULTS_DIR
        / "src04_04_factor_perceptual_mapping"
    ),
    "quadrant_analysis": (
        RESULTS_DIR
        / "src04_05_quadrant_analysis"
    ),
    "positioning_zones": (
        RESULTS_DIR
        / "src04_06_positioning_zones"
    ),
    "business_overlay": (
        RESULTS_DIR
        / "src04_07_business_overlay"
    ),
    "competitive_space": (
        RESULTS_DIR
        / "src04_08_competitive_space"
    ),
    "customer_profiles": (
        RESULTS_DIR
        / "src04_09_customer_profiles"
    ),
    "executive_summary": (
        RESULTS_DIR
        / "src04_10_executive_summary"
    ),
    "runtime": (
        RESULTS_DIR
        / "src04_11_runtime"
    ),
}

FIGURE_FOLDERS = {
    "dimension_selection": (
        FIGURES_DIR
        / "src04_01_dimension_selection"
    ),
    "pca_mapping": (
        FIGURES_DIR
        / "src04_02_pca_perceptual_mapping"
    ),
    "factor_mapping": (
        FIGURES_DIR
        / "src04_03_factor_perceptual_mapping"
    ),
    "quadrant_analysis": (
        FIGURES_DIR
        / "src04_04_quadrant_analysis"
    ),
    "positioning_zones": (
        FIGURES_DIR
        / "src04_05_positioning_zones"
    ),
    "business_overlay": (
        FIGURES_DIR
        / "src04_06_business_overlay"
    ),
    "competitive_space": (
        FIGURES_DIR
        / "src04_07_competitive_space"
    ),
    "customer_profiles": (
        FIGURES_DIR
        / "src04_08_customer_profiles"
    ),
    "executive_summary": (
        FIGURES_DIR
        / "src04_09_executive_summary"
    ),
}

EXECUTIVE_DASHBOARD_PATH = (
    FIGURE_FOLDERS["executive_summary"]
    / "perceptual_mapping_dashboard.html"
)

MAX_MAP_POINTS = 8_000

POSITIONING_ZONE_MIN_K = 3
POSITIONING_ZONE_MAX_K = 8

PRIMARY_LOADING_THRESHOLD = 0.40

HIGH_SCORE_THRESHOLD = 0.75
LOW_SCORE_THRESHOLD = -0.75

EXTREME_SCORE_THRESHOLD = 2.0

DEFAULT_BUBBLE_SIZE = 10
MAX_BUBBLE_SIZE = 42

BUSINESS_METRIC_CANDIDATES = {
    "Revenue": [
        "Total_Revenue_USD",
        "Revenue_USD",
        "Customer_Revenue_USD",
        "Lifetime_Revenue_USD",
        "Total_Spend_USD",
        "Monetary_Value",
        "Customer_Lifetime_Value",
        "CLV",
    ],
    "Profit": [
        "Customer_Profit_USD",
        "Total_Profit_USD",
        "Profit_USD",
        "Campaign_Profit_USD",
        "Gross_Profit_USD",
        "Net_Profit_USD",
        "Profitability",
        "Profitability_Score",
    ],
    "Orders": [
        "Total_Orders",
        "Order_Count",
        "Purchase_Frequency",
        "Frequency",
    ],
    "Satisfaction": [
        "Average_Rating",
        "Satisfaction_Score",
        "Customer_Satisfaction",
        "Review_Rating",
        "Advocacy_Score",
    ],
    "Retention Risk": [
        "Retention_Risk",
        "Retention_Risk_Score",
        "Churn_Risk",
        "Churn_Probability",
        "At_Risk_Score",
    ],
    "Engagement": [
        "Digital_Engagement",
        "Digital_Engagement_Score",
        "Engagement_Score",
        "Average_Session_Duration",
        "Website_Engagement_Score",
    ],
}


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


def print_metric(
    label: str,
    value,
) -> None:
    """Print an aligned console metric."""

    print(
        f"{label:<58}: {value}"
    )


def print_purpose(purpose: str) -> None:
    """Print the purpose of an analytical step."""

    print("\nPurpose:")
    print(purpose)


def create_project_folders() -> None:
    """Create all required output directories."""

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
    """Run a function and record its elapsed runtime."""

    start_time = perf_counter()

    result = function(
        *args,
        **kwargs,
    )

    elapsed_seconds = (
        perf_counter()
        - start_time
    )

    runtime_summary[
        step_name
    ] = elapsed_seconds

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


def save_plotly_figure(
    figure: go.Figure,
    output_path: Path,
) -> None:
    """Save a responsive standalone Plotly HTML figure."""

    figure.write_html(
        output_path,
        include_plotlyjs="cdn",
        full_html=True,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": False,
            "modeBarButtonsToRemove": [
                "lasso2d",
                "select2d",
            ],
        },
        default_width="100%",
        default_height="100%",
    )


def clean_feature_name(
    feature_name: str,
) -> str:
    """Convert technical feature names into readable labels."""

    return (
        str(feature_name)
        .replace("_", " ")
        .replace("Pct", "%")
        .replace("Avg", "Average")
        .replace("USD", "USD")
        .strip()
    )


def safe_numeric_series(
    series: pd.Series,
) -> pd.Series:
    """Convert a series to finite numeric values."""

    output = pd.to_numeric(
        series,
        errors="coerce",
    )

    output = output.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    median_value = output.median()

    if pd.isna(median_value):
        median_value = 0.0

    return output.fillna(
        median_value
    )


def safe_numeric_dataframe(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Convert all columns to finite numeric values."""

    output = dataframe.copy()

    for column in output.columns:
        output[column] = safe_numeric_series(
            output[column]
        )

    return output


def round_numeric_columns(
    dataframe: pd.DataFrame,
    decimals: int = 4,
) -> pd.DataFrame:
    """Round only numerical columns."""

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

    if dataframe is None or dataframe.empty:
        print("No records available.")
        return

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
        60,
    ):
        print(
            preview.to_string(
                index=False
            )
        )


def dataframe_to_html_table(
    dataframe: pd.DataFrame,
    max_rows: int = 20,
) -> str:
    """Convert a dataframe to an HTML table."""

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


def find_first_existing_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """Return the first candidate column found in a dataframe."""

    for candidate in candidates:
        if candidate in dataframe.columns:
            return candidate

    return None


def sample_for_visualization(
    dataframe: pd.DataFrame,
    maximum_rows: int = MAX_MAP_POINTS,
) -> pd.DataFrame:
    """Return a deterministic visualization sample."""

    if len(dataframe) <= maximum_rows:
        return dataframe.copy()

    return dataframe.sample(
        n=maximum_rows,
        random_state=RANDOM_STATE,
    )


def get_dimension_columns(
    dataframe: pd.DataFrame,
    prefix: str,
) -> list[str]:
    """Return ordered dimension columns matching a prefix."""

    matching_columns = [
        column
        for column in dataframe.columns
        if column.startswith(prefix)
    ]

    def dimension_number(
        column_name: str,
    ) -> int:
        try:
            return int(
                column_name.split("_")[-1]
            )
        except ValueError:
            return 999

    return sorted(
        matching_columns,
        key=dimension_number,
    )


def calculate_percentile_rank(
    series: pd.Series,
) -> pd.Series:
    """Calculate percentile ranks from zero to one."""

    return series.rank(
        method="average",
        pct=True,
    )


def classify_score_level(
    series: pd.Series,
) -> pd.Series:
    """Classify standardized scores into low, moderate, and high levels."""

    return pd.Series(
        np.select(
            [
                series >= HIGH_SCORE_THRESHOLD,
                series <= LOW_SCORE_THRESHOLD,
            ],
            [
                "High",
                "Low",
            ],
            default="Moderate",
        ),
        index=series.index,
    )


# =============================================================================
# PART 4: LOAD AND INTEGRATE ANALYTICAL DATA
# =============================================================================

def load_and_integrate_data() -> dict:
    """
    Load PCA scores, factor scores, latent dimensions, modeling data,
    component loadings, and factor loadings.
    """

    print_section("STEP 1: LOAD AND INTEGRATE ANALYTICAL DATA")

    print_purpose(
        "Combine customer latent-dimension scores with customer attributes, "
        "business performance indicators, and loading metadata required for "
        "enterprise perceptual mapping."
    )

    required_paths = {
        "PCA scores": PCA_SCORES_PATH,
        "Factor scores": FACTOR_SCORES_PATH,
        "Latent dimensions": LATENT_DIMENSIONS_PATH,
    }

    missing_paths = [
        f"{label}: {path}"
        for label, path in required_paths.items()
        if not path.exists()
    ]

    if missing_paths:
        raise FileNotFoundError(
            "Required analytical files are missing:\n\n"
            + "\n".join(missing_paths)
            + "\n\nRun the following script first:\n"
            + "python src/03_pca_factor_analysis.py"
        )

    pca_scores_df = pd.read_csv(
        PCA_SCORES_PATH,
        low_memory=False,
    )

    factor_scores_df = pd.read_csv(
        FACTOR_SCORES_PATH,
        low_memory=False,
    )

    latent_df = pd.read_csv(
        LATENT_DIMENSIONS_PATH,
        low_memory=False,
    )

    if MODELING_DATA_PATH.exists():
        modeling_df = pd.read_csv(
            MODELING_DATA_PATH,
            low_memory=False,
        )
    else:
        modeling_df = pd.DataFrame(
            {
                "Customer_ID": (
                    latent_df[
                        "Customer_ID"
                    ]
                )
            }
        )

    for dataframe_name, dataframe in {
        "PCA scores": pca_scores_df,
        "Factor scores": factor_scores_df,
        "Latent dimensions": latent_df,
        "Modeling data": modeling_df,
    }.items():
        if "Customer_ID" not in dataframe.columns:
            raise ValueError(
                f"Customer_ID is missing from {dataframe_name}."
            )

    integrated_df = latent_df.merge(
        modeling_df,
        on="Customer_ID",
        how="left",
        validate="one_to_one",
        suffixes=(
            "",
            "_Modeling",
        ),
    )

    duplicated_columns = [
        column
        for column in integrated_df.columns
        if column.endswith(
            "_Modeling"
        )
    ]

    integrated_df = integrated_df.drop(
        columns=duplicated_columns,
        errors="ignore",
    )

    pca_columns = get_dimension_columns(
        integrated_df,
        "PC_",
    )

    factor_columns = get_dimension_columns(
        integrated_df,
        "Factor_",
    )

    if len(pca_columns) < 2:
        raise ValueError(
            "At least 2 PCA score columns are required for perceptual mapping."
        )

    if len(factor_columns) < 2:
        raise ValueError(
            "At least 2 factor score columns are required for perceptual mapping."
        )

    for column in [
        *pca_columns,
        *factor_columns,
    ]:
        integrated_df[column] = (
            safe_numeric_series(
                integrated_df[column]
            )
        )

    if PCA_LOADINGS_PATH.exists():
        pca_loadings_df = pd.read_csv(
            PCA_LOADINGS_PATH,
            low_memory=False,
        )
    else:
        pca_loadings_df = pd.DataFrame()

    if PCA_PROFILES_PATH.exists():
        pca_profiles_df = pd.read_csv(
            PCA_PROFILES_PATH,
            low_memory=False,
        )
    else:
        pca_profiles_df = pd.DataFrame()

    if FACTOR_LOADINGS_PATH.exists():
        factor_loadings_df = pd.read_csv(
            FACTOR_LOADINGS_PATH,
            low_memory=False,
        )
    else:
        factor_loadings_df = pd.DataFrame()

    if FACTOR_PROFILES_PATH.exists():
        factor_profiles_df = pd.read_csv(
            FACTOR_PROFILES_PATH,
            low_memory=False,
        )
    else:
        factor_profiles_df = pd.DataFrame()

    integration_summary = {
        "customers_integrated": int(
            len(integrated_df)
        ),
        "pca_dimensions": int(
            len(pca_columns)
        ),
        "factor_dimensions": int(
            len(factor_columns)
        ),
        "integrated_columns": int(
            integrated_df.shape[1]
        ),
        "missing_customer_ids": int(
            integrated_df[
                "Customer_ID"
            ].isna().sum()
        ),
        "duplicate_customers": int(
            integrated_df[
                "Customer_ID"
            ].duplicated().sum()
        ),
        "modeling_attributes_available": int(
            max(
                integrated_df.shape[1]
                - len(pca_columns)
                - len(factor_columns)
                - 1,
                0,
            )
        ),
    }

    integrated_df.to_csv(
        RESULT_FOLDERS[
            "data_integration"
        ]
        / "integrated_perceptual_mapping_dataset.csv",
        index=False,
    )

    save_json(
        integration_summary,
        RESULT_FOLDERS[
            "data_integration"
        ]
        / "data_integration_summary.json",
    )

    print_metric(
        "Customers Integrated",
        f"{len(integrated_df):,}",
    )
    print_metric(
        "PCA Dimensions",
        f"{len(pca_columns):,}",
    )
    print_metric(
        "Factor Dimensions",
        f"{len(factor_columns):,}",
    )
    print_metric(
        "Integrated Columns",
        f"{integrated_df.shape[1]:,}",
    )
    print_metric(
        "Modeling Attributes",
        (
            f"{integration_summary['modeling_attributes_available']:,}"
        ),
    )

    return {
        "integrated_df": integrated_df,
        "pca_scores_df": pca_scores_df,
        "factor_scores_df": factor_scores_df,
        "pca_columns": pca_columns,
        "factor_columns": factor_columns,
        "pca_loadings": pca_loadings_df,
        "pca_profiles": pca_profiles_df,
        "factor_loadings": factor_loadings_df,
        "factor_profiles": factor_profiles_df,
        "summary": integration_summary,
    }


# =============================================================================
# PART 5: SELECT PRIMARY PERCEPTUAL MAP DIMENSIONS
# =============================================================================

def choose_primary_dimensions(
    integration_results: dict,
) -> dict:
    """
    Select the first 2 PCA dimensions and first 2 factor dimensions as the
    governed perceptual map coordinates.
    """

    print_section("STEP 2: SELECT PRIMARY PERCEPTUAL MAP DIMENSIONS")

    print_purpose(
        "Select the governed horizontal and vertical dimensions used for the "
        "primary customer perceptual maps while retaining all additional latent "
        "dimensions in the analytical output."
    )

    pca_columns = integration_results[
        "pca_columns"
    ]

    factor_columns = integration_results[
        "factor_columns"
    ]

    pca_x = pca_columns[0]
    pca_y = pca_columns[1]

    factor_x = factor_columns[0]
    factor_y = factor_columns[1]

    pca_profiles_df = integration_results[
        "pca_profiles"
    ]

    factor_profiles_df = integration_results[
        "factor_profiles"
    ]

    def retrieve_dimension_label(
        profile_df: pd.DataFrame,
        dimension_column: str,
        dimension_name: str,
    ) -> str:
        if profile_df.empty:
            return dimension_name

        identifier_candidates = [
            "Component",
            "Factor",
            "Dimension",
        ]

        identifier_column = find_first_existing_column(
            profile_df,
            identifier_candidates,
        )

        if identifier_column is None:
            return dimension_name

        label_column = find_first_existing_column(
            profile_df,
            [
                "Suggested_Label",
                "Dimension_Label",
                "Label",
            ],
        )

        if label_column is None:
            return dimension_name

        matching_rows = profile_df[
            profile_df[
                identifier_column
            ] == dimension_column
        ]

        if matching_rows.empty:
            return dimension_name

        label_value = matching_rows[
            label_column
        ].iloc[0]

        if pd.isna(label_value):
            return dimension_name

        return str(
            label_value
        )

    dimension_selection_df = pd.DataFrame(
        [
            {
                "Mapping_Method": "PCA",
                "Axis": "Horizontal",
                "Dimension": pca_x,
                "Interpretive_Label": (
                    retrieve_dimension_label(
                        pca_profiles_df,
                        pca_x,
                        pca_x,
                    )
                ),
            },
            {
                "Mapping_Method": "PCA",
                "Axis": "Vertical",
                "Dimension": pca_y,
                "Interpretive_Label": (
                    retrieve_dimension_label(
                        pca_profiles_df,
                        pca_y,
                        pca_y,
                    )
                ),
            },
            {
                "Mapping_Method": "Factor Analysis",
                "Axis": "Horizontal",
                "Dimension": factor_x,
                "Interpretive_Label": (
                    retrieve_dimension_label(
                        factor_profiles_df,
                        factor_x,
                        factor_x,
                    )
                ),
            },
            {
                "Mapping_Method": "Factor Analysis",
                "Axis": "Vertical",
                "Dimension": factor_y,
                "Interpretive_Label": (
                    retrieve_dimension_label(
                        factor_profiles_df,
                        factor_y,
                        factor_y,
                    )
                ),
            },
        ]
    )

    dimension_selection_df.to_csv(
        RESULT_FOLDERS[
            "dimension_selection"
        ]
        / "primary_perceptual_map_dimensions.csv",
        index=False,
    )

    selection_summary = {
        "pca_horizontal_dimension": pca_x,
        "pca_vertical_dimension": pca_y,
        "factor_horizontal_dimension": factor_x,
        "factor_vertical_dimension": factor_y,
    }

    save_json(
        selection_summary,
        RESULT_FOLDERS[
            "dimension_selection"
        ]
        / "dimension_selection_summary.json",
    )

    figure = px.bar(
        dimension_selection_df,
        x="Mapping_Method",
        y=[
            1,
            1,
            1,
            1,
        ],
        color="Axis",
        hover_data=[
            "Dimension",
            "Interpretive_Label",
        ],
        title="Primary Perceptual Map Dimension Selection",
    )

    figure.update_layout(
        title_x=0.5,
        height=620,
        xaxis_title="Analytical Method",
        yaxis_title="Selected Axis",
        showlegend=True,
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
        ),
    )

    save_plotly_figure(
        figure,
        FIGURE_FOLDERS[
            "dimension_selection"
        ]
        / "primary_dimension_selection.html",
    )

    print_metric(
        "PCA Horizontal Dimension",
        pca_x,
    )
    print_metric(
        "PCA Vertical Dimension",
        pca_y,
    )
    print_metric(
        "Factor Horizontal Dimension",
        factor_x,
    )
    print_metric(
        "Factor Vertical Dimension",
        factor_y,
    )

    print_subsection(
        "Primary Mapping Dimensions"
    )

    display_dataframe(
        dimension_selection_df,
        rows=len(
            dimension_selection_df
        ),
    )

    return {
        "selection_table": (
            dimension_selection_df
        ),
        "summary": selection_summary,
        "pca_x": pca_x,
        "pca_y": pca_y,
        "factor_x": factor_x,
        "factor_y": factor_y,
    }


# =============================================================================
# PART 6: CREATE PCA PERCEPTUAL MAP
# =============================================================================

def create_pca_perceptual_map(
    integration_results: dict,
    dimension_results: dict,
) -> dict:
    """Create the primary PCA customer perceptual map and PCA biplot."""

    print_section("STEP 3: CREATE PCA PERCEPTUAL MAP")

    print_purpose(
        "Map customers across the first 2 orthogonal PCA dimensions and display "
        "the observed positioning variables that most strongly influence each "
        "direction."
    )

    integrated_df = integration_results[
        "integrated_df"
    ]

    pca_x = dimension_results[
        "pca_x"
    ]

    pca_y = dimension_results[
        "pca_y"
    ]

    map_df = sample_for_visualization(
        integrated_df[
            [
                "Customer_ID",
                pca_x,
                pca_y,
            ]
        ]
    )

    pca_map_figure = go.Figure()

    pca_map_figure.add_trace(
        go.Scatter(
            x=map_df[pca_x],
            y=map_df[pca_y],
            mode="markers",
            name="Customers",
            text=map_df[
                "Customer_ID"
            ].astype(str),
            hovertemplate=(
                "Customer: %{text}<br>"
                f"{pca_x}: %{{x:.3f}}<br>"
                f"{pca_y}: %{{y:.3f}}"
                "<extra></extra>"
            ),
            marker=dict(
                size=6,
                opacity=0.55,
                color="#4F6BED",
                line=dict(
                    width=0,
                ),
            ),
            showlegend=False,
        )
    )

    pca_map_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    pca_map_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    pca_map_figure.update_traces(
        marker=dict(
            size=7,
        )
    )

    pca_map_figure.update_layout(
        title=dict(
            text="Customer PCA Perceptual Map",
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        height=650,
        xaxis_title=pca_x,
        yaxis_title=pca_y,
        margin=dict(
            l=70,
            r=40,
            t=80,
            b=80,
        ),
        showlegend=False,
    )

    pca_map_figure.update_xaxes(
        automargin=True,
        showgrid=True,
    )

    pca_map_figure.update_yaxes(
        automargin=True,
        showgrid=True,
    )

    save_plotly_figure(
        pca_map_figure,
        FIGURE_FOLDERS[
            "pca_mapping"
        ]
        / "customer_pca_perceptual_map.html",
    )

    pca_loadings_df = integration_results[
        "pca_loadings"
    ]

    biplot_figure = go.Figure()

    biplot_figure.add_trace(
        go.Scatter(
            x=map_df[pca_x],
            y=map_df[pca_y],
            mode="markers",
            name="Customers",
            text=map_df[
                "Customer_ID"
            ].astype(str),
            hovertemplate=(
                "Customer: %{text}<br>"
                f"{pca_x}: %{{x:.3f}}<br>"
                f"{pca_y}: %{{y:.3f}}"
                "<extra></extra>"
            ),
            marker=dict(
                size=5,
                opacity=0.40,
                color="#4F6BED",
                line=dict(
                    width=0,
                ),
            ),
        )
    )

    loading_records = []

    if (
        not pca_loadings_df.empty
        and "Feature" in pca_loadings_df.columns
        and pca_x in pca_loadings_df.columns
        and pca_y in pca_loadings_df.columns
    ):
        loading_data = pca_loadings_df[
            [
                "Feature",
                pca_x,
                pca_y,
            ]
        ].copy()

        loading_data[
            "Loading_Magnitude"
        ] = np.sqrt(
            loading_data[pca_x] ** 2
            + loading_data[pca_y] ** 2
        )

        loading_data = loading_data.sort_values(
            "Loading_Magnitude",
            ascending=False,
        ).head(12)

        customer_scale = max(
            map_df[
                [
                    pca_x,
                    pca_y,
                ]
            ].abs().quantile(0.95).max(),
            1.0,
        )

        loading_scale = max(
            loading_data[
                [
                    pca_x,
                    pca_y,
                ]
            ].abs().max().max(),
            0.01,
        )

        arrow_scale = (
            customer_scale
            / loading_scale
            * 0.65
        )

        for _, row in loading_data.iterrows():
            arrow_x = (
                row[pca_x]
                * arrow_scale
            )

            arrow_y = (
                row[pca_y]
                * arrow_scale
            )

            loading_records.append(
                {
                    "Feature": row[
                        "Feature"
                    ],
                    pca_x: row[
                        pca_x
                    ],
                    pca_y: row[
                        pca_y
                    ],
                    "Loading_Magnitude": row[
                        "Loading_Magnitude"
                    ],
                    "Biplot_X": arrow_x,
                    "Biplot_Y": arrow_y,
                }
            )

            biplot_figure.add_annotation(
                x=arrow_x,
                y=arrow_y,
                ax=0,
                ay=0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.2,
                arrowwidth=1.5,
                text=clean_feature_name(
                    row["Feature"]
                ),
                font=dict(
                    size=11,
                ),
            )

    biplot_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    biplot_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    biplot_figure.update_layout(
        title="PCA Customer Biplot",
        title_x=0.5,
        height=800,
        xaxis_title=pca_x,
        yaxis_title=pca_y,
        legend=dict(
            orientation="h",
            y=1.08,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
        ),
    )

    save_plotly_figure(
        biplot_figure,
        FIGURE_FOLDERS[
            "pca_mapping"
        ]
        / "customer_pca_biplot.html",
    )

    loading_vector_df = pd.DataFrame(
        loading_records
    )

    loading_vector_df.to_csv(
        RESULT_FOLDERS[
            "pca_mapping"
        ]
        / "pca_biplot_loading_vectors.csv",
        index=False,
    )

    pca_map_summary = {
        "customers_in_full_dataset": int(
            len(integrated_df)
        ),
        "customers_visualized": int(
            len(map_df)
        ),
        "horizontal_dimension": pca_x,
        "vertical_dimension": pca_y,
        "loading_vectors_displayed": int(
            len(loading_vector_df)
        ),
        "horizontal_score_mean": float(
            integrated_df[pca_x].mean()
        ),
        "vertical_score_mean": float(
            integrated_df[pca_y].mean()
        ),
    }

    save_json(
        pca_map_summary,
        RESULT_FOLDERS[
            "pca_mapping"
        ]
        / "pca_perceptual_map_summary.json",
    )

    print_metric(
        "Customers Visualized",
        f"{len(map_df):,}",
    )
    print_metric(
        "PCA Horizontal Axis",
        pca_x,
    )
    print_metric(
        "PCA Vertical Axis",
        pca_y,
    )
    print_metric(
        "Biplot Loading Vectors",
        f"{len(loading_vector_df):,}",
    )

    return {
        "map_data": map_df,
        "loading_vectors": (
            loading_vector_df
        ),
        "summary": pca_map_summary,
    }


# =============================================================================
# PART 7: CREATE FACTOR PERCEPTUAL MAP
# =============================================================================

def create_factor_perceptual_map(
    integration_results: dict,
    dimension_results: dict,
) -> dict:
    """Create the primary factor-score perceptual map and factor biplot."""

    print_section("STEP 4: CREATE FACTOR PERCEPTUAL MAP")

    print_purpose(
        "Map customers across the first 2 rotated factor dimensions and display "
        "the observed variables defining each interpretable latent positioning "
        "construct."
    )

    integrated_df = integration_results[
        "integrated_df"
    ]

    factor_x = dimension_results[
        "factor_x"
    ]

    factor_y = dimension_results[
        "factor_y"
    ]

    map_df = sample_for_visualization(
        integrated_df[
            [
                "Customer_ID",
                factor_x,
                factor_y,
            ]
        ]
    )

    factor_map_figure = go.Figure()

    factor_map_figure.add_trace(
        go.Scatter(
            x=map_df[factor_x],
            y=map_df[factor_y],
            mode="markers",
            name="Customers",
            text=map_df[
                "Customer_ID"
            ].astype(str),
            hovertemplate=(
                "Customer: %{text}<br>"
                f"{factor_x}: %{{x:.3f}}<br>"
                f"{factor_y}: %{{y:.3f}}"
                "<extra></extra>"
            ),
            marker=dict(
                size=6,
                opacity=0.55,
                color="#00A896",
                line=dict(
                    width=0,
                ),
            ),
            showlegend=False,
        )
    )

    factor_map_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    factor_map_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    factor_map_figure.update_traces(
        marker=dict(
            size=7,
        )
    )

    factor_map_figure.update_layout(
        title=dict(
            text="Customer Factor Perceptual Map",
            x=0.5,
            xanchor="center",
        ),
        template="plotly_white",
        height=650,
        xaxis_title=factor_x,
        yaxis_title=factor_y,
        margin=dict(
            l=70,
            r=40,
            t=80,
            b=80,
        ),
        showlegend=False,
    )

    factor_map_figure.update_xaxes(
        automargin=True,
        showgrid=True,
    )

    factor_map_figure.update_yaxes(
        automargin=True,
        showgrid=True,
    )

    save_plotly_figure(
        factor_map_figure,
        FIGURE_FOLDERS[
            "factor_mapping"
        ]
        / "customer_factor_perceptual_map.html",
    )

    factor_loadings_df = integration_results[
        "factor_loadings"
    ]

    biplot_figure = go.Figure()

    biplot_figure.add_trace(
        go.Scatter(
            x=map_df[factor_x],
            y=map_df[factor_y],
            mode="markers",
            name="Customers",
            text=map_df[
                "Customer_ID"
            ].astype(str),
            hovertemplate=(
                "Customer: %{text}<br>"
                f"{factor_x}: %{{x:.3f}}<br>"
                f"{factor_y}: %{{y:.3f}}"
                "<extra></extra>"
            ),
            marker=dict(
                size=5,
                opacity=0.40,
                color="#00A896",
                line=dict(
                    width=0,
                ),
            ),
        )
    )

    loading_records = []

    if (
        not factor_loadings_df.empty
        and "Feature" in factor_loadings_df.columns
        and factor_x in factor_loadings_df.columns
        and factor_y in factor_loadings_df.columns
    ):
        loading_data = factor_loadings_df[
            [
                "Feature",
                factor_x,
                factor_y,
            ]
        ].copy()

        loading_data[
            "Loading_Magnitude"
        ] = np.sqrt(
            loading_data[factor_x] ** 2
            + loading_data[factor_y] ** 2
        )

        loading_data = loading_data.sort_values(
            "Loading_Magnitude",
            ascending=False,
        ).head(12)

        customer_scale = max(
            map_df[
                [
                    factor_x,
                    factor_y,
                ]
            ].abs().quantile(0.95).max(),
            1.0,
        )

        loading_scale = max(
            loading_data[
                [
                    factor_x,
                    factor_y,
                ]
            ].abs().max().max(),
            0.01,
        )

        arrow_scale = (
            customer_scale
            / loading_scale
            * 0.65
        )

        for _, row in loading_data.iterrows():
            arrow_x = (
                row[factor_x]
                * arrow_scale
            )

            arrow_y = (
                row[factor_y]
                * arrow_scale
            )

            loading_records.append(
                {
                    "Feature": row[
                        "Feature"
                    ],
                    factor_x: row[
                        factor_x
                    ],
                    factor_y: row[
                        factor_y
                    ],
                    "Loading_Magnitude": row[
                        "Loading_Magnitude"
                    ],
                    "Biplot_X": arrow_x,
                    "Biplot_Y": arrow_y,
                }
            )

            biplot_figure.add_annotation(
                x=arrow_x,
                y=arrow_y,
                ax=0,
                ay=0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowsize=1.2,
                arrowwidth=1.5,
                text=clean_feature_name(
                    row["Feature"]
                ),
                font=dict(
                    size=11,
                ),
            )

    biplot_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    biplot_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    biplot_figure.update_layout(
        title="Factor Customer Biplot",
        title_x=0.5,
        height=800,
        xaxis_title=factor_x,
        yaxis_title=factor_y,
        legend=dict(
            orientation="h",
            y=1.08,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=130,
        ),
    )

    save_plotly_figure(
        biplot_figure,
        FIGURE_FOLDERS[
            "factor_mapping"
        ]
        / "customer_factor_biplot.html",
    )

    loading_vector_df = pd.DataFrame(
        loading_records
    )

    loading_vector_df.to_csv(
        RESULT_FOLDERS[
            "factor_mapping"
        ]
        / "factor_biplot_loading_vectors.csv",
        index=False,
    )

    factor_map_summary = {
        "customers_in_full_dataset": int(
            len(integrated_df)
        ),
        "customers_visualized": int(
            len(map_df)
        ),
        "horizontal_dimension": factor_x,
        "vertical_dimension": factor_y,
        "loading_vectors_displayed": int(
            len(loading_vector_df)
        ),
        "horizontal_score_mean": float(
            integrated_df[
                factor_x
            ].mean()
        ),
        "vertical_score_mean": float(
            integrated_df[
                factor_y
            ].mean()
        ),
    }

    save_json(
        factor_map_summary,
        RESULT_FOLDERS[
            "factor_mapping"
        ]
        / "factor_perceptual_map_summary.json",
    )

    print_metric(
        "Customers Visualized",
        f"{len(map_df):,}",
    )
    print_metric(
        "Factor Horizontal Axis",
        factor_x,
    )
    print_metric(
        "Factor Vertical Axis",
        factor_y,
    )
    print_metric(
        "Biplot Loading Vectors",
        f"{len(loading_vector_df):,}",
    )

    return {
        "map_data": map_df,
        "loading_vectors": (
            loading_vector_df
        ),
        "summary": factor_map_summary,
    }


# =============================================================================
# PART 8: QUADRANT ANALYSIS
# =============================================================================

def assign_quadrants(
    dataframe: pd.DataFrame,
    x_column: str,
    y_column: str,
    prefix: str,
) -> pd.DataFrame:
    """Assign customer positions to 4 quadrants."""

    output = dataframe.copy()

    output[
        f"{prefix}_Quadrant"
    ] = np.select(
        [
            (
                output[x_column] >= 0
            )
            & (
                output[y_column] >= 0
            ),
            (
                output[x_column] < 0
            )
            & (
                output[y_column] >= 0
            ),
            (
                output[x_column] < 0
            )
            & (
                output[y_column] < 0
            ),
            (
                output[x_column] >= 0
            )
            & (
                output[y_column] < 0
            ),
        ],
        [
            "Quadrant 1: High X / High Y",
            "Quadrant 2: Low X / High Y",
            "Quadrant 3: Low X / Low Y",
            "Quadrant 4: High X / Low Y",
        ],
        default="Unclassified",
    )

    output[
        f"{prefix}_Distance_From_Origin"
    ] = np.sqrt(
        output[x_column] ** 2
        + output[y_column] ** 2
    )

    output[
        f"{prefix}_Positioning_Intensity"
    ] = pd.cut(
        output[
            f"{prefix}_Distance_From_Origin"
        ],
        bins=[
            -np.inf,
            0.75,
            1.50,
            2.50,
            np.inf,
        ],
        labels=[
            "Central",
            "Moderate",
            "Strong",
            "Extreme",
        ],
    ).astype(str)

    return output


def analyze_quadrants(
    integration_results: dict,
    dimension_results: dict,
) -> dict:
    """Assign PCA and factor quadrants and summarize their business meaning."""

    print_section("STEP 5: PERCEPTUAL QUADRANT ANALYSIS")

    print_purpose(
        "Classify customers into strategic map quadrants, quantify positioning "
        "intensity, and identify the largest and most commercially important "
        "customer territories."
    )

    integrated_df = integration_results[
        "integrated_df"
    ].copy()

    pca_x = dimension_results[
        "pca_x"
    ]

    pca_y = dimension_results[
        "pca_y"
    ]

    factor_x = dimension_results[
        "factor_x"
    ]

    factor_y = dimension_results[
        "factor_y"
    ]

    positioned_df = assign_quadrants(
        dataframe=integrated_df,
        x_column=pca_x,
        y_column=pca_y,
        prefix="PCA",
    )

    positioned_df = assign_quadrants(
        dataframe=positioned_df,
        x_column=factor_x,
        y_column=factor_y,
        prefix="Factor",
    )

    positioned_df[
        "PCA_X_Level"
    ] = classify_score_level(
        positioned_df[pca_x]
    )

    positioned_df[
        "PCA_Y_Level"
    ] = classify_score_level(
        positioned_df[pca_y]
    )

    positioned_df[
        "Factor_X_Level"
    ] = classify_score_level(
        positioned_df[factor_x]
    )

    positioned_df[
        "Factor_Y_Level"
    ] = classify_score_level(
        positioned_df[factor_y]
    )

    pca_quadrant_summary = (
        positioned_df
        .groupby(
            "PCA_Quadrant",
            dropna=False,
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_X_Score=(
                pca_x,
                "mean",
            ),
            Average_Y_Score=(
                pca_y,
                "mean",
            ),
            Average_Distance=(
                "PCA_Distance_From_Origin",
                "mean",
            ),
            Maximum_Distance=(
                "PCA_Distance_From_Origin",
                "max",
            ),
        )
        .reset_index()
    )

    pca_quadrant_summary[
        "Customer_Share_Pct"
    ] = (
        pca_quadrant_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    factor_quadrant_summary = (
        positioned_df
        .groupby(
            "Factor_Quadrant",
            dropna=False,
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_X_Score=(
                factor_x,
                "mean",
            ),
            Average_Y_Score=(
                factor_y,
                "mean",
            ),
            Average_Distance=(
                "Factor_Distance_From_Origin",
                "mean",
            ),
            Maximum_Distance=(
                "Factor_Distance_From_Origin",
                "max",
            ),
        )
        .reset_index()
    )

    factor_quadrant_summary[
        "Customer_Share_Pct"
    ] = (
        factor_quadrant_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    pca_intensity_summary = (
        positioned_df[
            "PCA_Positioning_Intensity"
        ]
        .value_counts()
        .rename_axis(
            "Positioning_Intensity"
        )
        .reset_index(
            name="Customer_Count"
        )
    )

    pca_intensity_summary[
        "Customer_Share_Pct"
    ] = (
        pca_intensity_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    factor_intensity_summary = (
        positioned_df[
            "Factor_Positioning_Intensity"
        ]
        .value_counts()
        .rename_axis(
            "Positioning_Intensity"
        )
        .reset_index(
            name="Customer_Count"
        )
    )

    factor_intensity_summary[
        "Customer_Share_Pct"
    ] = (
        factor_intensity_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    positioned_df.to_csv(
        RESULT_FOLDERS[
            "quadrant_analysis"
        ]
        / "customer_quadrant_assignments.csv",
        index=False,
    )

    pca_quadrant_summary.to_csv(
        RESULT_FOLDERS[
            "quadrant_analysis"
        ]
        / "pca_quadrant_summary.csv",
        index=False,
    )

    factor_quadrant_summary.to_csv(
        RESULT_FOLDERS[
            "quadrant_analysis"
        ]
        / "factor_quadrant_summary.csv",
        index=False,
    )

    pca_intensity_summary.to_csv(
        RESULT_FOLDERS[
            "quadrant_analysis"
        ]
        / "pca_positioning_intensity_summary.csv",
        index=False,
    )

    factor_intensity_summary.to_csv(
        RESULT_FOLDERS[
            "quadrant_analysis"
        ]
        / "factor_positioning_intensity_summary.csv",
        index=False,
    )

    visual_df = sample_for_visualization(
        positioned_df
    )

    pca_figure = px.scatter(
        visual_df,
        x=pca_x,
        y=pca_y,
        color="PCA_Quadrant",
        symbol="PCA_Positioning_Intensity",
        hover_data=[
            "Customer_ID",
            "PCA_Distance_From_Origin",
        ],
        title="PCA Perceptual Map by Strategic Quadrant",
        opacity=0.65,
    )

    pca_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    pca_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    pca_figure.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title=pca_x,
        yaxis_title=pca_y,
        legend=dict(
            orientation="h",
            y=-0.20,
            x=0.5,
            xanchor="center",
            yanchor="top",
            font=dict(size=10),
        ),
        margin=dict(
            l=70,
            r=40,
            t=80,
            b=170,
        ),
    )

    save_plotly_figure(
        pca_figure,
        FIGURE_FOLDERS[
            "quadrant_analysis"
        ]
        / "pca_quadrant_map.html",
    )

    factor_figure = px.scatter(
        visual_df,
        x=factor_x,
        y=factor_y,
        color="Factor_Quadrant",
        symbol="Factor_Positioning_Intensity",
        hover_data=[
            "Customer_ID",
            "Factor_Distance_From_Origin",
        ],
        title="Factor Perceptual Map by Strategic Quadrant",
        opacity=0.65,
    )

    factor_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    factor_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    factor_figure.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title=factor_x,
        yaxis_title=factor_y,
        legend=dict(
            orientation="h",
            y=-0.75,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
            font=dict(size=10),
        ),
        margin=dict(
            l=70,
            r=40,
            t=80,
            b=170,
        ),
    )

    save_plotly_figure(
        factor_figure,
        FIGURE_FOLDERS[
            "quadrant_analysis"
        ]
        / "factor_quadrant_map.html",
    )

    largest_pca_quadrant = (
        pca_quadrant_summary
        .sort_values(
            "Customer_Count",
            ascending=False,
        )
        .iloc[0]
    )

    largest_factor_quadrant = (
        factor_quadrant_summary
        .sort_values(
            "Customer_Count",
            ascending=False,
        )
        .iloc[0]
    )

    summary = {
        "largest_pca_quadrant": (
            largest_pca_quadrant[
                "PCA_Quadrant"
            ]
        ),
        "largest_pca_quadrant_customers": int(
            largest_pca_quadrant[
                "Customer_Count"
            ]
        ),
        "largest_factor_quadrant": (
            largest_factor_quadrant[
                "Factor_Quadrant"
            ]
        ),
        "largest_factor_quadrant_customers": int(
            largest_factor_quadrant[
                "Customer_Count"
            ]
        ),
        "extreme_pca_customers": int(
            (
                positioned_df[
                    "PCA_Positioning_Intensity"
                ]
                == "Extreme"
            ).sum()
        ),
        "extreme_factor_customers": int(
            (
                positioned_df[
                    "Factor_Positioning_Intensity"
                ]
                == "Extreme"
            ).sum()
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "quadrant_analysis"
        ]
        / "quadrant_analysis_summary.json",
    )

    print_metric(
        "Largest PCA Quadrant",
        summary[
            "largest_pca_quadrant"
        ],
    )
    print_metric(
        "Largest PCA Quadrant Customers",
        (
            f"{summary['largest_pca_quadrant_customers']:,}"
        ),
    )
    print_metric(
        "Largest Factor Quadrant",
        summary[
            "largest_factor_quadrant"
        ],
    )
    print_metric(
        "Largest Factor Quadrant Customers",
        (
            f"{summary['largest_factor_quadrant_customers']:,}"
        ),
    )
    print_metric(
        "Extreme PCA Positions",
        (
            f"{summary['extreme_pca_customers']:,}"
        ),
    )
    print_metric(
        "Extreme Factor Positions",
        (
            f"{summary['extreme_factor_customers']:,}"
        ),
    )

    return {
        "positioned_df": positioned_df,
        "pca_quadrant_summary": (
            pca_quadrant_summary
        ),
        "factor_quadrant_summary": (
            factor_quadrant_summary
        ),
        "pca_intensity_summary": (
            pca_intensity_summary
        ),
        "factor_intensity_summary": (
            factor_intensity_summary
        ),
        "summary": summary,
    }


# =============================================================================
# PART 9: POSITIONING ZONE DISCOVERY
# =============================================================================

def select_positioning_zone_count(
    coordinate_df: pd.DataFrame,
) -> tuple[int, pd.DataFrame]:
    """Select the KMeans positioning-zone count using silhouette score."""

    feature_matrix = coordinate_df.to_numpy(
        dtype=float
    )

    evaluation_records = []

    maximum_k = min(
        POSITIONING_ZONE_MAX_K,
        len(coordinate_df) - 1,
    )

    minimum_k = min(
        POSITIONING_ZONE_MIN_K,
        maximum_k,
    )

    for cluster_count in range(
        minimum_k,
        maximum_k + 1,
    ):
        model = KMeans(
            n_clusters=cluster_count,
            random_state=RANDOM_STATE,
            n_init=20,
        )

        labels = model.fit_predict(
            feature_matrix
        )

        score = silhouette_score(
            feature_matrix,
            labels,
            sample_size=min(
                len(coordinate_df),
                10_000,
            ),
            random_state=RANDOM_STATE,
        )

        evaluation_records.append(
            {
                "Zone_Count": cluster_count,
                "Silhouette_Score": score,
                "Inertia": model.inertia_,
            }
        )

    evaluation_df = pd.DataFrame(
        evaluation_records
    )

    if evaluation_df.empty:
        return (
            2,
            evaluation_df,
        )

    best_row = evaluation_df.sort_values(
        [
            "Silhouette_Score",
            "Zone_Count",
        ],
        ascending=[
            False,
            True,
        ],
    ).iloc[0]

    selected_zone_count = int(
        best_row[
            "Zone_Count"
        ]
    )

    return (
        selected_zone_count,
        evaluation_df,
    )


def create_positioning_zones(
    quadrant_results: dict,
    dimension_results: dict,
) -> dict:
    """Discover natural customer positioning zones in the PCA map."""

    print_section("STEP 6: DISCOVER CUSTOMER POSITIONING ZONES")

    print_purpose(
        "Identify natural customer territories within the PCA perceptual space "
        "using deterministic clustering and silhouette-based model selection."
    )

    positioned_df = quadrant_results[
        "positioned_df"
    ].copy()

    pca_x = dimension_results[
        "pca_x"
    ]

    pca_y = dimension_results[
        "pca_y"
    ]

    coordinates = safe_numeric_dataframe(
        positioned_df[
            [
                pca_x,
                pca_y,
            ]
        ]
    )

    (
        selected_zone_count,
        zone_evaluation_df,
    ) = select_positioning_zone_count(
        coordinates
    )

    zone_model = KMeans(
        n_clusters=selected_zone_count,
        random_state=RANDOM_STATE,
        n_init=30,
    )

    positioned_df[
        "Positioning_Zone_ID"
    ] = (
        zone_model.fit_predict(
            coordinates
        )
        + 1
    )

    centroids = pd.DataFrame(
        zone_model.cluster_centers_,
        columns=[
            pca_x,
            pca_y,
        ],
    )

    centroids[
        "Positioning_Zone_ID"
    ] = np.arange(
        1,
        selected_zone_count + 1,
    )

    zone_name_records = []

    for _, row in centroids.iterrows():
        x_level = (
            "High"
            if row[pca_x] >= 0
            else "Low"
        )

        y_level = (
            "High"
            if row[pca_y] >= 0
            else "Low"
        )

        zone_name = (
            f"{x_level} {clean_feature_name(pca_x)}"
            f" / {y_level} {clean_feature_name(pca_y)}"
        )

        zone_name_records.append(
            {
                "Positioning_Zone_ID": int(
                    row[
                        "Positioning_Zone_ID"
                    ]
                ),
                "Positioning_Zone": (
                    zone_name
                ),
            }
        )

    zone_name_df = pd.DataFrame(
        zone_name_records
    )

    positioned_df = positioned_df.merge(
        zone_name_df,
        on="Positioning_Zone_ID",
        how="left",
        validate="many_to_one",
    )

    centroids = centroids.merge(
        zone_name_df,
        on="Positioning_Zone_ID",
        how="left",
        validate="one_to_one",
    )

    zone_summary = (
        positioned_df
        .groupby(
            [
                "Positioning_Zone_ID",
                "Positioning_Zone",
            ],
            dropna=False,
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_PCA_X=(
                pca_x,
                "mean",
            ),
            Average_PCA_Y=(
                pca_y,
                "mean",
            ),
            Average_Distance=(
                "PCA_Distance_From_Origin",
                "mean",
            ),
        )
        .reset_index()
    )

    zone_summary[
        "Customer_Share_Pct"
    ] = (
        zone_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    zone_evaluation_df.to_csv(
        RESULT_FOLDERS[
            "positioning_zones"
        ]
        / "positioning_zone_model_evaluation.csv",
        index=False,
    )

    zone_summary.to_csv(
        RESULT_FOLDERS[
            "positioning_zones"
        ]
        / "positioning_zone_summary.csv",
        index=False,
    )

    centroids.to_csv(
        RESULT_FOLDERS[
            "positioning_zones"
        ]
        / "positioning_zone_centroids.csv",
        index=False,
    )

    positioned_df.to_csv(
        RESULT_FOLDERS[
            "positioning_zones"
        ]
        / "customer_positioning_zone_assignments.csv",
        index=False,
    )

    evaluation_figure = go.Figure()

    if not zone_evaluation_df.empty:
        evaluation_figure.add_trace(
            go.Scatter(
                x=zone_evaluation_df[
                    "Zone_Count"
                ],
                y=zone_evaluation_df[
                    "Silhouette_Score"
                ],
                mode="lines+markers",
                name="Silhouette Score",
            )
        )

        evaluation_figure.add_vline(
            x=selected_zone_count,
            line_dash="dash",
            annotation_text=(
                f"Selected zones: "
                f"{selected_zone_count}"
            ),
            annotation_position="top",
        )

    evaluation_figure.update_layout(
        title="Positioning Zone Model Selection",
        title_x=0.5,
        height=620,
        xaxis_title="Number of Positioning Zones",
        yaxis_title="Silhouette Score",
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
            t=130,
        ),
    )

    save_plotly_figure(
        evaluation_figure,
        FIGURE_FOLDERS[
            "positioning_zones"
        ]
        / "positioning_zone_model_selection.html",
    )

    visual_df = sample_for_visualization(
        positioned_df
    )

    zone_figure = px.scatter(
        visual_df,
        x=pca_x,
        y=pca_y,
        color="Positioning_Zone",
        hover_data=[
            "Customer_ID",
            "PCA_Quadrant",
            "PCA_Positioning_Intensity",
        ],
        title="Customer Positioning Zones",
        opacity=0.68,
    )

    zone_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    zone_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    zone_figure.add_trace(
        go.Scatter(
            x=centroids[pca_x],
            y=centroids[pca_y],
            mode="markers+text",
            name="Zone Centroids",
            text=[
                f"Zone {zone_id}"
                for zone_id in centroids[
                    "Positioning_Zone_ID"
                ]
            ],
            textposition="top center",
            marker=dict(
                size=18,
                symbol="x",
                line=dict(
                    width=2,
                ),
            ),
            hovertemplate=(
                "Zone: %{text}<br>"
                f"{pca_x}: %{{x:.3f}}<br>"
                f"{pca_y}: %{{y:.3f}}"
                "<extra></extra>"
            ),
        )
    )

    zone_figure.update_layout(
        title_x=0.5,
        height=800,
        xaxis_title=pca_x,
        yaxis_title=pca_y,
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.18,
            yanchor="top",
            title_text="",
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0.95)",
            bordercolor="lightgray",
            borderwidth=1,
        ),
        margin=dict(
            l=70,
            r=40,
            t=80,
            b=170,
        ),
    )

    save_plotly_figure(
        zone_figure,
        FIGURE_FOLDERS[
            "positioning_zones"
        ]
        / "customer_positioning_zones.html",
    )

    largest_zone = (
        zone_summary
        .sort_values(
            "Customer_Count",
            ascending=False,
        )
        .iloc[0]
    )

    summary = {
        "selected_positioning_zones": int(
            selected_zone_count
        ),
        "best_silhouette_score": (
            float(
                zone_evaluation_df[
                    "Silhouette_Score"
                ].max()
            )
            if not zone_evaluation_df.empty
            else np.nan
        ),
        "largest_positioning_zone": (
            largest_zone[
                "Positioning_Zone"
            ]
        ),
        "largest_positioning_zone_customers": int(
            largest_zone[
                "Customer_Count"
            ]
        ),
        "largest_positioning_zone_share_pct": float(
            largest_zone[
                "Customer_Share_Pct"
            ]
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "positioning_zones"
        ]
        / "positioning_zone_summary.json",
    )

    print_metric(
        "Selected Positioning Zones",
        selected_zone_count,
    )
    print_metric(
        "Best Silhouette Score",
        (
            f"{summary['best_silhouette_score']:.4f}"
        ),
    )
    print_metric(
        "Largest Positioning Zone",
        summary[
            "largest_positioning_zone"
        ],
    )
    print_metric(
        "Largest Zone Customers",
        (
            f"{summary['largest_positioning_zone_customers']:,}"
        ),
    )

    print_subsection(
        "Positioning Zone Summary"
    )

    display_dataframe(
        zone_summary,
        rows=len(zone_summary),
    )

    return {
        "positioned_df": positioned_df,
        "zone_summary": zone_summary,
        "centroids": centroids,
        "evaluation": zone_evaluation_df,
        "summary": summary,
        "selected_zone_count": (
            selected_zone_count
        ),
    }



# =============================================================================
# PART 10: BUSINESS PERFORMANCE OVERLAY
# =============================================================================

def identify_business_metrics(
    dataframe: pd.DataFrame,
) -> dict[str, str]:
    """Identify available business metrics for perceptual-map overlays."""

    available_metrics = {}

    for metric_label, candidates in (
        BUSINESS_METRIC_CANDIDATES.items()
    ):
        matched_column = (
            find_first_existing_column(
                dataframe,
                candidates,
            )
        )

        if matched_column is not None:
            available_metrics[
                metric_label
            ] = matched_column

    return available_metrics


def create_business_overlays(
    positioning_results: dict,
    dimension_results: dict,
) -> dict:
    """Overlay available business metrics on the PCA perceptual space."""

    print_section("STEP 7: CREATE BUSINESS PERFORMANCE OVERLAYS")

    print_purpose(
        "Connect customer map positions with revenue, profit, satisfaction, "
        "orders, engagement, and retention-risk indicators available in the "
        "prepared modeling dataset."
    )

    positioned_df = positioning_results[
        "positioned_df"
    ].copy()

    pca_x = dimension_results[
        "pca_x"
    ]

    pca_y = dimension_results[
        "pca_y"
    ]

    available_metrics = (
        identify_business_metrics(
            positioned_df
        )
    )

    overlay_summary_records = []

    if not available_metrics:
        print(
            "\nNo supported business-performance metrics were found. "
            "Perceptual mapping will continue without metric overlays."
        )

        empty_summary = pd.DataFrame(
            columns=[
                "Metric_Label",
                "Metric_Column",
                "Total_Value",
                "Average_Value",
                "Top_Positioning_Zone",
                "Top_Zone_Average",
            ]
        )

        empty_summary.to_csv(
            RESULT_FOLDERS[
                "business_overlay"
            ]
            / "business_overlay_summary.csv",
            index=False,
        )

        return {
            "positioned_df": positioned_df,
            "available_metrics": {},
            "overlay_summary": empty_summary,
        }

    visual_df = sample_for_visualization(
        positioned_df
    )

    for metric_label, metric_column in (
        available_metrics.items()
    ):
        positioned_df[
            metric_column
        ] = safe_numeric_series(
            positioned_df[
                metric_column
            ]
        )

        visual_df[
            metric_column
        ] = safe_numeric_series(
            visual_df[
                metric_column
            ]
        )

        metric_percentile_column = (
            f"{metric_column}_Percentile"
        )

        positioned_df[
            metric_percentile_column
        ] = calculate_percentile_rank(
            positioned_df[
                metric_column
            ]
        )

        visual_df[
            metric_percentile_column
        ] = calculate_percentile_rank(
            visual_df[
                metric_column
            ]
        )

        zone_metric_summary = (
            positioned_df
            .groupby(
                [
                    "Positioning_Zone_ID",
                    "Positioning_Zone",
                ],
                dropna=False,
            )
            .agg(
                Customer_Count=(
                    "Customer_ID",
                    "count",
                ),
                Metric_Total=(
                    metric_column,
                    "sum",
                ),
                Metric_Average=(
                    metric_column,
                    "mean",
                ),
                Metric_Median=(
                    metric_column,
                    "median",
                ),
                Metric_Minimum=(
                    metric_column,
                    "min",
                ),
                Metric_Maximum=(
                    metric_column,
                    "max",
                ),
            )
            .reset_index()
        )

        total_metric_value = (
            zone_metric_summary[
                "Metric_Total"
            ].sum()
        )

        if total_metric_value != 0:
            zone_metric_summary[
                "Metric_Share_Pct"
            ] = (
                zone_metric_summary[
                    "Metric_Total"
                ]
                / total_metric_value
                * 100
            )
        else:
            zone_metric_summary[
                "Metric_Share_Pct"
            ] = 0.0

        zone_metric_summary[
            "Metric_Label"
        ] = metric_label

        zone_metric_summary[
            "Metric_Column"
        ] = metric_column

        output_filename = (
            metric_label
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        zone_metric_summary.to_csv(
            RESULT_FOLDERS[
                "business_overlay"
            ]
            / (
                f"{output_filename}_by_positioning_zone.csv"
            ),
            index=False,
        )

        top_zone_row = (
            zone_metric_summary
            .sort_values(
                "Metric_Average",
                ascending=False,
            )
            .iloc[0]
        )

        overlay_summary_records.append(
            {
                "Metric_Label": metric_label,
                "Metric_Column": metric_column,
                "Total_Value": float(
                    positioned_df[
                        metric_column
                    ].sum()
                ),
                "Average_Value": float(
                    positioned_df[
                        metric_column
                    ].mean()
                ),
                "Median_Value": float(
                    positioned_df[
                        metric_column
                    ].median()
                ),
                "Top_Positioning_Zone": (
                    top_zone_row[
                        "Positioning_Zone"
                    ]
                ),
                "Top_Zone_Average": float(
                    top_zone_row[
                        "Metric_Average"
                    ]
                ),
                "Top_Zone_Customer_Count": int(
                    top_zone_row[
                        "Customer_Count"
                    ]
                ),
            }
        )

        marker_size = (
            visual_df[
                metric_percentile_column
            ]
            * (
                MAX_BUBBLE_SIZE
                - DEFAULT_BUBBLE_SIZE
            )
            + DEFAULT_BUBBLE_SIZE
        )

        overlay_figure = px.scatter(
            visual_df,
            x=pca_x,
            y=pca_y,
            color=metric_column,
            size=metric_percentile_column,
            size_max=MAX_BUBBLE_SIZE,
            hover_data=[
                "Customer_ID",
                "Positioning_Zone",
                "PCA_Quadrant",
                metric_column,
            ],
            title=(
                f"Customer Perceptual Map by {metric_label}"
            ),
            opacity=0.70,
        )

        overlay_figure.update_traces(
            marker=dict(
                sizemin=DEFAULT_BUBBLE_SIZE,
            )
        )

        overlay_figure.add_hline(
            y=0,
            line_dash="dot",
        )

        overlay_figure.add_vline(
            x=0,
            line_dash="dot",
        )

        overlay_figure.update_layout(
            title_x=0.5,
            height=800,
            xaxis_title=pca_x,
            yaxis_title=pca_y,
            legend=dict(
                orientation="h",
                y=1.16,
                x=0.5,
                xanchor="center",
                yanchor="bottom",
            ),
            margin=dict(
                t=170,
            ),
        )

        save_plotly_figure(
            overlay_figure,
            FIGURE_FOLDERS[
                "business_overlay"
            ]
            / (
                f"customer_map_by_{output_filename}.html"
            ),
        )

        zone_bar_figure = px.bar(
            zone_metric_summary.sort_values(
                "Metric_Average",
                ascending=False,
            ),
            x="Positioning_Zone",
            y="Metric_Average",
            color="Positioning_Zone",
            text="Metric_Average",
            hover_data=[
                "Customer_Count",
                "Metric_Total",
                "Metric_Median",
                "Metric_Share_Pct",
            ],
            title=(
                f"Average {metric_label} by Positioning Zone"
            ),
        )

        zone_bar_figure.update_traces(
            texttemplate="%{text:.2f}",
            textposition="outside",
        )

        zone_bar_figure.update_layout(
            title_x=0.5,
            height=680,
            xaxis_title="Positioning Zone",
            yaxis_title=f"Average {metric_label}",
            xaxis_tickangle=-25,
            legend=dict(
                orientation="h",
                y=1.16,
                x=0.5,
                xanchor="center",
                yanchor="bottom",
            ),
            margin=dict(
                t=150,
                b=170,
            ),
        )

        save_plotly_figure(
            zone_bar_figure,
            FIGURE_FOLDERS[
                "business_overlay"
            ]
            / (
                f"average_{output_filename}_by_zone.html"
            ),
        )

    overlay_summary_df = pd.DataFrame(
        overlay_summary_records
    )

    overlay_summary_df.to_csv(
        RESULT_FOLDERS[
            "business_overlay"
        ]
        / "business_overlay_summary.csv",
        index=False,
    )

    positioned_df.to_csv(
        RESULT_FOLDERS[
            "business_overlay"
        ]
        / "customer_business_overlay_dataset.csv",
        index=False,
    )

    summary = {
        "available_business_metrics": int(
            len(available_metrics)
        ),
        "metric_labels": list(
            available_metrics.keys()
        ),
        "metric_columns": list(
            available_metrics.values()
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "business_overlay"
        ]
        / "business_overlay_metadata.json",
    )

    print_metric(
        "Business Metrics Identified",
        f"{len(available_metrics):,}",
    )

    for metric_label, metric_column in (
        available_metrics.items()
    ):
        print_metric(
            metric_label,
            metric_column,
        )

    print_subsection(
        "Business Overlay Summary"
    )

    display_dataframe(
        overlay_summary_df,
        rows=len(
            overlay_summary_df
        ),
    )

    return {
        "positioned_df": positioned_df,
        "available_metrics": (
            available_metrics
        ),
        "overlay_summary": (
            overlay_summary_df
        ),
        "summary": summary,
    }


# =============================================================================
# PART 11: COMPETITIVE SPACE ANALYSIS
# =============================================================================

def analyze_competitive_space(
    business_overlay_results: dict,
    dimension_results: dict,
) -> dict:
    """
    Analyze density, whitespace, concentration, and crowding across the
    customer perceptual space.
    """

    print_section("STEP 8: ANALYZE COMPETITIVE POSITIONING SPACE")

    print_purpose(
        "Evaluate customer concentration, crowded territories, whitespace, "
        "distance from the center, and underrepresented positioning areas."
    )

    positioned_df = business_overlay_results[
        "positioned_df"
    ].copy()

    pca_x = dimension_results[
        "pca_x"
    ]

    pca_y = dimension_results[
        "pca_y"
    ]

    x_quantiles = positioned_df[
        pca_x
    ].quantile(
        [
            0.20,
            0.40,
            0.60,
            0.80,
        ]
    ).tolist()

    y_quantiles = positioned_df[
        pca_y
    ].quantile(
        [
            0.20,
            0.40,
            0.60,
            0.80,
        ]
    ).tolist()

    x_bins = [
        -np.inf,
        *x_quantiles,
        np.inf,
    ]

    y_bins = [
        -np.inf,
        *y_quantiles,
        np.inf,
    ]

    bin_labels = [
        "Very Low",
        "Low",
        "Moderate",
        "High",
        "Very High",
    ]

    positioned_df[
        "PCA_X_Band"
    ] = pd.cut(
        positioned_df[pca_x],
        bins=x_bins,
        labels=bin_labels,
        include_lowest=True,
        duplicates="drop",
    ).astype(str)

    positioned_df[
        "PCA_Y_Band"
    ] = pd.cut(
        positioned_df[pca_y],
        bins=y_bins,
        labels=bin_labels,
        include_lowest=True,
        duplicates="drop",
    ).astype(str)

    positioned_df[
        "Perceptual_Grid_Cell"
    ] = (
        positioned_df[
            "PCA_X_Band"
        ]
        + " X / "
        + positioned_df[
            "PCA_Y_Band"
        ]
        + " Y"
    )

    grid_summary = (
        positioned_df
        .groupby(
            [
                "PCA_X_Band",
                "PCA_Y_Band",
                "Perceptual_Grid_Cell",
            ],
            dropna=False,
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_PCA_X=(
                pca_x,
                "mean",
            ),
            Average_PCA_Y=(
                pca_y,
                "mean",
            ),
            Average_Distance=(
                "PCA_Distance_From_Origin",
                "mean",
            ),
        )
        .reset_index()
    )

    grid_summary[
        "Customer_Share_Pct"
    ] = (
        grid_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    count_quantiles = grid_summary[
        "Customer_Count"
    ].quantile(
        [
            0.25,
            0.75,
        ]
    )

    low_density_threshold = (
        count_quantiles.loc[
            0.25
        ]
    )

    high_density_threshold = (
        count_quantiles.loc[
            0.75
        ]
    )

    grid_summary[
        "Density_Status"
    ] = np.select(
        [
            grid_summary[
                "Customer_Count"
            ] <= low_density_threshold,
            grid_summary[
                "Customer_Count"
            ] >= high_density_threshold,
        ],
        [
            "Whitespace Opportunity",
            "Crowded Position",
        ],
        default="Balanced Territory",
    )

    positioned_df = positioned_df.merge(
        grid_summary[
            [
                "Perceptual_Grid_Cell",
                "Customer_Count",
                "Customer_Share_Pct",
                "Density_Status",
            ]
        ].rename(
            columns={
                "Customer_Count": (
                    "Grid_Customer_Count"
                ),
                "Customer_Share_Pct": (
                    "Grid_Customer_Share_Pct"
                ),
            }
        ),
        on="Perceptual_Grid_Cell",
        how="left",
        validate="many_to_one",
    )

    grid_summary.to_csv(
        RESULT_FOLDERS[
            "competitive_space"
        ]
        / "perceptual_grid_density_summary.csv",
        index=False,
    )

    positioned_df.to_csv(
        RESULT_FOLDERS[
            "competitive_space"
        ]
        / "customer_competitive_space_assignments.csv",
        index=False,
    )

    heatmap_matrix = (
        grid_summary
        .pivot_table(
            index="PCA_Y_Band",
            columns="PCA_X_Band",
            values="Customer_Count",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(
            index=bin_labels,
            columns=bin_labels,
            fill_value=0,
        )
    )

    density_figure = go.Figure(
        data=go.Heatmap(
            z=heatmap_matrix.values,
            x=heatmap_matrix.columns,
            y=heatmap_matrix.index,
            colorbar=dict(
                title="Customers"
            ),
            hovertemplate=(
                "X Band: %{x}<br>"
                "Y Band: %{y}<br>"
                "Customers: %{z:,}"
                "<extra></extra>"
            ),
        )
    )

    density_figure.update_layout(
        title="Customer Density Across Perceptual Space",
        title_x=0.5,
        height=700,
        xaxis_title=(
            f"{pca_x} Positioning Band"
        ),
        yaxis_title=(
            f"{pca_y} Positioning Band"
        ),
        margin=dict(
            t=110,
        ),
    )

    save_plotly_figure(
        density_figure,
        FIGURE_FOLDERS[
            "competitive_space"
        ]
        / "perceptual_space_density_heatmap.html",
    )

    visual_df = sample_for_visualization(
        positioned_df
    )

    space_figure = px.scatter(
        visual_df,
        x=pca_x,
        y=pca_y,
        color="Density_Status",
        symbol="PCA_Positioning_Intensity",
        hover_data=[
            "Customer_ID",
            "Perceptual_Grid_Cell",
            "Grid_Customer_Count",
            "Positioning_Zone",
        ],
        title=(
            "Crowded and Underrepresented Customer Positions"
        ),
        opacity=0.68,
    )

    space_figure.add_hline(
        y=0,
        line_dash="dot",
    )

    space_figure.add_vline(
        x=0,
        line_dash="dot",
    )

    space_figure.update_layout(
        title_x=0.5,
        height=800,
        xaxis_title=pca_x,
        yaxis_title=pca_y,
        legend=dict(
            orientation="h",
            y=-1.18,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=180,
        ),
    )

    save_plotly_figure(
        space_figure,
        FIGURE_FOLDERS[
            "competitive_space"
        ]
        / "competitive_space_map.html",
    )

    whitespace_cells = (
        grid_summary[
            grid_summary[
                "Density_Status"
            ]
            == "Whitespace Opportunity"
        ]
        .sort_values(
            [
                "Customer_Count",
                "Average_Distance",
            ],
            ascending=[
                True,
                False,
            ],
        )
    )

    crowded_cells = (
        grid_summary[
            grid_summary[
                "Density_Status"
            ]
            == "Crowded Position"
        ]
        .sort_values(
            "Customer_Count",
            ascending=False,
        )
    )

    whitespace_cells.to_csv(
        RESULT_FOLDERS[
            "competitive_space"
        ]
        / "whitespace_opportunities.csv",
        index=False,
    )

    crowded_cells.to_csv(
        RESULT_FOLDERS[
            "competitive_space"
        ]
        / "crowded_positioning_cells.csv",
        index=False,
    )

    summary = {
        "grid_cells_evaluated": int(
            len(grid_summary)
        ),
        "whitespace_cells": int(
            len(whitespace_cells)
        ),
        "crowded_cells": int(
            len(crowded_cells)
        ),
        "largest_cell_customers": int(
            grid_summary[
                "Customer_Count"
            ].max()
        ),
        "smallest_cell_customers": int(
            grid_summary[
                "Customer_Count"
            ].min()
        ),
        "customers_in_whitespace_cells": int(
            positioned_df[
                "Density_Status"
            ].eq(
                "Whitespace Opportunity"
            ).sum()
        ),
        "customers_in_crowded_cells": int(
            positioned_df[
                "Density_Status"
            ].eq(
                "Crowded Position"
            ).sum()
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "competitive_space"
        ]
        / "competitive_space_summary.json",
    )

    print_metric(
        "Grid Cells Evaluated",
        f"{summary['grid_cells_evaluated']:,}",
    )
    print_metric(
        "Whitespace Cells",
        f"{summary['whitespace_cells']:,}",
    )
    print_metric(
        "Crowded Cells",
        f"{summary['crowded_cells']:,}",
    )
    print_metric(
        "Customers in Whitespace Cells",
        (
            f"{summary['customers_in_whitespace_cells']:,}"
        ),
    )
    print_metric(
        "Customers in Crowded Cells",
        (
            f"{summary['customers_in_crowded_cells']:,}"
        ),
    )

    return {
        "positioned_df": positioned_df,
        "grid_summary": grid_summary,
        "whitespace_cells": (
            whitespace_cells
        ),
        "crowded_cells": crowded_cells,
        "summary": summary,
    }


# =============================================================================
# PART 12: CUSTOMER POSITIONING PROFILES
# =============================================================================

def create_customer_positioning_profiles(
    competitive_space_results: dict,
    integration_results: dict,
    dimension_results: dict,
) -> dict:
    """Create customer-level and positioning-zone profile summaries."""

    print_section("STEP 9: CREATE CUSTOMER POSITIONING PROFILES")

    print_purpose(
        "Translate perceptual coordinates into practical customer positioning "
        "profiles that can be used by marketing, CRM, product, and strategy "
        "teams."
    )

    positioned_df = competitive_space_results[
        "positioned_df"
    ].copy()

    pca_columns = integration_results[
        "pca_columns"
    ]

    factor_columns = integration_results[
        "factor_columns"
    ]

    pca_x = dimension_results[
        "pca_x"
    ]

    pca_y = dimension_results[
        "pca_y"
    ]

    factor_x = dimension_results[
        "factor_x"
    ]

    factor_y = dimension_results[
        "factor_y"
    ]

    positioned_df[
        "Primary_Positioning_Profile"
    ] = (
        positioned_df[
            "Positioning_Zone"
        ]
        + " | "
        + positioned_df[
            "PCA_Positioning_Intensity"
        ]
    )

    positioned_df[
        "Strategic_Positioning_Status"
    ] = np.select(
        [
            (
                positioned_df[
                    "PCA_Positioning_Intensity"
                ]
                == "Extreme"
            ),
            (
                positioned_df[
                    "Density_Status"
                ]
                == "Whitespace Opportunity"
            ),
            (
                positioned_df[
                    "Density_Status"
                ]
                == "Crowded Position"
            ),
            (
                positioned_df[
                    "PCA_Positioning_Intensity"
                ]
                == "Central"
            ),
        ],
        [
            "Distinctive Extreme Position",
            "Underrepresented Position",
            "Crowded Mainstream Position",
            "Central Undifferentiated Position",
        ],
        default="Established Differentiated Position",
    )

    positioned_df[
        "Positioning_Confidence_Score"
    ] = (
        positioned_df[
            "PCA_Distance_From_Origin"
        ]
        .rank(
            method="average",
            pct=True,
        )
        * 100
    )

    positioned_df[
        "Extreme_Position_Flag"
    ] = (
        positioned_df[
            "PCA_Distance_From_Origin"
        ]
        >= EXTREME_SCORE_THRESHOLD
    )

    dimension_columns = [
        *pca_columns,
        *factor_columns,
    ]

    dimension_matrix = safe_numeric_dataframe(
        positioned_df[
            dimension_columns
        ]
    )

    positioned_df[
        "Dominant_Dimension"
    ] = (
        dimension_matrix
        .abs()
        .idxmax(
            axis=1
        )
    )

    dominant_values = []

    for row_index, dimension in (
        positioned_df[
            "Dominant_Dimension"
        ].items()
    ):
        dominant_values.append(
            positioned_df.loc[
                row_index,
                dimension,
            ]
        )

    positioned_df[
        "Dominant_Dimension_Score"
    ] = dominant_values

    positioned_df[
        "Dominant_Dimension_Direction"
    ] = np.where(
        positioned_df[
            "Dominant_Dimension_Score"
        ]
        >= 0,
        "Positive",
        "Negative",
    )

    zone_profile_aggregations = {
        "Customer_Count": (
            "Customer_ID",
            "count",
        ),
        "Average_PCA_X": (
            pca_x,
            "mean",
        ),
        "Average_PCA_Y": (
            pca_y,
            "mean",
        ),
        "Average_Factor_X": (
            factor_x,
            "mean",
        ),
        "Average_Factor_Y": (
            factor_y,
            "mean",
        ),
        "Average_Positioning_Confidence": (
            "Positioning_Confidence_Score",
            "mean",
        ),
        "Extreme_Position_Customers": (
            "Extreme_Position_Flag",
            "sum",
        ),
    }

    business_metrics = (
        identify_business_metrics(
            positioned_df
        )
    )

    for metric_label, metric_column in (
        business_metrics.items()
    ):
        zone_profile_aggregations[
            f"Average_{metric_label.replace(' ', '_')}"
        ] = (
            metric_column,
            "mean",
        )

        zone_profile_aggregations[
            f"Total_{metric_label.replace(' ', '_')}"
        ] = (
            metric_column,
            "sum",
        )

    zone_profiles_df = (
        positioned_df
        .groupby(
            [
                "Positioning_Zone_ID",
                "Positioning_Zone",
            ],
            dropna=False,
        )
        .agg(
            **zone_profile_aggregations
        )
        .reset_index()
    )

    zone_profiles_df[
        "Customer_Share_Pct"
    ] = (
        zone_profiles_df[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    dominant_dimension_summary = (
        positioned_df
        .groupby(
            [
                "Dominant_Dimension",
                "Dominant_Dimension_Direction",
            ],
            dropna=False,
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_Dominant_Score=(
                "Dominant_Dimension_Score",
                "mean",
            ),
            Average_Positioning_Confidence=(
                "Positioning_Confidence_Score",
                "mean",
            ),
        )
        .reset_index()
    )

    dominant_dimension_summary[
        "Customer_Share_Pct"
    ] = (
        dominant_dimension_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    strategic_status_summary = (
        positioned_df[
            "Strategic_Positioning_Status"
        ]
        .value_counts()
        .rename_axis(
            "Strategic_Positioning_Status"
        )
        .reset_index(
            name="Customer_Count"
        )
    )

    strategic_status_summary[
        "Customer_Share_Pct"
    ] = (
        strategic_status_summary[
            "Customer_Count"
        ]
        / len(positioned_df)
        * 100
    )

    customer_output_columns = [
        "Customer_ID",
        *pca_columns,
        *factor_columns,
        "PCA_Quadrant",
        "Factor_Quadrant",
        "PCA_Distance_From_Origin",
        "Factor_Distance_From_Origin",
        "PCA_Positioning_Intensity",
        "Factor_Positioning_Intensity",
        "Positioning_Zone_ID",
        "Positioning_Zone",
        "Perceptual_Grid_Cell",
        "Density_Status",
        "Primary_Positioning_Profile",
        "Strategic_Positioning_Status",
        "Positioning_Confidence_Score",
        "Extreme_Position_Flag",
        "Dominant_Dimension",
        "Dominant_Dimension_Score",
        "Dominant_Dimension_Direction",
    ]

    for metric_column in (
        business_metrics.values()
    ):
        if metric_column not in customer_output_columns:
            customer_output_columns.append(
                metric_column
            )

    customer_output_df = positioned_df[
        [
            column
            for column in customer_output_columns
            if column in positioned_df.columns
        ]
    ].copy()

    customer_output_df.to_csv(
        CUSTOMER_POSITIONING_OUTPUT_PATH,
        index=False,
    )

    customer_output_df.to_csv(
        RESULT_FOLDERS[
            "customer_profiles"
        ]
        / "customer_positioning_profiles.csv",
        index=False,
    )

    zone_profiles_df.to_csv(
        RESULT_FOLDERS[
            "customer_profiles"
        ]
        / "positioning_zone_profiles.csv",
        index=False,
    )

    dominant_dimension_summary.to_csv(
        RESULT_FOLDERS[
            "customer_profiles"
        ]
        / "dominant_dimension_summary.csv",
        index=False,
    )

    strategic_status_summary.to_csv(
        RESULT_FOLDERS[
            "customer_profiles"
        ]
        / "strategic_positioning_status_summary.csv",
        index=False,
    )

    status_figure = px.bar(
        strategic_status_summary,
        x="Strategic_Positioning_Status",
        y="Customer_Count",
        color="Strategic_Positioning_Status",
        text="Customer_Count",
        title="Customer Strategic Positioning Status",
    )

    status_figure.update_traces(
        textposition="outside",
    )

    status_figure.update_layout(
        title_x=0.5,
        height=680,
        xaxis_title="Strategic Positioning Status",
        yaxis_title="Customer Count",
        xaxis_tickangle=-25,
        legend=dict(
            orientation="h",
            y=1.17,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=160,
            b=180,
        ),
    )

    save_plotly_figure(
        status_figure,
        FIGURE_FOLDERS[
            "customer_profiles"
        ]
        / "strategic_positioning_status.html",
    )

    dominant_figure = px.bar(
        dominant_dimension_summary.sort_values(
            "Customer_Count",
            ascending=True,
        ),
        x="Customer_Count",
        y="Dominant_Dimension",
        color="Dominant_Dimension_Direction",
        orientation="h",
        text="Customer_Count",
        title="Dominant Customer Positioning Dimensions",
        hover_data=[
            "Average_Dominant_Score",
            "Average_Positioning_Confidence",
            "Customer_Share_Pct",
        ],
    )

    dominant_figure.update_traces(
        textposition="outside",
    )

    dominant_figure.update_layout(
        title_x=0.5,
        height=max(
            700,
            len(
                dominant_dimension_summary
            )
            * 35,
        ),
        xaxis_title="Customer Count",
        yaxis_title="Dominant Dimension",
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=140,
            l=220,
        ),
    )

    save_plotly_figure(
        dominant_figure,
        FIGURE_FOLDERS[
            "customer_profiles"
        ]
        / "dominant_positioning_dimensions.html",
    )

    summary = {
        "customers_profiled": int(
            len(customer_output_df)
        ),
        "positioning_zones_profiled": int(
            len(zone_profiles_df)
        ),
        "extreme_position_customers": int(
            customer_output_df[
                "Extreme_Position_Flag"
            ].sum()
        ),
        "average_positioning_confidence": float(
            customer_output_df[
                "Positioning_Confidence_Score"
            ].mean()
        ),
        "dominant_dimensions_identified": int(
            customer_output_df[
                "Dominant_Dimension"
            ].nunique()
        ),
        "customer_output_path": str(
            CUSTOMER_POSITIONING_OUTPUT_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "customer_profiles"
        ]
        / "customer_positioning_profile_summary.json",
    )

    print_metric(
        "Customers Profiled",
        f"{summary['customers_profiled']:,}",
    )
    print_metric(
        "Positioning Zones Profiled",
        (
            f"{summary['positioning_zones_profiled']:,}"
        ),
    )
    print_metric(
        "Extreme Position Customers",
        (
            f"{summary['extreme_position_customers']:,}"
        ),
    )
    print_metric(
        "Average Positioning Confidence",
        (
            f"{summary['average_positioning_confidence']:.2f}%"
        ),
    )
    print_metric(
        "Customer Positioning Output",
        summary[
            "customer_output_path"
        ],
    )

    print_subsection(
        "Positioning Zone Profiles"
    )

    display_dataframe(
        zone_profiles_df,
        rows=len(
            zone_profiles_df
        ),
    )

    return {
        "customer_output": customer_output_df,
        "positioned_df": positioned_df,
        "zone_profiles": zone_profiles_df,
        "dominant_dimension_summary": (
            dominant_dimension_summary
        ),
        "strategic_status_summary": (
            strategic_status_summary
        ),
        "summary": summary,
    }


# =============================================================================
# PART 13: EXECUTIVE SUMMARY
# =============================================================================

def build_executive_summary(
    integration_results: dict,
    quadrant_results: dict,
    positioning_zone_results: dict,
    business_overlay_results: dict,
    competitive_space_results: dict,
    customer_profile_results: dict,
) -> dict:
    """Build the final executive perceptual-mapping assessment."""

    print_section("STEP 10: BUILD EXECUTIVE PERCEPTUAL-MAPPING SUMMARY")

    print_purpose(
        "Consolidate map structure, positioning zones, business overlays, "
        "whitespace, crowded territories, and customer profiles into a concise "
        "decision-oriented assessment."
    )

    zone_summary = positioning_zone_results[
        "zone_summary"
    ]

    quadrant_summary = quadrant_results[
        "pca_quadrant_summary"
    ]

    strategic_status_summary = (
        customer_profile_results[
            "strategic_status_summary"
        ]
    )

    largest_zone = (
        zone_summary
        .sort_values(
            "Customer_Count",
            ascending=False,
        )
        .iloc[0]
    )

    most_distinct_zone = (
        zone_summary
        .sort_values(
            "Average_Distance",
            ascending=False,
        )
        .iloc[0]
    )

    largest_quadrant = (
        quadrant_summary
        .sort_values(
            "Customer_Count",
            ascending=False,
        )
        .iloc[0]
    )

    whitespace_cells = (
        competitive_space_results[
            "whitespace_cells"
        ]
    )

    crowded_cells = (
        competitive_space_results[
            "crowded_cells"
        ]
    )

    overlay_summary = (
        business_overlay_results[
            "overlay_summary"
        ]
    )

    recommendations = []

    if len(whitespace_cells) > 0:
        recommendations.append(
            "Evaluate underrepresented perceptual cells as potential whitespace "
            "for differentiated campaigns, product propositions, or customer "
            "experiences."
        )

    if len(crowded_cells) > 0:
        recommendations.append(
            "Avoid undifferentiated mass targeting in crowded positioning "
            "territories unless the campaign has a clear value proposition."
        )

    recommendations.append(
        "Use PCA coordinates for stable customer-map placement and factor "
        "scores for strategic interpretation of the underlying positioning "
        "constructs."
    )

    recommendations.append(
        "Prioritize customers with strong or extreme positioning intensity for "
        "highly tailored messaging because their behavioral orientation is more "
        "distinct."
    )

    if not overlay_summary.empty:
        recommendations.append(
            "Allocate campaign investment by comparing positioning-zone size "
            "with revenue, profit, satisfaction, engagement, and retention-risk "
            "performance rather than using customer volume alone."
        )

    executive_summary = {
        "customers_mapped": int(
            integration_results[
                "summary"
            ][
                "customers_integrated"
            ]
        ),
        "pca_dimensions_available": int(
            integration_results[
                "summary"
            ][
                "pca_dimensions"
            ]
        ),
        "factor_dimensions_available": int(
            integration_results[
                "summary"
            ][
                "factor_dimensions"
            ]
        ),
        "positioning_zones": int(
            positioning_zone_results[
                "selected_zone_count"
            ]
        ),
        "largest_positioning_zone": (
            largest_zone[
                "Positioning_Zone"
            ]
        ),
        "largest_zone_customers": int(
            largest_zone[
                "Customer_Count"
            ]
        ),
        "largest_zone_share_pct": float(
            largest_zone[
                "Customer_Share_Pct"
            ]
        ),
        "most_distinct_positioning_zone": (
            most_distinct_zone[
                "Positioning_Zone"
            ]
        ),
        "most_distinct_zone_average_distance": float(
            most_distinct_zone[
                "Average_Distance"
            ]
        ),
        "largest_pca_quadrant": (
            largest_quadrant[
                "PCA_Quadrant"
            ]
        ),
        "largest_pca_quadrant_customers": int(
            largest_quadrant[
                "Customer_Count"
            ]
        ),
        "whitespace_cells": int(
            len(
                whitespace_cells
            )
        ),
        "crowded_cells": int(
            len(
                crowded_cells
            )
        ),
        "business_metrics_available": int(
            len(
                business_overlay_results[
                    "available_metrics"
                ]
            )
        ),
        "extreme_position_customers": int(
            customer_profile_results[
                "summary"
            ][
                "extreme_position_customers"
            ]
        ),
        "average_positioning_confidence": float(
            customer_profile_results[
                "summary"
            ][
                "average_positioning_confidence"
            ]
        ),
        "managerial_recommendations": (
            recommendations
        ),
    }

    save_json(
        executive_summary,
        RESULT_FOLDERS[
            "executive_summary"
        ]
        / "executive_perceptual_mapping_summary.json",
    )

    recommendation_df = pd.DataFrame(
        {
            "Recommendation_Number": (
                np.arange(
                    1,
                    len(
                        recommendations
                    )
                    + 1,
                )
            ),
            "Managerial_Recommendation": (
                recommendations
            ),
        }
    )

    recommendation_df.to_csv(
        RESULT_FOLDERS[
            "executive_summary"
        ]
        / "managerial_recommendations.csv",
        index=False,
    )

    print_metric(
        "Customers Mapped",
        (
            f"{executive_summary['customers_mapped']:,}"
        ),
    )
    print_metric(
        "Positioning Zones",
        (
            f"{executive_summary['positioning_zones']:,}"
        ),
    )
    print_metric(
        "Largest Positioning Zone",
        (
            executive_summary[
                "largest_positioning_zone"
            ]
        ),
    )
    print_metric(
        "Largest Zone Share",
        (
            f"{executive_summary['largest_zone_share_pct']:.2f}%"
        ),
    )
    print_metric(
        "Whitespace Cells",
        (
            f"{executive_summary['whitespace_cells']:,}"
        ),
    )
    print_metric(
        "Crowded Cells",
        (
            f"{executive_summary['crowded_cells']:,}"
        ),
    )

    print_subsection(
        "Managerial Recommendations"
    )

    display_dataframe(
        recommendation_df,
        rows=len(
            recommendation_df
        ),
    )

    return {
        "summary": executive_summary,
        "recommendations": (
            recommendation_df
        ),
        "strategic_status_summary": (
            strategic_status_summary
        ),
    }


# =============================================================================
# PART 14: EXECUTIVE DASHBOARD
# =============================================================================

def create_executive_dashboard(
    integration_results: dict,
    dimension_results: dict,
    quadrant_results: dict,
    positioning_zone_results: dict,
    business_overlay_results: dict,
    competitive_space_results: dict,
    customer_profile_results: dict,
    executive_results: dict,
) -> None:
    """Create a standalone executive perceptual-mapping dashboard."""

    print_section("STEP 11: CREATE EXECUTIVE PERCEPTUAL-MAPPING DASHBOARD")

    print_purpose(
        "Combine map dimensions, strategic quadrants, positioning zones, "
        "business performance, whitespace, customer profiles, and managerial "
        "recommendations into one standalone HTML dashboard."
    )

    summary = executive_results[
        "summary"
    ]

    dimension_table = (
        dimension_results[
            "selection_table"
        ]
    )

    pca_quadrant_summary = (
        quadrant_results[
            "pca_quadrant_summary"
        ]
    )

    factor_quadrant_summary = (
        quadrant_results[
            "factor_quadrant_summary"
        ]
    )

    zone_summary = positioning_zone_results[
        "zone_summary"
    ]

    overlay_summary = (
        business_overlay_results[
            "overlay_summary"
        ]
    )

    whitespace_cells = (
        competitive_space_results[
            "whitespace_cells"
        ]
    )

    crowded_cells = (
        competitive_space_results[
            "crowded_cells"
        ]
    )

    strategic_status_summary = (
        customer_profile_results[
            "strategic_status_summary"
        ]
    )

    dominant_dimension_summary = (
        customer_profile_results[
            "dominant_dimension_summary"
        ]
    )

    recommendations = executive_results[
        "recommendations"
    ]

    dashboard_html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1.0"
    >

    <title>{PROJECT_NAME} - Perceptual Mapping</title>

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
            max-width: 1080px;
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
            Enterprise customer perceptual mapping across principal components,
            latent factors, strategic quadrants, positioning zones, business
            outcomes, customer density, whitespace opportunities, and
            differentiated customer profiles.
        </p>
    </div>

    <div class="container">

        <div class="section">
            <h2>Executive KPI Overview</h2>

            <div class="kpi-grid">

                <div class="kpi-card">
                    <div class="kpi-label">
                        Customers Mapped
                    </div>

                    <div class="kpi-value">
                        {summary['customers_mapped']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        PCA Dimensions
                    </div>

                    <div class="kpi-value">
                        {summary['pca_dimensions_available']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Factor Dimensions
                    </div>

                    <div class="kpi-value">
                        {summary['factor_dimensions_available']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Positioning Zones
                    </div>

                    <div class="kpi-value">
                        {summary['positioning_zones']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Largest Zone Share
                    </div>

                    <div class="kpi-value">
                        {summary['largest_zone_share_pct']:.1f}%
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Whitespace Cells
                    </div>

                    <div class="kpi-value">
                        {summary['whitespace_cells']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Crowded Cells
                    </div>

                    <div class="kpi-value">
                        {summary['crowded_cells']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Extreme Positions
                    </div>

                    <div class="kpi-value">
                        {summary['extreme_position_customers']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Business Metrics
                    </div>

                    <div class="kpi-value">
                        {summary['business_metrics_available']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Average Positioning Confidence
                    </div>

                    <div class="kpi-value">
                        {summary['average_positioning_confidence']:.1f}%
                    </div>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>Primary Map Dimensions</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dimension_table,
                    max_rows=10,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Positioning Zone Overview</h2>

            <div class="insight-box">
                <p>
                    The largest positioning zone is
                    <strong>
                        {summary['largest_positioning_zone']}
                    </strong>,
                    representing
                    <strong>
                        {summary['largest_zone_customers']:,}
                    </strong>
                    customers and
                    <strong>
                        {summary['largest_zone_share_pct']:.2f}%
                    </strong>
                    of the mapped customer population.
                </p>

                <p>
                    The most distinctive territory is
                    <strong>
                        {summary['most_distinct_positioning_zone']}
                    </strong>,
                    with an average distance from the map center of
                    <strong>
                        {summary['most_distinct_zone_average_distance']:.3f}
                    </strong>.
                </p>
            </div>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    zone_summary,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Strategic Quadrants</h2>

            <div class="two-column">

                <div>
                    <h3>PCA Quadrants</h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            pca_quadrant_summary,
                            max_rows=10,
                        )}
                    </div>
                </div>

                <div>
                    <h3>Factor Quadrants</h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            factor_quadrant_summary,
                            max_rows=10,
                        )}
                    </div>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>Business Performance by Position</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    overlay_summary,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Whitespace Opportunities</h2>

            <div class="warning-box">
                <p>
                    Whitespace cells contain relatively few customers. These
                    areas may represent differentiated customer needs,
                    underserved behavioral positions, or lower-priority spaces.
                    Commercial feasibility should be evaluated before action.
                </p>
            </div>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    whitespace_cells,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Crowded Positioning Territories</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    crowded_cells,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Strategic Positioning Status</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    strategic_status_summary,
                    max_rows=15,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Dominant Customer Dimensions</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dominant_dimension_summary,
                    max_rows=30,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Managerial Recommendations</h2>

            <div class="recommendation-box">
                <div class="table-wrapper">
                    {dataframe_to_html_table(
                        recommendations,
                        max_rows=20,
                    )}
                </div>
            </div>
        </div>

        <div class="section">
            <h2>Governed Output</h2>

            <div class="insight-box">
                <p>
                    <strong>
                        Customer positioning output:
                    </strong>
                </p>

                <p>
                    data/processed/customer_perceptual_positioning_output.csv
                </p>

                <p>
                    This customer-level file contains PCA scores, factor scores,
                    quadrants, map distance, positioning intensity, positioning
                    zones, density status, dominant dimensions, strategic
                    positioning status, and available business metrics.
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
# PART 15: EXECUTIVE CONSOLE SUMMARY
# =============================================================================

def print_executive_console_summary(
    executive_results: dict,
    positioning_zone_results: dict,
    business_overlay_results: dict,
    customer_profile_results: dict,
) -> None:
    """Print the final perceptual-mapping assessment."""

    print_section("EXECUTIVE PERCEPTUAL-MAPPING SUMMARY")

    summary = executive_results[
        "summary"
    ]

    print_metric(
        "Customers Mapped",
        f"{summary['customers_mapped']:,}",
    )
    print_metric(
        "PCA Dimensions Available",
        (
            f"{summary['pca_dimensions_available']:,}"
        ),
    )
    print_metric(
        "Factor Dimensions Available",
        (
            f"{summary['factor_dimensions_available']:,}"
        ),
    )
    print_metric(
        "Positioning Zones",
        (
            f"{summary['positioning_zones']:,}"
        ),
    )
    print_metric(
        "Best Zone Silhouette Score",
        (
            f"{positioning_zone_results['summary']['best_silhouette_score']:.4f}"
        ),
    )
    print_metric(
        "Largest Positioning Zone",
        (
            summary[
                "largest_positioning_zone"
            ]
        ),
    )
    print_metric(
        "Largest Zone Customers",
        (
            f"{summary['largest_zone_customers']:,}"
        ),
    )
    print_metric(
        "Largest Zone Share",
        (
            f"{summary['largest_zone_share_pct']:.2f}%"
        ),
    )
    print_metric(
        "Most Distinct Positioning Zone",
        (
            summary[
                "most_distinct_positioning_zone"
            ]
        ),
    )
    print_metric(
        "Largest PCA Quadrant",
        (
            summary[
                "largest_pca_quadrant"
            ]
        ),
    )
    print_metric(
        "Whitespace Cells",
        (
            f"{summary['whitespace_cells']:,}"
        ),
    )
    print_metric(
        "Crowded Cells",
        (
            f"{summary['crowded_cells']:,}"
        ),
    )
    print_metric(
        "Business Metrics Available",
        (
            f"{len(business_overlay_results['available_metrics']):,}"
        ),
    )
    print_metric(
        "Extreme Position Customers",
        (
            f"{summary['extreme_position_customers']:,}"
        ),
    )
    print_metric(
        "Average Positioning Confidence",
        (
            f"{summary['average_positioning_confidence']:.2f}%"
        ),
    )
    print_metric(
        "Customer Positioning Output",
        (
            customer_profile_results[
                "summary"
            ][
                "customer_output_path"
            ]
        ),
    )


# =============================================================================
# PART 16: RUNTIME SUMMARY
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
        RESULT_FOLDERS[
            "runtime"
        ]
        / "src04_runtime.csv",
        index=False,
    )

    return runtime_df


# =============================================================================
# PART 17: MAIN EXECUTION WORKFLOW
# =============================================================================

def main() -> None:
    """
    Execute the complete customer perceptual-mapping workflow.

    Execution order:
        1. Load and integrate analytical data
        2. Select primary map dimensions
        3. Create PCA perceptual map
        4. Create factor perceptual map
        5. Analyze strategic quadrants
        6. Discover positioning zones
        7. Create business overlays
        8. Analyze competitive positioning space
        9. Build customer positioning profiles
        10. Build executive summary
        11. Create executive dashboard
        12. Save runtime results
    """

    script_start_time = perf_counter()

    runtime_summary: dict[
        str,
        float,
    ] = {}

    print_section(
        f"{PROJECT_NAME.upper()} - PERCEPTUAL MAPPING"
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
        "Maximum Visualization Points",
        f"{MAX_MAP_POINTS:,}",
    )

    try:
        create_project_folders()

        integration_results = (
            run_timed_step(
                "01_load_and_integrate_data",
                runtime_summary,
                load_and_integrate_data,
            )
        )

        dimension_results = (
            run_timed_step(
                "02_choose_primary_dimensions",
                runtime_summary,
                choose_primary_dimensions,
                integration_results,
            )
        )

        run_timed_step(
            "03_create_pca_perceptual_map",
            runtime_summary,
            create_pca_perceptual_map,
            integration_results,
            dimension_results,
        )

        run_timed_step(
            "04_create_factor_perceptual_map",
            runtime_summary,
            create_factor_perceptual_map,
            integration_results,
            dimension_results,
        )

        quadrant_results = (
            run_timed_step(
                "05_analyze_quadrants",
                runtime_summary,
                analyze_quadrants,
                integration_results,
                dimension_results,
            )
        )

        positioning_zone_results = (
            run_timed_step(
                "06_create_positioning_zones",
                runtime_summary,
                create_positioning_zones,
                quadrant_results,
                dimension_results,
            )
        )

        business_overlay_results = (
            run_timed_step(
                "07_create_business_overlays",
                runtime_summary,
                create_business_overlays,
                positioning_zone_results,
                dimension_results,
            )
        )

        competitive_space_results = (
            run_timed_step(
                "08_analyze_competitive_space",
                runtime_summary,
                analyze_competitive_space,
                business_overlay_results,
                dimension_results,
            )
        )

        customer_profile_results = (
            run_timed_step(
                "09_create_customer_profiles",
                runtime_summary,
                create_customer_positioning_profiles,
                competitive_space_results,
                integration_results,
                dimension_results,
            )
        )

        executive_results = (
            run_timed_step(
                "10_build_executive_summary",
                runtime_summary,
                build_executive_summary,
                integration_results,
                quadrant_results,
                positioning_zone_results,
                business_overlay_results,
                competitive_space_results,
                customer_profile_results,
            )
        )

        run_timed_step(
            "11_create_executive_dashboard",
            runtime_summary,
            create_executive_dashboard,
            integration_results,
            dimension_results,
            quadrant_results,
            positioning_zone_results,
            business_overlay_results,
            competitive_space_results,
            customer_profile_results,
            executive_results,
        )

        print_executive_console_summary(
            executive_results=(
                executive_results
            ),
            positioning_zone_results=(
                positioning_zone_results
            ),
            business_overlay_results=(
                business_overlay_results
            ),
            customer_profile_results=(
                customer_profile_results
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
            rows=len(
                runtime_df
            ),
        )

        print_section("PROCESS COMPLETED")

        print_metric(
            "Status",
            "SUCCESS",
        )
        print_metric(
            "Customer Positioning Output",
            str(
                CUSTOMER_POSITIONING_OUTPUT_PATH.relative_to(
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
            "python src/05_customer_positioning.py"
        )

    except Exception as error:
        total_runtime_seconds = (
            perf_counter()
            - script_start_time
        )

        if runtime_summary:
            save_runtime_summary(
                runtime_summary=(
                    runtime_summary
                ),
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
# PART 18: SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()

