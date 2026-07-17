"""
Project: Ecommerce Customer Positioning Analytics
File: 05_customer_positioning.py
Purpose:
Transform perceptual-map outputs into actionable customer positioning profiles,
strategic customer groups, targeting priorities, value-risk matrices, campaign
recommendations, customer-level business scores, and executive-ready outputs.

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
SCRIPT_NAME = "05_customer_positioning.py"
AUTHOR = "Abdoulaye Diop"

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

PERCEPTUAL_POSITIONING_PATH = (
    PROCESSED_DATA_DIR
    / "customer_perceptual_positioning_output.csv"
)

MODELING_DATA_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_modeling_dataset.csv"
)

FINAL_CUSTOMER_POSITIONING_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_output.csv"
)

CUSTOMER_TARGETING_OUTPUT_PATH = (
    PROCESSED_DATA_DIR
    / "customer_targeting_recommendations.csv"
)

RESULT_FOLDERS = {
    "data_integration": (
        RESULTS_DIR
        / "src05_01_data_integration"
    ),
    "positioning_scores": (
        RESULTS_DIR
        / "src05_02_positioning_scores"
    ),
    "strategic_groups": (
        RESULTS_DIR
        / "src05_03_strategic_customer_groups"
    ),
    "value_risk": (
        RESULTS_DIR
        / "src05_04_value_risk_analysis"
    ),
    "targeting": (
        RESULTS_DIR
        / "src05_05_targeting_recommendations"
    ),
    "personas": (
        RESULTS_DIR
        / "src05_06_customer_personas"
    ),
    "opportunities": (
        RESULTS_DIR
        / "src05_07_growth_opportunities"
    ),
    "executive_summary": (
        RESULTS_DIR
        / "src05_08_executive_summary"
    ),
    "runtime": (
        RESULTS_DIR
        / "src05_09_runtime"
    ),
}

FIGURE_FOLDERS = {
    "positioning_scores": (
        FIGURES_DIR
        / "src05_01_positioning_scores"
    ),
    "strategic_groups": (
        FIGURES_DIR
        / "src05_02_strategic_customer_groups"
    ),
    "value_risk": (
        FIGURES_DIR
        / "src05_03_value_risk_analysis"
    ),
    "targeting": (
        FIGURES_DIR
        / "src05_04_targeting_recommendations"
    ),
    "personas": (
        FIGURES_DIR
        / "src05_05_customer_personas"
    ),
    "opportunities": (
        FIGURES_DIR
        / "src05_06_growth_opportunities"
    ),
    "executive_summary": (
        FIGURES_DIR
        / "src05_07_executive_summary"
    ),
}

EXECUTIVE_DASHBOARD_PATH = (
    FIGURE_FOLDERS["executive_summary"]
    / "customer_positioning_dashboard.html"
)

MIN_STRATEGIC_GROUPS = 3
MAX_STRATEGIC_GROUPS = 8

HIGH_PERCENTILE = 0.75
VERY_HIGH_PERCENTILE = 0.90
LOW_PERCENTILE = 0.25

MAX_VISUALIZATION_POINTS = 25_000

BUSINESS_METRIC_CANDIDATES = {
    "revenue": [
        "Total_Revenue_USD",
        "Revenue_USD",
        "Customer_Revenue_USD",
        "Lifetime_Revenue_USD",
        "Total_Spend_USD",
        "Monetary_Value",
    ],
    "profit": [
        "Customer_Profit_USD",
        "Total_Profit_USD",
        "Profit_USD",
        "Campaign_Profit_USD",
        "Gross_Profit_USD",
        "Net_Profit_USD",
        "Profitability",
        "Profitability_Score",
    ],
    "orders": [
        "Total_Orders",
        "Order_Count",
        "Purchase_Frequency",
        "Frequency",
    ],
    "retention_risk": [
        "Retention_Risk",
        "Retention_Risk_Score",
        "Churn_Risk",
        "Churn_Probability",
        "At_Risk_Score",
    ],
    "satisfaction": [
        "Average_Rating",
        "Satisfaction_Score",
        "Customer_Satisfaction",
        "Review_Rating",
        "Advocacy_Score",
    ],
    "engagement": [
        "Digital_Engagement",
        "Digital_Engagement_Score",
        "Engagement_Score",
        "Website_Engagement_Score",
    ],
    "loyalty": [
        "Brand_Loyalty",
        "Brand_Loyalty_Score",
        "Loyalty_Score",
        "Repeat_Purchase_Rate",
    ],
    "price_sensitivity": [
        "Price_Sensitivity",
        "Price_Sensitivity_Score",
        "Discount_Dependency",
        "Discount_Usage_Rate",
    ],
    "marketing_responsiveness": [
        "Marketing_Responsiveness",
        "Marketing_Responsiveness_Score",
        "Campaign_Response_Rate",
        "Conversion_Rate",
    ],
    "customer_value": [
        "Customer_Value_Orientation",
        "Customer_Value_Score",
        "Customer_Lifetime_Value",
        "CLV",
    ],
    "premium_orientation": [
        "Premium_Orientation",
        "Premium_Orientation_Score",
        "Premium_Preference",
    ],
    "innovation_preference": [
        "Innovation_Preference",
        "Innovation_Preference_Score",
    ],
    "sustainability": [
        "Sustainability_Orientation",
        "Sustainability_Orientation_Score",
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


def print_metric(label: str, value) -> None:
    """Print an aligned metric."""

    print(f"{label:<58}: {value}")


def print_purpose(purpose: str) -> None:
    """Print the purpose of an analytical step."""

    print("\nPurpose:")
    print(purpose)


def create_project_folders() -> None:
    """Create all required output folders."""

    PROCESSED_DATA_DIR.mkdir(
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
    """Run a function and store elapsed time."""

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
    """Save a dictionary as JSON."""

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
    """Save a Plotly figure as HTML."""

    figure.write_html(
        output_path,
        include_plotlyjs="cdn",
        full_html=True,
    )


def clean_name(value: str) -> str:
    """Convert technical names into readable labels."""

    return (
        str(value)
        .replace("_", " ")
        .replace("Pct", "%")
        .replace("Avg", "Average")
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


def percentile_score(
    series: pd.Series,
) -> pd.Series:
    """Convert a numeric series to a zero-to-100 percentile score."""

    numeric_series = safe_numeric_series(
        series
    )

    return (
        numeric_series.rank(
            method="average",
            pct=True,
        )
        * 100
    )


def inverse_percentile_score(
    series: pd.Series,
) -> pd.Series:
    """Return an inverse percentile score where low raw values are favorable."""

    return (
        100
        - percentile_score(
            series
        )
    )


def find_first_existing_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """Return the first matching column."""

    for column in candidates:
        if column in dataframe.columns:
            return column

    return None


def identify_business_metrics(
    dataframe: pd.DataFrame,
) -> dict[str, str]:
    """Identify available business metric columns."""

    available_metrics = {}

    for metric_name, candidates in (
        BUSINESS_METRIC_CANDIDATES.items()
    ):
        matching_column = (
            find_first_existing_column(
                dataframe,
                candidates,
            )
        )

        if matching_column is not None:
            available_metrics[
                metric_name
            ] = matching_column

    return available_metrics


def round_numeric_columns(
    dataframe: pd.DataFrame,
    decimals: int = 4,
) -> pd.DataFrame:
    """Round numerical dataframe columns."""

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
        dataframe.head(rows)
    )

    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        260,
        "display.max_colwidth",
        65,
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
    """Convert a dataframe to a formatted HTML table."""

    if dataframe is None or dataframe.empty:
        return (
            "<p class='empty-message'>"
            "No records were available."
            "</p>"
        )

    table_df = round_numeric_columns(
        dataframe.head(max_rows)
    )

    return table_df.to_html(
        index=False,
        border=0,
        classes="analytics-table",
        escape=True,
    )


def sample_for_visualization(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Create a deterministic visualization sample."""

    if len(dataframe) <= MAX_VISUALIZATION_POINTS:
        return dataframe.copy()

    return dataframe.sample(
        n=MAX_VISUALIZATION_POINTS,
        random_state=RANDOM_STATE,
    )


def classify_percentile(
    score_series: pd.Series,
) -> pd.Series:
    """Classify percentile scores."""

    return pd.Series(
        np.select(
            [
                score_series >= 90,
                score_series >= 75,
                score_series >= 50,
                score_series >= 25,
            ],
            [
                "Very High",
                "High",
                "Moderate",
                "Low",
            ],
            default="Very Low",
        ),
        index=score_series.index,
    )


# =============================================================================
# PART 4: LOAD AND INTEGRATE CUSTOMER POSITIONING DATA
# =============================================================================

def load_customer_positioning_data() -> dict:
    """Load perceptual positioning output and modeling attributes."""

    print_section("STEP 1: LOAD CUSTOMER POSITIONING DATA")

    print_purpose(
        "Load customer perceptual-map assignments and integrate all available "
        "customer value, profitability, engagement, loyalty, satisfaction, "
        "responsiveness, and risk attributes."
    )

    if not PERCEPTUAL_POSITIONING_PATH.exists():
        raise FileNotFoundError(
            f"Required file not found: {PERCEPTUAL_POSITIONING_PATH}\n\n"
            "Run the following script first:\n"
            "python src/04_perceptual_mapping.py"
        )

    positioning_df = pd.read_csv(
        PERCEPTUAL_POSITIONING_PATH,
        low_memory=False,
    )

    if "Customer_ID" not in positioning_df.columns:
        raise ValueError(
            "Customer_ID is missing from the perceptual positioning output."
        )

    if MODELING_DATA_PATH.exists():
        modeling_df = pd.read_csv(
            MODELING_DATA_PATH,
            low_memory=False,
        )

        if "Customer_ID" not in modeling_df.columns:
            raise ValueError(
                "Customer_ID is missing from the modeling dataset."
            )

        duplicate_modeling_columns = [
            column
            for column in modeling_df.columns
            if (
                column != "Customer_ID"
                and column in positioning_df.columns
            )
        ]

        modeling_df = modeling_df.drop(
            columns=duplicate_modeling_columns,
            errors="ignore",
        )

        customer_df = positioning_df.merge(
            modeling_df,
            on="Customer_ID",
            how="left",
            validate="one_to_one",
        )
    else:
        customer_df = positioning_df.copy()

    business_metrics = (
        identify_business_metrics(
            customer_df
        )
    )

    for column in business_metrics.values():
        customer_df[column] = (
            safe_numeric_series(
                customer_df[column]
            )
        )

    integration_summary = {
        "customers": int(
            len(customer_df)
        ),
        "columns": int(
            customer_df.shape[1]
        ),
        "duplicate_customers": int(
            customer_df[
                "Customer_ID"
            ].duplicated().sum()
        ),
        "missing_customer_ids": int(
            customer_df[
                "Customer_ID"
            ].isna().sum()
        ),
        "available_business_metrics": int(
            len(business_metrics)
        ),
        "business_metric_mapping": (
            business_metrics
        ),
    }

    customer_df.to_csv(
        RESULT_FOLDERS[
            "data_integration"
        ]
        / "integrated_customer_positioning_dataset.csv",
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
        "Customers Loaded",
        f"{len(customer_df):,}",
    )
    print_metric(
        "Integrated Columns",
        f"{customer_df.shape[1]:,}",
    )
    print_metric(
        "Business Metrics Available",
        f"{len(business_metrics):,}",
    )

    for metric_name, column in (
        business_metrics.items()
    ):
        print_metric(
            clean_name(metric_name),
            column,
        )

    return {
        "customer_df": customer_df,
        "business_metrics": (
            business_metrics
        ),
        "summary": integration_summary,
    }


# =============================================================================
# PART 5: POSITIONING AND BUSINESS SCORE ENGINEERING
# =============================================================================

def create_positioning_scores(
    integration_results: dict,
) -> dict:
    """Create governed customer positioning and commercial priority scores."""

    print_section("STEP 2: CREATE CUSTOMER POSITIONING SCORES")

    print_purpose(
        "Convert available customer attributes and perceptual-map indicators "
        "into standardized value, growth, engagement, loyalty, risk, "
        "differentiation, and targeting-priority scores."
    )

    customer_df = integration_results[
        "customer_df"
    ].copy()

    metrics = integration_results[
        "business_metrics"
    ]

    score_components: dict[str, pd.Series] = {}

    if "revenue" in metrics:
        score_components[
            "Revenue_Score"
        ] = percentile_score(
            customer_df[
                metrics["revenue"]
            ]
        )

    if "profit" in metrics:
        score_components[
            "Profit_Score"
        ] = percentile_score(
            customer_df[
                metrics["profit"]
            ]
        )

    if "orders" in metrics:
        score_components[
            "Order_Frequency_Score"
        ] = percentile_score(
            customer_df[
                metrics["orders"]
            ]
        )

    if "customer_value" in metrics:
        score_components[
            "Customer_Value_Score"
        ] = percentile_score(
            customer_df[
                metrics["customer_value"]
            ]
        )

    if "engagement" in metrics:
        score_components[
            "Engagement_Score"
        ] = percentile_score(
            customer_df[
                metrics["engagement"]
            ]
        )

    if "loyalty" in metrics:
        score_components[
            "Loyalty_Score"
        ] = percentile_score(
            customer_df[
                metrics["loyalty"]
            ]
        )

    if "satisfaction" in metrics:
        score_components[
            "Satisfaction_Score"
        ] = percentile_score(
            customer_df[
                metrics["satisfaction"]
            ]
        )

    if "marketing_responsiveness" in metrics:
        score_components[
            "Marketing_Response_Score"
        ] = percentile_score(
            customer_df[
                metrics[
                    "marketing_responsiveness"
                ]
            ]
        )

    if "premium_orientation" in metrics:
        score_components[
            "Premium_Orientation_Score"
        ] = percentile_score(
            customer_df[
                metrics[
                    "premium_orientation"
                ]
            ]
        )

    if "innovation_preference" in metrics:
        score_components[
            "Innovation_Score"
        ] = percentile_score(
            customer_df[
                metrics[
                    "innovation_preference"
                ]
            ]
        )

    if "sustainability" in metrics:
        score_components[
            "Sustainability_Score"
        ] = percentile_score(
            customer_df[
                metrics[
                    "sustainability"
                ]
            ]
        )

    if "price_sensitivity" in metrics:
        score_components[
            "Price_Flexibility_Score"
        ] = inverse_percentile_score(
            customer_df[
                metrics[
                    "price_sensitivity"
                ]
            ]
        )

    if "retention_risk" in metrics:
        score_components[
            "Retention_Stability_Score"
        ] = inverse_percentile_score(
            customer_df[
                metrics[
                    "retention_risk"
                ]
            ]
        )

        score_components[
            "Retention_Risk_Score"
        ] = percentile_score(
            customer_df[
                metrics[
                    "retention_risk"
                ]
            ]
        )

    for score_name, score_series in (
        score_components.items()
    ):
        customer_df[
            score_name
        ] = score_series

    value_candidates = [
        column
        for column in [
            "Revenue_Score",
            "Profit_Score",
            "Order_Frequency_Score",
            "Customer_Value_Score",
        ]
        if column in customer_df.columns
    ]

    relationship_candidates = [
        column
        for column in [
            "Engagement_Score",
            "Loyalty_Score",
            "Satisfaction_Score",
            "Retention_Stability_Score",
        ]
        if column in customer_df.columns
    ]

    growth_candidates = [
        column
        for column in [
            "Marketing_Response_Score",
            "Innovation_Score",
            "Premium_Orientation_Score",
            "Sustainability_Score",
            "Price_Flexibility_Score",
        ]
        if column in customer_df.columns
    ]

    if value_candidates:
        customer_df[
            "Commercial_Value_Score"
        ] = customer_df[
            value_candidates
        ].mean(axis=1)
    else:
        customer_df[
            "Commercial_Value_Score"
        ] = 50.0

    if relationship_candidates:
        customer_df[
            "Relationship_Strength_Score"
        ] = customer_df[
            relationship_candidates
        ].mean(axis=1)
    else:
        customer_df[
            "Relationship_Strength_Score"
        ] = 50.0

    if growth_candidates:
        customer_df[
            "Growth_Potential_Score"
        ] = customer_df[
            growth_candidates
        ].mean(axis=1)
    else:
        customer_df[
            "Growth_Potential_Score"
        ] = 50.0

    if (
        "Positioning_Confidence_Score"
        in customer_df.columns
    ):
        customer_df[
            "Differentiation_Score"
        ] = safe_numeric_series(
            customer_df[
                "Positioning_Confidence_Score"
            ]
        )
    elif (
        "PCA_Distance_From_Origin"
        in customer_df.columns
    ):
        customer_df[
            "Differentiation_Score"
        ] = percentile_score(
            customer_df[
                "PCA_Distance_From_Origin"
            ]
        )
    else:
        customer_df[
            "Differentiation_Score"
        ] = 50.0

    if "Retention_Risk_Score" not in customer_df.columns:
        customer_df[
            "Retention_Risk_Score"
        ] = 50.0

    customer_df[
        "Business_Score"
    ] = (
        customer_df[
            "Commercial_Value_Score"
        ]
        * 0.35
        + customer_df[
            "Relationship_Strength_Score"
        ]
        * 0.25
        + customer_df[
            "Growth_Potential_Score"
        ]
        * 0.20
        + customer_df[
            "Differentiation_Score"
        ]
        * 0.10
        + (
            100
            - customer_df[
                "Retention_Risk_Score"
            ]
        )
        * 0.10
    )

    customer_df[
        "Targeting_Priority_Score"
    ] = (
        customer_df[
            "Commercial_Value_Score"
        ]
        * 0.30
        + customer_df[
            "Growth_Potential_Score"
        ]
        * 0.25
        + customer_df[
            "Relationship_Strength_Score"
        ]
        * 0.20
        + customer_df[
            "Differentiation_Score"
        ]
        * 0.10
        + customer_df[
            "Retention_Risk_Score"
        ]
        * 0.15
    )

    customer_df[
        "Business_Score_Level"
    ] = classify_percentile(
        customer_df[
            "Business_Score"
        ]
    )

    customer_df[
        "Targeting_Priority"
    ] = pd.Series(
        np.select(
            [
                customer_df[
                    "Targeting_Priority_Score"
                ]
                >= 80,
                customer_df[
                    "Targeting_Priority_Score"
                ]
                >= 65,
                customer_df[
                    "Targeting_Priority_Score"
                ]
                >= 50,
                customer_df[
                    "Targeting_Priority_Score"
                ]
                >= 35,
            ],
            [
                "Priority 1: Immediate",
                "Priority 2: High",
                "Priority 3: Moderate",
                "Priority 4: Low",
            ],
            default="Priority 5: Monitor",
        ),
        index=customer_df.index,
    )

    score_columns = [
        column
        for column in customer_df.columns
        if column.endswith(
            "_Score"
        )
    ]

    score_summary = (
        customer_df[
            score_columns
        ]
        .describe()
        .T
        .reset_index()
        .rename(
            columns={
                "index": "Score"
            }
        )
    )

    score_summary.to_csv(
        RESULT_FOLDERS[
            "positioning_scores"
        ]
        / "customer_positioning_score_summary.csv",
        index=False,
    )

    customer_df[
        [
            "Customer_ID",
            *score_columns,
            "Business_Score_Level",
            "Targeting_Priority",
        ]
    ].to_csv(
        RESULT_FOLDERS[
            "positioning_scores"
        ]
        / "customer_positioning_scores.csv",
        index=False,
    )

    score_long_df = customer_df[
        [
            "Customer_ID",
            "Commercial_Value_Score",
            "Relationship_Strength_Score",
            "Growth_Potential_Score",
            "Differentiation_Score",
            "Retention_Risk_Score",
            "Business_Score",
            "Targeting_Priority_Score",
        ]
    ].melt(
        id_vars=[
            "Customer_ID"
        ],
        var_name="Score",
        value_name="Value",
    )

    score_figure = px.box(
        score_long_df,
        x="Score",
        y="Value",
        color="Score",
        points=False,
        title="Customer Positioning Score Distributions",
    )

    score_figure.update_layout(
        title_x=0.5,
        height=700,
        xaxis_title="Positioning Score",
        yaxis_title="Score",
        xaxis_tickangle=-25,
        legend=dict(
            orientation="h",
            y=-1.18,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=170,
            b=160,
        ),
    )

    save_plotly_figure(
        score_figure,
        FIGURE_FOLDERS[
            "positioning_scores"
        ]
        / "positioning_score_distributions.html",
    )

    priority_summary = (
        customer_df[
            "Targeting_Priority"
        ]
        .value_counts()
        .rename_axis(
            "Targeting_Priority"
        )
        .reset_index(
            name="Customer_Count"
        )
    )

    priority_summary[
        "Customer_Share_Pct"
    ] = (
        priority_summary[
            "Customer_Count"
        ]
        / len(customer_df)
        * 100
    )

    priority_summary.to_csv(
        RESULT_FOLDERS[
            "positioning_scores"
        ]
        / "targeting_priority_summary.csv",
        index=False,
    )

    summary = {
        "customers_scored": int(
            len(customer_df)
        ),
        "positioning_scores_created": int(
            len(score_columns)
        ),
        "average_business_score": float(
            customer_df[
                "Business_Score"
            ].mean()
        ),
        "average_targeting_priority_score": float(
            customer_df[
                "Targeting_Priority_Score"
            ].mean()
        ),
        "immediate_priority_customers": int(
            customer_df[
                "Targeting_Priority"
            ].eq(
                "Priority 1: Immediate"
            ).sum()
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "positioning_scores"
        ]
        / "positioning_score_summary.json",
    )

    print_metric(
        "Customers Scored",
        f"{len(customer_df):,}",
    )
    print_metric(
        "Positioning Scores Created",
        f"{len(score_columns):,}",
    )
    print_metric(
        "Average Business Score",
        f"{summary['average_business_score']:.2f}",
    )
    print_metric(
        "Immediate Priority Customers",
        (
            f"{summary['immediate_priority_customers']:,}"
        ),
    )

    return {
        "customer_df": customer_df,
        "score_summary": score_summary,
        "priority_summary": (
            priority_summary
        ),
        "summary": summary,
    }


# =============================================================================
# PART 6: STRATEGIC CUSTOMER GROUP DISCOVERY
# =============================================================================

def select_strategic_group_count(
    feature_df: pd.DataFrame,
) -> tuple[int, pd.DataFrame]:
    """Select the number of strategic groups using silhouette score."""

    evaluation_records = []

    maximum_groups = min(
        MAX_STRATEGIC_GROUPS,
        len(feature_df) - 1,
    )

    minimum_groups = min(
        MIN_STRATEGIC_GROUPS,
        maximum_groups,
    )

    for group_count in range(
        minimum_groups,
        maximum_groups + 1,
    ):
        model = KMeans(
            n_clusters=group_count,
            random_state=RANDOM_STATE,
            n_init=30,
        )

        labels = model.fit_predict(
            feature_df
        )

        score = silhouette_score(
            feature_df,
            labels,
            sample_size=min(
                len(feature_df),
                10_000,
            ),
            random_state=RANDOM_STATE,
        )

        evaluation_records.append(
            {
                "Strategic_Group_Count": (
                    group_count
                ),
                "Silhouette_Score": score,
                "Inertia": model.inertia_,
            }
        )

    evaluation_df = pd.DataFrame(
        evaluation_records
    )

    best_group_count = int(
        evaluation_df.sort_values(
            [
                "Silhouette_Score",
                "Strategic_Group_Count",
            ],
            ascending=[
                False,
                True,
            ],
        ).iloc[0][
            "Strategic_Group_Count"
        ]
    )

    return (
        best_group_count,
        evaluation_df,
    )


def create_strategic_customer_groups(
    scoring_results: dict,
) -> dict:
    """Create customer groups from business and positioning scores."""

    print_section("STEP 3: CREATE STRATEGIC CUSTOMER GROUPS")

    print_purpose(
        "Identify commercially meaningful customer groups using customer value, "
        "relationship strength, growth potential, differentiation, and "
        "retention risk."
    )

    customer_df = scoring_results[
        "customer_df"
    ].copy()

    clustering_features = [
        "Commercial_Value_Score",
        "Relationship_Strength_Score",
        "Growth_Potential_Score",
        "Differentiation_Score",
        "Retention_Risk_Score",
    ]

    clustering_df = customer_df[
        clustering_features
    ].copy()

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        clustering_df
    )

    scaled_df = pd.DataFrame(
        scaled_features,
        columns=clustering_features,
        index=customer_df.index,
    )

    (
        selected_group_count,
        evaluation_df,
    ) = select_strategic_group_count(
        scaled_df
    )

    group_model = KMeans(
        n_clusters=selected_group_count,
        random_state=RANDOM_STATE,
        n_init=50,
    )

    customer_df[
        "Strategic_Group_ID"
    ] = (
        group_model.fit_predict(
            scaled_df
        )
        + 1
    )

    raw_group_profile = (
        customer_df
        .groupby(
            "Strategic_Group_ID"
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_Commercial_Value=(
                "Commercial_Value_Score",
                "mean",
            ),
            Average_Relationship_Strength=(
                "Relationship_Strength_Score",
                "mean",
            ),
            Average_Growth_Potential=(
                "Growth_Potential_Score",
                "mean",
            ),
            Average_Differentiation=(
                "Differentiation_Score",
                "mean",
            ),
            Average_Retention_Risk=(
                "Retention_Risk_Score",
                "mean",
            ),
            Average_Business_Score=(
                "Business_Score",
                "mean",
            ),
            Average_Targeting_Priority=(
                "Targeting_Priority_Score",
                "mean",
            ),
        )
        .reset_index()
    )

    raw_group_profile[
        "Customer_Share_Pct"
    ] = (
        raw_group_profile[
            "Customer_Count"
        ]
        / len(customer_df)
        * 100
    )

    group_name_records = []

    for _, row in (
        raw_group_profile.iterrows()
    ):
        value = row[
            "Average_Commercial_Value"
        ]

        growth = row[
            "Average_Growth_Potential"
        ]

        relationship = row[
            "Average_Relationship_Strength"
        ]

        risk = row[
            "Average_Retention_Risk"
        ]

        differentiation = row[
            "Average_Differentiation"
        ]

        if (
            value >= 65
            and relationship >= 60
            and risk < 50
        ):
            group_name = (
                "High-Value Loyal Advocates"
            )
        elif (
            value >= 65
            and risk >= 60
        ):
            group_name = (
                "High-Value At-Risk Customers"
            )
        elif (
            growth >= 65
            and value < 65
        ):
            group_name = (
                "Emerging Growth Prospects"
            )
        elif (
            differentiation >= 65
            and growth >= 55
        ):
            group_name = (
                "Distinctive Innovation Seekers"
            )
        elif (
            relationship >= 60
            and value < 55
        ):
            group_name = (
                "Engaged Relationship Builders"
            )
        elif (
            value < 40
            and relationship < 40
        ):
            group_name = (
                "Low-Engagement Value Seekers"
            )
        else:
            group_name = (
                "Mainstream Opportunity Customers"
            )

        group_name_records.append(
            {
                "Strategic_Group_ID": int(
                    row[
                        "Strategic_Group_ID"
                    ]
                ),
                "Strategic_Group": (
                    group_name
                ),
            }
        )

    group_name_df = pd.DataFrame(
        group_name_records
    )

    duplicate_group_names = (
        group_name_df[
            "Strategic_Group"
        ].duplicated(
            keep=False
        )
    )

    group_name_df.loc[
        duplicate_group_names,
        "Strategic_Group",
    ] = (
        group_name_df.loc[
            duplicate_group_names,
            "Strategic_Group",
        ]
        + " - Group "
        + group_name_df.loc[
            duplicate_group_names,
            "Strategic_Group_ID",
        ].astype(str)
    )

    customer_df = customer_df.merge(
        group_name_df,
        on="Strategic_Group_ID",
        how="left",
        validate="many_to_one",
    )

    group_profile_df = (
        raw_group_profile.merge(
            group_name_df,
            on="Strategic_Group_ID",
            how="left",
            validate="one_to_one",
        )
    )

    evaluation_df.to_csv(
        RESULT_FOLDERS[
            "strategic_groups"
        ]
        / "strategic_group_model_evaluation.csv",
        index=False,
    )

    group_profile_df.to_csv(
        RESULT_FOLDERS[
            "strategic_groups"
        ]
        / "strategic_group_profiles.csv",
        index=False,
    )

    customer_df[
        [
            "Customer_ID",
            "Strategic_Group_ID",
            "Strategic_Group",
        ]
    ].to_csv(
        RESULT_FOLDERS[
            "strategic_groups"
        ]
        / "customer_strategic_group_assignments.csv",
        index=False,
    )

    evaluation_figure = px.line(
        evaluation_df,
        x="Strategic_Group_Count",
        y="Silhouette_Score",
        markers=True,
        title="Strategic Customer Group Selection",
    )

    evaluation_figure.add_vline(
        x=selected_group_count,
        line_dash="dash",
        annotation_text=(
            f"Selected groups: "
            f"{selected_group_count}"
        ),
        annotation_position="top",
    )

    evaluation_figure.update_layout(
        title_x=0.5,
        height=620,
        xaxis_title="Strategic Group Count",
        yaxis_title="Silhouette Score",
        xaxis=dict(
            dtick=1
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
        ),
    )

    save_plotly_figure(
        evaluation_figure,
        FIGURE_FOLDERS[
            "strategic_groups"
        ]
        / "strategic_group_selection.html",
    )

    visual_df = sample_for_visualization(
        customer_df
    )

    x_column = (
        "PC_1"
        if "PC_1" in visual_df.columns
        else "Commercial_Value_Score"
    )

    y_column = (
        "PC_2"
        if "PC_2" in visual_df.columns
        else "Growth_Potential_Score"
    )

    group_map_figure = px.scatter(
        visual_df,
        x=x_column,
        y=y_column,
        color="Strategic_Group",
        hover_data=[
            "Customer_ID",
            "Business_Score",
            "Targeting_Priority",
        ],
        title="Strategic Customer Groups",
        opacity=0.70,
    )

    group_map_figure.add_hline(
        y=0
        if y_column.startswith("PC_")
        else visual_df[y_column].median(),
        line_dash="dot",
    )

    group_map_figure.add_vline(
        x=0
        if x_column.startswith("PC_")
        else visual_df[x_column].median(),
        line_dash="dot",
    )

    group_map_figure.update_layout(
        title_x=0.5,
        height=800,
        xaxis_title=clean_name(
            x_column
        ),
        yaxis_title=clean_name(
            y_column
        ),
        legend=dict(
            orientation="h",
            y=-1.20,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=190,
        ),
    )

    save_plotly_figure(
        group_map_figure,
        FIGURE_FOLDERS[
            "strategic_groups"
        ]
        / "strategic_customer_group_map.html",
    )

    largest_group = (
        group_profile_df
        .sort_values(
            "Customer_Count",
            ascending=False,
        )
        .iloc[0]
    )

    highest_value_group = (
        group_profile_df
        .sort_values(
            "Average_Commercial_Value",
            ascending=False,
        )
        .iloc[0]
    )

    summary = {
        "selected_group_count": int(
            selected_group_count
        ),
        "best_silhouette_score": float(
            evaluation_df[
                "Silhouette_Score"
            ].max()
        ),
        "largest_group": (
            largest_group[
                "Strategic_Group"
            ]
        ),
        "largest_group_customers": int(
            largest_group[
                "Customer_Count"
            ]
        ),
        "highest_value_group": (
            highest_value_group[
                "Strategic_Group"
            ]
        ),
        "highest_value_group_score": float(
            highest_value_group[
                "Average_Commercial_Value"
            ]
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "strategic_groups"
        ]
        / "strategic_group_summary.json",
    )

    print_metric(
        "Strategic Groups",
        selected_group_count,
    )
    print_metric(
        "Best Silhouette Score",
        (
            f"{summary['best_silhouette_score']:.4f}"
        ),
    )
    print_metric(
        "Largest Strategic Group",
        summary[
            "largest_group"
        ],
    )
    print_metric(
        "Highest-Value Strategic Group",
        summary[
            "highest_value_group"
        ],
    )

    print_subsection(
        "Strategic Customer Group Profiles"
    )

    display_dataframe(
        group_profile_df,
        rows=len(
            group_profile_df
        ),
    )

    return {
        "customer_df": customer_df,
        "group_profiles": (
            group_profile_df
        ),
        "evaluation": evaluation_df,
        "summary": summary,
    }


# =============================================================================
# PART 7: VALUE-RISK POSITIONING ANALYSIS
# =============================================================================

def analyze_value_risk_positioning(
    strategic_group_results: dict,
) -> dict:
    """Create a customer value-risk matrix."""

    print_section("STEP 4: ANALYZE CUSTOMER VALUE AND RETENTION RISK")

    print_purpose(
        "Classify customers according to commercial value and retention risk so "
        "the business can separate protection, growth, nurture, and low-priority "
        "strategies."
    )

    customer_df = strategic_group_results[
        "customer_df"
    ].copy()

    value_median = customer_df[
        "Commercial_Value_Score"
    ].median()

    risk_median = customer_df[
        "Retention_Risk_Score"
    ].median()

    customer_df[
        "Value_Risk_Segment"
    ] = np.select(
        [
            (
                customer_df[
                    "Commercial_Value_Score"
                ]
                >= value_median
            )
            & (
                customer_df[
                    "Retention_Risk_Score"
                ]
                >= risk_median
            ),
            (
                customer_df[
                    "Commercial_Value_Score"
                ]
                >= value_median
            )
            & (
                customer_df[
                    "Retention_Risk_Score"
                ]
                < risk_median
            ),
            (
                customer_df[
                    "Commercial_Value_Score"
                ]
                < value_median
            )
            & (
                customer_df[
                    "Retention_Risk_Score"
                ]
                >= risk_median
            ),
        ],
        [
            "Protect: High Value / High Risk",
            "Grow: High Value / Low Risk",
            "Recover: Lower Value / High Risk",
        ],
        default=(
            "Nurture: Lower Value / Low Risk"
        ),
    )

    customer_df[
        "Retention_Action_Priority"
    ] = np.select(
        [
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Protect: High Value / High Risk"
            ),
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Recover: Lower Value / High Risk"
            ),
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Grow: High Value / Low Risk"
            ),
        ],
        [
            "Immediate Retention Intervention",
            "Automated Win-Back Campaign",
            "Loyalty and Cross-Sell Program",
        ],
        default=(
            "Low-Cost Nurture Journey"
        ),
    )

    value_risk_summary = (
        customer_df
        .groupby(
            [
                "Value_Risk_Segment",
                "Retention_Action_Priority",
            ],
            dropna=False,
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_Commercial_Value=(
                "Commercial_Value_Score",
                "mean",
            ),
            Average_Retention_Risk=(
                "Retention_Risk_Score",
                "mean",
            ),
            Average_Business_Score=(
                "Business_Score",
                "mean",
            ),
            Average_Targeting_Priority=(
                "Targeting_Priority_Score",
                "mean",
            ),
        )
        .reset_index()
    )

    value_risk_summary[
        "Customer_Share_Pct"
    ] = (
        value_risk_summary[
            "Customer_Count"
        ]
        / len(customer_df)
        * 100
    )

    value_risk_summary.to_csv(
        RESULT_FOLDERS[
            "value_risk"
        ]
        / "value_risk_segment_summary.csv",
        index=False,
    )

    customer_df[
        [
            "Customer_ID",
            "Commercial_Value_Score",
            "Retention_Risk_Score",
            "Value_Risk_Segment",
            "Retention_Action_Priority",
        ]
    ].to_csv(
        RESULT_FOLDERS[
            "value_risk"
        ]
        / "customer_value_risk_assignments.csv",
        index=False,
    )

    visual_df = sample_for_visualization(
        customer_df
    )

    value_risk_figure = px.scatter(
        visual_df,
        x="Commercial_Value_Score",
        y="Retention_Risk_Score",
        color="Value_Risk_Segment",
        size="Targeting_Priority_Score",
        size_max=35,
        hover_data=[
            "Customer_ID",
            "Strategic_Group",
            "Retention_Action_Priority",
        ],
        title="Customer Value-Risk Positioning Matrix",
        opacity=0.72,
    )

    value_risk_figure.add_hline(
        y=risk_median,
        line_dash="dot",
        annotation_text="Median risk",
    )

    value_risk_figure.add_vline(
        x=value_median,
        line_dash="dot",
        annotation_text="Median value",
    )

    value_risk_figure.update_layout(
        title_x=0.5,
        height=800,
        xaxis_title="Commercial Value Score",
        yaxis_title="Retention Risk Score",
        legend=dict(
            orientation="h",
            y=1.20,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=190,
        ),
    )

    save_plotly_figure(
        value_risk_figure,
        FIGURE_FOLDERS[
            "value_risk"
        ]
        / "customer_value_risk_matrix.html",
    )

    protection_customers = customer_df[
        "Value_Risk_Segment"
    ].eq(
        "Protect: High Value / High Risk"
    ).sum()

    summary = {
        "value_median": float(
            value_median
        ),
        "risk_median": float(
            risk_median
        ),
        "protect_customers": int(
            protection_customers
        ),
        "grow_customers": int(
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Grow: High Value / Low Risk"
            ).sum()
        ),
        "recover_customers": int(
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Recover: Lower Value / High Risk"
            ).sum()
        ),
        "nurture_customers": int(
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Nurture: Lower Value / Low Risk"
            ).sum()
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "value_risk"
        ]
        / "value_risk_summary.json",
    )

    print_metric(
        "Protect Customers",
        f"{summary['protect_customers']:,}",
    )
    print_metric(
        "Grow Customers",
        f"{summary['grow_customers']:,}",
    )
    print_metric(
        "Recover Customers",
        f"{summary['recover_customers']:,}",
    )
    print_metric(
        "Nurture Customers",
        f"{summary['nurture_customers']:,}",
    )

    return {
        "customer_df": customer_df,
        "segment_summary": (
            value_risk_summary
        ),
        "summary": summary,
    }


# =============================================================================
# PART 8: TARGETING RECOMMENDATIONS
# =============================================================================

def create_targeting_recommendations(
    value_risk_results: dict,
) -> dict:
    """Create customer-level campaign and engagement recommendations."""

    print_section("STEP 5: CREATE CUSTOMER TARGETING RECOMMENDATIONS")

    print_purpose(
        "Translate customer value, growth, relationship, risk, price, premium, "
        "innovation, and positioning information into practical marketing "
        "recommendations."
    )

    customer_df = value_risk_results[
        "customer_df"
    ].copy()

    def determine_primary_objective(
        row: pd.Series,
    ) -> str:
        if (
            row[
                "Value_Risk_Segment"
            ]
            == "Protect: High Value / High Risk"
        ):
            return "Retention"

        if (
            row[
                "Value_Risk_Segment"
            ]
            == "Grow: High Value / Low Risk"
        ):
            return "Cross-Sell and Loyalty Growth"

        if (
            row[
                "Value_Risk_Segment"
            ]
            == "Recover: Lower Value / High Risk"
        ):
            return "Win-Back"

        if (
            row[
                "Growth_Potential_Score"
            ]
            >= 70
        ):
            return "Customer Development"

        return "Nurture"

    def determine_offer_strategy(
        row: pd.Series,
    ) -> str:
        premium_score = row.get(
            "Premium_Orientation_Score",
            50,
        )

        price_score = row.get(
            "Price_Flexibility_Score",
            50,
        )

        innovation_score = row.get(
            "Innovation_Score",
            50,
        )

        if (
            premium_score >= 70
            and price_score >= 60
        ):
            return "Premium Bundle or Exclusive Access"

        if innovation_score >= 70:
            return "New Product or Early-Access Offer"

        if price_score < 40:
            return "Value Bundle or Targeted Discount"

        return "Personalized Product Recommendation"

    def determine_channel_strategy(
        row: pd.Series,
    ) -> str:
        engagement = row.get(
            "Engagement_Score",
            50,
        )

        response = row.get(
            "Marketing_Response_Score",
            50,
        )

        if (
            engagement >= 70
            and response >= 70
        ):
            return "Personalized Email and On-Site Messaging"

        if engagement >= 70:
            return "Digital Retargeting and App Messaging"

        if response >= 70:
            return "Campaign Email and Promotional Outreach"

        return "Low-Frequency Omnichannel Nurture"

    def determine_contact_intensity(
        row: pd.Series,
    ) -> str:
        priority = row[
            "Targeting_Priority_Score"
        ]

        risk = row[
            "Retention_Risk_Score"
        ]

        if (
            priority >= 80
            or risk >= 85
        ):
            return "High"

        if priority >= 60:
            return "Moderate"

        return "Low"

    customer_df[
        "Primary_Marketing_Objective"
    ] = customer_df.apply(
        determine_primary_objective,
        axis=1,
    )

    customer_df[
        "Recommended_Offer_Strategy"
    ] = customer_df.apply(
        determine_offer_strategy,
        axis=1,
    )

    customer_df[
        "Recommended_Channel_Strategy"
    ] = customer_df.apply(
        determine_channel_strategy,
        axis=1,
    )

    customer_df[
        "Recommended_Contact_Intensity"
    ] = customer_df.apply(
        determine_contact_intensity,
        axis=1,
    )

    customer_df[
        "Recommended_Message"
    ] = np.select(
        [
            customer_df[
                "Primary_Marketing_Objective"
            ].eq(
                "Retention"
            ),
            customer_df[
                "Primary_Marketing_Objective"
            ].eq(
                "Cross-Sell and Loyalty Growth"
            ),
            customer_df[
                "Primary_Marketing_Objective"
            ].eq(
                "Win-Back"
            ),
            customer_df[
                "Primary_Marketing_Objective"
            ].eq(
                "Customer Development"
            ),
        ],
        [
            (
                "Reinforce customer value, acknowledge loyalty, and provide a "
                "relevant retention benefit."
            ),
            (
                "Highlight complementary products, loyalty benefits, and "
                "exclusive value."
            ),
            (
                "Address disengagement with a concise reactivation message and "
                "a relevant incentive."
            ),
            (
                "Introduce products and experiences aligned with the customer's "
                "emerging needs."
            ),
        ],
        default=(
            "Maintain awareness through relevant, low-pressure communication."
        ),
    )

    targeting_columns = [
        "Customer_ID",
        "Strategic_Group",
        "Value_Risk_Segment",
        "Business_Score",
        "Targeting_Priority_Score",
        "Targeting_Priority",
        "Primary_Marketing_Objective",
        "Recommended_Offer_Strategy",
        "Recommended_Channel_Strategy",
        "Recommended_Contact_Intensity",
        "Recommended_Message",
    ]

    for optional_column in [
        "Positioning_Zone",
        "Primary_Positioning_Profile",
        "Strategic_Positioning_Status",
        "Dominant_Dimension",
    ]:
        if optional_column in customer_df.columns:
            targeting_columns.append(
                optional_column
            )

    targeting_df = customer_df[
        targeting_columns
    ].sort_values(
        "Targeting_Priority_Score",
        ascending=False,
    )

    targeting_df.to_csv(
        CUSTOMER_TARGETING_OUTPUT_PATH,
        index=False,
    )

    targeting_df.to_csv(
        RESULT_FOLDERS[
            "targeting"
        ]
        / "customer_targeting_recommendations.csv",
        index=False,
    )

    objective_summary = (
        customer_df
        .groupby(
            "Primary_Marketing_Objective"
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_Business_Score=(
                "Business_Score",
                "mean",
            ),
            Average_Targeting_Priority=(
                "Targeting_Priority_Score",
                "mean",
            ),
            Average_Commercial_Value=(
                "Commercial_Value_Score",
                "mean",
            ),
            Average_Retention_Risk=(
                "Retention_Risk_Score",
                "mean",
            ),
        )
        .reset_index()
    )

    objective_summary[
        "Customer_Share_Pct"
    ] = (
        objective_summary[
            "Customer_Count"
        ]
        / len(customer_df)
        * 100
    )

    objective_summary.to_csv(
        RESULT_FOLDERS[
            "targeting"
        ]
        / "marketing_objective_summary.csv",
        index=False,
    )

    objective_figure = px.bar(
        objective_summary.sort_values(
            "Customer_Count",
            ascending=False,
        ),
        x="Primary_Marketing_Objective",
        y="Customer_Count",
        color="Primary_Marketing_Objective",
        text="Customer_Count",
        title="Customers by Primary Marketing Objective",
    )

    objective_figure.update_traces(
        textposition="outside",
    )

    objective_figure.update_layout(
        title_x=0.5,
        height=680,
        xaxis_title="Marketing Objective",
        yaxis_title="Customer Count",
        xaxis_tickangle=-25,
        legend=dict(
            orientation="h",
            y=-1.17,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=160,
            b=160,
        ),
    )

    save_plotly_figure(
        objective_figure,
        FIGURE_FOLDERS[
            "targeting"
        ]
        / "marketing_objective_distribution.html",
    )

    priority_figure = px.histogram(
        customer_df,
        x="Targeting_Priority_Score",
        color="Targeting_Priority",
        nbins=30,
        title="Customer Targeting Priority Distribution",
    )

    priority_figure.update_layout(
        title_x=0.5,
        height=650,
        xaxis_title="Targeting Priority Score",
        yaxis_title="Customer Count",
        legend=dict(
            orientation="h",
            y=-1.16,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=150,
        ),
    )

    save_plotly_figure(
        priority_figure,
        FIGURE_FOLDERS[
            "targeting"
        ]
        / "targeting_priority_distribution.html",
    )

    summary = {
        "customers_with_recommendations": int(
            len(targeting_df)
        ),
        "marketing_objectives": int(
            targeting_df[
                "Primary_Marketing_Objective"
            ].nunique()
        ),
        "offer_strategies": int(
            targeting_df[
                "Recommended_Offer_Strategy"
            ].nunique()
        ),
        "high_contact_intensity_customers": int(
            targeting_df[
                "Recommended_Contact_Intensity"
            ].eq(
                "High"
            ).sum()
        ),
        "targeting_output": str(
            CUSTOMER_TARGETING_OUTPUT_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "targeting"
        ]
        / "targeting_recommendation_summary.json",
    )

    print_metric(
        "Customers with Recommendations",
        (
            f"{summary['customers_with_recommendations']:,}"
        ),
    )
    print_metric(
        "Marketing Objectives",
        summary[
            "marketing_objectives"
        ],
    )
    print_metric(
        "Offer Strategies",
        summary[
            "offer_strategies"
        ],
    )
    print_metric(
        "High-Intensity Customers",
        (
            f"{summary['high_contact_intensity_customers']:,}"
        ),
    )

    return {
        "customer_df": customer_df,
        "targeting_df": targeting_df,
        "objective_summary": (
            objective_summary
        ),
        "summary": summary,
    }


# =============================================================================
# PART 9: CUSTOMER PERSONA DEVELOPMENT
# =============================================================================

def create_customer_personas(
    targeting_results: dict,
) -> dict:
    """Create strategic persona profiles from customer groups."""

    print_section("STEP 6: CREATE CUSTOMER PERSONAS")

    print_purpose(
        "Create recruiter-ready customer personas by summarizing the commercial, "
        "behavioral, positioning, risk, and targeting characteristics of each "
        "strategic group."
    )

    customer_df = targeting_results[
        "customer_df"
    ].copy()

    persona_aggregations = {
        "Customer_Count": (
            "Customer_ID",
            "count",
        ),
        "Average_Business_Score": (
            "Business_Score",
            "mean",
        ),
        "Average_Commercial_Value": (
            "Commercial_Value_Score",
            "mean",
        ),
        "Average_Relationship_Strength": (
            "Relationship_Strength_Score",
            "mean",
        ),
        "Average_Growth_Potential": (
            "Growth_Potential_Score",
            "mean",
        ),
        "Average_Differentiation": (
            "Differentiation_Score",
            "mean",
        ),
        "Average_Retention_Risk": (
            "Retention_Risk_Score",
            "mean",
        ),
        "Average_Targeting_Priority": (
            "Targeting_Priority_Score",
            "mean",
        ),
    }

    persona_df = (
        customer_df
        .groupby(
            "Strategic_Group",
            dropna=False,
        )
        .agg(
            **persona_aggregations
        )
        .reset_index()
    )

    persona_df[
        "Customer_Share_Pct"
    ] = (
        persona_df[
            "Customer_Count"
        ]
        / len(customer_df)
        * 100
    )

    mode_columns = [
        "Primary_Marketing_Objective",
        "Recommended_Offer_Strategy",
        "Recommended_Channel_Strategy",
        "Recommended_Contact_Intensity",
        "Value_Risk_Segment",
    ]

    for column in mode_columns:
        mode_df = (
            customer_df
            .groupby(
                "Strategic_Group"
            )[column]
            .agg(
                lambda series: (
                    series.mode().iloc[0]
                    if not series.mode().empty
                    else "Not Available"
                )
            )
            .reset_index()
            .rename(
                columns={
                    column: f"Primary_{column}"
                }
            )
        )

        persona_df = persona_df.merge(
            mode_df,
            on="Strategic_Group",
            how="left",
            validate="one_to_one",
        )

    persona_df[
        "Persona_Description"
    ] = (
        persona_df[
            "Strategic_Group"
        ]
        + " represent "
        + persona_df[
            "Customer_Share_Pct"
        ].round(1).astype(str)
        + "% of customers. Their average commercial value score is "
        + persona_df[
            "Average_Commercial_Value"
        ].round(1).astype(str)
        + ", growth potential is "
        + persona_df[
            "Average_Growth_Potential"
        ].round(1).astype(str)
        + ", and retention risk is "
        + persona_df[
            "Average_Retention_Risk"
        ].round(1).astype(str)
        + "."
    )

    persona_df[
        "Recommended_Strategy"
    ] = (
        "Objective: "
        + persona_df[
            "Primary_Primary_Marketing_Objective"
        ].astype(str)
        + ". Offer: "
        + persona_df[
            "Primary_Recommended_Offer_Strategy"
        ].astype(str)
        + ". Channel: "
        + persona_df[
            "Primary_Recommended_Channel_Strategy"
        ].astype(str)
        + "."
    )

    persona_df.to_csv(
        RESULT_FOLDERS[
            "personas"
        ]
        / "strategic_customer_personas.csv",
        index=False,
    )

    radar_metrics = [
        "Average_Commercial_Value",
        "Average_Relationship_Strength",
        "Average_Growth_Potential",
        "Average_Differentiation",
        "Average_Retention_Risk",
    ]

    radar_figure = go.Figure()

    for _, row in persona_df.iterrows():
        radar_values = [
            row[column]
            for column in radar_metrics
        ]

        radar_figure.add_trace(
            go.Scatterpolar(
                r=[
                    *radar_values,
                    radar_values[0],
                ],
                theta=[
                    *[
                        clean_name(
                            column.replace(
                                "Average_",
                                "",
                            )
                        )
                        for column in radar_metrics
                    ],
                    clean_name(
                        radar_metrics[
                            0
                        ].replace(
                            "Average_",
                            "",
                        )
                    ),
                ],
                fill="toself",
                name=row[
                    "Strategic_Group"
                ],
            )
        )

    radar_figure.update_layout(
        title="Strategic Customer Persona Profiles",
        title_x=0.5,
        height=800,
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[
                    0,
                    100,
                ],
            )
        ),
        legend=dict(
            orientation="h",
            y=-1.15,
            x=0.5,
            xanchor="center",
            yanchor="bottom",
        ),
        margin=dict(
            t=170,
        ),
    )

    save_plotly_figure(
        radar_figure,
        FIGURE_FOLDERS[
            "personas"
        ]
        / "strategic_customer_persona_radar.html",
    )

    summary = {
        "personas_created": int(
            len(persona_df)
        ),
        "largest_persona": (
            persona_df.sort_values(
                "Customer_Count",
                ascending=False,
            ).iloc[0][
                "Strategic_Group"
            ]
        ),
        "highest_business_score_persona": (
            persona_df.sort_values(
                "Average_Business_Score",
                ascending=False,
            ).iloc[0][
                "Strategic_Group"
            ]
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "personas"
        ]
        / "persona_summary.json",
    )

    print_metric(
        "Customer Personas Created",
        summary[
            "personas_created"
        ],
    )
    print_metric(
        "Largest Persona",
        summary[
            "largest_persona"
        ],
    )
    print_metric(
        "Highest Business Score Persona",
        summary[
            "highest_business_score_persona"
        ],
    )

    print_subsection(
        "Strategic Customer Personas"
    )

    display_dataframe(
        persona_df,
        rows=len(
            persona_df
        ),
    )

    return {
        "customer_df": customer_df,
        "personas": persona_df,
        "summary": summary,
    }


# =============================================================================
# PART 10: GROWTH OPPORTUNITY ANALYSIS
# =============================================================================

def analyze_growth_opportunities(
    persona_results: dict,
) -> dict:
    """Identify customer growth, retention, and monetization opportunities."""

    print_section("STEP 7: ANALYZE CUSTOMER GROWTH OPPORTUNITIES")

    print_purpose(
        "Prioritize customer opportunities according to growth potential, "
        "commercial value, relationship strength, retention risk, and targeting "
        "readiness."
    )

    customer_df = persona_results[
        "customer_df"
    ].copy()

    customer_df[
        "Growth_Opportunity_Score"
    ] = (
        customer_df[
            "Growth_Potential_Score"
        ]
        * 0.35
        + customer_df[
            "Commercial_Value_Score"
        ]
        * 0.25
        + customer_df[
            "Relationship_Strength_Score"
        ]
        * 0.15
        + customer_df[
            "Targeting_Priority_Score"
        ]
        * 0.15
        + (
            100
            - customer_df[
                "Retention_Risk_Score"
            ]
        )
        * 0.10
    )

    customer_df[
        "Retention_Opportunity_Score"
    ] = (
        customer_df[
            "Retention_Risk_Score"
        ]
        * 0.45
        + customer_df[
            "Commercial_Value_Score"
        ]
        * 0.35
        + customer_df[
            "Relationship_Strength_Score"
        ]
        * 0.20
    )

    customer_df[
        "Monetization_Opportunity_Score"
    ] = (
        customer_df[
            "Commercial_Value_Score"
        ]
        * 0.40
        + customer_df[
            "Growth_Potential_Score"
        ]
        * 0.25
        + customer_df[
            "Differentiation_Score"
        ]
        * 0.15
        + customer_df[
            "Relationship_Strength_Score"
        ]
        * 0.20
    )

    customer_df[
        "Primary_Opportunity_Type"
    ] = customer_df[
        [
            "Growth_Opportunity_Score",
            "Retention_Opportunity_Score",
            "Monetization_Opportunity_Score",
        ]
    ].idxmax(
        axis=1
    ).replace(
        {
            "Growth_Opportunity_Score": (
                "Growth Development"
            ),
            "Retention_Opportunity_Score": (
                "Retention Protection"
            ),
            "Monetization_Opportunity_Score": (
                "Monetization Expansion"
            ),
        }
    )

    customer_df[
        "Primary_Opportunity_Score"
    ] = customer_df[
        [
            "Growth_Opportunity_Score",
            "Retention_Opportunity_Score",
            "Monetization_Opportunity_Score",
        ]
    ].max(
        axis=1
    )

    customer_df[
        "Opportunity_Priority"
    ] = pd.Series(
        np.select(
            [
                customer_df[
                    "Primary_Opportunity_Score"
                ]
                >= 80,
                customer_df[
                    "Primary_Opportunity_Score"
                ]
                >= 65,
                customer_df[
                    "Primary_Opportunity_Score"
                ]
                >= 50,
            ],
            [
                "Immediate Opportunity",
                "High Opportunity",
                "Moderate Opportunity",
            ],
            default="Monitor",
        ),
        index=customer_df.index,
    )

    opportunity_summary = (
        customer_df
        .groupby(
            [
                "Primary_Opportunity_Type",
                "Opportunity_Priority",
            ],
            dropna=False,
        )
        .agg(
            Customer_Count=(
                "Customer_ID",
                "count",
            ),
            Average_Opportunity_Score=(
                "Primary_Opportunity_Score",
                "mean",
            ),
            Average_Business_Score=(
                "Business_Score",
                "mean",
            ),
            Average_Commercial_Value=(
                "Commercial_Value_Score",
                "mean",
            ),
            Average_Retention_Risk=(
                "Retention_Risk_Score",
                "mean",
            ),
        )
        .reset_index()
    )

    opportunity_summary[
        "Customer_Share_Pct"
    ] = (
        opportunity_summary[
            "Customer_Count"
        ]
        / len(customer_df)
        * 100
    )

    opportunity_summary.to_csv(
        RESULT_FOLDERS[
            "opportunities"
        ]
        / "growth_opportunity_summary.csv",
        index=False,
    )

    customer_df[
        [
            "Customer_ID",
            "Strategic_Group",
            "Growth_Opportunity_Score",
            "Retention_Opportunity_Score",
            "Monetization_Opportunity_Score",
            "Primary_Opportunity_Type",
            "Primary_Opportunity_Score",
            "Opportunity_Priority",
        ]
    ].sort_values(
        "Primary_Opportunity_Score",
        ascending=False,
    ).to_csv(
        RESULT_FOLDERS[
            "opportunities"
        ]
        / "customer_growth_opportunities.csv",
        index=False,
    )

    opportunity_figure = px.scatter(
        sample_for_visualization(
            customer_df
        ),
        x="Commercial_Value_Score",
        y="Growth_Potential_Score",
        color="Primary_Opportunity_Type",
        size="Primary_Opportunity_Score",
        size_max=35,
        hover_data=[
            "Customer_ID",
            "Strategic_Group",
            "Opportunity_Priority",
        ],
        title="Customer Growth Opportunity Map",
        opacity=0.72,
    )

    opportunity_figure.update_layout(
        title_x=0.5,
        height=800,
        xaxis_title="Commercial Value Score",
        yaxis_title="Growth Potential Score",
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
        opportunity_figure,
        FIGURE_FOLDERS[
            "opportunities"
        ]
        / "customer_growth_opportunity_map.html",
    )

    immediate_opportunities = int(
        customer_df[
            "Opportunity_Priority"
        ].eq(
            "Immediate Opportunity"
        ).sum()
    )

    summary = {
        "customers_assessed": int(
            len(customer_df)
        ),
        "immediate_opportunities": (
            immediate_opportunities
        ),
        "growth_development_customers": int(
            customer_df[
                "Primary_Opportunity_Type"
            ].eq(
                "Growth Development"
            ).sum()
        ),
        "retention_protection_customers": int(
            customer_df[
                "Primary_Opportunity_Type"
            ].eq(
                "Retention Protection"
            ).sum()
        ),
        "monetization_expansion_customers": int(
            customer_df[
                "Primary_Opportunity_Type"
            ].eq(
                "Monetization Expansion"
            ).sum()
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "opportunities"
        ]
        / "growth_opportunity_summary.json",
    )

    print_metric(
        "Immediate Opportunities",
        (
            f"{summary['immediate_opportunities']:,}"
        ),
    )
    print_metric(
        "Growth Development Customers",
        (
            f"{summary['growth_development_customers']:,}"
        ),
    )
    print_metric(
        "Retention Protection Customers",
        (
            f"{summary['retention_protection_customers']:,}"
        ),
    )
    print_metric(
        "Monetization Expansion Customers",
        (
            f"{summary['monetization_expansion_customers']:,}"
        ),
    )

    return {
        "customer_df": customer_df,
        "opportunity_summary": (
            opportunity_summary
        ),
        "summary": summary,
    }


# =============================================================================
# PART 11: FINAL CUSTOMER OUTPUT
# =============================================================================

def create_final_customer_output(
    opportunity_results: dict,
) -> dict:
    """Create the final governed customer positioning output."""

    print_section("STEP 8: CREATE FINAL CUSTOMER POSITIONING OUTPUT")

    print_purpose(
        "Create one customer-level output containing perceptual positioning, "
        "strategic group, value-risk status, commercial scores, opportunity "
        "priorities, and marketing recommendations."
    )

    customer_df = opportunity_results[
        "customer_df"
    ].copy()

    preferred_columns = [
        "Customer_ID",
        "Strategic_Group_ID",
        "Strategic_Group",
        "Positioning_Zone_ID",
        "Positioning_Zone",
        "Primary_Positioning_Profile",
        "Strategic_Positioning_Status",
        "Dominant_Dimension",
        "Dominant_Dimension_Score",
        "Commercial_Value_Score",
        "Relationship_Strength_Score",
        "Growth_Potential_Score",
        "Differentiation_Score",
        "Retention_Risk_Score",
        "Business_Score",
        "Business_Score_Level",
        "Targeting_Priority_Score",
        "Targeting_Priority",
        "Value_Risk_Segment",
        "Retention_Action_Priority",
        "Primary_Marketing_Objective",
        "Recommended_Offer_Strategy",
        "Recommended_Channel_Strategy",
        "Recommended_Contact_Intensity",
        "Recommended_Message",
        "Growth_Opportunity_Score",
        "Retention_Opportunity_Score",
        "Monetization_Opportunity_Score",
        "Primary_Opportunity_Type",
        "Primary_Opportunity_Score",
        "Opportunity_Priority",
    ]

    latent_columns = [
        column
        for column in customer_df.columns
        if (
            column.startswith("PC_")
            or column.startswith(
                "Factor_"
            )
        )
    ]

    output_columns = [
        column
        for column in [
            *preferred_columns,
            *latent_columns,
        ]
        if column in customer_df.columns
    ]

    remaining_business_columns = [
        column
        for column in customer_df.columns
        if (
            column not in output_columns
            and (
                column.endswith("_USD")
                or column.endswith("_Pct")
                or column.endswith("_Rate")
                or column.endswith("_Score")
                or column
                in [
                    "Total_Orders",
                    "Order_Count",
                    "Average_Rating",
                ]
            )
        )
    ]

    output_columns.extend(
        remaining_business_columns
    )

    output_columns = list(
        dict.fromkeys(
            output_columns
        )
    )

    final_output_df = customer_df[
        output_columns
    ].copy()

    final_output_df = (
        final_output_df
        .sort_values(
            [
                "Targeting_Priority_Score",
                "Business_Score",
            ],
            ascending=[
                False,
                False,
            ],
        )
    )

    final_output_df.to_csv(
        FINAL_CUSTOMER_POSITIONING_PATH,
        index=False,
    )

    final_output_df.to_csv(
        RESULT_FOLDERS[
            "executive_summary"
        ]
        / "final_customer_positioning_output.csv",
        index=False,
    )

    summary = {
        "customers_in_final_output": int(
            len(final_output_df)
        ),
        "columns_in_final_output": int(
            final_output_df.shape[1]
        ),
        "missing_values": int(
            final_output_df.isna().sum().sum()
        ),
        "duplicate_customers": int(
            final_output_df[
                "Customer_ID"
            ].duplicated().sum()
        ),
        "final_output_path": str(
            FINAL_CUSTOMER_POSITIONING_PATH.relative_to(
                PROJECT_ROOT
            )
        ),
    }

    save_json(
        summary,
        RESULT_FOLDERS[
            "executive_summary"
        ]
        / "final_output_summary.json",
    )

    print_metric(
        "Customers in Final Output",
        (
            f"{summary['customers_in_final_output']:,}"
        ),
    )
    print_metric(
        "Columns in Final Output",
        (
            f"{summary['columns_in_final_output']:,}"
        ),
    )
    print_metric(
        "Final Output",
        summary[
            "final_output_path"
        ],
    )

    return {
        "final_output": final_output_df,
        "summary": summary,
    }


# =============================================================================
# PART 12: EXECUTIVE SUMMARY AND DASHBOARD
# =============================================================================

def create_executive_summary(
    strategic_group_results: dict,
    value_risk_results: dict,
    targeting_results: dict,
    persona_results: dict,
    opportunity_results: dict,
    final_output_results: dict,
) -> dict:
    """Create the executive customer-positioning summary."""

    print_section("STEP 9: CREATE EXECUTIVE CUSTOMER POSITIONING SUMMARY")

    group_profiles = strategic_group_results[
        "group_profiles"
    ]

    value_risk_summary = value_risk_results[
        "segment_summary"
    ]

    objective_summary = targeting_results[
        "objective_summary"
    ]

    personas = persona_results[
        "personas"
    ]

    opportunity_summary = opportunity_results[
        "opportunity_summary"
    ]

    final_output = final_output_results[
        "final_output"
    ]

    top_business_group = (
        group_profiles.sort_values(
            "Average_Business_Score",
            ascending=False,
        ).iloc[0]
    )

    top_priority_group = (
        group_profiles.sort_values(
            "Average_Targeting_Priority",
            ascending=False,
        ).iloc[0]
    )

    summary = {
        "customers_positioned": int(
            len(final_output)
        ),
        "strategic_groups": int(
            group_profiles[
                "Strategic_Group"
            ].nunique()
        ),
        "top_business_group": (
            top_business_group[
                "Strategic_Group"
            ]
        ),
        "top_business_group_score": float(
            top_business_group[
                "Average_Business_Score"
            ]
        ),
        "top_priority_group": (
            top_priority_group[
                "Strategic_Group"
            ]
        ),
        "top_priority_group_score": float(
            top_priority_group[
                "Average_Targeting_Priority"
            ]
        ),
        "protect_customers": int(
            value_risk_results[
                "summary"
            ][
                "protect_customers"
            ]
        ),
        "immediate_priority_customers": int(
            final_output[
                "Targeting_Priority"
            ].eq(
                "Priority 1: Immediate"
            ).sum()
        ),
        "immediate_opportunities": int(
            opportunity_results[
                "summary"
            ][
                "immediate_opportunities"
            ]
        ),
        "average_business_score": float(
            final_output[
                "Business_Score"
            ].mean()
        ),
        "average_targeting_priority": float(
            final_output[
                "Targeting_Priority_Score"
            ].mean()
        ),
    }

    recommendations = [
        (
            "Prioritize high-value customers with elevated retention risk for "
            "immediate personalized intervention."
        ),
        (
            "Use strategic customer groups as the primary audience framework "
            "for campaign planning, creative development, and budget allocation."
        ),
        (
            "Use positioning zones and dominant dimensions to tailor messages "
            "to each customer group's behavioral orientation."
        ),
        (
            "Separate growth, retention, and monetization opportunities because "
            "the recommended commercial action differs by opportunity type."
        ),
        (
            "Evaluate campaign performance by strategic group, value-risk "
            "segment, positioning zone, and targeting priority."
        ),
    ]

    recommendation_df = pd.DataFrame(
        {
            "Recommendation_Number": (
                np.arange(
                    1,
                    len(recommendations) + 1,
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

    save_json(
        summary,
        RESULT_FOLDERS[
            "executive_summary"
        ]
        / "executive_customer_positioning_summary.json",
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

    <title>{PROJECT_NAME} - Customer Positioning</title>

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
            max-width: 1100px;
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
            font-size: 27px;
            font-weight: 700;
            color: #102a43;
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

        .recommendation-box {{
            border-left: 5px solid #2c8b57;
            background: #ecf8f0;
            padding: 20px 24px;
            border-radius: 8px;
        }}

        .insight-box {{
            border-left: 5px solid #2673a8;
            background: #eef6fb;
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
    </style>
</head>

<body>

    <div class="hero">
        <h1>{PROJECT_NAME}</h1>

        <p>
            Enterprise customer positioning framework combining perceptual
            mapping, customer value, relationship strength, growth potential,
            retention risk, strategic groups, personas, targeting priorities,
            and commercial opportunity analysis.
        </p>
    </div>

    <div class="container">

        <div class="section">
            <h2>Executive KPI Overview</h2>

            <div class="kpi-grid">

                <div class="kpi-card">
                    <div class="kpi-label">
                        Customers Positioned
                    </div>

                    <div class="kpi-value">
                        {summary['customers_positioned']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Strategic Groups
                    </div>

                    <div class="kpi-value">
                        {summary['strategic_groups']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Protect Customers
                    </div>

                    <div class="kpi-value">
                        {summary['protect_customers']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Immediate Targeting Priority
                    </div>

                    <div class="kpi-value">
                        {summary['immediate_priority_customers']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Immediate Opportunities
                    </div>

                    <div class="kpi-value">
                        {summary['immediate_opportunities']:,}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Average Business Score
                    </div>

                    <div class="kpi-value">
                        {summary['average_business_score']:.1f}
                    </div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">
                        Average Targeting Priority
                    </div>

                    <div class="kpi-value">
                        {summary['average_targeting_priority']:.1f}
                    </div>
                </div>

            </div>
        </div>

        <div class="section">
            <h2>Executive Assessment</h2>

            <div class="insight-box">
                <p>
                    The highest-scoring commercial group is
                    <strong>
                        {summary['top_business_group']}
                    </strong>
                    with an average business score of
                    <strong>
                        {summary['top_business_group_score']:.2f}
                    </strong>.
                </p>

                <p>
                    The highest targeting-priority group is
                    <strong>
                        {summary['top_priority_group']}
                    </strong>
                    with an average targeting-priority score of
                    <strong>
                        {summary['top_priority_group_score']:.2f}
                    </strong>.
                </p>
            </div>
        </div>

        <div class="section">
            <h2>Strategic Customer Groups</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    group_profiles,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Value-Risk Segments</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    value_risk_summary,
                    max_rows=15,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Marketing Objectives</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    objective_summary,
                    max_rows=15,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Strategic Customer Personas</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    personas,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Growth Opportunities</h2>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    opportunity_summary,
                    max_rows=20,
                )}
            </div>
        </div>

        <div class="section">
            <h2>Managerial Recommendations</h2>

            <div class="recommendation-box">
                <div class="table-wrapper">
                    {dataframe_to_html_table(
                        recommendation_df,
                        max_rows=20,
                    )}
                </div>
            </div>
        </div>

        <div class="section">
            <h2>Governed Outputs</h2>

            <div class="insight-box">
                <p>
                    <strong>
                        Final customer positioning output:
                    </strong><br>
                    data/processed/customer_positioning_output.csv
                </p>

                <p>
                    <strong>
                        Customer targeting recommendations:
                    </strong><br>
                    data/processed/customer_targeting_recommendations.csv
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

    print_metric(
        "Top Business Group",
        summary[
            "top_business_group"
        ],
    )
    print_metric(
        "Top Priority Group",
        summary[
            "top_priority_group"
        ],
    )
    print_metric(
        "Immediate Priority Customers",
        (
            f"{summary['immediate_priority_customers']:,}"
        ),
    )

    return {
        "summary": summary,
        "recommendations": (
            recommendation_df
        ),
    }


# =============================================================================
# PART 13: RUNTIME SUMMARY
# =============================================================================

def save_runtime_summary(
    runtime_summary: dict[str, float],
    total_runtime_seconds: float,
) -> pd.DataFrame:
    """Save section-level and total runtime."""

    runtime_records = []

    for step_name, seconds in (
        runtime_summary.items()
    ):
        runtime_records.append(
            {
                "Step": step_name,
                "Runtime_Seconds": seconds,
                "Runtime_Minutes": (
                    seconds / 60
                ),
                "Runtime_Formatted": str(
                    timedelta(
                        seconds=round(
                            seconds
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
                total_runtime_seconds
                / 60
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
        / "src05_runtime.csv",
        index=False,
    )

    return runtime_df


# =============================================================================
# PART 14: MAIN EXECUTION WORKFLOW
# =============================================================================

def main() -> None:
    """
    Execute the complete customer-positioning workflow.

    Execution order:
        1. Load perceptual positioning data
        2. Create positioning and business scores
        3. Discover strategic customer groups
        4. Analyze customer value and retention risk
        5. Create targeting recommendations
        6. Create customer personas
        7. Analyze customer growth opportunities
        8. Create final customer positioning output
        9. Create executive summary and dashboard
        10. Save runtime results
    """

    script_start_time = perf_counter()

    runtime_summary: dict[
        str,
        float,
    ] = {}

    print_section(
        f"{PROJECT_NAME.upper()} - CUSTOMER POSITIONING"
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

        integration_results = (
            run_timed_step(
                "01_load_customer_positioning_data",
                runtime_summary,
                load_customer_positioning_data,
            )
        )

        scoring_results = (
            run_timed_step(
                "02_create_positioning_scores",
                runtime_summary,
                create_positioning_scores,
                integration_results,
            )
        )

        strategic_group_results = (
            run_timed_step(
                "03_create_strategic_customer_groups",
                runtime_summary,
                create_strategic_customer_groups,
                scoring_results,
            )
        )

        value_risk_results = (
            run_timed_step(
                "04_analyze_value_risk_positioning",
                runtime_summary,
                analyze_value_risk_positioning,
                strategic_group_results,
            )
        )

        targeting_results = (
            run_timed_step(
                "05_create_targeting_recommendations",
                runtime_summary,
                create_targeting_recommendations,
                value_risk_results,
            )
        )

        persona_results = (
            run_timed_step(
                "06_create_customer_personas",
                runtime_summary,
                create_customer_personas,
                targeting_results,
            )
        )

        opportunity_results = (
            run_timed_step(
                "07_analyze_growth_opportunities",
                runtime_summary,
                analyze_growth_opportunities,
                persona_results,
            )
        )

        final_output_results = (
            run_timed_step(
                "08_create_final_customer_output",
                runtime_summary,
                create_final_customer_output,
                opportunity_results,
            )
        )

        executive_results = (
            run_timed_step(
                "09_create_executive_summary",
                runtime_summary,
                create_executive_summary,
                strategic_group_results,
                value_risk_results,
                targeting_results,
                persona_results,
                opportunity_results,
                final_output_results,
            )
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

        print_section(
            "EXECUTIVE CUSTOMER POSITIONING SUMMARY"
        )

        summary = executive_results[
            "summary"
        ]

        print_metric(
            "Customers Positioned",
            (
                f"{summary['customers_positioned']:,}"
            ),
        )
        print_metric(
            "Strategic Groups",
            (
                f"{summary['strategic_groups']:,}"
            ),
        )
        print_metric(
            "Top Business Group",
            summary[
                "top_business_group"
            ],
        )
        print_metric(
            "Protect Customers",
            (
                f"{summary['protect_customers']:,}"
            ),
        )
        print_metric(
            "Immediate Priority Customers",
            (
                f"{summary['immediate_priority_customers']:,}"
            ),
        )
        print_metric(
            "Immediate Opportunities",
            (
                f"{summary['immediate_opportunities']:,}"
            ),
        )
        print_metric(
            "Average Business Score",
            (
                f"{summary['average_business_score']:.2f}"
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
            "Final Customer Output",
            str(
                FINAL_CUSTOMER_POSITIONING_PATH.relative_to(
                    PROJECT_ROOT
                )
            ),
        )
        print_metric(
            "Targeting Recommendations",
            str(
                CUSTOMER_TARGETING_OUTPUT_PATH.relative_to(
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
            "python src/06_executive_dashboard.py"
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
# PART 15: SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()