"""
Project: Ecommerce Customer Positioning Analytics
File: 06_executive_dashboard.py
Purpose:
Assemble the final enterprise executive dashboard for the ecommerce customer
positioning analytics project. The dashboard consolidates data quality,
dimensionality reduction, perceptual mapping, strategic customer groups,
customer value, retention risk, targeting priorities, business opportunities,
managerial recommendations, and governed analytical outputs into one
standalone recruiter-ready HTML report.

Author: Abdoulaye Diop
"""

# =============================================================================
# PART 1: IMPORTS
# =============================================================================

from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from html import escape
from pathlib import Path
from time import perf_counter
import json
import re
import shutil
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

warnings.filterwarnings("ignore")


# =============================================================================
# PART 2: PROJECT CONFIGURATION
# =============================================================================

PROJECT_NAME = "Ecommerce Customer Positioning Analytics"
SCRIPT_NAME = "06_executive_dashboard.py"
AUTHOR = "Abdoulaye Diop"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

DASHBOARD_OUTPUT_DIR = (PROJECT_ROOT / "dashboard")


DASHBOARD_ASSET_DIR = (
    DASHBOARD_OUTPUT_DIR
    / "assets"
)

DASHBOARD_RESULT_DIR = (
    RESULTS_DIR
    / "src06_01_executive_dashboard"
)

RUNTIME_RESULT_DIR = (
    RESULTS_DIR
    / "src06_02_runtime"
)

EXECUTIVE_DASHBOARD_PATH = (
    DASHBOARD_OUTPUT_DIR
    / "executive_dashboard.html"
)

EXECUTIVE_SUMMARY_PATH = (
    DASHBOARD_RESULT_DIR
    / "executive_dashboard_summary.json"
)

DASHBOARD_MANIFEST_PATH = (
    DASHBOARD_RESULT_DIR
    / "dashboard_asset_manifest.csv"
)

RUNTIME_OUTPUT_PATH = (
    RUNTIME_RESULT_DIR
    / "src06_runtime.csv"
)

FINAL_CUSTOMER_POSITIONING_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_output.csv"
)

TARGETING_RECOMMENDATIONS_PATH = (
    PROCESSED_DATA_DIR
    / "customer_targeting_recommendations.csv"
)

PERCEPTUAL_POSITIONING_PATH = (
    PROCESSED_DATA_DIR
    / "customer_perceptual_positioning_output.csv"
)

PCA_READY_FEATURES_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_pca_ready_features.csv"
)

LATENT_DIMENSIONS_PATH = (
    PROCESSED_DATA_DIR
    / "customer_positioning_latent_dimensions.csv"
)

DATA_PREPARATION_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src01_01_data_preparation"
    / "data_preparation_summary.json",

    RESULTS_DIR
    / "src01_09_executive_summary"
    / "executive_data_preparation_summary.json",

    RESULTS_DIR
    / "src01_10_executive_summary"
    / "executive_data_preparation_summary.json",
]

DIAGNOSTIC_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src02_10_executive_summary"
    / "executive_diagnostics_summary.json",

    RESULTS_DIR
    / "src02_11_executive_summary"
    / "executive_diagnostics_summary.json",

    RESULTS_DIR
    / "src02_12_executive_summary"
    / "executive_diagnostics_summary.json",
]

PCA_FACTOR_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src03_10_executive_summary"
    / "executive_pca_factor_summary.json",

    RESULTS_DIR
    / "src03_11_executive_summary"
    / "executive_pca_factor_summary.json",

    RESULTS_DIR
    / "src03_12_executive_summary"
    / "executive_pca_factor_summary.json",
]

PERCEPTUAL_MAPPING_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src04_10_executive_summary"
    / "executive_perceptual_mapping_summary.json",
]

CUSTOMER_POSITIONING_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src05_08_executive_summary"
    / "executive_customer_positioning_summary.json",
]

STRATEGIC_GROUP_PROFILE_CANDIDATES = [
    RESULTS_DIR
    / "src05_03_strategic_customer_groups"
    / "strategic_group_profiles.csv",
]

VALUE_RISK_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src05_04_value_risk_analysis"
    / "value_risk_segment_summary.csv",
]

MARKETING_OBJECTIVE_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src05_05_targeting_recommendations"
    / "marketing_objective_summary.csv",
]

PERSONA_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src05_06_customer_personas"
    / "strategic_customer_personas.csv",
]

OPPORTUNITY_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src05_07_growth_opportunities"
    / "growth_opportunity_summary.csv",
]

POSITIONING_ZONE_PROFILE_CANDIDATES = [
    RESULTS_DIR
    / "src04_09_customer_profiles"
    / "positioning_zone_profiles.csv",
]

PCA_QUADRANT_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src04_05_quadrant_analysis"
    / "pca_quadrant_summary.csv",
]

FACTOR_QUADRANT_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src04_05_quadrant_analysis"
    / "factor_quadrant_summary.csv",
]

WHITESPACE_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src04_08_competitive_space"
    / "whitespace_opportunities.csv",
]

CROWDED_POSITION_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src04_08_competitive_space"
    / "crowded_positioning_cells.csv",
]

BUSINESS_OVERLAY_SUMMARY_CANDIDATES = [
    RESULTS_DIR
    / "src04_07_business_overlay"
    / "business_overlay_summary.csv",
]

MANAGERIAL_RECOMMENDATION_CANDIDATES = [
    RESULTS_DIR
    / "src05_08_executive_summary"
    / "managerial_recommendations.csv",

    RESULTS_DIR
    / "src04_10_executive_summary"
    / "managerial_recommendations.csv",
]

SUPPORTED_HTML_ASSET_PATTERNS = [
    "customer_pca_perceptual_map.html",
    "customer_pca_biplot.html",
    "customer_factor_perceptual_map.html",
    "customer_factor_biplot.html",
    "pca_quadrant_map.html",
    "factor_quadrant_map.html",
    "customer_positioning_zones.html",
    "perceptual_space_density_heatmap.html",
    "competitive_space_map.html",
    "strategic_customer_group_map.html",
    "customer_value_risk_matrix.html",
    "marketing_objective_distribution.html",
    "targeting_priority_distribution.html",
    "strategic_customer_persona_radar.html",
    "customer_growth_opportunity_map.html",
    "positioning_score_distributions.html",
    "strategic_group_selection.html",
    "positioning_zone_model_selection.html",
]

MAX_TABLE_ROWS = 25
MAX_CUSTOMER_PREVIEW_ROWS = 50
MAX_DASHBOARD_FIGURES = 18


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
    """Create all required output folders."""

    DASHBOARD_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DASHBOARD_ASSET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DASHBOARD_RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUNTIME_RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DOCS_DIR.mkdir(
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
    """Run a function and record elapsed runtime."""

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
    """Save a dictionary to JSON."""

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


def load_json_if_exists(
    path: Path,
) -> dict:
    """Load JSON when the path exists."""

    if not path.exists():
        return {}

    try:
        with open(
            path,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    except Exception:
        return {}


def load_first_json(
    candidates: list[Path],
) -> tuple[dict, Path | None]:
    """Load the first valid JSON file from a candidate list."""

    for path in candidates:
        if path.exists():
            data = load_json_if_exists(
                path
            )

            if data:
                return data, path

    return {}, None


def load_csv_if_exists(
    path: Path,
) -> pd.DataFrame:
    """Load a CSV file when it exists."""

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(
            path,
            low_memory=False,
        )

    except Exception:
        return pd.DataFrame()


def load_first_csv(
    candidates: list[Path],
) -> tuple[pd.DataFrame, Path | None]:
    """Load the first valid CSV from a candidate list."""

    for path in candidates:
        if path.exists():
            dataframe = load_csv_if_exists(
                path
            )

            if not dataframe.empty:
                return dataframe, path

    return pd.DataFrame(), None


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


def round_numeric_columns(
    dataframe: pd.DataFrame,
    decimals: int = 4,
) -> pd.DataFrame:
    """Round numeric columns in a dataframe."""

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
        280,
        "display.max_colwidth",
        80,
    ):
        print(
            preview.to_string(
                index=False
            )
        )


def dataframe_to_html_table(
    dataframe: pd.DataFrame,
    max_rows: int = MAX_TABLE_ROWS,
) -> str:
    """Convert a dataframe to an HTML table."""

    if dataframe is None or dataframe.empty:
        return (
            "<p class='empty-message'>"
            "No records were available for this section."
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


def clean_name(value: str) -> str:
    """Convert a technical value into a readable label."""

    return (
        str(value)
        .replace("_", " ")
        .replace("Pct", "%")
        .replace("Avg", "Average")
        .replace("USD", "USD")
        .strip()
    )


def format_number(
    value,
    decimals: int = 2,
) -> str:
    """Format numerical values safely."""

    try:
        numeric_value = float(value)

        if np.isnan(numeric_value):
            return "Not Available"

        return f"{numeric_value:,.{decimals}f}"

    except Exception:
        return str(value)


def format_integer(value) -> str:
    """Format a value as an integer."""

    try:
        numeric_value = float(value)

        if np.isnan(numeric_value):
            return "0"

        return f"{int(round(numeric_value)):,}"

    except Exception:
        return "0"


def format_percentage(
    value,
    decimals: int = 1,
) -> str:
    """Format a percentage value."""

    try:
        numeric_value = float(value)

        if np.isnan(numeric_value):
            return "Not Available"

        return f"{numeric_value:,.{decimals}f}%"

    except Exception:
        return "Not Available"


def get_first_existing_value(
    data: dict,
    keys: list[str],
    default=None,
):
    """Return the first available dictionary value."""

    for key in keys:
        if key in data:
            return data[key]

    return default


def get_first_existing_column(
    dataframe: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """Return the first available dataframe column."""

    for column in candidates:
        if column in dataframe.columns:
            return column

    return None


def safe_relative_path(
    path: Path,
) -> str:
    """Return a project-relative path when possible."""

    try:
        return str(
            path.relative_to(
                PROJECT_ROOT
            )
        )

    except ValueError:
        return str(path)


def sanitize_filename(
    filename: str,
) -> str:
    """Create a safe dashboard asset filename."""

    output = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        filename,
    )

    return output.strip("_")


def create_kpi_card(
    label: str,
    value: str,
    description: str = "",
    css_class: str = "",
) -> str:
    """Create a dashboard KPI card."""

    return f"""
    <div class="kpi-card {escape(css_class)}">
        <div class="kpi-label">
            {escape(label)}
        </div>

        <div class="kpi-value">
            {escape(value)}
        </div>

        <div class="kpi-description">
            {escape(description)}
        </div>
    </div>
    """


def create_section_header(
    title: str,
    subtitle: str,
) -> str:
    """Create a standardized dashboard section header."""

    return f"""
    <div class="section-header">
        <h2>{escape(title)}</h2>
        <p>{escape(subtitle)}</p>
    </div>
    """


def create_iframe_card(
    title: str,
    description: str,
    relative_asset_path: str,
) -> str:
    """Create a dashboard iframe card."""

    return f"""
    <div class="visual-card">
        <h3>{escape(title)}</h3>

        <p>{escape(description)}</p>

        <iframe
            src="{escape(relative_asset_path)}"
            loading="lazy"
            title="{escape(title)}"
        ></iframe>
    </div>
    """





# =============================================================================
# PART 4: VALIDATE PROJECT INPUTS
# =============================================================================

def validate_project_inputs() -> dict:
    """Validate the required upstream analytical outputs."""

    print_section("STEP 1: VALIDATE PROJECT INPUTS")

    print_purpose(
        "Confirm that the final customer positioning, targeting, perceptual "
        "mapping, latent-dimension, and PCA-ready analytical outputs required "
        "for the enterprise dashboard are available."
    )

    required_files = {
        "Final Customer Positioning": (
            FINAL_CUSTOMER_POSITIONING_PATH
        ),
        "Targeting Recommendations": (
            TARGETING_RECOMMENDATIONS_PATH
        ),
        "Perceptual Positioning": (
            PERCEPTUAL_POSITIONING_PATH
        ),
    }

    optional_files = {
        "PCA-Ready Features": (
            PCA_READY_FEATURES_PATH
        ),
        "Latent Dimensions": (
            LATENT_DIMENSIONS_PATH
        ),
    }

    validation_records = []

    for label, path in required_files.items():
        validation_records.append(
            {
                "Input": label,
                "Requirement": "Required",
                "Path": safe_relative_path(path),
                "Exists": path.exists(),
                "Status": (
                    "Available"
                    if path.exists()
                    else "Missing"
                ),
            }
        )

    for label, path in optional_files.items():
        validation_records.append(
            {
                "Input": label,
                "Requirement": "Optional",
                "Path": safe_relative_path(path),
                "Exists": path.exists(),
                "Status": (
                    "Available"
                    if path.exists()
                    else "Not Available"
                ),
            }
        )

    validation_df = pd.DataFrame(
        validation_records
    )

    missing_required = (
        validation_df[
            (
                validation_df[
                    "Requirement"
                ]
                == "Required"
            )
            & (
                validation_df[
                    "Exists"
                ]
                == False
            )
        ]
    )

    validation_df.to_csv(
        DASHBOARD_RESULT_DIR
        / "dashboard_input_validation.csv",
        index=False,
    )

    print_subsection(
        "Input Validation"
    )

    display_dataframe(
        validation_df,
        rows=len(
            validation_df
        ),
    )

    if not missing_required.empty:
        missing_text = "\n".join(
            missing_required[
                "Path"
            ].tolist()
        )

        raise FileNotFoundError(
            "Required project outputs are missing:\n\n"
            f"{missing_text}\n\n"
            "Run the scripts in the following order:\n"
            "python src/01_data_preparation.py\n"
            "python src/02_positioning_diagnostics.py\n"
            "python src/03_pca_factor_analysis.py\n"
            "python src/04_perceptual_mapping.py\n"
            "python src/05_customer_positioning.py"
        )

    required_mask = (
        validation_df[
            "Requirement"
        ].eq(
            "Required"
        )
        & validation_df[
            "Exists"
        ].fillna(
            False
        ).astype(bool)
    )

    optional_mask = (
        validation_df[
            "Requirement"
        ].eq(
            "Optional"
        )
        & validation_df[
            "Exists"
        ].fillna(
            False
        ).astype(bool)
    )

    summary = {
        "required_inputs": int(
            len(required_files)
        ),
        "required_inputs_available": int(
            required_mask.sum()
        ),
        "optional_inputs": int(
            len(optional_files)
        ),
        "optional_inputs_available": int(
            optional_mask.sum()
        ),
    }

    print_metric(
        "Required Inputs Available",
        (
            f"{summary['required_inputs_available']}"
            f"/{summary['required_inputs']}"
        ),
    )

    print_metric(
        "Optional Inputs Available",
        (
            f"{summary['optional_inputs_available']}"
            f"/{summary['optional_inputs']}"
        ),
    )

    return {
        "validation_df": validation_df,
        "summary": summary,
    }


# =============================================================================
# PART 5: LOAD EXECUTIVE ANALYTICAL DATA
# =============================================================================

def load_executive_data() -> dict:
    """Load all final analytical outputs used by the dashboard."""

    print_section("STEP 2: LOAD EXECUTIVE ANALYTICAL DATA")

    print_purpose(
        "Load the final customer-level positioning output, targeting "
        "recommendations, perceptual assignments, summary tables, model "
        "diagnostics, and managerial recommendations produced by Scripts 01–05."
    )

    final_customer_df = pd.read_csv(
        FINAL_CUSTOMER_POSITIONING_PATH,
        low_memory=False,
    )

    targeting_df = pd.read_csv(
        TARGETING_RECOMMENDATIONS_PATH,
        low_memory=False,
    )

    perceptual_df = pd.read_csv(
        PERCEPTUAL_POSITIONING_PATH,
        low_memory=False,
    )

    pca_ready_df = (
        load_csv_if_exists(
            PCA_READY_FEATURES_PATH
        )
    )

    latent_df = (
        load_csv_if_exists(
            LATENT_DIMENSIONS_PATH
        )
    )

    if "Customer_ID" not in final_customer_df.columns:
        raise ValueError(
            "Customer_ID is missing from customer_positioning_output.csv."
        )

    if "Customer_ID" not in targeting_df.columns:
        raise ValueError(
            "Customer_ID is missing from customer_targeting_recommendations.csv."
        )

    if "Customer_ID" not in perceptual_df.columns:
        raise ValueError(
            "Customer_ID is missing from customer_perceptual_positioning_output.csv."
        )

    (
        data_preparation_summary,
        data_preparation_summary_path,
    ) = load_first_json(
        DATA_PREPARATION_SUMMARY_CANDIDATES
    )

    (
        diagnostics_summary,
        diagnostics_summary_path,
    ) = load_first_json(
        DIAGNOSTIC_SUMMARY_CANDIDATES
    )

    (
        pca_factor_summary,
        pca_factor_summary_path,
    ) = load_first_json(
        PCA_FACTOR_SUMMARY_CANDIDATES
    )

    (
        perceptual_summary,
        perceptual_summary_path,
    ) = load_first_json(
        PERCEPTUAL_MAPPING_SUMMARY_CANDIDATES
    )

    (
        customer_positioning_summary,
        customer_positioning_summary_path,
    ) = load_first_json(
        CUSTOMER_POSITIONING_SUMMARY_CANDIDATES
    )

    (
        strategic_group_profiles,
        strategic_group_profiles_path,
    ) = load_first_csv(
        STRATEGIC_GROUP_PROFILE_CANDIDATES
    )

    (
        value_risk_summary,
        value_risk_summary_path,
    ) = load_first_csv(
        VALUE_RISK_SUMMARY_CANDIDATES
    )

    (
        marketing_objective_summary,
        marketing_objective_summary_path,
    ) = load_first_csv(
        MARKETING_OBJECTIVE_SUMMARY_CANDIDATES
    )

    (
        persona_summary,
        persona_summary_path,
    ) = load_first_csv(
        PERSONA_SUMMARY_CANDIDATES
    )

    (
        opportunity_summary,
        opportunity_summary_path,
    ) = load_first_csv(
        OPPORTUNITY_SUMMARY_CANDIDATES
    )

    (
        positioning_zone_profiles,
        positioning_zone_profiles_path,
    ) = load_first_csv(
        POSITIONING_ZONE_PROFILE_CANDIDATES
    )

    (
        pca_quadrant_summary,
        pca_quadrant_summary_path,
    ) = load_first_csv(
        PCA_QUADRANT_SUMMARY_CANDIDATES
    )

    (
        factor_quadrant_summary,
        factor_quadrant_summary_path,
    ) = load_first_csv(
        FACTOR_QUADRANT_SUMMARY_CANDIDATES
    )

    (
        whitespace_summary,
        whitespace_summary_path,
    ) = load_first_csv(
        WHITESPACE_SUMMARY_CANDIDATES
    )

    (
        crowded_summary,
        crowded_summary_path,
    ) = load_first_csv(
        CROWDED_POSITION_SUMMARY_CANDIDATES
    )

    (
        business_overlay_summary,
        business_overlay_summary_path,
    ) = load_first_csv(
        BUSINESS_OVERLAY_SUMMARY_CANDIDATES
    )

    (
        managerial_recommendations,
        managerial_recommendations_path,
    ) = load_first_csv(
        MANAGERIAL_RECOMMENDATION_CANDIDATES
    )

    source_manifest_records = [
        {
            "Source": "Final Customer Positioning",
            "Path": safe_relative_path(
                FINAL_CUSTOMER_POSITIONING_PATH
            ),
            "Available": True,
        },
        {
            "Source": "Targeting Recommendations",
            "Path": safe_relative_path(
                TARGETING_RECOMMENDATIONS_PATH
            ),
            "Available": True,
        },
        {
            "Source": "Perceptual Positioning",
            "Path": safe_relative_path(
                PERCEPTUAL_POSITIONING_PATH
            ),
            "Available": True,
        },
        {
            "Source": "PCA-Ready Features",
            "Path": safe_relative_path(
                PCA_READY_FEATURES_PATH
            ),
            "Available": (
                PCA_READY_FEATURES_PATH.exists()
            ),
        },
        {
            "Source": "Latent Dimensions",
            "Path": safe_relative_path(
                LATENT_DIMENSIONS_PATH
            ),
            "Available": (
                LATENT_DIMENSIONS_PATH.exists()
            ),
        },
    ]

    additional_sources = {
        "Data Preparation Summary": (
            data_preparation_summary_path
        ),
        "Diagnostics Summary": (
            diagnostics_summary_path
        ),
        "PCA and Factor Summary": (
            pca_factor_summary_path
        ),
        "Perceptual Mapping Summary": (
            perceptual_summary_path
        ),
        "Customer Positioning Summary": (
            customer_positioning_summary_path
        ),
        "Strategic Group Profiles": (
            strategic_group_profiles_path
        ),
        "Value-Risk Summary": (
            value_risk_summary_path
        ),
        "Marketing Objective Summary": (
            marketing_objective_summary_path
        ),
        "Persona Summary": (
            persona_summary_path
        ),
        "Opportunity Summary": (
            opportunity_summary_path
        ),
        "Positioning Zone Profiles": (
            positioning_zone_profiles_path
        ),
        "PCA Quadrant Summary": (
            pca_quadrant_summary_path
        ),
        "Factor Quadrant Summary": (
            factor_quadrant_summary_path
        ),
        "Whitespace Summary": (
            whitespace_summary_path
        ),
        "Crowded Position Summary": (
            crowded_summary_path
        ),
        "Business Overlay Summary": (
            business_overlay_summary_path
        ),
        "Managerial Recommendations": (
            managerial_recommendations_path
        ),
    }

    for source, path in (
        additional_sources.items()
    ):
        source_manifest_records.append(
            {
                "Source": source,
                "Path": (
                    safe_relative_path(path)
                    if path is not None
                    else "Not Available"
                ),
                "Available": (
                    path is not None
                ),
            }
        )

    source_manifest_df = pd.DataFrame(
        source_manifest_records
    )

    source_manifest_df.to_csv(
        DASHBOARD_RESULT_DIR
        / "dashboard_data_source_manifest.csv",
        index=False,
    )

    summary = {
        "final_customer_rows": int(
            len(final_customer_df)
        ),
        "final_customer_columns": int(
            final_customer_df.shape[1]
        ),
        "targeting_rows": int(
            len(targeting_df)
        ),
        "perceptual_rows": int(
            len(perceptual_df)
        ),
        "pca_ready_rows": int(
            len(pca_ready_df)
        ),
        "latent_rows": int(
            len(latent_df)
        ),
        "summary_sources_available": int(
            source_manifest_df[
                "Available"
            ].sum()
        ),
        "summary_sources_evaluated": int(
            len(source_manifest_df)
        ),
    }

    print_metric(
        "Final Customers Loaded",
        f"{len(final_customer_df):,}",
    )
    print_metric(
        "Final Customer Columns",
        f"{final_customer_df.shape[1]:,}",
    )
    print_metric(
        "Targeting Records",
        f"{len(targeting_df):,}",
    )
    print_metric(
        "Perceptual Records",
        f"{len(perceptual_df):,}",
    )
    print_metric(
        "Dashboard Sources Available",
        (
            f"{summary['summary_sources_available']}"
            f"/{summary['summary_sources_evaluated']}"
        ),
    )

    return {
        "final_customer_df": final_customer_df,
        "targeting_df": targeting_df,
        "perceptual_df": perceptual_df,
        "pca_ready_df": pca_ready_df,
        "latent_df": latent_df,
        "data_preparation_summary": (
            data_preparation_summary
        ),
        "diagnostics_summary": diagnostics_summary,
        "pca_factor_summary": pca_factor_summary,
        "perceptual_summary": perceptual_summary,
        "customer_positioning_summary": (
            customer_positioning_summary
        ),
        "strategic_group_profiles": (
            strategic_group_profiles
        ),
        "value_risk_summary": value_risk_summary,
        "marketing_objective_summary": (
            marketing_objective_summary
        ),
        "persona_summary": persona_summary,
        "opportunity_summary": opportunity_summary,
        "positioning_zone_profiles": (
            positioning_zone_profiles
        ),
        "pca_quadrant_summary": (
            pca_quadrant_summary
        ),
        "factor_quadrant_summary": (
            factor_quadrant_summary
        ),
        "whitespace_summary": whitespace_summary,
        "crowded_summary": crowded_summary,
        "business_overlay_summary": (
            business_overlay_summary
        ),
        "managerial_recommendations": (
            managerial_recommendations
        ),
        "source_manifest_df": source_manifest_df,
        "summary": summary,
    }


# =============================================================================
# PART 6: CALCULATE EXECUTIVE KPIS
# =============================================================================

def calculate_executive_kpis(
    data_results: dict,
) -> dict:
    """Calculate enterprise customer positioning KPIs."""

    print_section("STEP 3: CALCULATE EXECUTIVE KPIS")

    print_purpose(
        "Calculate customer volume, strategic-group, positioning-zone, "
        "retention-risk, commercial-value, targeting, growth-opportunity, "
        "differentiation, and dashboard-governance KPIs."
    )

    customer_df = data_results[
        "final_customer_df"
    ].copy()

    targeting_df = data_results[
        "targeting_df"
    ].copy()

    perceptual_df = data_results[
        "perceptual_df"
    ].copy()

    numeric_candidates = [
        "Business_Score",
        "Targeting_Priority_Score",
        "Commercial_Value_Score",
        "Relationship_Strength_Score",
        "Growth_Potential_Score",
        "Differentiation_Score",
        "Retention_Risk_Score",
        "Primary_Opportunity_Score",
        "Positioning_Confidence_Score",
    ]

    for column in numeric_candidates:
        if column in customer_df.columns:
            customer_df[column] = (
                safe_numeric_series(
                    customer_df[column]
                )
            )

    total_customers = int(
        customer_df[
            "Customer_ID"
        ].nunique()
    )

    strategic_groups = (
        int(
            customer_df[
                "Strategic_Group"
            ].nunique()
        )
        if "Strategic_Group" in customer_df.columns
        else 0
    )

    positioning_zones = (
        int(
            customer_df[
                "Positioning_Zone"
            ].nunique()
        )
        if "Positioning_Zone" in customer_df.columns
        else 0
    )

    immediate_priority_customers = (
        int(
            customer_df[
                "Targeting_Priority"
            ].eq(
                "Priority 1: Immediate"
            ).sum()
        )
        if "Targeting_Priority" in customer_df.columns
        else 0
    )

    high_priority_customers = (
        int(
            customer_df[
                "Targeting_Priority"
            ].isin(
                [
                    "Priority 1: Immediate",
                    "Priority 2: High",
                ]
            ).sum()
        )
        if "Targeting_Priority" in customer_df.columns
        else 0
    )

    protect_customers = (
        int(
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Protect: High Value / High Risk"
            ).sum()
        )
        if "Value_Risk_Segment" in customer_df.columns
        else 0
    )

    grow_customers = (
        int(
            customer_df[
                "Value_Risk_Segment"
            ].eq(
                "Grow: High Value / Low Risk"
            ).sum()
        )
        if "Value_Risk_Segment" in customer_df.columns
        else 0
    )

    immediate_opportunities = (
        int(
            customer_df[
                "Opportunity_Priority"
            ].eq(
                "Immediate Opportunity"
            ).sum()
        )
        if "Opportunity_Priority" in customer_df.columns
        else 0
    )

    extreme_position_customers = (
        int(
            customer_df[
                "Extreme_Position_Flag"
            ].astype(bool).sum()
        )
        if "Extreme_Position_Flag" in customer_df.columns
        else 0
    )

    average_business_score = (
        float(
            customer_df[
                "Business_Score"
            ].mean()
        )
        if "Business_Score" in customer_df.columns
        else np.nan
    )

    average_targeting_priority = (
        float(
            customer_df[
                "Targeting_Priority_Score"
            ].mean()
        )
        if "Targeting_Priority_Score" in customer_df.columns
        else np.nan
    )

    average_commercial_value = (
        float(
            customer_df[
                "Commercial_Value_Score"
            ].mean()
        )
        if "Commercial_Value_Score" in customer_df.columns
        else np.nan
    )

    average_growth_potential = (
        float(
            customer_df[
                "Growth_Potential_Score"
            ].mean()
        )
        if "Growth_Potential_Score" in customer_df.columns
        else np.nan
    )

    average_retention_risk = (
        float(
            customer_df[
                "Retention_Risk_Score"
            ].mean()
        )
        if "Retention_Risk_Score" in customer_df.columns
        else np.nan
    )

    average_differentiation = (
        float(
            customer_df[
                "Differentiation_Score"
            ].mean()
        )
        if "Differentiation_Score" in customer_df.columns
        else np.nan
    )

    top_business_group = "Not Available"
    top_business_group_score = np.nan

    if (
        "Strategic_Group" in customer_df.columns
        and "Business_Score" in customer_df.columns
    ):
        top_group_row = (
            customer_df
            .groupby(
                "Strategic_Group",
                dropna=False,
            )
            .agg(
                Average_Business_Score=(
                    "Business_Score",
                    "mean",
                )
            )
            .reset_index()
            .sort_values(
                "Average_Business_Score",
                ascending=False,
            )
            .iloc[0]
        )

        top_business_group = str(
            top_group_row[
                "Strategic_Group"
            ]
        )

        top_business_group_score = float(
            top_group_row[
                "Average_Business_Score"
            ]
        )

    largest_group = "Not Available"
    largest_group_customers = 0

    if "Strategic_Group" in customer_df.columns:
        group_counts = (
            customer_df[
                "Strategic_Group"
            ]
            .value_counts()
        )

        if not group_counts.empty:
            largest_group = str(
                group_counts.index[0]
            )

            largest_group_customers = int(
                group_counts.iloc[0]
            )

    largest_zone = "Not Available"
    largest_zone_customers = 0

    if "Positioning_Zone" in customer_df.columns:
        zone_counts = (
            customer_df[
                "Positioning_Zone"
            ]
            .value_counts()
        )

        if not zone_counts.empty:
            largest_zone = str(
                zone_counts.index[0]
            )

            largest_zone_customers = int(
                zone_counts.iloc[0]
            )

    high_priority_share = (
        high_priority_customers
        / total_customers
        * 100
        if total_customers > 0
        else 0
    )

    protect_share = (
        protect_customers
        / total_customers
        * 100
        if total_customers > 0
        else 0
    )

    opportunity_share = (
        immediate_opportunities
        / total_customers
        * 100
        if total_customers > 0
        else 0
    )

    final_output_completeness = (
        (
            1
            - (
                customer_df.isna().sum().sum()
                / max(
                    customer_df.shape[0]
                    * customer_df.shape[1],
                    1,
                )
            )
        )
        * 100
    )

    targeting_coverage = (
        targeting_df[
            "Customer_ID"
        ].nunique()
        / max(
            total_customers,
            1,
        )
        * 100
    )

    perceptual_coverage = (
        perceptual_df[
            "Customer_ID"
        ].nunique()
        / max(
            total_customers,
            1,
        )
        * 100
    )

    kpis = {
        "total_customers": total_customers,
        "strategic_groups": strategic_groups,
        "positioning_zones": positioning_zones,
        "largest_group": largest_group,
        "largest_group_customers": (
            largest_group_customers
        ),
        "largest_zone": largest_zone,
        "largest_zone_customers": (
            largest_zone_customers
        ),
        "top_business_group": top_business_group,
        "top_business_group_score": (
            top_business_group_score
        ),
        "immediate_priority_customers": (
            immediate_priority_customers
        ),
        "high_priority_customers": (
            high_priority_customers
        ),
        "high_priority_share_pct": (
            high_priority_share
        ),
        "protect_customers": protect_customers,
        "protect_share_pct": protect_share,
        "grow_customers": grow_customers,
        "immediate_opportunities": (
            immediate_opportunities
        ),
        "immediate_opportunity_share_pct": (
            opportunity_share
        ),
        "extreme_position_customers": (
            extreme_position_customers
        ),
        "average_business_score": (
            average_business_score
        ),
        "average_targeting_priority": (
            average_targeting_priority
        ),
        "average_commercial_value": (
            average_commercial_value
        ),
        "average_growth_potential": (
            average_growth_potential
        ),
        "average_retention_risk": (
            average_retention_risk
        ),
        "average_differentiation": (
            average_differentiation
        ),
        "final_output_completeness_pct": (
            final_output_completeness
        ),
        "targeting_coverage_pct": (
            targeting_coverage
        ),
        "perceptual_coverage_pct": (
            perceptual_coverage
        ),
        "final_output_columns": int(
            customer_df.shape[1]
        ),
        "dashboard_sources_available": int(
            data_results[
                "summary"
            ][
                "summary_sources_available"
            ]
        ),
        "dashboard_sources_evaluated": int(
            data_results[
                "summary"
            ][
                "summary_sources_evaluated"
            ]
        ),
    }

    save_json(
        kpis,
        DASHBOARD_RESULT_DIR
        / "executive_kpis.json",
    )

    kpi_df = pd.DataFrame(
        [
            {
                "KPI": clean_name(key),
                "Value": value,
            }
            for key, value in kpis.items()
        ]
    )

    kpi_df.to_csv(
        DASHBOARD_RESULT_DIR
        / "executive_kpis.csv",
        index=False,
    )

    print_metric(
        "Total Customers",
        f"{total_customers:,}",
    )
    print_metric(
        "Strategic Groups",
        f"{strategic_groups:,}",
    )
    print_metric(
        "Positioning Zones",
        f"{positioning_zones:,}",
    )
    print_metric(
        "High-Priority Customers",
        f"{high_priority_customers:,}",
    )
    print_metric(
        "Protect Customers",
        f"{protect_customers:,}",
    )
    print_metric(
        "Immediate Opportunities",
        f"{immediate_opportunities:,}",
    )
    print_metric(
        "Average Business Score",
        format_number(
            average_business_score
        ),
    )
    print_metric(
        "Final Output Completeness",
        format_percentage(
            final_output_completeness
        ),
    )

    return {
        "customer_df": customer_df,
        "kpis": kpis,
        "kpi_df": kpi_df,
    }


# =============================================================================
# PART 7: CREATE DASHBOARD SUMMARY TABLES
# =============================================================================

def create_dashboard_tables(
    data_results: dict,
    kpi_results: dict,
) -> dict:
    """Create all executive summary tables used in the dashboard."""

    print_section("STEP 4: CREATE DASHBOARD SUMMARY TABLES")

    print_purpose(
        "Create executive-level strategic-group, value-risk, targeting, "
        "opportunity, positioning-zone, data-governance, and customer-priority "
        "tables."
    )

    customer_df = kpi_results[
        "customer_df"
    ].copy()

    strategic_group_table = (
        data_results[
            "strategic_group_profiles"
        ].copy()
    )

    if strategic_group_table.empty:
        if "Strategic_Group" in customer_df.columns:
            aggregations = {
                "Customer_Count": (
                    "Customer_ID",
                    "count",
                ),
            }

            optional_metrics = {
                "Average_Business_Score": (
                    "Business_Score"
                ),
                "Average_Commercial_Value": (
                    "Commercial_Value_Score"
                ),
                "Average_Relationship_Strength": (
                    "Relationship_Strength_Score"
                ),
                "Average_Growth_Potential": (
                    "Growth_Potential_Score"
                ),
                "Average_Differentiation": (
                    "Differentiation_Score"
                ),
                "Average_Retention_Risk": (
                    "Retention_Risk_Score"
                ),
                "Average_Targeting_Priority": (
                    "Targeting_Priority_Score"
                ),
            }

            for output_name, source_column in (
                optional_metrics.items()
            ):
                if source_column in customer_df.columns:
                    aggregations[
                        output_name
                    ] = (
                        source_column,
                        "mean",
                    )

            strategic_group_table = (
                customer_df
                .groupby(
                    "Strategic_Group",
                    dropna=False,
                )
                .agg(
                    **aggregations
                )
                .reset_index()
            )

            strategic_group_table[
                "Customer_Share_Pct"
            ] = (
                strategic_group_table[
                    "Customer_Count"
                ]
                / len(customer_df)
                * 100
            )

    value_risk_table = (
        data_results[
            "value_risk_summary"
        ].copy()
    )

    if (
        value_risk_table.empty
        and "Value_Risk_Segment"
        in customer_df.columns
    ):
        value_risk_table = (
            customer_df
            .groupby(
                "Value_Risk_Segment",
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

        value_risk_table[
            "Customer_Share_Pct"
        ] = (
            value_risk_table[
                "Customer_Count"
            ]
            / len(customer_df)
            * 100
        )

    targeting_priority_table = pd.DataFrame()

    if "Targeting_Priority" in customer_df.columns:
        targeting_priority_table = (
            customer_df
            .groupby(
                "Targeting_Priority",
                dropna=False,
            )
            .agg(
                Customer_Count=(
                    "Customer_ID",
                    "count",
                ),
                Average_Targeting_Priority_Score=(
                    "Targeting_Priority_Score",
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

        targeting_priority_table[
            "Customer_Share_Pct"
        ] = (
            targeting_priority_table[
                "Customer_Count"
            ]
            / len(customer_df)
            * 100
        )

    opportunity_table = (
        data_results[
            "opportunity_summary"
        ].copy()
    )

    if (
        opportunity_table.empty
        and "Primary_Opportunity_Type"
        in customer_df.columns
    ):
        opportunity_table = (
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

    zone_table = (
        data_results[
            "positioning_zone_profiles"
        ].copy()
    )

    if (
        zone_table.empty
        and "Positioning_Zone"
        in customer_df.columns
    ):
        zone_aggregations = {
            "Customer_Count": (
                "Customer_ID",
                "count",
            ),
        }

        optional_zone_metrics = {
            "Average_Business_Score": (
                "Business_Score"
            ),
            "Average_Targeting_Priority": (
                "Targeting_Priority_Score"
            ),
            "Average_Commercial_Value": (
                "Commercial_Value_Score"
            ),
            "Average_Retention_Risk": (
                "Retention_Risk_Score"
            ),
            "Average_Differentiation": (
                "Differentiation_Score"
            ),
        }

        for output_name, source_column in (
            optional_zone_metrics.items()
        ):
            if source_column in customer_df.columns:
                zone_aggregations[
                    output_name
                ] = (
                    source_column,
                    "mean",
                )

        zone_table = (
            customer_df
            .groupby(
                "Positioning_Zone",
                dropna=False,
            )
            .agg(
                **zone_aggregations
            )
            .reset_index()
        )

        zone_table[
            "Customer_Share_Pct"
        ] = (
            zone_table[
                "Customer_Count"
            ]
            / len(customer_df)
            * 100
        )

    marketing_objective_table = (
        data_results[
            "marketing_objective_summary"
        ].copy()
    )

    if (
        marketing_objective_table.empty
        and "Primary_Marketing_Objective"
        in customer_df.columns
    ):
        marketing_objective_table = (
            customer_df
            .groupby(
                "Primary_Marketing_Objective",
                dropna=False,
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

    persona_table = (
        data_results[
            "persona_summary"
        ].copy()
    )

    business_overlay_table = (
        data_results[
            "business_overlay_summary"
        ].copy()
    )

    whitespace_table = (
        data_results[
            "whitespace_summary"
        ].copy()
    )

    crowded_table = (
        data_results[
            "crowded_summary"
        ].copy()
    )

    pca_quadrant_table = (
        data_results[
            "pca_quadrant_summary"
        ].copy()
    )

    factor_quadrant_table = (
        data_results[
            "factor_quadrant_summary"
        ].copy()
    )

    source_manifest_table = (
        data_results[
            "source_manifest_df"
        ].copy()
    )

    customer_preview_columns = [
        "Customer_ID",
        "Strategic_Group",
        "Positioning_Zone",
        "Value_Risk_Segment",
        "Business_Score",
        "Targeting_Priority_Score",
        "Targeting_Priority",
        "Primary_Marketing_Objective",
        "Primary_Opportunity_Type",
        "Primary_Opportunity_Score",
        "Opportunity_Priority",
    ]

    customer_preview_columns = [
        column
        for column in customer_preview_columns
        if column in customer_df.columns
    ]

    sort_columns = [
        column
        for column in [
            "Targeting_Priority_Score",
            "Business_Score",
        ]
        if column in customer_df.columns
    ]

    if sort_columns:
        customer_preview_table = (
            customer_df
            .sort_values(
                sort_columns,
                ascending=False,
            )[
                customer_preview_columns
            ]
            .head(
                MAX_CUSTOMER_PREVIEW_ROWS
            )
        )
    else:
        customer_preview_table = (
            customer_df[
                customer_preview_columns
            ]
            .head(
                MAX_CUSTOMER_PREVIEW_ROWS
            )
        )

    output_tables = {
        "strategic_group_table": (
            strategic_group_table
        ),
        "value_risk_table": value_risk_table,
        "targeting_priority_table": (
            targeting_priority_table
        ),
        "opportunity_table": opportunity_table,
        "zone_table": zone_table,
        "marketing_objective_table": (
            marketing_objective_table
        ),
        "persona_table": persona_table,
        "business_overlay_table": (
            business_overlay_table
        ),
        "whitespace_table": whitespace_table,
        "crowded_table": crowded_table,
        "pca_quadrant_table": (
            pca_quadrant_table
        ),
        "factor_quadrant_table": (
            factor_quadrant_table
        ),
        "source_manifest_table": (
            source_manifest_table
        ),
        "customer_preview_table": (
            customer_preview_table
        ),
    }

    for table_name, dataframe in (
        output_tables.items()
    ):
        dataframe.to_csv(
            DASHBOARD_RESULT_DIR
            / f"{table_name}.csv",
            index=False,
        )

    print_metric(
        "Strategic Group Rows",
        f"{len(strategic_group_table):,}",
    )
    print_metric(
        "Value-Risk Rows",
        f"{len(value_risk_table):,}",
    )
    print_metric(
        "Targeting Priority Rows",
        f"{len(targeting_priority_table):,}",
    )
    print_metric(
        "Opportunity Rows",
        f"{len(opportunity_table):,}",
    )
    print_metric(
        "Positioning Zone Rows",
        f"{len(zone_table):,}",
    )

    return output_tables


# =============================================================================
# PART 8: CREATE EXECUTIVE DASHBOARD VISUALIZATIONS
# =============================================================================

def create_executive_visualizations(
    kpi_results: dict,
    dashboard_tables: dict,
) -> dict:
    """Create dashboard-native Plotly visualizations."""

    print_section("STEP 5: CREATE EXECUTIVE DASHBOARD VISUALIZATIONS")

    print_purpose(
        "Create executive-native visualizations for customer groups, "
        "value-risk segments, targeting priorities, growth opportunities, "
        "business score distribution, and strategic customer positioning."
    )

    customer_df = kpi_results[
        "customer_df"
    ].copy()

    generated_figures = {}

    strategic_group_table = dashboard_tables[
        "strategic_group_table"
    ]

    if not strategic_group_table.empty:
        group_label_column = (
            get_first_existing_column(
                strategic_group_table,
                [
                    "Strategic_Group",
                    "Segment",
                    "Group",
                ],
            )
        )

        if (
            group_label_column is not None
            and "Customer_Count"
            in strategic_group_table.columns
        ):
            strategic_group_plot_df = (
                strategic_group_table
                .sort_values(
                    "Customer_Count",
                    ascending=False,
                )
                .copy()
            )

            figure = px.bar(
                strategic_group_plot_df,
                x=group_label_column,
                y="Customer_Count",
                text="Customer_Count",
                hover_data=[
                    column
                    for column in [
                        "Customer_Share_Pct",
                        "Average_Business_Score",
                        "Average_Commercial_Value",
                        "Average_Retention_Risk",
                    ]
                    if column
                    in strategic_group_plot_df.columns
                ],
            )

            figure.update_traces(
                textposition="outside",
                texttemplate="%{text:,.0f}",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Customer Count: %{y:,.0f}"
                    "<extra></extra>"
                ),
            )

            figure.update_layout(
                title={
                    "text": (
                        "Strategic Customer Group Distribution"
                    ),
                    "x": 0.5,
                    "xanchor": "center",
                    "y": 0.97,
                    "yanchor": "top",
                    "font": {
                        "size": 22,
                    },
                },
                template="plotly_white",
                height=540,
                autosize=True,
                showlegend=False,
                margin={
                    "l": 80,
                    "r": 35,
                    "t": 95,
                    "b": 155,
                },
                font={
                    "size": 13,
                },
                paper_bgcolor="white",
                plot_bgcolor="white",
                bargap=0.22,
            )

            figure.update_xaxes(
                title_text=(
                    "Strategic Customer Group"
                ),
                tickangle=-20,
                automargin=True,
                title_standoff=18,
                tickfont={
                    "size": 11,
                },
                title_font={
                    "size": 14,
                },
                showgrid=False,
                zeroline=False,
            )

            figure.update_yaxes(
                title_text="Customer Count",
                automargin=True,
                title_standoff=18,
                tickfont={
                    "size": 11,
                },
                title_font={
                    "size": 14,
                },
                showgrid=True,
                gridcolor=(
                    "rgba(215,222,230,0.60)"
                ),
                zeroline=False,
                rangemode="tozero",
            )

            output_path = (
                DASHBOARD_ASSET_DIR
                / "executive_strategic_group_distribution.html"
            )

            figure.write_html(
                output_path,
                include_plotlyjs="cdn",
                full_html=True,
                config={
                    "responsive": True,
                    "displaylogo": False,
                    "scrollZoom": False,
                },
                default_width="100%",
                default_height="100%",
            )

            generated_figures[
                "strategic_group_distribution"
            ] = output_path

    value_risk_table = dashboard_tables[
    "value_risk_table"
    ]

    if (
        not value_risk_table.empty
        and "Value_Risk_Segment"
        in value_risk_table.columns
        and "Customer_Count"
        in value_risk_table.columns
    ):
        value_risk_plot_df = (
            value_risk_table
            .sort_values(
                "Customer_Count",
                ascending=False,
            )
            .copy()
        )

        figure = px.pie(
            value_risk_plot_df,
            names="Value_Risk_Segment",
            values="Customer_Count",
            hole=0.48,
        )

        figure.update_traces(
            textposition="inside",
            textinfo="percent",
            textfont={
                "size": 12,
            },
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Customers: %{value:,.0f}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            ),
            sort=False,
        )

        figure.update_layout(
            title={
                "text": (
                    "Customer Value-Risk Portfolio"
                ),
                "x": 0.5,
                "xanchor": "center",
                "y": 0.96,
                "yanchor": "top",
                "font": {
                    "size": 22,
                },
            },
            template="plotly_white",
            height=540,
            autosize=True,
            margin={
                "l": 35,
                "r": 35,
                "t": 90,
                "b": 155,
            },
            font={
                "size": 13,
            },
            paper_bgcolor="white",
            plot_bgcolor="white",
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -0.20,
                "yanchor": "bottom",
                "font": {
                    "size": 10,
                },
                "bgcolor": (
                    "rgba(255,255,255,0.92)"
                ),
                "bordercolor": (
                    "rgba(180,190,200,0.65)"
                ),
                "borderwidth": 1,
                "title": {
                    "text": (
                        "Value-Risk Segment"
                    ),
                    "font": {
                        "size": 11,
                    },
                },
            },
            uniformtext_minsize=10,
            uniformtext_mode="hide",
        )

        output_path = (
            DASHBOARD_ASSET_DIR
            / "executive_value_risk_portfolio.html"
        )

        figure.write_html(
            output_path,
            include_plotlyjs="cdn",
            full_html=True,
            config={
                "responsive": True,
                "displaylogo": False,
                "scrollZoom": False,
            },
            default_width="100%",
            default_height="100%",
        )

        generated_figures[
            "value_risk_portfolio"
        ] = output_path

    targeting_priority_table = dashboard_tables[
        "targeting_priority_table"
    ]

    if (
        not targeting_priority_table.empty
        and "Targeting_Priority"
        in targeting_priority_table.columns
        and "Customer_Count"
        in targeting_priority_table.columns
    ):
        targeting_priority_plot_df = (
            targeting_priority_table
            .sort_values(
                "Average_Targeting_Priority_Score",
                ascending=False,
            )
            .copy()
        )

        figure = px.bar(
            targeting_priority_plot_df,
            x="Targeting_Priority",
            y="Customer_Count",
            text="Customer_Count",
            hover_data=[
                column
                for column in [
                    "Average_Targeting_Priority_Score",
                    "Average_Business_Score",
                    "Average_Commercial_Value",
                    "Average_Retention_Risk",
                    "Customer_Share_Pct",
                ]
                if column
                in targeting_priority_plot_df.columns
            ],
        )

        figure.update_traces(
            textposition="outside",
            texttemplate="%{text:,.0f}",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Customer Count: %{y:,.0f}"
                "<extra></extra>"
            ),
        )

        figure.update_layout(
            title={
                "text": (
                    "Customer Targeting Priority"
                ),
                "x": 0.5,
                "xanchor": "center",
                "y": 0.97,
                "yanchor": "top",
                "font": {
                    "size": 22,
                },
            },
            template="plotly_white",
            height=540,
            autosize=True,
            showlegend=False,
            margin={
                "l": 80,
                "r": 35,
                "t": 95,
                "b": 145,
            },
            font={
                "size": 13,
            },
            paper_bgcolor="white",
            plot_bgcolor="white",
            bargap=0.24,
        )

        figure.update_xaxes(
            title_text="Targeting Priority",
            tickangle=-15,
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=False,
            zeroline=False,
            categoryorder="array",
            categoryarray=(
                targeting_priority_plot_df[
                    "Targeting_Priority"
                ].tolist()
            ),
        )

        figure.update_yaxes(
            title_text="Customer Count",
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=True,
            gridcolor=(
                "rgba(215,222,230,0.60)"
            ),
            zeroline=False,
            rangemode="tozero",
        )

        output_path = (
            DASHBOARD_ASSET_DIR
            / "executive_targeting_priority.html"
        )

        figure.write_html(
            output_path,
            include_plotlyjs="cdn",
            full_html=True,
            config={
                "responsive": True,
                "displaylogo": False,
                "scrollZoom": False,
            },
            default_width="100%",
            default_height="100%",
        )

        generated_figures[
            "targeting_priority"
        ] = output_path

    opportunity_table = dashboard_tables[
        "opportunity_table"
    ]

    if (
        not opportunity_table.empty
        and "Primary_Opportunity_Type"
        in opportunity_table.columns
        and "Customer_Count"
        in opportunity_table.columns
    ):
        opportunity_plot_df = (
            opportunity_table
            .sort_values(
                "Customer_Count",
                ascending=False,
            )
            .copy()
        )

        color_column = (
            "Opportunity_Priority"
            if "Opportunity_Priority"
            in opportunity_plot_df.columns
            else None
        )

        figure = px.bar(
            opportunity_plot_df,
            x="Primary_Opportunity_Type",
            y="Customer_Count",
            color=color_column,
            text="Customer_Count",
            hover_data=[
                column
                for column in [
                    "Opportunity_Priority",
                    "Average_Opportunity_Score",
                    "Average_Business_Score",
                    "Average_Commercial_Value",
                    "Average_Retention_Risk",
                ]
                if column
                in opportunity_plot_df.columns
            ],
        )

        figure.update_traces(
            textposition="outside",
            texttemplate="%{text:,.0f}",
            cliponaxis=False,
        )

        figure.update_layout(
            title={
                "text": (
                    "Customer Commercial Opportunities"
                ),
                "x": 0.5,
                "xanchor": "center",
                "y": 0.97,
                "yanchor": "top",
                "font": {
                    "size": 22,
                },
            },
            template="plotly_white",
            height=560,
            autosize=True,
            showlegend=(
                color_column is not None
            ),
            margin={
                "l": 80,
                "r": 35,
                "t": 95,
                "b": (
                    175
                    if color_column is not None
                    else 145
                ),
            },
            font={
                "size": 13,
            },
            paper_bgcolor="white",
            plot_bgcolor="white",
            bargap=0.22,
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -1.12,
                "yanchor": "top",
                "font": {
                    "size": 10,
                },
                "bgcolor": (
                    "rgba(255,255,255,0.92)"
                ),
                "bordercolor": (
                    "rgba(180,190,200,0.65)"
                ),
                "borderwidth": 1,
                "title": {
                    "text": (
                        "Opportunity Priority"
                    ),
                    "font": {
                        "size": 11,
                    },
                },
            },
        )

        figure.update_xaxes(
            title_text="Opportunity Type",
            tickangle=-20,
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=False,
            zeroline=False,
            categoryorder="array",
            categoryarray=(
                opportunity_plot_df[
                    "Primary_Opportunity_Type"
                ]
                .drop_duplicates()
                .tolist()
            ),
        )

        figure.update_yaxes(
            title_text="Customer Count",
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=True,
            gridcolor=(
                "rgba(215,222,230,0.60)"
            ),
            zeroline=False,
            rangemode="tozero",
        )

        output_path = (
            DASHBOARD_ASSET_DIR
            / "executive_commercial_opportunities.html"
        )

        figure.write_html(
            output_path,
            include_plotlyjs="cdn",
            full_html=True,
            config={
                "responsive": True,
                "displaylogo": False,
                "scrollZoom": False,
            },
            default_width="100%",
            default_height="100%",
        )

        generated_figures[
            "commercial_opportunities"
        ] = output_path

    if (
        "Business_Score" in customer_df.columns
        and "Strategic_Group" in customer_df.columns
    ):
        business_score_plot_df = (
            customer_df[
                [
                    "Strategic_Group",
                    "Business_Score",
                ]
            ]
            .copy()
        )

        business_score_plot_df[
            "Business_Score"
        ] = pd.to_numeric(
            business_score_plot_df[
                "Business_Score"
            ],
            errors="coerce",
        )

        business_score_plot_df = (
            business_score_plot_df
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna(
                subset=[
                    "Strategic_Group",
                    "Business_Score",
                ]
            )
        )

        group_order = (
            business_score_plot_df
            .groupby(
                "Strategic_Group",
                dropna=False,
            )[
                "Business_Score"
            ]
            .median()
            .sort_values(
                ascending=False
            )
            .index
            .astype(str)
            .tolist()
        )

        figure = px.box(
            business_score_plot_df,
            x="Strategic_Group",
            y="Business_Score",
            color="Strategic_Group",
            points=False,
            category_orders={
                "Strategic_Group": group_order,
            },
        )

        figure.update_traces(
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Business Score: %{y:,.2f}"
                "<extra></extra>"
            ),
            line={
                "width": 1.5,
            },
        )

        figure.update_layout(
            title={
                "text": (
                    "Business Score Distribution "
                    "by Strategic Group"
                ),
                "x": 0.5,
                "xanchor": "center",
                "y": 0.97,
                "yanchor": "top",
                "font": {
                    "size": 22,
                },
            },
            template="plotly_white",
            height=570,
            autosize=True,
            showlegend=False,
            margin={
                "l": 80,
                "r": 35,
                "t": 95,
                "b": 155,
            },
            font={
                "size": 13,
            },
            paper_bgcolor="white",
            plot_bgcolor="white",
            boxgap=0.28,
        )

        figure.update_xaxes(
            title_text=(
                "Strategic Customer Group"
            ),
            categoryorder="array",
            categoryarray=group_order,
            tickangle=-20,
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=False,
            zeroline=False,
        )

        figure.update_yaxes(
            title_text="Business Score",
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=True,
            gridcolor=(
                "rgba(215,222,230,0.60)"
            ),
            zeroline=False,
        )

        output_path = (
            DASHBOARD_ASSET_DIR
            / "executive_business_score_distribution.html"
        )

        figure.write_html(
            output_path,
            include_plotlyjs="cdn",
            full_html=True,
            config={
                "responsive": True,
                "displaylogo": False,
                "scrollZoom": False,
            },
            default_width="100%",
            default_height="100%",
        )

        generated_figures[
            "business_score_distribution"
        ] = output_path

    if (
        "Commercial_Value_Score"
        in customer_df.columns
        and "Retention_Risk_Score"
        in customer_df.columns
    ):
        value_risk_plot_df = (
            customer_df.copy()
        )

        value_risk_plot_df[
            "Commercial_Value_Score"
        ] = pd.to_numeric(
            value_risk_plot_df[
                "Commercial_Value_Score"
            ],
            errors="coerce",
        )

        value_risk_plot_df[
            "Retention_Risk_Score"
        ] = pd.to_numeric(
            value_risk_plot_df[
                "Retention_Risk_Score"
            ],
            errors="coerce",
        )

        value_risk_plot_df = (
            value_risk_plot_df
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna(
                subset=[
                    "Commercial_Value_Score",
                    "Retention_Risk_Score",
                ]
            )
        )

        if len(value_risk_plot_df) > 25_000:
            value_risk_plot_df = (
                value_risk_plot_df
                .sample(
                    n=25_000,
                    random_state=42,
                )
                .copy()
            )

        color_column = (
            "Value_Risk_Segment"
            if "Value_Risk_Segment"
            in value_risk_plot_df.columns
            else None
        )

        size_column = None

        if (
            "Targeting_Priority_Score"
            in value_risk_plot_df.columns
        ):
            value_risk_plot_df[
                "Targeting_Priority_Score"
            ] = pd.to_numeric(
                value_risk_plot_df[
                    "Targeting_Priority_Score"
                ],
                errors="coerce",
            )

            value_risk_plot_df[
                "Targeting_Priority_Score"
            ] = (
                value_risk_plot_df[
                    "Targeting_Priority_Score"
                ]
                .replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
                .fillna(0)
                .clip(lower=0)
            )

            if (
                value_risk_plot_df[
                    "Targeting_Priority_Score"
                ].max()
                > 0
            ):
                size_column = (
                    "Targeting_Priority_Score"
                )

        hover_columns = [
            column
            for column in [
                "Customer_ID",
                "Strategic_Group",
                "Targeting_Priority",
                "Business_Score",
                "Primary_Opportunity_Type",
            ]
            if column
            in value_risk_plot_df.columns
        ]

        figure = px.scatter(
            value_risk_plot_df,
            x="Commercial_Value_Score",
            y="Retention_Risk_Score",
            color=color_column,
            size=size_column,
            size_max=18,
            hover_data=hover_columns,
            opacity=0.62,
        )

        figure.update_traces(
            marker={
                "line": {
                    "width": 0.4,
                    "color": (
                        "rgba(255,255,255,0.70)"
                    ),
                },
            },
            selector={
                "mode": "markers",
            },
        )

        value_median = float(
            value_risk_plot_df[
                "Commercial_Value_Score"
            ].median()
        )

        risk_median = float(
            value_risk_plot_df[
                "Retention_Risk_Score"
            ].median()
        )

        figure.add_vline(
            x=value_median,
            line_dash="dot",
            line_width=1.5,
            annotation_text="Median Value",
            annotation_position="top right",
        )

        figure.add_hline(
            y=risk_median,
            line_dash="dot",
            line_width=1.5,
            annotation_text="Median Risk",
            annotation_position="top right",
        )

        figure.update_layout(
            title={
                "text": (
                    "Executive Customer Value-Risk Matrix"
                ),
                "x": 0.5,
                "xanchor": "center",
                "y": 0.97,
                "yanchor": "top",
                "font": {
                    "size": 22,
                },
            },
            template="plotly_white",
            height=620,
            autosize=True,
            margin={
                "l": 85,
                "r": 45,
                "t": 100,
                "b": (
                    165
                    if color_column is not None
                    else 90
                ),
            },
            font={
                "size": 13,
            },
            paper_bgcolor="white",
            plot_bgcolor="white",
            hovermode="closest",
            showlegend=(
                color_column is not None
            ),
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -1.19,
                "yanchor": "top",
                "font": {
                    "size": 10,
                },
                "bgcolor": (
                    "rgba(255,255,255,0.94)"
                ),
                "bordercolor": (
                    "rgba(180,190,200,0.65)"
                ),
                "borderwidth": 1,
                "title": {
                    "text": (
                        "Value-Risk Segment"
                        if color_column is not None
                        else ""
                    ),
                    "font": {
                        "size": 11,
                    },
                },
            },
        )

        figure.update_xaxes(
            title_text="Commercial Value Score",
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=True,
            gridcolor=(
                "rgba(215,222,230,0.60)"
            ),
            zeroline=False,
        )

        figure.update_yaxes(
            title_text="Retention Risk Score",
            automargin=True,
            title_standoff=18,
            tickfont={
                "size": 11,
            },
            title_font={
                "size": 14,
            },
            showgrid=True,
            gridcolor=(
                "rgba(215,222,230,0.60)"
            ),
            zeroline=False,
        )

        output_path = (
            DASHBOARD_ASSET_DIR
            / "executive_customer_value_risk_matrix.html"
        )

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

        generated_figures[
            "customer_value_risk_matrix"
        ] = output_path

    manifest_records = []

    for figure_name, figure_path in (
        generated_figures.items()
    ):
        manifest_records.append(
            {
                "Figure_Name": figure_name,
                "Figure_Path": (
                    safe_relative_path(
                        figure_path
                    )
                ),
                "Exists": figure_path.exists(),
                "Source": "Script 06",
            }
        )

    manifest_df = pd.DataFrame(
        manifest_records
    )

    manifest_df.to_csv(
        DASHBOARD_RESULT_DIR
        / "native_dashboard_figure_manifest.csv",
        index=False,
    )

    print_metric(
        "Native Dashboard Figures",
        f"{len(generated_figures):,}",
    )

    return {
        "generated_figures": generated_figures,
        "manifest_df": manifest_df,
    }


# =============================================================================
# PART 9: DISCOVER AND COPY EXISTING INTERACTIVE FIGURES
# =============================================================================

def discover_existing_figures() -> dict:
    """Discover and copy selected upstream HTML figures."""

    print_section("STEP 6: DISCOVER EXISTING INTERACTIVE FIGURES")

    print_purpose(
        "Locate the most decision-relevant Plotly HTML files generated by "
        "Scripts 02–05 and copy them into the final dashboard asset folder so "
        "the executive dashboard remains portable."
    )

    discovered_records = []
    copied_assets = {}

    all_html_files = list(
        FIGURES_DIR.rglob("*.html")
    )

    all_html_files = [
        path
        for path in all_html_files
        if (
            path.resolve()
            != EXECUTIVE_DASHBOARD_PATH.resolve()
            and DASHBOARD_ASSET_DIR
            not in path.parents
        )
    ]

    for pattern in SUPPORTED_HTML_ASSET_PATTERNS:
        matches = [
            path
            for path in all_html_files
            if path.name == pattern
        ]

        if not matches:
            continue

        source_path = sorted(
            matches,
            key=lambda item: (
                len(item.parts),
                str(item),
            ),
        )[0]

        destination_name = sanitize_filename(
            f"upstream_{source_path.parent.name}_{source_path.name}"
        )

        destination_path = (
            DASHBOARD_ASSET_DIR
            / destination_name
        )

        shutil.copy2(
            source_path,
            destination_path,
        )

        asset_key = (
            source_path
            .stem
            .replace("-", "_")
        )

        copied_assets[
            asset_key
        ] = destination_path

        discovered_records.append(
            {
                "Asset_Key": asset_key,
                "Source_Path": safe_relative_path(
                    source_path
                ),
                "Dashboard_Path": safe_relative_path(
                    destination_path
                ),
                "Filename": destination_path.name,
                "Exists": destination_path.exists(),
            }
        )

        if (
            len(discovered_records)
            >= MAX_DASHBOARD_FIGURES
        ):
            break

    manifest_df = pd.DataFrame(
        discovered_records
    )

    manifest_df.to_csv(
        DASHBOARD_MANIFEST_PATH,
        index=False,
    )

    print_metric(
        "Upstream HTML Files Evaluated",
        f"{len(all_html_files):,}",
    )
    print_metric(
        "Interactive Figures Copied",
        f"{len(copied_assets):,}",
    )

    if not manifest_df.empty:
        print_subsection(
            "Dashboard Asset Manifest"
        )

        display_dataframe(
            manifest_df,
            rows=len(
                manifest_df
            ),
        )

    return {
        "copied_assets": copied_assets,
        "manifest_df": manifest_df,
    }


# =============================================================================
# PART 10: BUILD EXECUTIVE NARRATIVE
# =============================================================================

def build_executive_narrative(
    kpi_results: dict,
    dashboard_tables: dict,
    data_results: dict,
) -> dict:
    """Build a governed executive assessment and recommendations."""

    print_section("STEP 7: BUILD EXECUTIVE ASSESSMENT")

    print_purpose(
        "Translate the analytical results into a concise business assessment "
        "covering customer value, retention exposure, targeting readiness, "
        "growth opportunities, positioning differentiation, and governance."
    )

    kpis = kpi_results[
        "kpis"
    ]

    customer_df = kpi_results[
        "customer_df"
    ]

    assessment_points = [
        (
            f"The analysis positions {kpis['total_customers']:,} customers "
            f"across {kpis['strategic_groups']:,} strategic groups and "
            f"{kpis['positioning_zones']:,} perceptual positioning zones."
        ),
        (
            f"The largest strategic group is {kpis['largest_group']}, "
            f"containing {kpis['largest_group_customers']:,} customers."
        ),
        (
            f"The highest-scoring strategic group is "
            f"{kpis['top_business_group']} with an average business score of "
            f"{format_number(kpis['top_business_group_score'])}."
        ),
        (
            f"{kpis['high_priority_customers']:,} customers are classified as "
            f"immediate or high targeting priority, representing "
            f"{format_percentage(kpis['high_priority_share_pct'])} of the "
            f"customer portfolio."
        ),
        (
            f"{kpis['protect_customers']:,} high-value customers have elevated "
            f"retention risk and require protection-oriented intervention."
        ),
        (
            f"{kpis['immediate_opportunities']:,} customers are classified as "
            f"immediate commercial opportunities across growth, retention, or "
            f"monetization strategies."
        ),
        (
            f"The final governed customer output is "
            f"{format_percentage(kpis['final_output_completeness_pct'])} "
            f"complete and provides "
            f"{format_percentage(kpis['targeting_coverage_pct'])} targeting "
            f"coverage."
        ),
    ]

    recommendations = []

    existing_recommendations = (
        data_results[
            "managerial_recommendations"
        ]
    )

    recommendation_column = (
        get_first_existing_column(
            existing_recommendations,
            [
                "Managerial_Recommendation",
                "Recommendation",
            ],
        )
    )

    if (
        recommendation_column is not None
        and not existing_recommendations.empty
    ):
        recommendations.extend(
            existing_recommendations[
                recommendation_column
            ]
            .dropna()
            .astype(str)
            .tolist()
        )

    governed_recommendations = [
        (
            "Protect high-value, high-risk customers through personalized "
            "retention interventions, service recovery, and loyalty benefits."
        ),
        (
            "Prioritize immediate and high-priority customers for campaign "
            "execution while controlling contact frequency to reduce fatigue."
        ),
        (
            "Use strategic customer groups as the primary campaign planning "
            "framework and use positioning zones to refine message design."
        ),
        (
            "Separate growth, retention, and monetization opportunity programs "
            "because each requires a different value proposition and success "
            "metric."
        ),
        (
            "Use business score, targeting priority, and retention risk jointly "
            "rather than relying on customer revenue alone."
        ),
        (
            "Track conversion, incremental revenue, retained value, response "
            "rate, and campaign profitability by strategic customer group."
        ),
        (
            "Review positioning models periodically as customer behavior, "
            "product preferences, and campaign responsiveness change."
        ),
    ]

    for recommendation in governed_recommendations:
        if recommendation not in recommendations:
            recommendations.append(
                recommendation
            )

    recommendations = recommendations[:10]

    recommendation_df = pd.DataFrame(
        {
            "Recommendation_Number": np.arange(
                1,
                len(recommendations) + 1,
            ),
            "Managerial_Recommendation": (
                recommendations
            ),
        }
    )

    assessment_df = pd.DataFrame(
        {
            "Assessment_Number": np.arange(
                1,
                len(assessment_points) + 1,
            ),
            "Executive_Assessment": (
                assessment_points
            ),
        }
    )

    assessment_df.to_csv(
        DASHBOARD_RESULT_DIR
        / "executive_assessment.csv",
        index=False,
    )

    recommendation_df.to_csv(
        DASHBOARD_RESULT_DIR
        / "managerial_recommendations.csv",
        index=False,
    )

    priority_customers = pd.DataFrame()

    required_priority_columns = [
        "Customer_ID",
        "Strategic_Group",
        "Business_Score",
        "Targeting_Priority_Score",
        "Targeting_Priority",
        "Value_Risk_Segment",
        "Primary_Opportunity_Type",
        "Primary_Opportunity_Score",
        "Recommended_Offer_Strategy",
        "Recommended_Channel_Strategy",
    ]

    available_priority_columns = [
        column
        for column in required_priority_columns
        if column in customer_df.columns
    ]

    if available_priority_columns:
        priority_customers = (
            customer_df[
                available_priority_columns
            ]
            .sort_values(
                [
                    column
                    for column in [
                        "Targeting_Priority_Score",
                        "Business_Score",
                    ]
                    if column
                    in customer_df.columns
                ],
                ascending=False,
            )
            .head(100)
        )

        priority_customers.to_csv(
            DASHBOARD_RESULT_DIR
            / "top_100_priority_customers.csv",
            index=False,
        )

    summary = {
        "assessment_points": int(
            len(assessment_points)
        ),
        "managerial_recommendations": int(
            len(recommendations)
        ),
        "priority_customer_records": int(
            len(priority_customers)
        ),
    }

    print_metric(
        "Executive Assessment Points",
        f"{len(assessment_points):,}",
    )
    print_metric(
        "Managerial Recommendations",
        f"{len(recommendations):,}",
    )
    print_metric(
        "Priority Customer Records",
        f"{len(priority_customers):,}",
    )

    return {
        "assessment_df": assessment_df,
        "recommendation_df": recommendation_df,
        "priority_customers": priority_customers,
        "summary": summary,
    }


# =============================================================================
# PART 11: ASSEMBLE EXECUTIVE DASHBOARD HTML
# =============================================================================

def assemble_dashboard_html(
    validation_results: dict,
    data_results: dict,
    kpi_results: dict,
    dashboard_tables: dict,
    visualization_results: dict,
    discovery_results: dict,
    narrative_results: dict,
) -> str:
    """Assemble the final standalone executive dashboard."""

    print_section("STEP 8: ASSEMBLE EXECUTIVE DASHBOARD HTML")

    print_purpose(
        "Combine executive KPIs, strategic customer analytics, perceptual "
        "mapping, targeting priorities, business opportunities, governance, "
        "managerial recommendations, and interactive visualizations into one "
        "portable HTML dashboard."
    )

    kpis = kpi_results[
        "kpis"
    ]

    native_figures = visualization_results[
        "generated_figures"
    ]

    copied_assets = discovery_results[
        "copied_assets"
    ]

    all_assets = {
        **native_figures,
        **copied_assets,
    }

    def dashboard_asset_reference(
        path: Path,
    ) -> str:
        return (
            "assets/"
            + path.name
        )

    executive_kpi_cards = "".join(
        [
            create_kpi_card(
                "Customers Positioned",
                format_integer(
                    kpis[
                        "total_customers"
                    ]
                ),
                (
                    "Customers with governed positioning "
                    "and targeting outputs."
                ),
            ),
            create_kpi_card(
                "Strategic Groups",
                format_integer(
                    kpis[
                        "strategic_groups"
                    ]
                ),
                (
                    "Commercially interpretable customer "
                    "groups."
                ),
            ),
            create_kpi_card(
                "Positioning Zones",
                format_integer(
                    kpis[
                        "positioning_zones"
                    ]
                ),
                (
                    "Customer territories identified in "
                    "perceptual space."
                ),
            ),
            create_kpi_card(
                "High-Priority Customers",
                format_integer(
                    kpis[
                        "high_priority_customers"
                    ]
                ),
                (
                    f"{format_percentage(kpis['high_priority_share_pct'])} "
                    f"of the customer portfolio."
                ),
                "warning",
            ),
            create_kpi_card(
                "Protect Customers",
                format_integer(
                    kpis[
                        "protect_customers"
                    ]
                ),
                (
                    "High-value customers with elevated "
                    "retention risk."
                ),
                "risk",
            ),
            create_kpi_card(
                "Immediate Opportunities",
                format_integer(
                    kpis[
                        "immediate_opportunities"
                    ]
                ),
                (
                    "Immediate growth, retention, or "
                    "monetization opportunities."
                ),
                "positive",
            ),
            create_kpi_card(
                "Average Business Score",
                format_number(
                    kpis[
                        "average_business_score"
                    ],
                    1,
                ),
                (
                    "Composite score combining customer "
                    "value, relationship, growth, and risk."
                ),
            ),
            create_kpi_card(
                "Average Targeting Priority",
                format_number(
                    kpis[
                        "average_targeting_priority"
                    ],
                    1,
                ),
                (
                    "Average campaign targeting readiness "
                    "score."
                ),
            ),
            create_kpi_card(
                "Average Commercial Value",
                format_number(
                    kpis[
                        "average_commercial_value"
                    ],
                    1,
                ),
                (
                    "Average customer commercial value "
                    "percentile score."
                ),
            ),
            create_kpi_card(
                "Average Growth Potential",
                format_number(
                    kpis[
                        "average_growth_potential"
                    ],
                    1,
                ),
                (
                    "Average customer development and "
                    "expansion potential."
                ),
                "positive",
            ),
            create_kpi_card(
                "Average Retention Risk",
                format_number(
                    kpis[
                        "average_retention_risk"
                    ],
                    1,
                ),
                (
                    "Average customer retention exposure "
                    "score."
                ),
                "risk",
            ),
            create_kpi_card(
                "Output Completeness",
                format_percentage(
                    kpis[
                        "final_output_completeness_pct"
                    ]
                ),
                (
                    "Completeness of the final governed "
                    "customer output."
                ),
                "governance",
            ),
        ]
    )

    assessment_list = "".join(
        [
            f"<li>{escape(str(value))}</li>"
            for value in narrative_results[
                "assessment_df"
            ][
                "Executive_Assessment"
            ].tolist()
        ]
    )

    recommendation_list = "".join(
        [
            f"<li>{escape(str(value))}</li>"
            for value in narrative_results[
                "recommendation_df"
            ][
                "Managerial_Recommendation"
            ].tolist()
        ]
    )

    visual_cards = []

    figure_metadata = {
        "strategic_group_distribution": (
            "Strategic Customer Groups",
            (
                "Distribution and relative size of the final "
                "strategic customer groups."
            ),
        ),
        "value_risk_portfolio": (
            "Customer Value-Risk Portfolio",
            (
                "Portfolio composition across protect, grow, "
                "recover, and nurture strategies."
            ),
        ),
        "targeting_priority": (
            "Customer Targeting Priority",
            (
                "Customer volume and commercial profile by "
                "targeting priority."
            ),
        ),
        "commercial_opportunities": (
            "Commercial Opportunity Portfolio",
            (
                "Growth, retention, and monetization "
                "opportunities identified in the customer base."
            ),
        ),
        "business_score_distribution": (
            "Business Score Distribution",
            (
                "Variation in composite business value across "
                "strategic groups."
            ),
        ),
        "customer_value_risk_matrix": (
            "Executive Value-Risk Matrix",
            (
                "Customer-level commercial value and retention "
                "risk relationship."
            ),
        ),
        "customer_pca_perceptual_map": (
            "PCA Customer Perceptual Map",
            (
                "Customer positions across the primary principal "
                "component dimensions."
            ),
        ),
        "customer_pca_biplot": (
            "PCA Customer Biplot",
            (
                "Customer locations and the observed features "
                "driving the primary PCA directions."
            ),
        ),
        "customer_factor_perceptual_map": (
            "Factor Customer Perceptual Map",
            (
                "Customer positions across interpretable latent "
                "factor dimensions."
            ),
        ),
        "customer_factor_biplot": (
            "Factor Customer Biplot",
            (
                "Factor positions and observed variables defining "
                "the latent constructs."
            ),
        ),
        "pca_quadrant_map": (
            "PCA Strategic Quadrants",
            (
                "Customer classification across the primary PCA "
                "perceptual quadrants."
            ),
        ),
        "factor_quadrant_map": (
            "Factor Strategic Quadrants",
            (
                "Customer classification across rotated factor "
                "quadrants."
            ),
        ),
        "customer_positioning_zones": (
            "Customer Positioning Zones",
            (
                "Natural customer territories discovered in "
                "perceptual space."
            ),
        ),
        "perceptual_space_density_heatmap": (
            "Perceptual Space Density",
            (
                "Customer concentration and whitespace across the "
                "perceptual map."
            ),
        ),
        "competitive_space_map": (
            "Crowded and Underrepresented Positions",
            (
                "Comparison of crowded mainstream positions and "
                "underrepresented customer territories."
            ),
        ),
        "strategic_customer_group_map": (
            "Strategic Customer Group Map",
            (
                "Customer strategic groups displayed within the "
                "primary positioning space."
            ),
        ),
        "customer_value_risk_matrix": (
            "Customer Value-Risk Matrix",
            (
                "Customer value and retention exposure used to "
                "guide protection and growth actions."
            ),
        ),
        "strategic_customer_persona_radar": (
            "Strategic Customer Personas",
            (
                "Comparison of customer persona value, growth, "
                "relationship, differentiation, and risk profiles."
            ),
        ),
        "customer_growth_opportunity_map": (
            "Customer Growth Opportunity Map",
            (
                "Commercial value and growth potential across the "
                "customer opportunity portfolio."
            ),
        ),
    }

    for asset_key, asset_path in (
        all_assets.items()
    ):
        metadata = figure_metadata.get(
            asset_key,
            (
                clean_name(
                    asset_key
                ).title(),
                (
                    "Interactive analytical visualization generated "
                    "by the project workflow."
                ),
            ),
        )

        visual_cards.append(
            create_iframe_card(
                title=metadata[0],
                description=metadata[1],
                relative_asset_path=(
                    dashboard_asset_reference(
                        asset_path
                    )
                ),
            )
        )

    if visual_cards:
        visuals_html = "".join(
            visual_cards
        )
    else:
        visuals_html = (
            "<p class='empty-message'>"
            "No interactive visualizations were discovered."
            "</p>"
        )

    #generated_at = datetime.now().strftime(
      #  "%Y-%m-%d %H:%M:%S"
    #)

    html = f"""
<!DOCTYPE html>
<html lang="en">

<head>

    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1.0"
    >

    <title>{escape(PROJECT_NAME)}</title>

    <style>

        :root {{
            --background: #eef2f7;
            --surface: #ffffff;
            --surface-alt: #f8fafc;
            --primary: #102a43;
            --secondary: #1e4d73;
            --accent: #2f80a8;
            --positive: #26734d;
            --warning: #b66a00;
            --risk: #a63a3a;
            --governance: #5c4b8a;
            --text: #1f2933;
            --muted: #5f6c7b;
            --border: #d9e2ec;
            --shadow:
                0 12px 32px
                rgba(15, 23, 42, 0.09);
        }}

        * {{
            box-sizing: border-box;
        }}

        html {{
            scroll-behavior: smooth;
        }}

        body {{
            margin: 0;
            font-family:
                Inter,
                Arial,
                Helvetica,
                sans-serif;
            background: var(--background);
            color: var(--text);
            line-height: 1.65;
        }}

        .hero {{
            background:
                linear-gradient(
                    135deg,
                    #071c2c,
                    #123d5d 55%,
                    #206388
                );
            color: white;
            padding: 64px 6% 54px 6%;
        }}

        .hero-content {{
            max-width: 1500px;
            margin: 0 auto;
        }}

        .hero-badge {{
            display: inline-block;
            background:
                rgba(
                    255,
                    255,
                    255,
                    0.13
                );
            border:
                1px solid
                rgba(
                    255,
                    255,
                    255,
                    0.28
                );
            border-radius: 999px;
            padding: 7px 14px;
            margin-bottom: 18px;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }}

        .hero h1 {{
            margin: 0;
            max-width: 1100px;
            font-size: clamp(
                34px,
                5vw,
                58px
            );
            line-height: 1.12;
        }}

        .hero p {{
            max-width: 1150px;
            margin: 20px 0 0 0;
            font-size: 18px;
            opacity: 0.93;
        }}

        .hero-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px 24px;
            margin-top: 28px;
            font-size: 14px;
            opacity: 0.9;
        }}

        .navigation {{
            position: sticky;
            top: 0;
            z-index: 1000;
            background:
                rgba(
                    255,
                    255,
                    255,
                    0.96
                );
            border-bottom:
                1px solid
                var(--border);
            backdrop-filter: blur(12px);
        }}

        .navigation-inner {{
            max-width: 1500px;
            margin: 0 auto;
            padding: 12px 5%;
            display: flex;
            gap: 10px;
            overflow-x: auto;
        }}

        .navigation a {{
            flex: 0 0 auto;
            color: var(--primary);
            text-decoration: none;
            font-size: 13px;
            font-weight: 700;
            padding: 8px 12px;
            border-radius: 8px;
        }}

        .navigation a:hover {{
            background: #e8f1f7;
        }}

        .container {{
            width: 94%;
            max-width: 1500px;
            margin: 32px auto 70px auto;
        }}

        .section {{
            background: var(--surface);
            border:
                1px solid
                rgba(
                    217,
                    226,
                    236,
                    0.85
                );
            border-radius: 16px;
            padding: 30px;
            margin-bottom: 28px;
            box-shadow: var(--shadow);
        }}

        .section-header {{
            margin-bottom: 22px;
        }}

        .section-header h2 {{
            margin: 0 0 7px 0;
            color: var(--primary);
            font-size: 28px;
        }}

        .section-header p {{
            margin: 0;
            color: var(--muted);
            max-width: 1100px;
        }}

        .kpi-grid {{
            display: grid;
            grid-template-columns:
                repeat(
                    auto-fit,
                    minmax(220px, 1fr)
                );
            gap: 18px;
        }}

        .kpi-card {{
            min-height: 155px;
            padding: 20px;
            border-radius: 13px;
            border:
                1px solid
                var(--border);
            border-top:
                5px solid
                var(--secondary);
            background:
                linear-gradient(
                    180deg,
                    #ffffff,
                    #f8fafc
                );
        }}

        .kpi-card.warning {{
            border-top-color: var(--warning);
        }}

        .kpi-card.risk {{
            border-top-color: var(--risk);
        }}

        .kpi-card.positive {{
            border-top-color: var(--positive);
        }}

        .kpi-card.governance {{
            border-top-color: var(--governance);
        }}

        .kpi-label {{
            color: var(--muted);
            font-size: 13px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}

        .kpi-value {{
            margin-top: 8px;
            color: var(--primary);
            font-size: 30px;
            font-weight: 800;
            line-height: 1.15;
        }}

        .kpi-description {{
            margin-top: 10px;
            color: var(--muted);
            font-size: 13px;
        }}

        .executive-grid {{
            display: grid;
            grid-template-columns:
                repeat(
                    auto-fit,
                    minmax(420px, 1fr)
                );
            gap: 22px;
        }}

        .assessment-box,
        .recommendation-box,
        .governance-box {{
            border-radius: 12px;
            padding: 22px 24px;
        }}

        .assessment-box {{
            background: #edf6fb;
            border-left: 5px solid var(--accent);
        }}

        .recommendation-box {{
            background: #edf8f1;
            border-left: 5px solid var(--positive);
        }}

        .governance-box {{
            background: #f3f0fa;
            border-left: 5px solid var(--governance);
        }}

        .assessment-box h3,
        .recommendation-box h3,
        .governance-box h3 {{
            margin-top: 0;
            color: var(--primary);
        }}

        .assessment-box li,
        .recommendation-box li,
        .governance-box li {{
            margin-bottom: 10px;
        }}

        .visual-grid {{
            display: grid;
            grid-template-columns:
                repeat(
                    auto-fit,
                    minmax(560px, 1fr)
                );
            gap: 24px;
        }}

        .visual-card {{
            background: var(--surface-alt);
            border:
                1px solid
                var(--border);
            border-radius: 13px;
            padding: 18px;
            overflow: hidden;
        }}

        .visual-card h3 {{
            margin:
                0
                0
                6px
                0;
            color: var(--primary);
            font-size: 20px;
        }}

        .visual-card p {{
            margin:
                0
                0
                14px
                0;
            color: var(--muted);
            font-size: 14px;
        }}

        .visual-card iframe {{
            width: 100%;
            height: 620px;
            border:
                1px solid
                var(--border);
            border-radius: 10px;
            background: white;
        }}

        .table-wrapper {{
            overflow-x: auto;
            overflow-y: auto;
            max-height: 650px;
            border:
                1px solid
                var(--border);
            border-radius: 10px;
        }}

        .analytics-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }}

        .analytics-table th {{
            background: var(--primary);
            color: white;
            padding: 12px;
            text-align: left;
            position: sticky;
            top: 0;
            z-index: 2;
            white-space: nowrap;
        }}

        .analytics-table td {{
            padding: 11px 12px;
            border-bottom:
                1px solid
                var(--border);
            vertical-align: top;
        }}

        .analytics-table tr:nth-child(even) {{
            background: var(--surface-alt);
        }}

        .analytics-table tr:hover {{
            background: #eaf3f8;
        }}

        .two-column {{
            display: grid;
            grid-template-columns:
                repeat(
                    auto-fit,
                    minmax(440px, 1fr)
                );
            gap: 22px;
        }}

        .subsection {{
            background: var(--surface-alt);
            border:
                1px solid
                var(--border);
            border-radius: 12px;
            padding: 20px;
        }}

        .subsection h3 {{
            margin-top: 0;
            color: var(--primary);
        }}

        .metric-highlight {{
            padding: 20px;
            border-radius: 12px;
            background:
                linear-gradient(
                    135deg,
                    #0d2f47,
                    #1f6285
                );
            color: white;
        }}

        .metric-highlight h3 {{
            margin-top: 0;
            color: white;
        }}

        .metric-highlight strong {{
            font-size: 20px;
        }}

        .empty-message {{
            color: var(--muted);
            font-style: italic;
        }}

        .output-list {{
            list-style: none;
            padding: 0;
            margin: 0;
        }}

        .output-list li {{
            margin-bottom: 10px;
            padding: 12px 14px;
            background: var(--surface-alt);
            border:
                1px solid
                var(--border);
            border-radius: 8px;
            word-break: break-all;
        }}

        .footer {{
            background: var(--primary);
            color: white;
            padding: 34px 6%;
            text-align: center;
        }}

        .footer p {{
            margin: 5px 0;
            opacity: 0.9;
        }}

        @media (
            max-width: 800px
        ) {{
            .section {{
                padding: 20px;
            }}

            .visual-grid,
            .executive-grid,
            .two-column {{
                grid-template-columns: 1fr;
            }}

            .visual-card iframe {{
                height: 500px;
            }}

            .navigation-inner {{
                padding-left: 3%;
                padding-right: 3%;
            }}
        }}

    </style>

</head>

<body>

    <header class="hero">

        <div class="hero-content">

            <div class="hero-badge">
                Enterprise Customer Analytics
            </div>

            <h1>
                {escape(PROJECT_NAME)}
            </h1>

            <p>
                End-to-end customer positioning analytics combining data
                preparation, multivariate diagnostics, principal component
                analysis, factor analysis, perceptual mapping, strategic
                customer groups, value-risk analysis, customer personas,
                campaign targeting, commercial opportunities, and governed
                customer-level outputs.
            </p>

            <div class="hero-meta">
                <span>
                    Prepared by: {escape(AUTHOR)}
                </span>

                <span>
                    
                </span>

                <span>
                    Dashboard Script: {escape(SCRIPT_NAME)}
                </span>
            </div>

        </div>

    </header>

    <nav class="navigation">

        <div class="navigation-inner">

            <a href="#executive-overview">
                Executive Overview
            </a>

            <a href="#assessment">
                Executive Assessment
            </a>

            <a href="#strategic-groups">
                Strategic Groups
            </a>

            <a href="#value-risk">
                Value-Risk
            </a>

            <a href="#targeting">
                Targeting
            </a>

            <a href="#opportunities">
                Opportunities
            </a>

            <a href="#positioning">
                Perceptual Mapping
            </a>

            <a href="#personas">
                Personas
            </a>

            <a href="#governance">
                Governance
            </a>

        </div>

    </nav>

    <main class="container">

        <section
            class="section"
            id="executive-overview"
        >

            {create_section_header(
                "Executive KPI Overview",
                (
                    "Portfolio-level customer positioning, value, risk, "
                    "targeting, opportunity, and governance metrics."
                ),
            )}

            <div class="kpi-grid">
                {executive_kpi_cards}
            </div>

        </section>

        <section
            class="section"
            id="assessment"
        >

            {create_section_header(
                "Executive Assessment",
                (
                    "Decision-oriented interpretation of the customer "
                    "positioning analytics."
                ),
            )}

            <div class="executive-grid">

                <div class="assessment-box">

                    <h3>
                        Executive Findings
                    </h3>

                    <ol>
                        {assessment_list}
                    </ol>

                </div>

                <div class="recommendation-box">

                    <h3>
                        Managerial Recommendations
                    </h3>

                    <ol>
                        {recommendation_list}
                    </ol>

                </div>

            </div>

        </section>

        <section
            class="section"
            id="strategic-groups"
        >

            {create_section_header(
                "Strategic Customer Groups",
                (
                    "Commercially interpretable customer groups based on "
                    "value, relationship strength, growth potential, "
                    "differentiation, and retention risk."
                ),
            )}

            <div class="metric-highlight">

                <h3>
                    Highest-Scoring Strategic Group
                </h3>

                <p>
                    <strong>
                        {escape(str(kpis['top_business_group']))}
                    </strong>
                    achieved an average business score of
                    <strong>
                        {format_number(
                            kpis['top_business_group_score']
                        )}
                    </strong>.
                </p>

            </div>

            <br>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dashboard_tables[
                        'strategic_group_table'
                    ],
                    max_rows=MAX_TABLE_ROWS,
                )}
            </div>

        </section>

        <section
            class="section"
            id="value-risk"
        >

            {create_section_header(
                "Customer Value and Retention Risk",
                (
                    "Customer portfolio classification used to separate "
                    "protection, growth, recovery, and nurture strategies."
                ),
            )}

            <div class="two-column">

                <div class="subsection">

                    <h3>
                        Value-Risk Portfolio
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'value_risk_table'
                            ],
                            max_rows=20,
                        )}
                    </div>

                </div>

                <div class="subsection">

                    <h3>
                        PCA Strategic Quadrants
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'pca_quadrant_table'
                            ],
                            max_rows=10,
                        )}
                    </div>

                </div>

            </div>

        </section>

        <section
            class="section"
            id="targeting"
        >

            {create_section_header(
                "Customer Targeting Strategy",
                (
                    "Campaign priorities and primary marketing objectives "
                    "derived from customer value, growth potential, "
                    "relationship strength, and retention risk."
                ),
            )}

            <div class="two-column">

                <div class="subsection">

                    <h3>
                        Targeting Priority
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'targeting_priority_table'
                            ],
                            max_rows=15,
                        )}
                    </div>

                </div>

                <div class="subsection">

                    <h3>
                        Marketing Objectives
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'marketing_objective_table'
                            ],
                            max_rows=15,
                        )}
                    </div>

                </div>

            </div>

        </section>

        <section
            class="section"
            id="opportunities"
        >

            {create_section_header(
                "Commercial Opportunity Portfolio",
                (
                    "Customer-level growth, retention, and monetization "
                    "opportunities prioritized by commercial readiness."
                ),
            )}

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dashboard_tables[
                        'opportunity_table'
                    ],
                    max_rows=MAX_TABLE_ROWS,
                )}
            </div>

        </section>

        <section
            class="section"
            id="positioning"
        >

            {create_section_header(
                "Perceptual Positioning and Competitive Space",
                (
                    "Customer positions, positioning zones, quadrants, "
                    "crowded territories, and whitespace opportunities."
                ),
            )}

            <div class="two-column">

                <div class="subsection">

                    <h3>
                        Positioning Zone Profiles
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'zone_table'
                            ],
                            max_rows=MAX_TABLE_ROWS,
                        )}
                    </div>

                </div>

                <div class="subsection">

                    <h3>
                        Factor Strategic Quadrants
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'factor_quadrant_table'
                            ],
                            max_rows=10,
                        )}
                    </div>

                </div>

            </div>

            <br>

            <div class="two-column">

                <div class="subsection">

                    <h3>
                        Whitespace Opportunities
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'whitespace_table'
                            ],
                            max_rows=15,
                        )}
                    </div>

                </div>

                <div class="subsection">

                    <h3>
                        Crowded Positioning Territories
                    </h3>

                    <div class="table-wrapper">
                        {dataframe_to_html_table(
                            dashboard_tables[
                                'crowded_table'
                            ],
                            max_rows=15,
                        )}
                    </div>

                </div>

            </div>

        </section>

        <section class="section">

            {create_section_header(
                "Interactive Analytics",
                (
                    "Interactive visualizations generated across the "
                    "customer positioning workflow."
                ),
            )}

            <div class="visual-grid">
                {visuals_html}
            </div>

        </section>

        <section
            class="section"
            id="personas"
        >

            {create_section_header(
                "Strategic Customer Personas",
                (
                    "Persona-level customer profiles combining value, "
                    "relationship strength, growth potential, "
                    "differentiation, risk, and targeting strategy."
                ),
            )}

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dashboard_tables[
                        'persona_table'
                    ],
                    max_rows=MAX_TABLE_ROWS,
                )}
            </div>

        </section>

        <section class="section">

            {create_section_header(
                "Business Performance by Position",
                (
                    "Available revenue, profit, engagement, satisfaction, "
                    "order, and retention metrics by positioning zone."
                ),
            )}

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dashboard_tables[
                        'business_overlay_table'
                    ],
                    max_rows=MAX_TABLE_ROWS,
                )}
            </div>

        </section>

        <section class="section">

            {create_section_header(
                "Top Priority Customer Preview",
                (
                    "Preview of the highest-priority customer records for "
                    "marketing activation and retention management."
                ),
            )}

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dashboard_tables[
                        'customer_preview_table'
                    ],
                    max_rows=MAX_CUSTOMER_PREVIEW_ROWS,
                )}
            </div>

        </section>

        <section
            class="section"
            id="governance"
        >

            {create_section_header(
                "Model Governance and Reproducibility",
                (
                    "Project input validation, analytical source coverage, "
                    "customer output coverage, and governed deliverables."
                ),
            )}

            <div class="executive-grid">

                <div class="governance-box">

                    <h3>
                        Governance Summary
                    </h3>

                    <ul>
                        <li>
                            Required input availability:
                            <strong>
                                {
                                    validation_results[
                                        'summary'
                                    ][
                                        'required_inputs_available'
                                    ]
                                }/
                                {
                                    validation_results[
                                        'summary'
                                    ][
                                        'required_inputs'
                                    ]
                                }
                            </strong>
                        </li>

                        <li>
                            Dashboard source coverage:
                            <strong>
                                {
                                    kpis[
                                        'dashboard_sources_available'
                                    ]
                                }/
                                {
                                    kpis[
                                        'dashboard_sources_evaluated'
                                    ]
                                }
                            </strong>
                        </li>

                        <li>
                            Targeting coverage:
                            <strong>
                                {
                                    format_percentage(
                                        kpis[
                                            'targeting_coverage_pct'
                                        ]
                                    )
                                }
                            </strong>
                        </li>

                        <li>
                            Perceptual mapping coverage:
                            <strong>
                                {
                                    format_percentage(
                                        kpis[
                                            'perceptual_coverage_pct'
                                        ]
                                    )
                                }
                            </strong>
                        </li>

                        <li>
                            Final customer output columns:
                            <strong>
                                {
                                    format_integer(
                                        kpis[
                                            'final_output_columns'
                                        ]
                                    )
                                }
                            </strong>
                        </li>
                    </ul>

                </div>

                <div class="governance-box">

                    <h3>
                        Governed Outputs
                    </h3>

                    <ul class="output-list">

                        <li>
                            data/processed/customer_positioning_output.csv
                        </li>

                        <li>
                            data/processed/customer_targeting_recommendations.csv
                        </li>

                        <li>
                            data/processed/customer_perceptual_positioning_output.csv
                        </li>

                        <li>
                            figures/src06_01_executive_dashboard/executive_dashboard.html
                        </li>

                        <li>
                            results/src06_01_executive_dashboard/
                        </li>

                    </ul>

                </div>

            </div>

            <br>

            <div class="table-wrapper">
                {dataframe_to_html_table(
                    dashboard_tables[
                        'source_manifest_table'
                    ],
                    max_rows=50,
                )}
            </div>

        </section>

    </main>

    <footer class="footer">

        <p>
            <strong>
                {escape(PROJECT_NAME)}
            </strong>
        </p>

        <p>
            Prepared by {escape(AUTHOR)}
        </p>

        <p>
            Generated through {escape(SCRIPT_NAME)}
        </p>

    </footer>

    <!-- =============================================================== -->
    <!-- EXECUTIVE CONCLUSION -->
    <!-- =============================================================== -->

    <div class="section">

        <h2>Executive Conclusion</h2>

        <div class="two-column">

            <div class="card">

                <h3>Business Summary</h3>

                <p>
                    This customer analytics solution integrates customer
                    segmentation, behavioral profiling, perceptual mapping,
                    principal component analysis (PCA), factor analysis,
                    strategic quadrant analysis, commercial opportunity
                    assessment, and business scoring into a unified executive
                    decision-support framework.
                </p>

                <p>
                    Rather than evaluating customers solely by historical
                    purchasing behavior, the framework identifies underlying
                    customer positioning, commercial potential, engagement
                    characteristics, and long-term strategic value. These
                    analytical perspectives enable organizations to prioritize
                    customer acquisition, retention, monetization, and
                    relationship management using objective, data-driven
                    evidence.
                </p>

            </div>

            <div class="card">

                <h3>Strategic Value</h3>

                <ul>

                    <li>
                        Customer segments prioritized by commercial opportunity
                        and business impact.
                    </li>

                    <li>
                        High-value customer groups identified for retention and
                        loyalty initiatives.
                    </li>

                    <li>
                        Growth opportunities highlighted through perceptual
                        positioning and strategic quadrant analysis.
                    </li>

                    <li>
                        Marketing investment aligned with customer profitability
                        and long-term value creation.
                    </li>

                    <li>
                        Executive KPIs consolidated into a single enterprise
                        decision-support dashboard.
                    </li>

                    <li>
                        Analytical outputs designed to support strategic
                        planning, campaign optimization, and continuous
                        performance monitoring.
                    </li>

                </ul>

            </div>

        </div>

        <div class="card">

            <h3>Final Assessment</h3>

            <p>
                Overall, this analytical framework transforms large-scale
                customer data into actionable business intelligence by combining
                machine learning, multivariate statistical analysis, customer
                segmentation, and executive visualization techniques. The
                resulting insights support more effective customer portfolio
                management, improve commercial decision-making, strengthen
                marketing resource allocation, and provide a scalable foundation
                for long-term customer value optimization.
            </p>

        </div>

    </div>

</body>

</html>
"""

    print_metric(
        "Dashboard HTML Characters",
        f"{len(html):,}",
    )
    print_metric(
        "Interactive Visual Cards",
        f"{len(visual_cards):,}",
    )

    return html


# =============================================================================
# PART 12: SAVE DASHBOARD AND GOVERNANCE OUTPUTS
# =============================================================================

def save_dashboard_outputs(
    dashboard_html: str,
    validation_results: dict,
    data_results: dict,
    kpi_results: dict,
    visualization_results: dict,
    discovery_results: dict,
    narrative_results: dict,
) -> dict:
    """Save the final dashboard and dashboard governance outputs."""

    print_section("STEP 9: SAVE EXECUTIVE DASHBOARD OUTPUTS")

    print_purpose(
        "Save the final HTML dashboard, executive summary, asset manifest, "
        "governance metadata, and recruiter-ready copies."
    )

    EXECUTIVE_DASHBOARD_PATH.write_text(
        dashboard_html,
        encoding="utf-8",
    )

    docs_dashboard_path = (
        DOCS_DIR
        / "executive_dashboard.html"
    )

    shutil.copy2(
        EXECUTIVE_DASHBOARD_PATH,
        docs_dashboard_path,
    )

    docs_asset_dir = (
        DOCS_DIR
        / "assets"
    )

    if docs_asset_dir.exists():
        shutil.rmtree(
            docs_asset_dir
        )

    shutil.copytree(
        DASHBOARD_ASSET_DIR,
        docs_asset_dir,
    )

    dashboard_summary = {
        "project": PROJECT_NAME,
        "script": SCRIPT_NAME,
        "author": AUTHOR,
        #"generated_at": (
            #datetime.now().isoformat()
        #),
        "dashboard_path": safe_relative_path(
            EXECUTIVE_DASHBOARD_PATH
        ),
        "github_pages_dashboard_path": (
            safe_relative_path(
                docs_dashboard_path
            )
        ),
        "dashboard_assets": int(
            len(
                list(
                    DASHBOARD_ASSET_DIR.glob(
                        "*.html"
                    )
                )
            )
        ),
        "native_figures": int(
            len(
                visualization_results[
                    "generated_figures"
                ]
            )
        ),
        "upstream_figures": int(
            len(
                discovery_results[
                    "copied_assets"
                ]
            )
        ),
        "customers_positioned": int(
            kpi_results[
                "kpis"
            ][
                "total_customers"
            ]
        ),
        "strategic_groups": int(
            kpi_results[
                "kpis"
            ][
                "strategic_groups"
            ]
        ),
        "positioning_zones": int(
            kpi_results[
                "kpis"
            ][
                "positioning_zones"
            ]
        ),
        "required_inputs_available": int(
            validation_results[
                "summary"
            ][
                "required_inputs_available"
            ]
        ),
        "required_inputs": int(
            validation_results[
                "summary"
            ][
                "required_inputs"
            ]
        ),
        "dashboard_sources_available": int(
            data_results[
                "summary"
            ][
                "summary_sources_available"
            ]
        ),
        "dashboard_sources_evaluated": int(
            data_results[
                "summary"
            ][
                "summary_sources_evaluated"
            ]
        ),
        "executive_assessment_points": int(
            narrative_results[
                "summary"
            ][
                "assessment_points"
            ]
        ),
        "managerial_recommendations": int(
            narrative_results[
                "summary"
            ][
                "managerial_recommendations"
            ]
        ),
    }

    save_json(
        dashboard_summary,
        EXECUTIVE_SUMMARY_PATH,
    )

    output_manifest = pd.DataFrame(
        [
            {
                "Output": (
                    "Final Executive Dashboard"
                ),
                "Path": safe_relative_path(
                    EXECUTIVE_DASHBOARD_PATH
                ),
                "Purpose": (
                    "Primary standalone executive dashboard."
                ),
            },
            {
                "Output": (
                    "GitHub Pages Dashboard"
                ),
                "Path": safe_relative_path(
                    docs_dashboard_path
                ),
                "Purpose": (
                    "Dashboard copy prepared for GitHub Pages."
                ),
            },
            {
                "Output": (
                    "Dashboard Asset Folder"
                ),
                "Path": safe_relative_path(
                    DASHBOARD_ASSET_DIR
                ),
                "Purpose": (
                    "Portable interactive visual assets."
                ),
            },
            {
                "Output": (
                    "Final Customer Positioning"
                ),
                "Path": safe_relative_path(
                    FINAL_CUSTOMER_POSITIONING_PATH
                ),
                "Purpose": (
                    "Governed customer-level positioning output."
                ),
            },
            {
                "Output": (
                    "Targeting Recommendations"
                ),
                "Path": safe_relative_path(
                    TARGETING_RECOMMENDATIONS_PATH
                ),
                "Purpose": (
                    "Customer-level targeting recommendations."
                ),
            },
            {
                "Output": (
                    "Dashboard Results"
                ),
                "Path": safe_relative_path(
                    DASHBOARD_RESULT_DIR
                ),
                "Purpose": (
                    "Executive KPIs, summaries, tables, and manifests."
                ),
            },
        ]
    )

    output_manifest.to_csv(
        DASHBOARD_RESULT_DIR
        / "dashboard_output_manifest.csv",
        index=False,
    )

    print_metric(
        "Primary Dashboard",
        safe_relative_path(
            EXECUTIVE_DASHBOARD_PATH
        ),
    )
    print_metric(
        "GitHub Pages Dashboard",
        safe_relative_path(
            docs_dashboard_path
        ),
    )
    print_metric(
        "Dashboard Assets",
        (
            f"{dashboard_summary['dashboard_assets']:,}"
        ),
    )

    return {
        "dashboard_summary": dashboard_summary,
        "output_manifest": output_manifest,
        "docs_dashboard_path": (
            docs_dashboard_path
        ),
    }


# =============================================================================
# PART 13: EXECUTIVE CONSOLE SUMMARY
# =============================================================================

def print_executive_console_summary(
    kpi_results: dict,
    dashboard_output_results: dict,
) -> None:
    """Print the final executive dashboard summary."""

    print_section("EXECUTIVE DASHBOARD SUMMARY")

    kpis = kpi_results[
        "kpis"
    ]

    dashboard_summary = (
        dashboard_output_results[
            "dashboard_summary"
        ]
    )

    print_metric(
        "Customers Positioned",
        format_integer(
            kpis[
                "total_customers"
            ]
        ),
    )
    print_metric(
        "Strategic Customer Groups",
        format_integer(
            kpis[
                "strategic_groups"
            ]
        ),
    )
    print_metric(
        "Positioning Zones",
        format_integer(
            kpis[
                "positioning_zones"
            ]
        ),
    )
    print_metric(
        "Largest Strategic Group",
        kpis[
            "largest_group"
        ],
    )
    print_metric(
        "Top Business Group",
        kpis[
            "top_business_group"
        ],
    )
    print_metric(
        "High-Priority Customers",
        format_integer(
            kpis[
                "high_priority_customers"
            ]
        ),
    )
    print_metric(
        "Protect Customers",
        format_integer(
            kpis[
                "protect_customers"
            ]
        ),
    )
    print_metric(
        "Immediate Opportunities",
        format_integer(
            kpis[
                "immediate_opportunities"
            ]
        ),
    )
    print_metric(
        "Average Business Score",
        format_number(
            kpis[
                "average_business_score"
            ],
            2,
        ),
    )
    print_metric(
        "Average Targeting Priority",
        format_number(
            kpis[
                "average_targeting_priority"
            ],
            2,
        ),
    )
    print_metric(
        "Final Output Completeness",
        format_percentage(
            kpis[
                "final_output_completeness_pct"
            ],
            2,
        ),
    )
    print_metric(
        "Dashboard Assets",
        format_integer(
            dashboard_summary[
                "dashboard_assets"
            ]
        ),
    )
    print_metric(
        "Executive Dashboard",
        dashboard_summary[
            "dashboard_path"
        ],
    )
    print_metric(
        "GitHub Pages Dashboard",
        dashboard_summary[
            "github_pages_dashboard_path"
        ],
    )


# =============================================================================
# PART 14: RUNTIME SUMMARY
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
        RUNTIME_OUTPUT_PATH,
        index=False,
    )

    return runtime_df


# =============================================================================
# PART 15: MAIN EXECUTION WORKFLOW
# =============================================================================

def main() -> None:
    """
    Execute the complete executive dashboard workflow.

    Execution order:
        1. Validate project inputs
        2. Load executive analytical data
        3. Calculate executive KPIs
        4. Create dashboard summary tables
        5. Create executive dashboard visualizations
        6. Discover and copy upstream interactive figures
        7. Build executive narrative
        8. Assemble dashboard HTML
        9. Save dashboard and governance outputs
        10. Print executive summary
        11. Save runtime results

    Primary outputs:
        figures/src06_01_executive_dashboard/executive_dashboard.html
        docs/executive_dashboard.html
        results/src06_01_executive_dashboard/
    """

    script_start_time = perf_counter()

    runtime_summary: dict[
        str,
        float,
    ] = {}

    print_section(
        f"{PROJECT_NAME.upper()} - EXECUTIVE DASHBOARD"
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
        "Project Root",
        PROJECT_ROOT,
    )

    try:
        create_project_folders()

        validation_results = (
            run_timed_step(
                "01_validate_project_inputs",
                runtime_summary,
                validate_project_inputs,
            )
        )

        data_results = (
            run_timed_step(
                "02_load_executive_data",
                runtime_summary,
                load_executive_data,
            )
        )

        kpi_results = (
            run_timed_step(
                "03_calculate_executive_kpis",
                runtime_summary,
                calculate_executive_kpis,
                data_results,
            )
        )

        dashboard_tables = (
            run_timed_step(
                "04_create_dashboard_tables",
                runtime_summary,
                create_dashboard_tables,
                data_results,
                kpi_results,
            )
        )

        visualization_results = (
            run_timed_step(
                "05_create_executive_visualizations",
                runtime_summary,
                create_executive_visualizations,
                kpi_results,
                dashboard_tables,
            )
        )

        discovery_results = (
            run_timed_step(
                "06_discover_existing_figures",
                runtime_summary,
                discover_existing_figures,
            )
        )

        narrative_results = (
            run_timed_step(
                "07_build_executive_narrative",
                runtime_summary,
                build_executive_narrative,
                kpi_results,
                dashboard_tables,
                data_results,
            )
        )

        dashboard_html = (
            run_timed_step(
                "08_assemble_dashboard_html",
                runtime_summary,
                assemble_dashboard_html,
                validation_results,
                data_results,
                kpi_results,
                dashboard_tables,
                visualization_results,
                discovery_results,
                narrative_results,
            )
        )

        dashboard_output_results = (
            run_timed_step(
                "09_save_dashboard_outputs",
                runtime_summary,
                save_dashboard_outputs,
                dashboard_html,
                validation_results,
                data_results,
                kpi_results,
                visualization_results,
                discovery_results,
                narrative_results,
            )
        )

        print_executive_console_summary(
            kpi_results=(
                kpi_results
            ),
            dashboard_output_results=(
                dashboard_output_results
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
            "Executive Dashboard",
            safe_relative_path(
                EXECUTIVE_DASHBOARD_PATH
            ),
        )
        print_metric(
            "GitHub Pages Dashboard",
            safe_relative_path(
                DOCS_DIR
                / "executive_dashboard.html"
            ),
        )
        print_metric(
            "Dashboard Results",
            safe_relative_path(
                DASHBOARD_RESULT_DIR
            ),
        )
        print_metric(
            "Runtime Output",
            safe_relative_path(
                RUNTIME_OUTPUT_PATH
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
# PART 16: SCRIPT ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()