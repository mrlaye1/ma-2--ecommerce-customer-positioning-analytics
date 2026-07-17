# =============================================================================
# Project : 2- ecommerce-customer-positioning-analytics
# File    : 01_data_preparation.py
# Purpose : Build a customer-level positioning dataset from ecommerce data
# Author  : Abdoulaye Diop
# =============================================================================

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# =============================================================================
# SECTION 1: PROJECT CONFIGURATION
# =============================================================================
# Purpose:
# Configure project directories, input datasets, output files, and deterministic
# processing settings.
#
# Objective:
# Ensure the data-preparation workflow uses relative paths, creates all required
# folders automatically, and produces reproducible customer-positioning outputs.
# =============================================================================

PROJECT_NAME = "2- ecommerce-customer-positioning-analytics"
AUTHOR = "Abdoulaye Diop"
RANDOM_STATE = 1990

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
DATA_PREPARATION_RESULTS_DIR = RESULTS_DIR / "data_preparation"

FIGURES_DIR = PROJECT_ROOT / "figures"
DATA_PREPARATION_FIGURES_DIR = FIGURES_DIR / "data_preparation"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_PREPARATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_PREPARATION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CUSTOMER_MASTER_FILE = RAW_DATA_DIR / "customer_master.csv"
SALES_TRANSACTIONS_FILE = RAW_DATA_DIR / "sales_transactions.csv"
BROWSING_HISTORY_FILE = RAW_DATA_DIR / "browsing_history.csv"
MARKETING_CAMPAIGNS_FILE = RAW_DATA_DIR / "marketing_campaigns.csv"
PRODUCT_MASTER_FILE = RAW_DATA_DIR / "product_master.csv"
PRODUCT_REVIEWS_FILE = RAW_DATA_DIR / "product_reviews.csv"

MODELING_DATASET_FILE = (
    PROCESSED_DATA_DIR / "customer_positioning_modeling_dataset.csv"
)

SCALED_FEATURES_FILE = (
    PROCESSED_DATA_DIR / "customer_positioning_scaled_features.csv"
)

POSITIONING_FEATURE_DICTIONARY_FILE = (
    DATA_PREPARATION_RESULTS_DIR / "positioning_feature_dictionary.csv"
)

DATASET_SUMMARY_FILE = (
    DATA_PREPARATION_RESULTS_DIR / "src01_dataset_summary.csv"
)

DATA_QUALITY_FILE = (
    DATA_PREPARATION_RESULTS_DIR / "src01_data_quality_summary.csv"
)

FEATURE_SUMMARY_FILE = (
    DATA_PREPARATION_RESULTS_DIR / "src01_feature_summary.csv"
)

SCALING_SUMMARY_FILE = (
    DATA_PREPARATION_RESULTS_DIR / "src01_scaling_summary.csv"
)

JOIN_DIAGNOSTICS_FILE = (
    DATA_PREPARATION_RESULTS_DIR / "src01_join_diagnostics.csv"
)

RUNTIME_FILE = (
    DATA_PREPARATION_RESULTS_DIR / "src01_runtime.csv"
)

MISSING_VALUES_DASHBOARD_FILE = (
    DATA_PREPARATION_FIGURES_DIR / "missing_values_dashboard.html"
)

POSITIONING_DISTRIBUTIONS_FILE = (
    DATA_PREPARATION_FIGURES_DIR / "positioning_feature_distributions.html"
)

POSITIONING_CORRELATION_FILE = (
    DATA_PREPARATION_FIGURES_DIR / "positioning_feature_correlation.html"
)

DATA_PREPARATION_DASHBOARD_FILE = (
    DATA_PREPARATION_FIGURES_DIR / "customer_positioning_data_preparation_dashboard.html"
)

REQUIRED_FILES = {
    "Customer Master": CUSTOMER_MASTER_FILE,
    "Sales Transactions": SALES_TRANSACTIONS_FILE,
    "Browsing History": BROWSING_HISTORY_FILE,
    "Marketing Campaigns": MARKETING_CAMPAIGNS_FILE,
    "Product Master": PRODUCT_MASTER_FILE,
    "Product Reviews": PRODUCT_REVIEWS_FILE,
}


# =============================================================================
# SECTION 2: HELPER FUNCTIONS
# =============================================================================
# Purpose:
# Define reusable functions for logging, validation, column resolution,
# numerical safety, formatting, scaling, and output generation.
#
# Objective:
# Standardize the workflow and make the script easier to read, debug, maintain,
# and adapt to minor column-name differences across datasets.
# =============================================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def print_metric(label: str, value) -> None:
    print(f"{label:<45}: {value}")


def print_step(message: str) -> None:
    print(f"- {message}")


def print_purpose_objective(purpose: str, objective: str) -> None:
    print(f"\nPurpose   : {purpose}")
    print(f"Objective : {objective}\n")


def section_completed(section_number: int, next_step: str) -> None:
    print()
    print(f"Section {section_number} completed successfully.")
    print_metric("Next Step", next_step)
    print_section(f"SECTION {section_number} COMPLETED")


def project_path(path: Path) -> str:
    return "\\" + str(path.relative_to(PROJECT_ROOT)).replace("/", "\\")


def validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {project_path(path)}"
        )


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    cleaned.columns = (
        cleaned.columns.astype(str)
        .str.strip()
        .str.replace(r"[^\w]+", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )

    return cleaned


def resolve_column(
    df: pd.DataFrame,
    candidates: list[str],
    required: bool = False,
    dataset_name: str = "dataset",
) -> str | None:
    exact_lookup = {column.lower(): column for column in df.columns}

    for candidate in candidates:
        candidate_lower = candidate.lower()

        if candidate_lower in exact_lookup:
            return exact_lookup[candidate_lower]

    normalized_lookup = {
        column.lower().replace("_", ""): column
        for column in df.columns
    }

    for candidate in candidates:
        normalized_candidate = candidate.lower().replace("_", "")

        if normalized_candidate in normalized_lookup:
            return normalized_lookup[normalized_candidate]

    if required:
        raise KeyError(
            f"Unable to identify a required column in {dataset_name}. "
            f"Expected one of: {candidates}"
        )

    return None


def numeric_series(
    df: pd.DataFrame,
    column: str | None,
    default: float = 0.0,
) -> pd.Series:
    if column is None or column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)

    return (
        pd.to_numeric(df[column], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(default)
    )


def text_series(
    df: pd.DataFrame,
    column: str | None,
    default: str = "Unknown",
) -> pd.Series:
    if column is None or column not in df.columns:
        return pd.Series(default, index=df.index, dtype="object")

    return (
        df[column]
        .fillna(default)
        .astype(str)
        .str.strip()
        .replace("", default)
    )


def datetime_series(
    df: pd.DataFrame,
    column: str | None,
) -> pd.Series:
    if column is None or column not in df.columns:
        return pd.Series(pd.NaT, index=df.index)

    return pd.to_datetime(df[column], errors="coerce")


def safe_divide(
    numerator: pd.Series | np.ndarray | float,
    denominator: pd.Series | np.ndarray | float,
    default: float = 0.0,
):
    numerator_array = np.asarray(numerator, dtype=float)
    denominator_array = np.asarray(denominator, dtype=float)

    result = np.full(
        np.broadcast(numerator_array, denominator_array).shape,
        default,
        dtype=float,
    )

    np.divide(
        numerator_array,
        denominator_array,
        out=result,
        where=denominator_array != 0,
    )

    if result.ndim == 0:
        return float(result)

    return result


def safe_percentage(
    numerator: pd.Series | np.ndarray | float,
    denominator: pd.Series | np.ndarray | float,
):
    return safe_divide(numerator, denominator, default=0.0) * 100


def safe_mode(series: pd.Series) -> str:
    valid = series.dropna().astype(str)

    if valid.empty:
        return "Unknown"

    mode_values = valid.mode()

    if mode_values.empty:
        return "Unknown"

    return str(mode_values.iloc[0])


def percentile_score(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0)

    if values.nunique() <= 1:
        return pd.Series(50.0, index=values.index)

    return values.rank(method="average", pct=True) * 100


def inverse_percentile_score(series: pd.Series) -> pd.Series:
    return 100 - percentile_score(series)


def round_numeric_columns(
    df: pd.DataFrame,
    decimals: int = 3,
) -> pd.DataFrame:
    rounded = df.copy()
    numeric_columns = rounded.select_dtypes(include=[np.number]).columns
    rounded[numeric_columns] = rounded[numeric_columns].round(decimals)
    return rounded


def print_table_preview(
    title: str,
    df: pd.DataFrame,
    rows: int = 10,
    columns: list[str] | None = None,
) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)

    preview = df.copy()

    if columns:
        available_columns = [
            column for column in columns if column in preview.columns
        ]
        preview = preview[available_columns]

    preview = round_numeric_columns(preview.head(rows), 3)

    with pd.option_context(
        "display.max_columns",
        None,
        "display.width",
        240,
        "display.max_colwidth",
        40,
    ):
        print(preview.to_string(index=False))


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    flattened = df.copy()

    if isinstance(flattened.columns, pd.MultiIndex):
        flattened.columns = [
            "_".join(
                str(level)
                for level in column
                if str(level) not in {"", "None"}
            ).strip("_")
            for column in flattened.columns
        ]

    return flattened


def create_empty_customer_frame(customer_ids: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {"Customer_ID": customer_ids.astype(str).drop_duplicates()}
    )


def combine_available_scores(
    df: pd.DataFrame,
    columns: list[str],
    output_column: str,
) -> pd.DataFrame:
    available = [column for column in columns if column in df.columns]

    if available:
        df[output_column] = df[available].mean(axis=1)
    else:
        df[output_column] = 50.0

    return df


# =============================================================================
# SECTION 3: VALIDATE PROJECT STRUCTURE
# =============================================================================
# Purpose:
# Verify that required project folders and raw input datasets exist.
#
# Objective:
# Prevent the workflow from running with missing files or invalid paths.
# =============================================================================

def validate_project_structure() -> None:
    print_section("SECTION 3: VALIDATE PROJECT STRUCTURE")

    print_purpose_objective(
        purpose="Validate folders and required raw datasets.",
        objective="Confirm that all six source datasets are available before processing begins.",
    )

    print_step("Checking project directories...")

    print_metric("Project Directory", "VERIFIED")
    print_metric("Raw Data Directory", project_path(RAW_DATA_DIR))
    print_metric("Processed Data Directory", project_path(PROCESSED_DATA_DIR))
    print_metric(
        "Results Directory",
        project_path(DATA_PREPARATION_RESULTS_DIR),
    )
    print_metric(
        "Figures Directory",
        project_path(DATA_PREPARATION_FIGURES_DIR),
    )

    print_step("Checking required input files...")

    for dataset_name, file_path in REQUIRED_FILES.items():
        validate_file(file_path)
        print_metric(dataset_name, "VERIFIED")

    section_completed(3, "Load Raw Datasets")


# =============================================================================
# SECTION 4: LOAD RAW DATASETS
# =============================================================================
# Purpose:
# Load and standardize the six ecommerce source datasets.
#
# Objective:
# Create clean in-memory datasets with consistent column names for downstream
# validation, aggregation, feature engineering, and customer-level integration.
# =============================================================================

def load_raw_datasets() -> dict[str, pd.DataFrame]:
    print_section("SECTION 4: LOAD RAW DATASETS")

    print_purpose_objective(
        purpose="Load customer, sales, browsing, campaign, product, and review datasets.",
        objective="Standardize source columns and create validated inputs for customer positioning analysis.",
    )

    datasets = {}

    for dataset_name, file_path in REQUIRED_FILES.items():
        print_step(f"Loading {dataset_name}...")

        dataframe = pd.read_csv(file_path, low_memory=False)
        dataframe = clean_column_names(dataframe)

        datasets[dataset_name] = dataframe

        print_metric(
            f"{dataset_name} Records",
            f"{len(dataframe):,}",
        )
        print_metric(
            f"{dataset_name} Variables",
            f"{dataframe.shape[1]:,}",
        )

    section_completed(4, "Data Quality Assessment")

    return datasets


# =============================================================================
# SECTION 5: DATA QUALITY ASSESSMENT
# =============================================================================
# Purpose:
# Evaluate missing values, duplicate rows, duplicate identifiers, and schema
# consistency across all raw datasets.
#
# Objective:
# Identify source-data issues before customer-level aggregation and merging.
# =============================================================================

def assess_data_quality(
    datasets: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 5: DATA QUALITY ASSESSMENT")

    print_purpose_objective(
        purpose="Evaluate completeness, uniqueness, and structural consistency.",
        objective="Detect missing values, duplicates, invalid identifiers, and join risks before feature engineering.",
    )

    dataset_summary_records = []
    data_quality_records = []

    customer_id_candidates = [
        "Customer_ID",
        "CustomerID",
        "customer_id",
        "customerid",
    ]

    for dataset_name, df in datasets.items():
        print_step(f"Assessing {dataset_name}...")

        customer_id_column = resolve_column(
            df,
            customer_id_candidates,
            required=dataset_name != "Product Master",
            dataset_name=dataset_name,
        )

        duplicate_rows = int(df.duplicated().sum())
        total_missing = int(df.isna().sum().sum())
        missing_percentage = (
            total_missing / max(df.size, 1) * 100
        )

        duplicate_customer_ids = 0
        missing_customer_ids = 0
        unique_customers = 0

        if customer_id_column is not None:
            duplicate_customer_ids = int(
                df[customer_id_column].duplicated().sum()
            )
            missing_customer_ids = int(
                df[customer_id_column].isna().sum()
            )
            unique_customers = int(
                df[customer_id_column].nunique(dropna=True)
            )

        dataset_summary_records.append(
            {
                "Dataset": dataset_name,
                "Rows": len(df),
                "Columns": df.shape[1],
                "Unique_Customers": unique_customers,
                "Missing_Values": total_missing,
                "Missing_Pct": missing_percentage,
                "Duplicate_Rows": duplicate_rows,
                "Duplicate_Customer_IDs": duplicate_customer_ids,
                "Missing_Customer_IDs": missing_customer_ids,
                "Memory_MB": df.memory_usage(deep=True).sum() / 1024**2,
            }
        )

        for column in df.columns:
            data_quality_records.append(
                {
                    "Dataset": dataset_name,
                    "Column": column,
                    "Data_Type": str(df[column].dtype),
                    "Missing_Values": int(df[column].isna().sum()),
                    "Missing_Pct": (
                        df[column].isna().mean() * 100
                    ),
                    "Unique_Values": int(
                        df[column].nunique(dropna=True)
                    ),
                }
            )

    dataset_summary = pd.DataFrame(dataset_summary_records)
    data_quality = pd.DataFrame(data_quality_records)

    print()
    print_metric(
        "Datasets Assessed",
        f"{len(dataset_summary):,}",
    )
    print_metric(
        "Total Source Records",
        f"{dataset_summary['Rows'].sum():,}",
    )
    print_metric(
        "Total Missing Values",
        f"{dataset_summary['Missing_Values'].sum():,}",
    )
    print_metric(
        "Total Duplicate Rows",
        f"{dataset_summary['Duplicate_Rows'].sum():,}",
    )

    print_table_preview(
        "RAW DATASET QUALITY SUMMARY",
        dataset_summary,
        rows=10,
    )

    section_completed(5, "Prepare Customer Master")

    return dataset_summary, data_quality


# =============================================================================
# SECTION 6: PREPARE CUSTOMER MASTER
# =============================================================================
# Purpose:
# Clean the customer master and preserve descriptive variables used for
# profiling and positioning interpretation.
#
# Objective:
# Create a unique one-row-per-customer foundation for all subsequent joins.
# =============================================================================

def prepare_customer_master(
    customer_master: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 6: PREPARE CUSTOMER MASTER")

    print_purpose_objective(
        purpose="Create a clean one-row-per-customer master table.",
        objective="Preserve customer demographics, loyalty, tenure, and channel descriptors for positioning analysis.",
    )

    df = customer_master.copy()

    customer_id_col = resolve_column(
        df,
        ["Customer_ID", "CustomerID"],
        required=True,
        dataset_name="Customer Master",
    )

    df = df.rename(columns={customer_id_col: "Customer_ID"})
    df["Customer_ID"] = df["Customer_ID"].astype(str).str.strip()

    df = df[
        df["Customer_ID"].notna()
        & df["Customer_ID"].ne("")
        & df["Customer_ID"].ne("nan")
    ].copy()

    df = df.drop_duplicates(
        subset=["Customer_ID"],
        keep="last",
    )

    rename_candidates = {
        "Age": ["Age", "Customer_Age"],
        "Gender": ["Gender", "Sex"],
        "Annual_Income_USD": [
            "Annual_Income_USD",
            "Annual_Income",
            "Income_USD",
            "Income",
        ],
        "Occupation": ["Occupation", "Job", "Profession"],
        "City": ["City", "Customer_City"],
        "Region": ["Region", "State", "Province"],
        "Country": ["Country", "Customer_Country"],
        "Loyalty_Tier": [
            "Loyalty_Tier",
            "Membership_Tier",
            "Customer_Tier",
        ],
        "Loyalty_Points": [
            "Loyalty_Points",
            "Reward_Points",
            "Points",
        ],
        "Household_Size": [
            "Household_Size",
            "Family_Size",
        ],
        "Customer_Tenure_Years": [
            "Customer_Tenure_Years",
            "Tenure_Years",
            "Customer_Tenure",
        ],
        "Preferred_Channel": [
            "Preferred_Channel",
            "Preferred_Communication_Channel",
        ],
        "Preferred_Device": [
            "Preferred_Device",
            "Device_Preference",
        ],
        "Satisfaction_Score": [
            "Satisfaction_Score",
            "Customer_Satisfaction",
        ],
    }

    for output_column, candidates in rename_candidates.items():
        source_column = resolve_column(df, candidates)

        if source_column and source_column != output_column:
            df = df.rename(columns={source_column: output_column})

    numeric_columns = [
        "Age",
        "Annual_Income_USD",
        "Loyalty_Points",
        "Household_Size",
        "Customer_Tenure_Years",
        "Satisfaction_Score",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    print()
    print_metric("Unique Customers", f"{len(df):,}")
    print_metric("Customer Variables", f"{df.shape[1]:,}")
    print_metric(
        "Duplicate Customer IDs",
        f"{df['Customer_ID'].duplicated().sum():,}",
    )

    section_completed(6, "Prepare Product Master")

    return df


# =============================================================================
# SECTION 7: PREPARE PRODUCT MASTER
# =============================================================================
# Purpose:
# Clean product attributes used to measure premium orientation, innovation,
# quality, sustainability, and category preference.
#
# Objective:
# Create a unique product lookup table for enriching transaction and review data.
# =============================================================================

def prepare_product_master(
    product_master: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 7: PREPARE PRODUCT MASTER")

    print_purpose_objective(
        purpose="Prepare product attributes for transaction and review enrichment.",
        objective="Create consistent product-level indicators for premium, innovation, quality, sustainability, and brand positioning.",
    )

    df = product_master.copy()

    product_id_col = resolve_column(
        df,
        ["Product_ID", "ProductID", "SKU_ID", "SKU"],
        required=True,
        dataset_name="Product Master",
    )

    df = df.rename(columns={product_id_col: "Product_ID"})
    df["Product_ID"] = df["Product_ID"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["Product_ID"], keep="last")

    rename_candidates = {
        "Product_Name": ["Product_Name", "Name"],
        "Brand": ["Brand", "Product_Brand"],
        "Category": ["Category", "Product_Category"],
        "Subcategory": ["Subcategory", "Sub_Category"],
        "Selling_Price_USD": [
            "Selling_Price_USD",
            "Selling_Price",
            "Price_USD",
            "Product_Price_USD",
            "Price",
        ],
        "Cost_USD": [
            "Cost_USD",
            "Unit_Cost_USD",
            "Product_Cost_USD",
            "Cost",
        ],
        "Profit_Margin_Pct": [
            "Profit_Margin_Pct",
            "Margin_Pct",
            "Product_Margin_Pct",
        ],
        "Customer_Rating": [
            "Customer_Rating",
            "Average_Rating",
            "Product_Rating",
        ],
        "Launch_Year": [
            "Launch_Year",
            "Release_Year",
        ],
        "Premium_Flag": [
            "Premium_Flag",
            "Luxury_Flag",
            "Is_Premium",
        ],
        "Innovation_Score": [
            "Innovation_Score",
            "Technology_Score",
        ],
        "Quality_Score": [
            "Quality_Score",
            "Product_Quality_Score",
        ],
        "Eco_Friendly_Flag": [
            "Eco_Friendly_Flag",
            "Eco_Flag",
            "Sustainable_Flag",
        ],
        "Brand_Prestige_Score": [
            "Brand_Prestige_Score",
            "Prestige_Score",
        ],
    }

    for output_column, candidates in rename_candidates.items():
        source_column = resolve_column(df, candidates)

        if source_column and source_column != output_column:
            df = df.rename(columns={source_column: output_column})

    for column in [
        "Selling_Price_USD",
        "Cost_USD",
        "Profit_Margin_Pct",
        "Customer_Rating",
        "Launch_Year",
        "Innovation_Score",
        "Quality_Score",
        "Brand_Prestige_Score",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    for column in ["Premium_Flag", "Eco_Friendly_Flag"]:
        if column in df.columns:
            normalized = (
                df[column]
                .astype(str)
                .str.lower()
                .str.strip()
            )

            df[column] = normalized.isin(
                ["1", "true", "yes", "y", "premium", "eco", "sustainable"]
            ).astype(int)

    if "Premium_Flag" not in df.columns:
        if "Selling_Price_USD" in df.columns:
            threshold = df["Selling_Price_USD"].quantile(0.75)
            df["Premium_Flag"] = (
                df["Selling_Price_USD"] >= threshold
            ).astype(int)
        else:
            df["Premium_Flag"] = 0

    if "Eco_Friendly_Flag" not in df.columns:
        df["Eco_Friendly_Flag"] = 0

    if "Innovation_Score" not in df.columns:
        if "Launch_Year" in df.columns:
            df["Innovation_Score"] = percentile_score(
                df["Launch_Year"].fillna(
                    df["Launch_Year"].median()
                )
            )
        else:
            df["Innovation_Score"] = 50.0

    if "Brand_Prestige_Score" not in df.columns:
        if "Selling_Price_USD" in df.columns:
            brand_average_price = (
                df.groupby(
                    df.get(
                        "Brand",
                        pd.Series("Unknown", index=df.index),
                    )
                )["Selling_Price_USD"]
                .transform("mean")
            )

            df["Brand_Prestige_Score"] = percentile_score(
                brand_average_price
            )
        else:
            df["Brand_Prestige_Score"] = 50.0

    print()
    print_metric("Unique Products", f"{len(df):,}")
    print_metric(
        "Premium Products",
        f"{int(df['Premium_Flag'].sum()):,}",
    )
    print_metric(
        "Eco-Friendly Products",
        f"{int(df['Eco_Friendly_Flag'].sum()):,}",
    )

    section_completed(7, "Aggregate Sales Positioning Features")

    return df


# =============================================================================
# SECTION 8: AGGREGATE SALES POSITIONING FEATURES
# =============================================================================
# Purpose:
# Convert transaction-level activity into customer-level purchase, value,
# premium, discount, loyalty, innovation, and profitability measures.
#
# Objective:
# Capture how customer purchasing behavior reflects strategic positioning.
# =============================================================================

def aggregate_sales_features(
    sales_transactions: pd.DataFrame,
    product_master: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 8: AGGREGATE SALES POSITIONING FEATURES")

    print_purpose_objective(
        purpose="Aggregate sales and product behavior at customer level.",
        objective="Measure purchase intensity, premium orientation, price sensitivity, brand loyalty, innovation preference, sustainability, and profitability.",
    )

    sales = sales_transactions.copy()

    customer_id_col = resolve_column(
        sales,
        ["Customer_ID", "CustomerID"],
        required=True,
        dataset_name="Sales Transactions",
    )

    product_id_col = resolve_column(
        sales,
        ["Product_ID", "ProductID", "SKU_ID", "SKU"],
        required=False,
    )

    transaction_id_col = resolve_column(
        sales,
        [
            "Transaction_ID",
            "Order_ID",
            "Sales_ID",
            "Invoice_ID",
        ],
    )

    date_col = resolve_column(
        sales,
        [
            "Transaction_Date",
            "Order_Date",
            "Purchase_Date",
            "Date",
        ],
    )

    quantity_col = resolve_column(
        sales,
        ["Quantity", "Units", "Order_Quantity"],
    )

    revenue_col = resolve_column(
        sales,
        [
            "Revenue_USD",
            "Sales_Amount_USD",
            "Total_Amount_USD",
            "Order_Value_USD",
            "Revenue",
            "Sales_Amount",
        ],
    )

    profit_col = resolve_column(
        sales,
        [
            "Profit_USD",
            "Sales_Profit_USD",
            "Profit",
        ],
    )

    cost_col = resolve_column(
        sales,
        [
            "Cost_USD",
            "Total_Cost_USD",
            "Sales_Cost_USD",
            "Cost",
        ],
    )

    discount_col = resolve_column(
        sales,
        [
            "Discount_Pct",
            "Discount_Percentage",
            "Discount",
        ],
    )

    coupon_col = resolve_column(
        sales,
        [
            "Coupon_Used",
            "Coupon_Flag",
            "Used_Coupon",
        ],
    )

    returned_col = resolve_column(
        sales,
        [
            "Returned_Flag",
            "Return_Flag",
            "Is_Returned",
            "Order_Returned",
        ],
    )

    sales = sales.rename(columns={customer_id_col: "Customer_ID"})

    if product_id_col:
        sales = sales.rename(columns={product_id_col: "Product_ID"})
        sales["Product_ID"] = sales["Product_ID"].astype(str)

        sales = sales.merge(
            product_master,
            on="Product_ID",
            how="left",
            suffixes=("", "_Product"),
        )

    sales["Customer_ID"] = sales["Customer_ID"].astype(str)
    sales["_Quantity"] = numeric_series(sales, quantity_col, 1.0)
    sales["_Revenue"] = numeric_series(sales, revenue_col, 0.0)
    sales["_Profit"] = numeric_series(sales, profit_col, np.nan)
    sales["_Cost"] = numeric_series(sales, cost_col, np.nan)
    sales["_Discount"] = numeric_series(sales, discount_col, 0.0)

    if sales["_Discount"].max() <= 1.0:
        sales["_Discount"] = sales["_Discount"] * 100

    if sales["_Profit"].isna().all():
        if not sales["_Cost"].isna().all():
            sales["_Profit"] = sales["_Revenue"] - sales["_Cost"]
        elif "Cost_USD" in sales.columns:
            sales["_Profit"] = (
                sales["_Revenue"]
                - numeric_series(sales, "Cost_USD", 0.0)
                * sales["_Quantity"]
            )
        else:
            sales["_Profit"] = sales["_Revenue"] * 0.20

    sales["_Coupon_Used"] = (
        text_series(sales, coupon_col, "0")
        .str.lower()
        .isin(["1", "true", "yes", "y", "used"])
        .astype(int)
    )

    sales["_Returned"] = (
        text_series(sales, returned_col, "0")
        .str.lower()
        .isin(["1", "true", "yes", "y", "returned"])
        .astype(int)
    )

    if "Selling_Price_USD" not in sales.columns:
        sales["Selling_Price_USD"] = safe_divide(
            sales["_Revenue"],
            sales["_Quantity"],
        )

    if "Premium_Flag" not in sales.columns:
        threshold = sales["Selling_Price_USD"].quantile(0.75)
        sales["Premium_Flag"] = (
            sales["Selling_Price_USD"] >= threshold
        ).astype(int)

    if "Eco_Friendly_Flag" not in sales.columns:
        sales["Eco_Friendly_Flag"] = 0

    if "Innovation_Score" not in sales.columns:
        sales["Innovation_Score"] = 50.0

    if "Brand_Prestige_Score" not in sales.columns:
        sales["Brand_Prestige_Score"] = 50.0

    if "Brand" not in sales.columns:
        sales["Brand"] = "Unknown"

    if "Category" not in sales.columns:
        sales["Category"] = "Unknown"

    sales["_Transaction_Date"] = datetime_series(sales, date_col)

    grouped = sales.groupby("Customer_ID", dropna=False)

    sales_agg = grouped.agg(
        Sales_Total_Transactions=(
            transaction_id_col
            if transaction_id_col in sales.columns
            else "_Revenue",
            "count",
        ),
        Sales_Total_Quantity=("_Quantity", "sum"),
        Sales_Total_Revenue_USD=("_Revenue", "sum"),
        Sales_Total_Profit_USD=("_Profit", "sum"),
        Sales_Avg_Order_Value_USD=("_Revenue", "mean"),
        Sales_Avg_Product_Price_USD=("Selling_Price_USD", "mean"),
        Sales_Avg_Discount_Pct=("_Discount", "mean"),
        Sales_Coupon_Usage_Rate=("_Coupon_Used", "mean"),
        Sales_Return_Rate=("_Returned", "mean"),
        Sales_Premium_Purchase_Rate=("Premium_Flag", "mean"),
        Sales_Eco_Purchase_Rate=("Eco_Friendly_Flag", "mean"),
        Sales_Avg_Innovation_Score=("Innovation_Score", "mean"),
        Sales_Avg_Brand_Prestige=("Brand_Prestige_Score", "mean"),
        Sales_Unique_Brands=("Brand", "nunique"),
        Sales_Unique_Categories=("Category", "nunique"),
        Sales_Last_Purchase_Date=("_Transaction_Date", "max"),
        Sales_First_Purchase_Date=("_Transaction_Date", "min"),
    ).reset_index()

    sales_agg["Sales_Profit_Margin_Pct"] = safe_percentage(
        sales_agg["Sales_Total_Profit_USD"],
        sales_agg["Sales_Total_Revenue_USD"],
    )

    sales_agg["Sales_Purchase_Span_Days"] = (
        sales_agg["Sales_Last_Purchase_Date"]
        - sales_agg["Sales_First_Purchase_Date"]
    ).dt.days.fillna(0)

    sales_agg["Sales_Purchase_Frequency_Per_Month"] = safe_divide(
        sales_agg["Sales_Total_Transactions"],
        np.maximum(
            sales_agg["Sales_Purchase_Span_Days"] / 30,
            1,
        ),
    )

    reference_date = sales["_Transaction_Date"].max()

    if pd.isna(reference_date):
        reference_date = pd.Timestamp.today().normalize()

    sales_agg["Sales_Days_Since_Last_Purchase"] = (
        reference_date
        - sales_agg["Sales_Last_Purchase_Date"]
    ).dt.days.fillna(0)

    sales_agg["Sales_Repeat_Purchase_Score"] = percentile_score(
        sales_agg["Sales_Total_Transactions"]
    )

    print()
    print_metric(
        "Customers with Sales Activity",
        f"{len(sales_agg):,}",
    )
    print_metric(
        "Total Revenue",
        f"${sales_agg['Sales_Total_Revenue_USD'].sum():,.2f}",
    )
    print_metric(
        "Total Profit",
        f"${sales_agg['Sales_Total_Profit_USD'].sum():,.2f}",
    )
    print_metric(
        "Average Premium Purchase Rate",
        f"{sales_agg['Sales_Premium_Purchase_Rate'].mean() * 100:,.2f}%",
    )

    section_completed(8, "Aggregate Browsing Positioning Features")

    return sales_agg


# =============================================================================
# SECTION 9: AGGREGATE BROWSING POSITIONING FEATURES
# =============================================================================
# Purpose:
# Convert browsing activity into customer-level digital engagement,
# consideration, exploration, and purchase-intent measures.
#
# Objective:
# Quantify how customers interact with the ecommerce platform before purchase.
# =============================================================================

def aggregate_browsing_features(
    browsing_history: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 9: AGGREGATE BROWSING POSITIONING FEATURES")

    print_purpose_objective(
        purpose="Aggregate customer browsing behavior.",
        objective="Measure digital engagement, exploration, consideration, cart behavior, and online purchase intent.",
    )

    browsing = browsing_history.copy()

    customer_id_col = resolve_column(
        browsing,
        ["Customer_ID", "CustomerID"],
        required=True,
        dataset_name="Browsing History",
    )

    session_id_col = resolve_column(
        browsing,
        ["Session_ID", "SessionID", "Browsing_ID"],
    )

    duration_col = resolve_column(
        browsing,
        [
            "Session_Duration_Minutes",
            "Session_Duration",
            "Duration_Minutes",
        ],
    )

    pages_col = resolve_column(
        browsing,
        [
            "Pages_Viewed",
            "Page_Views",
            "Total_Pages_Viewed",
        ],
    )

    searches_col = resolve_column(
        browsing,
        [
            "Search_Count",
            "Searches",
            "Search_Queries",
        ],
    )

    wishlist_col = resolve_column(
        browsing,
        [
            "Wishlist_Adds",
            "Wishlist_Count",
            "Added_To_Wishlist",
        ],
    )

    cart_add_col = resolve_column(
        browsing,
        [
            "Cart_Adds",
            "Add_To_Cart_Count",
            "Added_To_Cart",
        ],
    )

    abandoned_col = resolve_column(
        browsing,
        [
            "Cart_Abandoned",
            "Cart_Abandonment_Flag",
            "Abandoned_Cart",
        ],
    )

    purchased_col = resolve_column(
        browsing,
        [
            "Purchase_Completed",
            "Conversion_Flag",
            "Purchased",
        ],
    )

    bounce_col = resolve_column(
        browsing,
        ["Bounce_Flag", "Bounced", "Is_Bounce"],
    )

    recommendation_click_col = resolve_column(
        browsing,
        [
            "Recommendation_Clicks",
            "Recommended_Product_Clicks",
        ],
    )

    comparison_col = resolve_column(
        browsing,
        [
            "Comparison_Usage",
            "Product_Comparisons",
            "Compare_Clicks",
        ],
    )

    browsing = browsing.rename(
        columns={customer_id_col: "Customer_ID"}
    )

    browsing["Customer_ID"] = browsing["Customer_ID"].astype(str)

    browsing["_Duration"] = numeric_series(
        browsing,
        duration_col,
        0.0,
    )

    browsing["_Pages"] = numeric_series(
        browsing,
        pages_col,
        0.0,
    )

    browsing["_Searches"] = numeric_series(
        browsing,
        searches_col,
        0.0,
    )

    browsing["_Wishlist"] = numeric_series(
        browsing,
        wishlist_col,
        0.0,
    )

    browsing["_Cart_Adds"] = numeric_series(
        browsing,
        cart_add_col,
        0.0,
    )

    browsing["_Recommendation_Clicks"] = numeric_series(
        browsing,
        recommendation_click_col,
        0.0,
    )

    browsing["_Comparisons"] = numeric_series(
        browsing,
        comparison_col,
        0.0,
    )

    for output_column, source_column in {
        "_Cart_Abandoned": abandoned_col,
        "_Purchase_Completed": purchased_col,
        "_Bounced": bounce_col,
    }.items():
        browsing[output_column] = (
            text_series(browsing, source_column, "0")
            .str.lower()
            .isin(["1", "true", "yes", "y"])
            .astype(int)
        )

    grouped = browsing.groupby("Customer_ID", dropna=False)

    browsing_agg = grouped.agg(
        Browsing_Total_Sessions=(
            session_id_col
            if session_id_col in browsing.columns
            else "_Duration",
            "count",
        ),
        Browsing_Total_Duration_Minutes=("_Duration", "sum"),
        Browsing_Avg_Session_Duration_Minutes=("_Duration", "mean"),
        Browsing_Total_Pages_Viewed=("_Pages", "sum"),
        Browsing_Avg_Pages_Per_Session=("_Pages", "mean"),
        Browsing_Total_Searches=("_Searches", "sum"),
        Browsing_Total_Wishlist_Adds=("_Wishlist", "sum"),
        Browsing_Total_Cart_Adds=("_Cart_Adds", "sum"),
        Browsing_Total_Recommendation_Clicks=(
            "_Recommendation_Clicks",
            "sum",
        ),
        Browsing_Total_Product_Comparisons=("_Comparisons", "sum"),
        Browsing_Cart_Abandonment_Rate=("_Cart_Abandoned", "mean"),
        Browsing_Purchase_Completion_Rate=(
            "_Purchase_Completed",
            "mean",
        ),
        Browsing_Bounce_Rate=("_Bounced", "mean"),
    ).reset_index()

    browsing_agg["Browsing_Search_Depth"] = safe_divide(
        browsing_agg["Browsing_Total_Searches"],
        browsing_agg["Browsing_Total_Sessions"],
    )

    browsing_agg["Browsing_Consideration_Score"] = (
        percentile_score(
            browsing_agg["Browsing_Total_Wishlist_Adds"]
        )
        + percentile_score(
            browsing_agg["Browsing_Total_Product_Comparisons"]
        )
        + percentile_score(
            browsing_agg["Browsing_Total_Cart_Adds"]
        )
    ) / 3

    print()
    print_metric(
        "Customers with Browsing Activity",
        f"{len(browsing_agg):,}",
    )
    print_metric(
        "Total Sessions",
        f"{browsing_agg['Browsing_Total_Sessions'].sum():,.0f}",
    )
    print_metric(
        "Average Purchase Completion Rate",
        f"{browsing_agg['Browsing_Purchase_Completion_Rate'].mean() * 100:,.2f}%",
    )

    section_completed(9, "Aggregate Campaign Positioning Features")

    return browsing_agg


# =============================================================================
# SECTION 10: AGGREGATE CAMPAIGN POSITIONING FEATURES
# =============================================================================
# Purpose:
# Convert campaign interactions into customer-level responsiveness,
# personalization, channel, offer, conversion, and ROI measures.
#
# Objective:
# Measure how customers respond to marketing communication and incentives.
# =============================================================================

def aggregate_campaign_features(
    marketing_campaigns: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 10: AGGREGATE CAMPAIGN POSITIONING FEATURES")

    print_purpose_objective(
        purpose="Aggregate marketing campaign interactions.",
        objective="Measure customer responsiveness to opens, clicks, conversions, offers, personalization, and campaign investment.",
    )

    campaigns = marketing_campaigns.copy()

    customer_id_col = resolve_column(
        campaigns,
        ["Customer_ID", "CustomerID"],
        required=True,
        dataset_name="Marketing Campaigns",
    )

    campaign_id_col = resolve_column(
        campaigns,
        ["Campaign_ID", "CampaignID"],
    )

    sent_col = resolve_column(
        campaigns,
        ["Email_Sent", "Sent_Flag", "Message_Sent"],
    )

    opened_col = resolve_column(
        campaigns,
        ["Email_Opened", "Opened_Flag", "Open_Flag"],
    )

    clicked_col = resolve_column(
        campaigns,
        ["Clicked", "Click_Flag", "Email_Clicked"],
    )

    converted_col = resolve_column(
        campaigns,
        [
            "Converted",
            "Conversion_Flag",
            "Campaign_Conversion",
        ],
    )

    revenue_col = resolve_column(
        campaigns,
        [
            "Campaign_Revenue_USD",
            "Revenue_USD",
            "Conversion_Revenue_USD",
        ],
    )

    cost_col = resolve_column(
        campaigns,
        [
            "Campaign_Cost_USD",
            "Cost_USD",
            "Marketing_Cost_USD",
        ],
    )

    discount_col = resolve_column(
        campaigns,
        [
            "Discount_Depth_Pct",
            "Discount_Pct",
            "Offer_Discount_Pct",
        ],
    )

    personalization_col = resolve_column(
        campaigns,
        [
            "Personalization_Level",
            "Personalization_Score",
        ],
    )

    channel_col = resolve_column(
        campaigns,
        ["Channel", "Campaign_Channel"],
    )

    campaigns = campaigns.rename(
        columns={customer_id_col: "Customer_ID"}
    )

    campaigns["Customer_ID"] = campaigns["Customer_ID"].astype(str)

    for output_column, source_column in {
        "_Sent": sent_col,
        "_Opened": opened_col,
        "_Clicked": clicked_col,
        "_Converted": converted_col,
    }.items():
        campaigns[output_column] = (
            text_series(campaigns, source_column, "0")
            .str.lower()
            .isin(["1", "true", "yes", "y"])
            .astype(int)
        )

    campaigns["_Revenue"] = numeric_series(
        campaigns,
        revenue_col,
        0.0,
    )

    campaigns["_Cost"] = numeric_series(
        campaigns,
        cost_col,
        0.0,
    )

    campaigns["_Discount"] = numeric_series(
        campaigns,
        discount_col,
        0.0,
    )

    campaigns["_Personalization"] = numeric_series(
        campaigns,
        personalization_col,
        0.0,
    )

    campaigns["_Channel"] = text_series(
        campaigns,
        channel_col,
        "Unknown",
    )

    grouped = campaigns.groupby("Customer_ID", dropna=False)

    campaigns_agg = grouped.agg(
        Campaign_Total_Records=(
            campaign_id_col
            if campaign_id_col in campaigns.columns
            else "_Sent",
            "count",
        ),
        Campaign_Total_Sent=("_Sent", "sum"),
        Campaign_Total_Opened=("_Opened", "sum"),
        Campaign_Total_Clicked=("_Clicked", "sum"),
        Campaign_Total_Converted=("_Converted", "sum"),
        Campaign_Total_Revenue_USD=("_Revenue", "sum"),
        Campaign_Total_Cost_USD=("_Cost", "sum"),
        Campaign_Avg_Discount_Pct=("_Discount", "mean"),
        Campaign_Avg_Personalization=("_Personalization", "mean"),
        Campaign_Preferred_Channel=("_Channel", safe_mode),
    ).reset_index()

    campaigns_agg["Campaign_Open_Rate"] = safe_percentage(
        campaigns_agg["Campaign_Total_Opened"],
        campaigns_agg["Campaign_Total_Sent"],
    )

    campaigns_agg["Campaign_Click_Rate"] = safe_percentage(
        campaigns_agg["Campaign_Total_Clicked"],
        campaigns_agg["Campaign_Total_Opened"],
    )

    campaigns_agg["Campaign_Conversion_Rate"] = safe_percentage(
        campaigns_agg["Campaign_Total_Converted"],
        campaigns_agg["Campaign_Total_Clicked"],
    )

    campaigns_agg["Campaign_Profit_USD"] = (
        campaigns_agg["Campaign_Total_Revenue_USD"]
        - campaigns_agg["Campaign_Total_Cost_USD"]
    )

    campaigns_agg["Campaign_ROI_Pct"] = safe_percentage(
        campaigns_agg["Campaign_Profit_USD"],
        campaigns_agg["Campaign_Total_Cost_USD"],
    )

    print()
    print_metric(
        "Customers with Campaign Activity",
        f"{len(campaigns_agg):,}",
    )
    print_metric(
        "Average Open Rate",
        f"{campaigns_agg['Campaign_Open_Rate'].mean():,.2f}%",
    )
    print_metric(
        "Average Conversion Rate",
        f"{campaigns_agg['Campaign_Conversion_Rate'].mean():,.2f}%",
    )
    print_metric(
        "Campaign Profit",
        f"${campaigns_agg['Campaign_Profit_USD'].sum():,.2f}",
    )

    section_completed(10, "Aggregate Review Positioning Features")

    return campaigns_agg


# =============================================================================
# SECTION 11: AGGREGATE REVIEW POSITIONING FEATURES
# =============================================================================
# Purpose:
# Convert customer reviews into satisfaction, sentiment, recommendation,
# advocacy, complaint, and product-quality measures.
#
# Objective:
# Quantify customer perceptions using review behavior and product feedback.
# =============================================================================

def aggregate_review_features(
    product_reviews: pd.DataFrame,
    product_master: pd.DataFrame,
) -> pd.DataFrame:
    print_section("SECTION 11: AGGREGATE REVIEW POSITIONING FEATURES")

    print_purpose_objective(
        purpose="Aggregate product reviews and recommendation behavior.",
        objective="Measure customer satisfaction, advocacy, negative sentiment, and perceived product quality.",
    )

    reviews = product_reviews.copy()

    customer_id_col = resolve_column(
        reviews,
        ["Customer_ID", "CustomerID"],
        required=True,
        dataset_name="Product Reviews",
    )

    product_id_col = resolve_column(
        reviews,
        ["Product_ID", "ProductID", "SKU_ID", "SKU"],
    )

    rating_col = resolve_column(
        reviews,
        ["Rating", "Review_Rating", "Customer_Rating"],
    )

    sentiment_col = resolve_column(
        reviews,
        [
            "Sentiment_Score",
            "Review_Sentiment_Score",
            "Sentiment",
        ],
    )

    recommended_col = resolve_column(
        reviews,
        [
            "Recommended_Flag",
            "Would_Recommend",
            "Recommendation",
            "NPS_Recommendation",
        ],
    )

    verified_col = resolve_column(
        reviews,
        ["Verified_Purchase", "Verified_Flag"],
    )

    helpful_col = resolve_column(
        reviews,
        ["Helpful_Votes", "Review_Helpful_Count"],
    )

    reviews = reviews.rename(
        columns={customer_id_col: "Customer_ID"}
    )

    reviews["Customer_ID"] = reviews["Customer_ID"].astype(str)

    if product_id_col:
        reviews = reviews.rename(columns={product_id_col: "Product_ID"})
        reviews["Product_ID"] = reviews["Product_ID"].astype(str)

        reviews = reviews.merge(
            product_master,
            on="Product_ID",
            how="left",
            suffixes=("", "_Product"),
        )

    reviews["_Rating"] = numeric_series(
        reviews,
        rating_col,
        0.0,
    )

    sentiment_numeric = pd.to_numeric(
        reviews[sentiment_col],
        errors="coerce",
    ) if sentiment_col else pd.Series(np.nan, index=reviews.index)

    if sentiment_numeric.notna().any():
        reviews["_Sentiment"] = sentiment_numeric.fillna(0)
    elif sentiment_col:
        sentiment_text = (
            reviews[sentiment_col]
            .fillna("Neutral")
            .astype(str)
            .str.lower()
        )

        reviews["_Sentiment"] = np.select(
            [
                sentiment_text.str.contains("positive"),
                sentiment_text.str.contains("negative"),
            ],
            [1.0, -1.0],
            default=0.0,
        )
    else:
        reviews["_Sentiment"] = np.select(
            [
                reviews["_Rating"] >= 4,
                reviews["_Rating"] <= 2,
            ],
            [1.0, -1.0],
            default=0.0,
        )

    reviews["_Recommended"] = (
        text_series(reviews, recommended_col, "0")
        .str.lower()
        .isin(["1", "true", "yes", "y", "recommended"])
        .astype(int)
    )

    reviews["_Verified"] = (
        text_series(reviews, verified_col, "0")
        .str.lower()
        .isin(["1", "true", "yes", "y", "verified"])
        .astype(int)
    )

    reviews["_Helpful"] = numeric_series(
        reviews,
        helpful_col,
        0.0,
    )

    reviews["_Positive"] = (
        (reviews["_Rating"] >= 4)
        | (reviews["_Sentiment"] > 0)
    ).astype(int)

    reviews["_Negative"] = (
        (reviews["_Rating"] <= 2)
        | (reviews["_Sentiment"] < 0)
    ).astype(int)

    if "Customer_Rating" not in reviews.columns:
        reviews["Customer_Rating"] = reviews["_Rating"]

    grouped = reviews.groupby("Customer_ID", dropna=False)

    reviews_agg = grouped.agg(
        Review_Total_Reviews=("_Rating", "count"),
        Review_Avg_Rating=("_Rating", "mean"),
        Review_Avg_Sentiment=("_Sentiment", "mean"),
        Review_Positive_Rate=("_Positive", "mean"),
        Review_Negative_Rate=("_Negative", "mean"),
        Review_Recommendation_Rate=("_Recommended", "mean"),
        Review_Verified_Purchase_Rate=("_Verified", "mean"),
        Review_Total_Helpful_Votes=("_Helpful", "sum"),
        Review_Avg_Product_Rating=("Customer_Rating", "mean"),
    ).reset_index()

    print()
    print_metric(
        "Customers with Reviews",
        f"{len(reviews_agg):,}",
    )
    print_metric(
        "Average Review Rating",
        f"{reviews_agg['Review_Avg_Rating'].mean():,.3f}",
    )
    print_metric(
        "Average Recommendation Rate",
        f"{reviews_agg['Review_Recommendation_Rate'].mean() * 100:,.2f}%",
    )

    section_completed(11, "Integrate Customer-Level Dataset")

    return reviews_agg


# =============================================================================
# SECTION 12: INTEGRATE CUSTOMER-LEVEL DATASET
# =============================================================================
# Purpose:
# Merge customer, sales, browsing, campaign, and review summaries.
#
# Objective:
# Create one complete row per customer while measuring join coverage and
# preventing hidden data loss.
# =============================================================================

def integrate_customer_dataset(
    customer_master: pd.DataFrame,
    sales_features: pd.DataFrame,
    browsing_features: pd.DataFrame,
    campaign_features: pd.DataFrame,
    review_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 12: INTEGRATE CUSTOMER-LEVEL DATASET")

    print_purpose_objective(
        purpose="Combine customer-level features from every data source.",
        objective="Create one integrated modeling record per customer and document join coverage.",
    )

    customer_dataset = customer_master.copy()
    join_records = []

    join_sources = {
        "Sales": sales_features,
        "Browsing": browsing_features,
        "Campaigns": campaign_features,
        "Reviews": review_features,
    }

    for source_name, source_df in join_sources.items():
        print_step(f"Merging {source_name} features...")

        before_rows = len(customer_dataset)
        matched_customers = customer_dataset["Customer_ID"].isin(
            source_df["Customer_ID"]
        ).sum()

        customer_dataset = customer_dataset.merge(
            source_df,
            on="Customer_ID",
            how="left",
        )

        join_records.append(
            {
                "Source": source_name,
                "Master_Customers": before_rows,
                "Matched_Customers": int(matched_customers),
                "Unmatched_Customers": int(
                    before_rows - matched_customers
                ),
                "Match_Rate_Pct": (
                    matched_customers / max(before_rows, 1) * 100
                ),
                "Rows_After_Join": len(customer_dataset),
            }
        )

    numeric_columns = customer_dataset.select_dtypes(
        include=[np.number]
    ).columns

    customer_dataset[numeric_columns] = (
        customer_dataset[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    object_columns = customer_dataset.select_dtypes(
        include=["object"]
    ).columns

    for column in object_columns:
        if column != "Customer_ID":
            customer_dataset[column] = (
                customer_dataset[column]
                .fillna("Unknown")
                .astype(str)
            )

    join_diagnostics = pd.DataFrame(join_records)

    print()
    print_metric(
        "Integrated Customers",
        f"{len(customer_dataset):,}",
    )
    print_metric(
        "Integrated Variables",
        f"{customer_dataset.shape[1]:,}",
    )
    print_metric(
        "Duplicate Customers",
        f"{customer_dataset['Customer_ID'].duplicated().sum():,}",
    )

    print_table_preview(
        "JOIN COVERAGE SUMMARY",
        join_diagnostics,
        rows=10,
    )

    section_completed(12, "Engineer Positioning Dimensions")

    return customer_dataset, join_diagnostics


# =============================================================================
# SECTION 13: ENGINEER POSITIONING DIMENSIONS
# =============================================================================
# Purpose:
# Translate raw customer metrics into strategic customer-positioning dimensions.
#
# Objective:
# Produce transparent scores for premium orientation, value orientation,
# digital engagement, loyalty, innovation, satisfaction, responsiveness,
# price sensitivity, sustainability, and profitability.
# =============================================================================

def engineer_positioning_dimensions(
    customer_dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    print_section("SECTION 13: ENGINEER POSITIONING DIMENSIONS")

    print_purpose_objective(
        purpose="Create strategic customer-positioning scores.",
        objective="Transform operational metrics into business dimensions suitable for PCA, perceptual mapping, and executive interpretation.",
    )

    df = customer_dataset.copy()

    print_step("Creating customer value and profitability measures...")

    df["Customer_Lifetime_Value_USD"] = (
        df.get("Sales_Total_Revenue_USD", 0)
        + df.get("Campaign_Total_Revenue_USD", 0)
    )

    df["Customer_Total_Profit_USD"] = (
        df.get("Sales_Total_Profit_USD", 0)
        + df.get("Campaign_Profit_USD", 0)
    )

    df["Customer_Profit_Margin_Pct"] = safe_percentage(
        df["Customer_Total_Profit_USD"],
        df["Customer_Lifetime_Value_USD"],
    )

    print_step("Scoring premium orientation...")

    df["Premium_Product_Score"] = percentile_score(
        df.get(
            "Sales_Premium_Purchase_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Premium_Price_Score"] = percentile_score(
        df.get(
            "Sales_Avg_Product_Price_USD",
            pd.Series(0, index=df.index),
        )
    )

    df["Brand_Prestige_Score"] = percentile_score(
        df.get(
            "Sales_Avg_Brand_Prestige",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Premium_Product_Score",
            "Premium_Price_Score",
            "Brand_Prestige_Score",
        ],
        "Premium_Orientation_Score",
    )

    print_step("Scoring customer value orientation...")

    df["Revenue_Value_Score"] = percentile_score(
        df["Customer_Lifetime_Value_USD"]
    )

    df["Order_Value_Score"] = percentile_score(
        df.get(
            "Sales_Avg_Order_Value_USD",
            pd.Series(0, index=df.index),
        )
    )

    df["Purchase_Quantity_Score"] = percentile_score(
        df.get(
            "Sales_Total_Quantity",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Revenue_Value_Score",
            "Order_Value_Score",
            "Purchase_Quantity_Score",
        ],
        "Customer_Value_Orientation_Score",
    )

    print_step("Scoring price sensitivity...")

    df["Discount_Sensitivity_Score"] = percentile_score(
        df.get(
            "Sales_Avg_Discount_Pct",
            pd.Series(0, index=df.index),
        )
    )

    df["Coupon_Sensitivity_Score"] = percentile_score(
        df.get(
            "Sales_Coupon_Usage_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Campaign_Discount_Sensitivity_Score"] = percentile_score(
        df.get(
            "Campaign_Avg_Discount_Pct",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Discount_Sensitivity_Score",
            "Coupon_Sensitivity_Score",
            "Campaign_Discount_Sensitivity_Score",
        ],
        "Price_Sensitivity_Score",
    )

    print_step("Scoring digital engagement...")

    df["Session_Engagement_Score"] = percentile_score(
        df.get(
            "Browsing_Total_Sessions",
            pd.Series(0, index=df.index),
        )
    )

    df["Duration_Engagement_Score"] = percentile_score(
        df.get(
            "Browsing_Total_Duration_Minutes",
            pd.Series(0, index=df.index),
        )
    )

    df["Page_Engagement_Score"] = percentile_score(
        df.get(
            "Browsing_Total_Pages_Viewed",
            pd.Series(0, index=df.index),
        )
    )

    df["Digital_Conversion_Score"] = percentile_score(
        df.get(
            "Browsing_Purchase_Completion_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Digital_Exploration_Score"] = percentile_score(
        df.get(
            "Browsing_Consideration_Score",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Session_Engagement_Score",
            "Duration_Engagement_Score",
            "Page_Engagement_Score",
            "Digital_Conversion_Score",
            "Digital_Exploration_Score",
        ],
        "Digital_Engagement_Score",
    )

    print_step("Scoring brand loyalty...")

    df["Repeat_Purchase_Score"] = percentile_score(
        df.get(
            "Sales_Total_Transactions",
            pd.Series(0, index=df.index),
        )
    )

    df["Purchase_Frequency_Score"] = percentile_score(
        df.get(
            "Sales_Purchase_Frequency_Per_Month",
            pd.Series(0, index=df.index),
        )
    )

    df["Loyalty_Points_Score"] = percentile_score(
        df.get(
            "Loyalty_Points",
            pd.Series(0, index=df.index),
        )
    )

    df["Tenure_Score"] = percentile_score(
        df.get(
            "Customer_Tenure_Years",
            pd.Series(0, index=df.index),
        )
    )

    df["Brand_Concentration_Score"] = inverse_percentile_score(
        df.get(
            "Sales_Unique_Brands",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Repeat_Purchase_Score",
            "Purchase_Frequency_Score",
            "Loyalty_Points_Score",
            "Tenure_Score",
            "Brand_Concentration_Score",
        ],
        "Brand_Loyalty_Score",
    )

    print_step("Scoring innovation preference...")

    df["Product_Innovation_Score"] = percentile_score(
        df.get(
            "Sales_Avg_Innovation_Score",
            pd.Series(0, index=df.index),
        )
    )

    df["Product_Exploration_Score"] = percentile_score(
        df.get(
            "Sales_Unique_Categories",
            pd.Series(0, index=df.index),
        )
    )

    df["Comparison_Behavior_Score"] = percentile_score(
        df.get(
            "Browsing_Total_Product_Comparisons",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Product_Innovation_Score",
            "Product_Exploration_Score",
            "Comparison_Behavior_Score",
        ],
        "Innovation_Preference_Score",
    )

    print_step("Scoring satisfaction and advocacy...")

    df["Review_Rating_Score"] = percentile_score(
        df.get(
            "Review_Avg_Rating",
            pd.Series(0, index=df.index),
        )
    )

    df["Positive_Sentiment_Score"] = percentile_score(
        df.get(
            "Review_Positive_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Recommendation_Score"] = percentile_score(
        df.get(
            "Review_Recommendation_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Low_Negative_Review_Score"] = inverse_percentile_score(
        df.get(
            "Review_Negative_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Review_Rating_Score",
            "Positive_Sentiment_Score",
            "Recommendation_Score",
            "Low_Negative_Review_Score",
        ],
        "Satisfaction_Advocacy_Score",
    )

    print_step("Scoring marketing responsiveness...")

    df["Campaign_Open_Score"] = percentile_score(
        df.get(
            "Campaign_Open_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Campaign_Click_Score"] = percentile_score(
        df.get(
            "Campaign_Click_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Campaign_Conversion_Score"] = percentile_score(
        df.get(
            "Campaign_Conversion_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Campaign_ROI_Score"] = percentile_score(
        df.get(
            "Campaign_ROI_Pct",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Campaign_Open_Score",
            "Campaign_Click_Score",
            "Campaign_Conversion_Score",
            "Campaign_ROI_Score",
        ],
        "Marketing_Responsiveness_Score",
    )

    print_step("Scoring sustainability preference...")

    df["Sustainable_Purchase_Score"] = percentile_score(
        df.get(
            "Sales_Eco_Purchase_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Sustainability_Orientation_Score"] = (
        df["Sustainable_Purchase_Score"]
    )

    print_step("Scoring profitability...")

    df["Profit_Value_Score"] = percentile_score(
        df["Customer_Total_Profit_USD"]
    )

    df["Profit_Margin_Score"] = percentile_score(
        df["Customer_Profit_Margin_Pct"]
    )

    df["Campaign_Profitability_Score"] = percentile_score(
        df.get(
            "Campaign_Profit_USD",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Profit_Value_Score",
            "Profit_Margin_Score",
            "Campaign_Profitability_Score",
        ],
        "Profitability_Positioning_Score",
    )

    print_step("Scoring retention risk...")

    df["Recency_Risk_Score"] = percentile_score(
        df.get(
            "Sales_Days_Since_Last_Purchase",
            pd.Series(0, index=df.index),
        )
    )

    df["Return_Risk_Score"] = percentile_score(
        df.get(
            "Sales_Return_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Cart_Abandonment_Risk_Score"] = percentile_score(
        df.get(
            "Browsing_Cart_Abandonment_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df["Negative_Review_Risk_Score"] = percentile_score(
        df.get(
            "Review_Negative_Rate",
            pd.Series(0, index=df.index),
        )
    )

    df = combine_available_scores(
        df,
        [
            "Recency_Risk_Score",
            "Return_Risk_Score",
            "Cart_Abandonment_Risk_Score",
            "Negative_Review_Risk_Score",
        ],
        "Retention_Risk_Positioning_Score",
    )

    positioning_dimensions = [
        "Premium_Orientation_Score",
        "Customer_Value_Orientation_Score",
        "Price_Sensitivity_Score",
        "Digital_Engagement_Score",
        "Brand_Loyalty_Score",
        "Innovation_Preference_Score",
        "Satisfaction_Advocacy_Score",
        "Marketing_Responsiveness_Score",
        "Sustainability_Orientation_Score",
        "Profitability_Positioning_Score",
        "Retention_Risk_Positioning_Score",
    ]

    df["Overall_Positioning_Strength_Score"] = df[
        [
            "Premium_Orientation_Score",
            "Customer_Value_Orientation_Score",
            "Digital_Engagement_Score",
            "Brand_Loyalty_Score",
            "Innovation_Preference_Score",
            "Satisfaction_Advocacy_Score",
            "Marketing_Responsiveness_Score",
            "Sustainability_Orientation_Score",
            "Profitability_Positioning_Score",
        ]
    ].mean(axis=1)

    feature_dictionary_records = [
        {
            "Positioning_Dimension": "Premium Orientation",
            "Column": "Premium_Orientation_Score",
            "Interpretation": "Preference for premium products, higher prices, and prestigious brands.",
        },
        {
            "Positioning_Dimension": "Customer Value Orientation",
            "Column": "Customer_Value_Orientation_Score",
            "Interpretation": "Customer spending, order value, and purchase quantity.",
        },
        {
            "Positioning_Dimension": "Price Sensitivity",
            "Column": "Price_Sensitivity_Score",
            "Interpretation": "Reliance on discounts, coupons, and promotional offers.",
        },
        {
            "Positioning_Dimension": "Digital Engagement",
            "Column": "Digital_Engagement_Score",
            "Interpretation": "Browsing activity, digital exploration, and online conversion.",
        },
        {
            "Positioning_Dimension": "Brand Loyalty",
            "Column": "Brand_Loyalty_Score",
            "Interpretation": "Repeat purchases, frequency, tenure, loyalty, and brand concentration.",
        },
        {
            "Positioning_Dimension": "Innovation Preference",
            "Column": "Innovation_Preference_Score",
            "Interpretation": "Preference for innovative products, categories, and comparison activity.",
        },
        {
            "Positioning_Dimension": "Satisfaction and Advocacy",
            "Column": "Satisfaction_Advocacy_Score",
            "Interpretation": "Ratings, positive sentiment, recommendations, and low negative feedback.",
        },
        {
            "Positioning_Dimension": "Marketing Responsiveness",
            "Column": "Marketing_Responsiveness_Score",
            "Interpretation": "Campaign opens, clicks, conversions, and return on marketing investment.",
        },
        {
            "Positioning_Dimension": "Sustainability Orientation",
            "Column": "Sustainability_Orientation_Score",
            "Interpretation": "Preference for eco-friendly and sustainable products.",
        },
        {
            "Positioning_Dimension": "Profitability",
            "Column": "Profitability_Positioning_Score",
            "Interpretation": "Customer profit, margin, and campaign profitability.",
        },
        {
            "Positioning_Dimension": "Retention Risk",
            "Column": "Retention_Risk_Positioning_Score",
            "Interpretation": "Purchase recency, returns, cart abandonment, and negative reviews.",
        },
    ]

    feature_dictionary = pd.DataFrame(feature_dictionary_records)

    print()
    print_metric(
        "Positioning Dimensions",
        f"{len(positioning_dimensions):,}",
    )
    print_metric(
        "Average Positioning Strength",
        f"{df['Overall_Positioning_Strength_Score'].mean():,.3f}",
    )

    print_table_preview(
        "CUSTOMER POSITIONING DIMENSION PREVIEW",
        df,
        rows=10,
        columns=["Customer_ID"] + positioning_dimensions,
    )

    section_completed(13, "Prepare PCA Feature Matrix")

    return df, feature_dictionary


# =============================================================================
# SECTION 14: PREPARE PCA FEATURE MATRIX
# =============================================================================
# Purpose:
# Select stable positioning variables and standardize them for PCA and factor
# analysis.
#
# Objective:
# Create a clean numerical feature matrix with no missing, infinite, or
# zero-variance variables.
# =============================================================================

def prepare_scaled_features(
    modeling_dataset: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    print_section("SECTION 14: PREPARE PCA FEATURE MATRIX")

    print_purpose_objective(
        purpose="Prepare numerical features for PCA and factor analysis.",
        objective="Remove invalid variables, standardize positioning metrics, and preserve customer identifiers.",
    )

    preferred_features = [
        "Sales_Total_Transactions",
        "Sales_Total_Quantity",
        "Sales_Total_Revenue_USD",
        "Sales_Total_Profit_USD",
        "Sales_Avg_Order_Value_USD",
        "Sales_Avg_Product_Price_USD",
        "Sales_Avg_Discount_Pct",
        "Sales_Coupon_Usage_Rate",
        "Sales_Return_Rate",
        "Sales_Premium_Purchase_Rate",
        "Sales_Eco_Purchase_Rate",
        "Sales_Avg_Innovation_Score",
        "Sales_Avg_Brand_Prestige",
        "Sales_Unique_Brands",
        "Sales_Unique_Categories",
        "Sales_Purchase_Frequency_Per_Month",
        "Sales_Days_Since_Last_Purchase",
        "Browsing_Total_Sessions",
        "Browsing_Total_Duration_Minutes",
        "Browsing_Avg_Session_Duration_Minutes",
        "Browsing_Total_Pages_Viewed",
        "Browsing_Total_Searches",
        "Browsing_Total_Wishlist_Adds",
        "Browsing_Total_Cart_Adds",
        "Browsing_Total_Recommendation_Clicks",
        "Browsing_Total_Product_Comparisons",
        "Browsing_Cart_Abandonment_Rate",
        "Browsing_Purchase_Completion_Rate",
        "Browsing_Bounce_Rate",
        "Campaign_Open_Rate",
        "Campaign_Click_Rate",
        "Campaign_Conversion_Rate",
        "Campaign_Avg_Discount_Pct",
        "Campaign_Avg_Personalization",
        "Campaign_ROI_Pct",
        "Review_Avg_Rating",
        "Review_Avg_Sentiment",
        "Review_Positive_Rate",
        "Review_Negative_Rate",
        "Review_Recommendation_Rate",
        "Review_Verified_Purchase_Rate",
        "Premium_Orientation_Score",
        "Customer_Value_Orientation_Score",
        "Price_Sensitivity_Score",
        "Digital_Engagement_Score",
        "Brand_Loyalty_Score",
        "Innovation_Preference_Score",
        "Satisfaction_Advocacy_Score",
        "Marketing_Responsiveness_Score",
        "Sustainability_Orientation_Score",
        "Profitability_Positioning_Score",
        "Retention_Risk_Positioning_Score",
    ]

    available_features = [
        column
        for column in preferred_features
        if column in modeling_dataset.columns
    ]

    feature_matrix = modeling_dataset[available_features].copy()

    feature_matrix = (
        feature_matrix.apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    for column in feature_matrix.columns:
        median_value = feature_matrix[column].median()

        if pd.isna(median_value):
            median_value = 0.0

        feature_matrix[column] = feature_matrix[column].fillna(
            median_value
        )

    constant_features = [
        column
        for column in feature_matrix.columns
        if feature_matrix[column].nunique() <= 1
    ]

    feature_matrix = feature_matrix.drop(
        columns=constant_features,
        errors="ignore",
    )

    selected_features = feature_matrix.columns.tolist()

    if not selected_features:
        raise ValueError(
            "No valid positioning features were available for scaling."
        )

    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(feature_matrix)

    scaled_features = pd.DataFrame(
        scaled_values,
        columns=selected_features,
        index=modeling_dataset.index,
    )

    scaled_features.insert(
        0,
        "Customer_ID",
        modeling_dataset["Customer_ID"].astype(str).values,
    )

    scaling_summary = pd.DataFrame(
        {
            "Feature": selected_features,
            "Original_Mean": feature_matrix.mean().values,
            "Original_Std": feature_matrix.std().values,
            "Scaled_Mean": scaled_features[selected_features].mean().values,
            "Scaled_Std": scaled_features[selected_features].std().values,
            "Scaler_Mean": scaler.mean_,
            "Scaler_Scale": scaler.scale_,
        }
    )

    print()
    print_metric(
        "Candidate Features",
        f"{len(available_features):,}",
    )
    print_metric(
        "Constant Features Removed",
        f"{len(constant_features):,}",
    )
    print_metric(
        "Final PCA Features",
        f"{len(selected_features):,}",
    )
    print_metric(
        "Scaled Missing Values",
        f"{scaled_features[selected_features].isna().sum().sum():,}",
    )

    section_completed(14, "Create Data Preparation Visualizations")

    return scaled_features, scaling_summary, selected_features


# =============================================================================
# SECTION 15: CREATE DATA PREPARATION VISUALIZATIONS
# =============================================================================
# Purpose:
# Generate interactive data-quality and feature-readiness visualizations.
#
# Objective:
# Provide reviewer-friendly evidence that the customer-positioning dataset is
# complete, interpretable, and ready for PCA diagnostics.
# =============================================================================

def create_visualizations(
    dataset_summary: pd.DataFrame,
    modeling_dataset: pd.DataFrame,
    scaled_features: pd.DataFrame,
    selected_features: list[str],
) -> None:
    print_section("SECTION 15: CREATE DATA PREPARATION VISUALIZATIONS")

    print_purpose_objective(
        purpose="Create interactive data-preparation visualizations.",
        objective="Summarize missingness, positioning distributions, correlations, and PCA readiness.",
    )

    print_step("Creating missing-values dashboard...")

    missing_plot_df = dataset_summary[
        ["Dataset", "Missing_Values", "Missing_Pct"]
    ].copy()

    fig_missing = px.bar(
        missing_plot_df,
        x="Dataset",
        y="Missing_Pct",
        text="Missing_Values",
        title="Missing Values by Source Dataset",
        labels={
            "Missing_Pct": "Missing Values (%)",
            "Dataset": "Source Dataset",
        },
    )

    fig_missing.update_traces(
        texttemplate="%{text:,}",
        textposition="outside",
    )

    fig_missing.update_layout(
        xaxis_tickangle=-20,
        margin=dict(t=80),
    )

    fig_missing.write_html(MISSING_VALUES_DASHBOARD_FILE)

    print_step("Creating positioning dimension distributions...")

    positioning_columns = [
        "Premium_Orientation_Score",
        "Customer_Value_Orientation_Score",
        "Price_Sensitivity_Score",
        "Digital_Engagement_Score",
        "Brand_Loyalty_Score",
        "Innovation_Preference_Score",
        "Satisfaction_Advocacy_Score",
        "Marketing_Responsiveness_Score",
        "Sustainability_Orientation_Score",
        "Profitability_Positioning_Score",
        "Retention_Risk_Positioning_Score",
    ]

    available_positioning_columns = [
        column
        for column in positioning_columns
        if column in modeling_dataset.columns
    ]

    positioning_long = modeling_dataset[
        ["Customer_ID"] + available_positioning_columns
    ].melt(
        id_vars="Customer_ID",
        var_name="Positioning_Dimension",
        value_name="Score",
    )

    fig_distributions = px.histogram(
        positioning_long,
        x="Score",
        facet_col="Positioning_Dimension",
        facet_col_wrap=3,
        nbins=30,
        title="Customer Positioning Dimension Distributions",
    )

    fig_distributions.update_layout(
        height=1_150,
        showlegend=False,
    )

    fig_distributions.for_each_annotation(
        lambda annotation: annotation.update(
            text=annotation.text.replace(
                "Positioning_Dimension=",
                "",
            )
        )
    )

    fig_distributions.write_html(
        POSITIONING_DISTRIBUTIONS_FILE
    )

    print_step("Creating positioning feature correlation heatmap...")

    correlation_features = selected_features[:40]

    correlation_matrix = scaled_features[
        correlation_features
    ].corr()

    fig_correlation = px.imshow(
        correlation_matrix,
        title="Customer Positioning Feature Correlation Heatmap",
        labels=dict(color="Correlation"),
        aspect="auto",
        zmin=-1,
        zmax=1,
    )

    fig_correlation.write_html(POSITIONING_CORRELATION_FILE)

    print()
    print_metric(
        "Missing Values Dashboard",
        project_path(MISSING_VALUES_DASHBOARD_FILE),
    )
    print_metric(
        "Positioning Distributions",
        project_path(POSITIONING_DISTRIBUTIONS_FILE),
    )
    print_metric(
        "Positioning Correlation",
        project_path(POSITIONING_CORRELATION_FILE),
    )

    section_completed(15, "Save Data Preparation Outputs")


# =============================================================================
# SECTION 16: SAVE DATA PREPARATION OUTPUTS
# =============================================================================
# Purpose:
# Save processed datasets, summaries, feature metadata, diagnostics, and
# scaling outputs.
#
# Objective:
# Create reusable inputs for positioning diagnostics, PCA, perceptual mapping,
# and executive dashboard scripts.
# =============================================================================

def save_outputs(
    modeling_dataset: pd.DataFrame,
    scaled_features: pd.DataFrame,
    dataset_summary: pd.DataFrame,
    data_quality: pd.DataFrame,
    feature_dictionary: pd.DataFrame,
    scaling_summary: pd.DataFrame,
    join_diagnostics: pd.DataFrame,
    selected_features: list[str],
) -> pd.DataFrame:
    print_section("SECTION 16: SAVE DATA PREPARATION OUTPUTS")

    print_purpose_objective(
        purpose="Save all processed datasets and supporting outputs.",
        objective="Provide reproducible inputs for PCA, factor analysis, perceptual mapping, and positioning diagnostics.",
    )

    print_step("Saving customer positioning modeling dataset...")

    round_numeric_columns(
        modeling_dataset,
        3,
    ).to_csv(
        MODELING_DATASET_FILE,
        index=False,
    )

    print_step("Saving scaled PCA feature dataset...")

    round_numeric_columns(
        scaled_features,
        6,
    ).to_csv(
        SCALED_FEATURES_FILE,
        index=False,
    )

    print_step("Saving source dataset summary...")

    round_numeric_columns(
        dataset_summary,
        3,
    ).to_csv(
        DATASET_SUMMARY_FILE,
        index=False,
    )

    print_step("Saving data quality assessment...")

    round_numeric_columns(
        data_quality,
        3,
    ).to_csv(
        DATA_QUALITY_FILE,
        index=False,
    )

    print_step("Saving positioning feature dictionary...")

    feature_dictionary.to_csv(
        POSITIONING_FEATURE_DICTIONARY_FILE,
        index=False,
    )

    print_step("Saving scaling summary...")

    round_numeric_columns(
        scaling_summary,
        6,
    ).to_csv(
        SCALING_SUMMARY_FILE,
        index=False,
    )

    print_step("Saving join diagnostics...")

    round_numeric_columns(
        join_diagnostics,
        3,
    ).to_csv(
        JOIN_DIAGNOSTICS_FILE,
        index=False,
    )

    feature_summary_records = []

    for feature in selected_features:
        values = scaled_features[feature]

        feature_summary_records.append(
            {
                "Feature": feature,
                "Mean": values.mean(),
                "Std_Dev": values.std(),
                "Min": values.min(),
                "Q1": values.quantile(0.25),
                "Median": values.median(),
                "Q3": values.quantile(0.75),
                "Max": values.max(),
                "Missing_Values": values.isna().sum(),
                "Unique_Values": values.nunique(),
            }
        )

    feature_summary = pd.DataFrame(feature_summary_records)

    round_numeric_columns(
        feature_summary,
        6,
    ).to_csv(
        FEATURE_SUMMARY_FILE,
        index=False,
    )

    print()
    print_metric(
        "Modeling Dataset",
        project_path(MODELING_DATASET_FILE),
    )
    print_metric(
        "Scaled Features",
        project_path(SCALED_FEATURES_FILE),
    )
    print_metric(
        "Dataset Summary",
        project_path(DATASET_SUMMARY_FILE),
    )
    print_metric(
        "Data Quality Summary",
        project_path(DATA_QUALITY_FILE),
    )
    print_metric(
        "Feature Dictionary",
        project_path(POSITIONING_FEATURE_DICTIONARY_FILE),
    )
    print_metric(
        "Feature Summary",
        project_path(FEATURE_SUMMARY_FILE),
    )
    print_metric(
        "Scaling Summary",
        project_path(SCALING_SUMMARY_FILE),
    )
    print_metric(
        "Join Diagnostics",
        project_path(JOIN_DIAGNOSTICS_FILE),
    )

    section_completed(16, "Create Data Preparation Dashboard")

    return feature_summary


# =============================================================================
# SECTION 17: CREATE DATA PREPARATION DASHBOARD
# =============================================================================
# Purpose:
# Combine data quality, integration, positioning dimensions, and output
# readiness into one interactive HTML report.
#
# Objective:
# Tell a structured story from raw data coverage to PCA-ready customer
# positioning features.
# =============================================================================

def create_data_preparation_dashboard(
    dataset_summary: pd.DataFrame,
    join_diagnostics: pd.DataFrame,
    modeling_dataset: pd.DataFrame,
    scaled_features: pd.DataFrame,
    feature_dictionary: pd.DataFrame,
    selected_features: list[str],
) -> None:
    print_section("SECTION 17: CREATE DATA PREPARATION DASHBOARD")

    print_purpose_objective(
        purpose="Create an interactive data-preparation dashboard.",
        objective="Tell a logical story from source data coverage to strategic positioning dimensions and PCA readiness.",
    )

    total_source_records = int(dataset_summary["Rows"].sum())
    total_customers = int(len(modeling_dataset))
    positioning_dimensions = int(len(feature_dictionary))
    pca_features = int(len(selected_features))
    total_missing_processed = int(
        modeling_dataset.isna().sum().sum()
    )
    duplicate_customers = int(
        modeling_dataset["Customer_ID"].duplicated().sum()
    )

    total_customer_value = float(
        modeling_dataset.get(
            "Customer_Lifetime_Value_USD",
            pd.Series(0, index=modeling_dataset.index),
        ).sum()
    )

    total_customer_profit = float(
        modeling_dataset.get(
            "Customer_Total_Profit_USD",
            pd.Series(0, index=modeling_dataset.index),
        ).sum()
    )

    source_table = round_numeric_columns(
        dataset_summary,
        3,
    ).to_html(
        index=False,
        classes="data-table",
    )

    join_table = round_numeric_columns(
        join_diagnostics,
        3,
    ).to_html(
        index=False,
        classes="data-table",
    )

    feature_dictionary_table = feature_dictionary.to_html(
        index=False,
        classes="data-table",
    )

    positioning_columns = [
        column
        for column in feature_dictionary["Column"].tolist()
        if column in modeling_dataset.columns
    ]

    positioning_summary = (
        modeling_dataset[positioning_columns]
        .agg(["mean", "std", "min", "max"])
        .T
        .reset_index()
        .rename(columns={"index": "Positioning_Dimension"})
    )

    positioning_summary_table = round_numeric_columns(
        positioning_summary,
        3,
    ).to_html(
        index=False,
        classes="data-table",
    )

    figure_sample = modeling_dataset[
        ["Customer_ID"] + positioning_columns
    ].melt(
        id_vars="Customer_ID",
        var_name="Dimension",
        value_name="Score",
    )

    fig_positioning = px.box(
        figure_sample,
        x="Dimension",
        y="Score",
        title="Customer Positioning Score Distribution",
        points=False,
    )

    fig_positioning.update_layout(
        xaxis_tickangle=-25,
        margin=dict(t=80, b=160),
    )

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Customer Positioning Data Preparation Dashboard</title>

        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 0;
                background-color: #f4f6f8;
                color: #1f2937;
            }}

            .container {{
                width: 92%;
                margin: auto;
                padding: 30px 0;
            }}

            .hero {{
                background: linear-gradient(135deg, #0f172a, #334155);
                color: white;
                padding: 38px;
                border-radius: 16px;
                margin-bottom: 28px;
            }}

            .hero h1 {{
                margin: 0 0 12px 0;
                font-size: 36px;
            }}

            .hero p {{
                max-width: 1,050px;
                line-height: 1.65;
                font-size: 16px;
            }}

            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 18px;
                margin-bottom: 28px;
            }}

            .kpi-card {{
                background: white;
                padding: 22px;
                border-radius: 14px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            }}

            .kpi-label {{
                color: #6b7280;
                font-size: 13px;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }}

            .kpi-value {{
                margin-top: 10px;
                font-size: 27px;
                font-weight: bold;
                color: #111827;
            }}

            .section {{
                background: white;
                padding: 28px;
                margin-bottom: 28px;
                border-radius: 14px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
            }}

            .section h2 {{
                margin-top: 0;
            }}

            .section p {{
                color: #374151;
                line-height: 1.65;
            }}

            .story-box {{
                padding: 18px;
                background: #eef2ff;
                border-left: 5px solid #4f46e5;
                border-radius: 8px;
                margin-bottom: 20px;
            }}

            .success-box {{
                padding: 18px;
                background: #ecfdf5;
                border-left: 5px solid #10b981;
                border-radius: 8px;
                margin-bottom: 20px;
            }}

            .table-wrapper {{
                overflow-x: auto;
            }}

            table.data-table {{
                width: 100%;
                min-width: 900px;
                border-collapse: collapse;
                font-size: 13px;
            }}

            table.data-table th {{
                background: #111827;
                color: white;
                padding: 10px;
                text-align: center;
            }}

            table.data-table td {{
                border: 1px solid #e5e7eb;
                padding: 9px;
                text-align: center;
            }}

            table.data-table tr:nth-child(even) {{
                background: #f9fafb;
            }}

            .footer {{
                text-align: center;
                color: #6b7280;
                margin-top: 28px;
                font-size: 13px;
            }}

            @media (max-width: 1,000px) {{
                .kpi-grid {{
                    grid-template-columns: repeat(2, 1fr);
                }}
            }}

            @media (max-width: 600px) {{
                .kpi-grid {{
                    grid-template-columns: 1fr;
                }}
            }}
        </style>
    </head>

    <body>
        <div class="container">

            <div class="hero">
                <h1>Customer Positioning Data Preparation</h1>
                <p>
                    This dashboard summarizes the preparation of an integrated
                    customer-positioning dataset from customer, sales, browsing,
                    campaign, product, and review data. The workflow converts raw
                    operational data into strategic dimensions suitable for PCA,
                    factor analysis, perceptual mapping, and executive positioning.
                </p>
            </div>

            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Source Records</div>
                    <div class="kpi-value">{total_source_records:,}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Customers Prepared</div>
                    <div class="kpi-value">{total_customers:,}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Positioning Dimensions</div>
                    <div class="kpi-value">{positioning_dimensions}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">PCA Features</div>
                    <div class="kpi-value">{pca_features}</div>
                </div>
            </div>

            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Processed Missing Values</div>
                    <div class="kpi-value">{total_missing_processed:,}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Duplicate Customers</div>
                    <div class="kpi-value">{duplicate_customers:,}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Total Customer Value</div>
                    <div class="kpi-value">${total_customer_value:,.0f}</div>
                </div>

                <div class="kpi-card">
                    <div class="kpi-label">Total Customer Profit</div>
                    <div class="kpi-value">${total_customer_profit:,.0f}</div>
                </div>
            </div>

            <div class="section">
                <h2>1. Preparation Objective</h2>

                <div class="story-box">
                    <strong>Purpose:</strong>
                    Integrate six ecommerce datasets into one customer-level
                    positioning dataset.
                    <br><br>
                    <strong>Logic:</strong>
                    Customer positioning requires behavioral, financial, digital,
                    marketing, product, and perception data. Each source is first
                    aggregated independently and then merged at customer level.
                </div>
            </div>

            <div class="section">
                <h2>2. Source Dataset Coverage</h2>

                <p>
                    This table summarizes the size, completeness, uniqueness,
                    and memory usage of every raw source dataset.
                </p>

                <div class="table-wrapper">
                    {source_table}
                </div>
            </div>

            <div class="section">
                <h2>3. Customer Join Coverage</h2>

                <p>
                    Join diagnostics show how many customer-master records were
                    successfully matched to sales, browsing, campaign, and review
                    activity.
                </p>

                <div class="table-wrapper">
                    {join_table}
                </div>
            </div>

            <div class="section">
                <h2>4. Strategic Positioning Dimensions</h2>

                <p>
                    Operational features were transformed into transparent
                    strategic dimensions that describe how customers engage
                    with the brand and marketplace.
                </p>

                <div class="table-wrapper">
                    {feature_dictionary_table}
                </div>
            </div>

            <div class="section">
                <h2>5. Positioning Score Distribution</h2>

                <p>
                    These distributions show the spread of customer positioning
                    scores across premium orientation, value, price sensitivity,
                    digital engagement, loyalty, innovation, satisfaction,
                    responsiveness, sustainability, profitability, and risk.
                </p>

                {fig_positioning.to_html(
                    full_html=False,
                    include_plotlyjs="cdn",
                )}
            </div>

            <div class="section">
                <h2>6. Positioning Dimension Summary</h2>

                <div class="table-wrapper">
                    {positioning_summary_table}
                </div>
            </div>

            <div class="section">
                <h2>7. PCA Readiness</h2>

                <div class="success-box">
                    <strong>Status:</strong> READY
                    <br><br>
                    The final scaled dataset contains
                    <strong>{pca_features}</strong> numerical features across
                    <strong>{total_customers:,}</strong> customers, with no
                    missing or infinite values. The data is ready for correlation,
                    KMO, Bartlett, eigenvalue, parallel-analysis, PCA, and factor
                    diagnostics.
                </div>
            </div>

            <div class="footer">
                Generated by src/01_data_preparation.py
            </div>

        </div>
    </body>
    </html>
    """

    DATA_PREPARATION_DASHBOARD_FILE.write_text(
        html_content,
        encoding="utf-8",
    )

    print()
    print_metric(
        "Data Preparation Dashboard",
        project_path(DATA_PREPARATION_DASHBOARD_FILE),
    )

    section_completed(17, "Executive Preparation Summary")


# =============================================================================
# SECTION 18: EXECUTIVE PREPARATION SUMMARY
# =============================================================================
# Purpose:
# Print a concise final assessment of customer-positioning data preparation.
#
# Objective:
# Confirm successful completion, dataset readiness, output locations, and the
# correct next script.
# =============================================================================

def print_executive_summary(
    modeling_dataset: pd.DataFrame,
    scaled_features: pd.DataFrame,
    feature_dictionary: pd.DataFrame,
    runtime_seconds: float,
) -> None:
    print_section("SECTION 18: EXECUTIVE PREPARATION SUMMARY")

    print_purpose_objective(
        purpose="Summarize the final customer-positioning dataset.",
        objective="Confirm data quality, positioning coverage, PCA readiness, and downstream execution order.",
    )

    dimension_columns = [
        column
        for column in feature_dictionary["Column"].tolist()
        if column in modeling_dataset.columns
    ]

    print_metric(
        "Customers Prepared",
        f"{len(modeling_dataset):,}",
    )
    print_metric(
        "Modeling Variables",
        f"{modeling_dataset.shape[1]:,}",
    )
    print_metric(
        "Scaled PCA Features",
        f"{scaled_features.shape[1] - 1:,}",
    )
    print_metric(
        "Positioning Dimensions",
        f"{len(dimension_columns):,}",
    )
    print_metric(
        "Missing Values",
        f"{modeling_dataset.isna().sum().sum():,}",
    )
    print_metric(
        "Duplicate Customers",
        f"{modeling_dataset['Customer_ID'].duplicated().sum():,}",
    )
    print_metric(
        "Total Customer Value",
        f"${modeling_dataset['Customer_Lifetime_Value_USD'].sum():,.2f}",
    )
    print_metric(
        "Total Customer Profit",
        f"${modeling_dataset['Customer_Total_Profit_USD'].sum():,.2f}",
    )
    print_metric(
        "Average Premium Orientation",
        f"{modeling_dataset['Premium_Orientation_Score'].mean():,.3f}",
    )
    print_metric(
        "Average Digital Engagement",
        f"{modeling_dataset['Digital_Engagement_Score'].mean():,.3f}",
    )
    print_metric(
        "Average Brand Loyalty",
        f"{modeling_dataset['Brand_Loyalty_Score'].mean():,.3f}",
    )
    print_metric(
        "Average Satisfaction and Advocacy",
        f"{modeling_dataset['Satisfaction_Advocacy_Score'].mean():,.3f}",
    )
    print_metric(
        "Runtime",
        f"{runtime_seconds:,.3f} seconds",
    )

    section_completed(18, "Process Completed")


# =============================================================================
# SECTION 19: MAIN EXECUTION
# =============================================================================
# Purpose:
# Execute the complete customer-positioning data-preparation workflow.
#
# Objective:
# Produce integrated, scored, standardized, documented, and visualized inputs
# for positioning diagnostics and PCA.
# =============================================================================

def main() -> None:
    workflow_start = perf_counter()

    print_section("CUSTOMER POSITIONING DATA PREPARATION STARTED")

    print_purpose_objective(
        purpose="Build a complete customer-level positioning dataset.",
        objective="Transform raw ecommerce data into strategic positioning dimensions and PCA-ready standardized features.",
    )

    print_metric("Project", PROJECT_NAME)
    print_metric("Author", AUTHOR)
    print_metric("Random State", RANDOM_STATE)

    validate_project_structure()

    datasets = load_raw_datasets()

    dataset_summary, data_quality = assess_data_quality(
        datasets
    )

    customer_master = prepare_customer_master(
        datasets["Customer Master"]
    )

    product_master = prepare_product_master(
        datasets["Product Master"]
    )

    sales_features = aggregate_sales_features(
        sales_transactions=datasets["Sales Transactions"],
        product_master=product_master,
    )

    browsing_features = aggregate_browsing_features(
        datasets["Browsing History"]
    )

    campaign_features = aggregate_campaign_features(
        datasets["Marketing Campaigns"]
    )

    review_features = aggregate_review_features(
        product_reviews=datasets["Product Reviews"],
        product_master=product_master,
    )

    customer_dataset, join_diagnostics = integrate_customer_dataset(
        customer_master=customer_master,
        sales_features=sales_features,
        browsing_features=browsing_features,
        campaign_features=campaign_features,
        review_features=review_features,
    )

    modeling_dataset, feature_dictionary = (
        engineer_positioning_dimensions(customer_dataset)
    )

    scaled_features, scaling_summary, selected_features = (
        prepare_scaled_features(modeling_dataset)
    )

    create_visualizations(
        dataset_summary=dataset_summary,
        modeling_dataset=modeling_dataset,
        scaled_features=scaled_features,
        selected_features=selected_features,
    )

    save_outputs(
        modeling_dataset=modeling_dataset,
        scaled_features=scaled_features,
        dataset_summary=dataset_summary,
        data_quality=data_quality,
        feature_dictionary=feature_dictionary,
        scaling_summary=scaling_summary,
        join_diagnostics=join_diagnostics,
        selected_features=selected_features,
    )

    create_data_preparation_dashboard(
        dataset_summary=dataset_summary,
        join_diagnostics=join_diagnostics,
        modeling_dataset=modeling_dataset,
        scaled_features=scaled_features,
        feature_dictionary=feature_dictionary,
        selected_features=selected_features,
    )

    runtime_seconds = perf_counter() - workflow_start

    runtime_df = pd.DataFrame(
        [
            {
                "Project": PROJECT_NAME,
                "Script": "01_data_preparation.py",
                "Status": "SUCCESS",
                "Customers_Prepared": len(modeling_dataset),
                "Modeling_Variables": modeling_dataset.shape[1],
                "Scaled_Features": scaled_features.shape[1] - 1,
                "Positioning_Dimensions": len(feature_dictionary),
                "Runtime_Seconds": runtime_seconds,
            }
        ]
    )

    round_numeric_columns(
        runtime_df,
        3,
    ).to_csv(
        RUNTIME_FILE,
        index=False,
    )

    print_executive_summary(
        modeling_dataset=modeling_dataset,
        scaled_features=scaled_features,
        feature_dictionary=feature_dictionary,
        runtime_seconds=runtime_seconds,
    )

    print_section("PROCESS COMPLETED")
    print("Customer positioning data preparation completed successfully.")
    print()
    print_metric("Status", "SUCCESS")
    print_metric(
        "Modeling Dataset",
        project_path(MODELING_DATASET_FILE),
    )
    print_metric(
        "Scaled PCA Features",
        project_path(SCALED_FEATURES_FILE),
    )
    print_metric(
        "Data Preparation Dashboard",
        project_path(DATA_PREPARATION_DASHBOARD_FILE),
    )
    print_metric(
        "Runtime Output",
        project_path(RUNTIME_FILE),
    )
    print_metric(
        "Next Script",
        "python src/02_positioning_diagnostics.py",
    )


if __name__ == "__main__":
    main()