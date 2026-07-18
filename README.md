# Ecommerce Customer Positioning Analytics

> **Enterprise Customer Positioning, Perceptual Mapping, and Strategic Opportunity Analytics using Principal Component Analysis (PCA), Factor Analysis, Customer Segmentation, Competitive Positioning, and Interactive Executive Dashboards.**

---
<p align="center">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![PCA](https://img.shields.io/badge/PCA-Dimensionality%20Reduction-1E88E5?style=for-the-badge)
![Factor%20Analysis](https://img.shields.io/badge/Factor%20Analysis-Latent%20Dimensions-6A1B9A?style=for-the-badge)
![K-Means](https://img.shields.io/badge/K--Means-Clustering-00897B?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Visualization-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![HTML5](https://img.shields.io/badge/HTML5-Executive%20Dashboard-E34F26?style=for-the-badge&logo=html5&logoColor=white)
![CSS3](https://img.shields.io/badge/CSS3-Dashboard%20Styling-1572B6?style=for-the-badge&logo=css3&logoColor=white)
![Marketing%20Analytics](https://img.shields.io/badge/Marketing-Analytics-43A047?style=for-the-badge)
![Customer%20Positioning](https://img.shields.io/badge/Customer-Positioning-5E35B1?style=for-the-badge)
![Business%20Intelligence](https://img.shields.io/badge/Business-Intelligence-FFB300?style=for-the-badge)
![Executive%20Dashboard](https://img.shields.io/badge/Executive-Dashboard-546E7A?style=for-the-badge)

</p>
---

# Overview

Customer positioning extends beyond traditional customer segmentation by identifying how customers naturally occupy strategic positions within a multidimensional behavioral space. Understanding these positions enables organizations to develop targeted marketing strategies, optimize customer portfolios, improve customer retention, and prioritize commercial opportunities.

This project develops an end-to-end customer positioning analytics framework that combines statistical learning, perceptual mapping, clustering, competitive positioning analysis, and business performance overlays into a comprehensive executive decision-support system.

The project produces interactive visualizations, customer-level positioning outputs, business intelligence reports, and a fully integrated executive HTML dashboard suitable for strategic marketing and executive decision-making.

---

# Business Problem

Organizations frequently possess large volumes of customer transaction and behavioral data but lack a structured framework to answer questions such as:

- Which customers occupy similar strategic positions?
- Which customer groups represent the highest commercial opportunity?
- Which customers should receive premium marketing investment?
- Which market spaces are overcrowded?
- Where do untapped customer opportunities exist?
- How do customer positioning and business performance relate?

Without customer positioning analytics, marketing resources are often allocated inefficiently, resulting in lower campaign effectiveness and missed growth opportunities.

---

# Project Objectives

This project aims to:

- Construct enterprise customer perceptual maps using Principal Component Analysis (PCA)
- Build interpretable latent customer dimensions using Factor Analysis
- Identify strategic customer positioning quadrants
- Discover natural customer positioning zones using clustering techniques
- Overlay revenue, profitability, engagement, and business metrics onto customer maps
- Identify competitive customer density and whitespace opportunities
- Generate executive-ready business recommendations
- Produce a fully interactive executive dashboard for strategic decision making

---

# Dataset

The project uses a realistic enterprise e-commerce customer dataset containing customer demographics, purchasing behavior, marketing engagement, transactional history, and business performance indicators.

| Dataset | Description |
|----------|-------------|
| customer_master | Customer demographic information |
| customer_transactions | Purchase history |
| browsing_behavior | Digital engagement metrics |
| campaign_history | Marketing campaign interactions |
| product_master | Product information |
| customer_reviews | Customer satisfaction metrics |
| engineered_features | Behavioral and analytical features |

---

# Analytics Workflow

## 1. Data Integration

- Customer data integration
- Feature validation
- Missing value handling
- Analytical dataset construction

---

## 2. Principal Component Analysis (PCA)

- Dimensionality reduction
- Customer perceptual mapping
- PCA score generation
- Component interpretation
- PCA biplots

---

## 3. Factor Analysis

- Latent dimension discovery
- Rotated factor interpretation
- Factor score computation
- Business dimension identification

---

## 4. Customer Perceptual Mapping

- PCA perceptual maps
- Factor perceptual maps
- Strategic quadrant assignment
- Positioning intensity analysis

---

## 5. Customer Positioning Zones

- K-Means clustering
- Silhouette evaluation
- Positioning zone discovery
- Zone centroid analysis

---

## 6. Business Performance Overlay

Customer positioning is enriched with business metrics including:

- Revenue
- Profitability
- Customer Lifetime Value
- Satisfaction
- Engagement
- Retention Risk
- Purchase Frequency

---

## 7. Competitive Positioning Analysis

The project identifies:

- Competitive customer concentration
- Customer density
- Market whitespace
- Crowded customer territories
- Strategic positioning opportunities

---

## 8. Customer Positioning Profiles

Each customer receives:

- Strategic Position
- Positioning Zone
- Positioning Intensity
- Positioning Confidence
- Dominant Dimension
- Strategic Positioning Status
- Business Performance Indicators

---

## 9. Executive Dashboard

A standalone interactive HTML dashboard summarizes the complete analytical workflow.

Dashboard sections include:

- Executive KPI Overview
- Primary Dimensions
- PCA Perceptual Maps
- Factor Perceptual Maps
- Strategic Quadrants
- Positioning Zones
- Business Performance Overlay
- Competitive Positioning
- Customer Profiles
- Commercial Opportunity Assessment
- Interactive Visualizations
- Executive Conclusion

---

# Repository Structure

```text
ecommerce-customer-positioning-analytics/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── dashboard/
│   ├── executive_dashboard.html
│   └── assets/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── figures/
│
├── results/
│
└── src/
    ├── 01_data_preparation.py
    ├── 02_positioning_diagnostics.py
    ├── 03_pca_factor_analysis.py
    ├── 04_perceptual_mapping.py
    ├── 05_customer_positioning.py
    └── 06_executive_dashboard.py
```

---

# Project Outputs

## Processed Data

- Customer positioning dataset
- PCA scores
- Factor scores
- Positioning zones
- Customer positioning profiles

---

## Interactive Visualizations

- PCA Perceptual Map
- PCA Biplot
- Factor Perceptual Map
- Factor Biplot
- Strategic Quadrant Maps
- Customer Positioning Zones
- Business Performance Maps
- Competitive Density Maps
- Customer Positioning Profiles

---

## Executive Reports

- Positioning Zone Summary
- Strategic Quadrant Analysis
- Competitive Positioning Analysis
- Business Overlay Summary
- Executive Assessment
- Customer Positioning Output

---

# Key Business Insights

This analytical framework enables organizations to:

- Prioritize high-value customer segments
- Improve marketing campaign targeting
- Optimize customer acquisition strategies
- Strengthen customer retention initiatives
- Identify underserved market opportunities
- Understand customer positioning within competitive landscapes
- Align marketing investments with business performance
- Support executive decision-making through interactive analytics

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- SciPy
- HTML
- CSS

---

# Reproducibility

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project in the following order:

```bash
python src/01_data_preparation.py
python src/02_positioning_diagnostics.py
python src/03_pca_factor_analysis.py
python src/04_perceptual_mapping.py
python src/05_customer_positioning.py
python src/06_executive_dashboard.py
```

---

# Results

The project generates outputs in:

```text
results/
```

Interactive figures are generated in:

```text
figures/
```

The executive dashboard is generated in:

```text
dashboard/
```

---

# Executive Conclusion

This project demonstrates how advanced customer positioning analytics can transform high-dimensional customer data into actionable business intelligence. By integrating Principal Component Analysis, Factor Analysis, clustering, perceptual mapping, competitive positioning, and business performance analytics, the framework enables organizations to better understand customer behavior, prioritize commercial opportunities, and optimize marketing strategy.

The resulting interactive dashboard provides executives with an intuitive, data-driven view of customer positioning, strategic market opportunities, and business performance, supporting more informed decision-making and long-term customer value creation.

---

# Author

**Abdoulaye Diop**

MBA/M.Sc. • Data Scientist • Marketing Analytics • Machine Learning • Customer Analytics