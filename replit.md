# Overview

Restat.AI is a comprehensive statistical analysis tool built with Streamlit that provides interactive data visualization and statistical testing capabilities. The application allows users to upload Excel files and perform various statistical analyses including descriptive statistics, hypothesis testing (t-tests, ANOVA, chi-square), correlation analysis, and generate interactive visualizations using Plotly. It's designed as a web-based tool for researchers, data analysts, and students who need quick statistical insights from their data.

# User Preferences

Preferred communication style: Simple, everyday language.

# System Architecture

## Frontend Architecture
- **Framework**: Streamlit for web-based user interface
- **Layout**: Wide layout with expandable sidebar for file upload and controls
- **Visualization Engine**: Plotly Express and Plotly Graph Objects for interactive charts
- **Data Display**: Pandas DataFrames integrated with Streamlit's native display components

## Application Structure
- **Modular Design**: Separated into three main modules:
  - `app.py`: Main application interface and orchestration
  - `statistical_functions.py`: Core statistical computation functions
  - `visualization_functions.py`: Chart and graph generation functions
- **Single-page Application**: All functionality accessible from one main interface
- **File Processing**: Excel file upload and processing using pandas

## Statistical Analysis Components
- **Descriptive Statistics**: Comprehensive metrics including mean, median, mode, standard deviation, variance, quartiles, skewness, and kurtosis
- **Hypothesis Testing**: Support for t-tests, one-way and two-way ANOVA, and chi-square tests
- **Correlation Analysis**: Correlation matrix calculation and visualization
- **Error Handling**: Graceful handling of missing data and invalid inputs with scipy.stats integration

## Visualization Architecture
- **Interactive Charts**: Histogram, box plots, scatter plots, and distribution plots
- **Correlation Heatmaps**: Visual correlation matrix representation
- **Statistical Summaries**: Combined statistical and visual summaries
- **Responsive Design**: Charts adapt to data characteristics and user selections

# External Dependencies

## Core Libraries
- **Streamlit**: Web application framework for the user interface
- **Pandas**: Data manipulation and analysis, Excel file reading
- **NumPy**: Numerical computing and array operations
- **SciPy**: Statistical functions and hypothesis testing (scipy.stats)

## Visualization Dependencies
- **Plotly Express**: High-level plotting interface for quick visualizations
- **Plotly Graph Objects**: Low-level plotting for custom interactive charts
- **Seaborn**: Statistical visualization support (imported but usage may vary)

## File Processing
- **Excel File Support**: Native pandas Excel reading capabilities (.xlsx, .xls formats)
- **Base64 Encoding**: For file handling and potential download features

## Statistical Computing
- **SciPy Stats Module**: Comprehensive statistical testing and distribution functions
- **NumPy Statistical Functions**: Basic statistical computations and array operations
- **Error Suppression**: Warnings module integration for clean user experience