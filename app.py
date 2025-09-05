import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import base64
from statistical_functions import (
    calculate_descriptive_stats,
    perform_ttest,
    perform_paired_ttest,
    perform_anova_oneway,
    perform_anova_twoway,
    perform_chi_square_test,
    calculate_correlation_matrix
)
from visualization_functions import (
    create_histogram,
    create_box_plot,
    create_scatter_plot,
    create_correlation_heatmap,
    create_distribution_plot,
    create_statistical_summary_plot
)

# Page configuration
st.set_page_config(
    page_title="Restat.AI - Statistical Analysis Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state for login
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'user_info' not in st.session_state:
    st.session_state.user_info = {}

def show_login():
    """Display login form"""
    st.title("📊 Welcome to Restat.AI")
    st.markdown("**Please login to access the Statistical Analysis Tool**")
    
    st.divider()
    
    # Login features overview
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔐 Login")
        st.markdown("Please fill in your details to continue:")
        
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input(
                "👤 User Name",
                placeholder="Enter your name",
                help="Your full name"
            )
            
            organization = st.text_input(
                "🏢 Institute/Organization", 
                placeholder="Enter your institution or organization",
                help="Name of your institute or organization"
            )
                
            phone = st.text_input(
                "📱 Phone Number",
                placeholder="e.g., +1-234-567-8900",
                help="Your contact phone number"
            )
            
            submitted = st.form_submit_button("🚀 Login to Restat.AI", use_container_width=True)
            
            if submitted:
                if username and organization and phone:
                    # Store user information
                    st.session_state.user_info = {
                        'username': username,
                        'organization': organization, 
                        'phone': phone
                    }
                    st.session_state.logged_in = True
                    st.success("✅ Login successful! Redirecting to statistical analysis...")
                    st.rerun()
                else:
                    st.error("❌ Please fill in all required fields to continue.")
    
    with col2:
        st.header("✨ Features")
        st.markdown("""
        **Statistical Analysis:**
        - Descriptive Statistics
        - T-tests & ANOVA
        - Chi-square tests
        - Correlation analysis
        
        **Interactive Visualizations:**
        - Charts & Graphs
        - Statistical Plots
        - Data Export
        """)

def show_main_app():
    """Display main application"""
    # Main title and description
    st.title("📊 Restat.AI")
    st.markdown("**Comprehensive Statistical Analysis Tool with Interactive Visualizations**")
    st.markdown("Upload your Excel data and get detailed statistical insights with interactive charts and graphs.")

    st.divider()

    # File Upload Section on Main Page
    st.header("📁 Upload Your Data")
    st.markdown("Get started by uploading your Excel file to begin statistical analysis")

    uploaded_file = st.file_uploader(
        "Choose an Excel file",
        type=['xlsx', 'xls'],
        help="Upload your Excel file (.xlsx or .xls format)"
    )

    selected_sheet = None  # Initialize selected_sheet

    if uploaded_file is not None:
        st.success("✅ File uploaded successfully!")
        
        # Sheet selection
        try:
            excel_file = pd.ExcelFile(uploaded_file)
            sheet_names = excel_file.sheet_names
            
            if len(sheet_names) > 1:
                st.write("**Select Sheet:**")
                selected_sheet = st.selectbox("Choose the sheet to analyze:", sheet_names, label_visibility="collapsed")
            else:
                selected_sheet = sheet_names[0]
                st.info(f"📄 Using sheet: **{selected_sheet}**")
                
        except Exception as e:
            st.error(f"❌ Error reading Excel file: {str(e)}")
            selected_sheet = None
            st.stop()

    # Sidebar for additional options (optional)
    with st.sidebar:
        # User info display
        if st.session_state.user_info:
            st.header("👤 User Info")
            st.markdown(f"**Name:** {st.session_state.user_info['username']}")
            st.markdown(f"**Organization:** {st.session_state.user_info['organization']}")
            st.markdown(f"**Phone:** {st.session_state.user_info['phone']}")
            
            if st.button("🚪 Logout"):
                st.session_state.logged_in = False
                st.session_state.user_info = {}
                st.rerun()
            
            st.divider()
        
        if uploaded_file is not None:
            st.header("📊 Quick Info")
            st.markdown(f"**File:** {uploaded_file.name}")
            if selected_sheet:
                st.markdown(f"**Sheet:** {selected_sheet}")
        else:
            st.header("ℹ️ Instructions")
            st.markdown("""
            **Steps to get started:**
            1. Upload your Excel file above
            2. Select sheet if multiple available
            3. Explore your data analysis options
            4. Generate visualizations and reports
            """)

    # Analysis Section
    if uploaded_file is not None and selected_sheet is not None:
        st.divider()
        try:
            # Load data
            df = pd.read_excel(uploaded_file, sheet_name=selected_sheet)
            
            # Display data preview
            st.header("📋 Data Preview")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Rows", df.shape[0])
            with col2:
                st.metric("Columns", df.shape[1])
            with col3:
                st.metric("Numeric Columns", len(df.select_dtypes(include=[np.number]).columns))
            
            st.dataframe(df.head(10), width='stretch')
            
            # Data type information
            with st.expander("📊 Column Information"):
                col_info = pd.DataFrame({
                    'Column': df.columns,
                    'Data Type': df.dtypes.astype(str),
                    'Non-Null Count': df.count(),
                    'Null Count': df.isnull().sum()
                })
                st.dataframe(col_info, width='stretch')
            
            # Get numeric columns for analysis
            numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
            
            if len(numeric_columns) == 0:
                st.error("No numeric columns found in the data. Please upload a file with numeric data for statistical analysis.")
                st.stop()
            
            # Analysis options
            st.header("🔬 Statistical Analysis Options")
            
            # Create tabs for different analyses
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📈 Descriptive Statistics", 
                "🧪 Inferential Statistics", 
                "📊 Visualizations",
                "🔗 Correlation Analysis",
                "📋 Summary Report"
            ])
            
            with tab1:
                st.subheader("📈 Descriptive Statistics")
                
                # Column selection for descriptive stats
                selected_desc_columns = st.multiselect(
                    "Select columns for descriptive statistics:",
                    numeric_columns,
                    default=numeric_columns[:5] if len(numeric_columns) >= 5 else numeric_columns
                )
                
                if selected_desc_columns:
                    desc_stats = calculate_descriptive_stats(df[selected_desc_columns])
                    st.dataframe(desc_stats, width='stretch')
                    
                    # Visualization of descriptive statistics
                    fig = create_statistical_summary_plot(desc_stats, selected_desc_columns)
                    st.plotly_chart(fig, width='stretch')
                    
            with tab2:
                st.subheader("🧪 Inferential Statistics")
                
                # T-test section
                st.write("**One-Sample T-Test**")
                col1, col2 = st.columns(2)
                with col1:
                    ttest_column = st.selectbox("Select column for t-test:", numeric_columns, key="ttest_col")
                with col2:
                    test_value = st.number_input("Test value:", value=0.0, key="test_val")
                
                if st.button("Perform One-Sample T-Test"):
                    if ttest_column:
                        ttest_results = perform_ttest(df[ttest_column].dropna(), test_value)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("T-Statistic", f"{ttest_results['t_statistic']:.4f}")
                        with col2:
                            st.metric("P-Value", f"{ttest_results['p_value']:.6f}")
                        with col3:
                            significance = "Significant" if ttest_results['p_value'] < 0.05 else "Not Significant"
                            st.metric("Result (α=0.05)", significance)
                
                st.divider()
                
                # Paired Sample T-test section
                st.write("**Paired Sample T-Test**")
                if len(numeric_columns) >= 2:
                    col1, col2 = st.columns(2)
                    with col1:
                        paired_col1 = st.selectbox("Select first sample:", numeric_columns, key="paired_col1")
                    with col2:
                        available_cols = [col for col in numeric_columns if col != paired_col1]
                        paired_col2 = st.selectbox("Select second sample:", available_cols, key="paired_col2") if available_cols else None
                    
                    if paired_col1 and paired_col2 and st.button("Perform Paired T-Test"):
                        paired_results = perform_paired_ttest(df[paired_col1], df[paired_col2])
                        
                        if 'error' in paired_results:
                            st.error(f"Error: {paired_results['error']}")
                        else:
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("T-Statistic", f"{paired_results['t_statistic']:.4f}")
                            with col2:
                                st.metric("P-Value", f"{paired_results['p_value']:.6f}")
                            with col3:
                                st.metric("Mean Difference", f"{paired_results['mean_difference']:.4f}")
                            with col4:
                                significance = "Significant" if paired_results['p_value'] < 0.05 else "Not Significant"
                                st.metric("Result (α=0.05)", significance)
                            
                            # Additional statistics
                            st.write("**Detailed Results:**")
                            detailed_results = pd.DataFrame({
                                'Statistic': ['Sample Size', 'Mean Sample 1', 'Mean Sample 2', 'Mean Difference', 'Std Difference', 'Degrees of Freedom'],
                                'Value': [
                                    paired_results['sample_size'],
                                    f"{paired_results['mean_sample1']:.4f}",
                                    f"{paired_results['mean_sample2']:.4f}",
                                    f"{paired_results['mean_difference']:.4f}",
                                    f"{paired_results['std_difference']:.4f}",
                                    paired_results['degrees_of_freedom']
                                ]
                            })
                            st.dataframe(detailed_results, width='content')
                else:
                    st.info("Need at least 2 numeric columns for paired sample t-test.")
                
                st.divider()
                
                # ANOVA section
                st.write("**Analysis of Variance (ANOVA)**")
                
                if len(categorical_columns) > 0:
                    col1, col2 = st.columns(2)
                    with col1:
                        anova_dependent = st.selectbox("Dependent variable (numeric):", numeric_columns, key="anova_dep")
                    with col2:
                        anova_factor = st.selectbox("Factor (categorical):", categorical_columns, key="anova_factor")
                    
                    if st.button("Perform One-Way ANOVA"):
                        if anova_dependent and anova_factor:
                            anova_results = perform_anova_oneway(df, anova_dependent, anova_factor)
                            
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("F-Statistic", f"{anova_results['f_statistic']:.4f}")
                            with col2:
                                st.metric("P-Value", f"{anova_results['p_value']:.6f}")
                            with col3:
                                significance = "Significant" if anova_results['p_value'] < 0.05 else "Not Significant"
                                st.metric("Result (α=0.05)", significance)
                    
                    # Two-way ANOVA
                    if len(categorical_columns) > 1:
                        st.write("**Two-Way ANOVA**")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            anova2_dependent = st.selectbox("Dependent variable:", numeric_columns, key="anova2_dep")
                        with col2:
                            anova2_factor1 = st.selectbox("Factor 1:", categorical_columns, key="anova2_f1")
                        with col3:
                            available_factors = [col for col in categorical_columns if col != anova2_factor1]
                            anova2_factor2 = st.selectbox("Factor 2:", available_factors, key="anova2_f2") if available_factors else None
                        
                        if anova2_factor2 and st.button("Perform Two-Way ANOVA"):
                            anova2_results = perform_anova_twoway(df, anova2_dependent, anova2_factor1, anova2_factor2)
                            st.dataframe(anova2_results, width='stretch')
                else:
                    st.info("No categorical columns found for ANOVA analysis.")
                
                st.divider()
                
                # Chi-square test
                st.write("**Chi-Square Test of Independence**")
                if len(categorical_columns) >= 2:
                    col1, col2 = st.columns(2)
                    with col1:
                        chi_var1 = st.selectbox("Variable 1:", categorical_columns, key="chi_var1")
                    with col2:
                        available_vars = [col for col in categorical_columns if col != chi_var1]
                        chi_var2 = st.selectbox("Variable 2:", available_vars, key="chi_var2") if available_vars else None
                    
                    if chi_var2 and st.button("Perform Chi-Square Test"):
                        chi_results = perform_chi_square_test(df, chi_var1, chi_var2)
                        
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Chi-Square", f"{chi_results['chi2']:.4f}")
                        with col2:
                            st.metric("P-Value", f"{chi_results['p_value']:.6f}")
                        with col3:
                            st.metric("Degrees of Freedom", chi_results['dof'])
                        with col4:
                            significance = "Significant" if chi_results['p_value'] < 0.05 else "Not Significant"
                            st.metric("Result (α=0.05)", significance)
                else:
                    st.info("Need at least 2 categorical columns for Chi-Square test.")
            
            with tab3:
                st.subheader("📊 Data Visualizations")
                
                # Visualization options
                viz_type = st.selectbox(
                    "Select visualization type:",
                    ["Histogram", "Box Plot", "Scatter Plot", "Distribution Plot"]
                )
                
                if viz_type == "Histogram":
                    hist_column = st.selectbox("Select column for histogram:", numeric_columns)
                    bins = st.slider("Number of bins:", 10, 100, 30)
                    
                    if hist_column:
                        fig = create_histogram(df, hist_column, bins)
                        st.plotly_chart(fig, width='stretch')
                
                elif viz_type == "Box Plot":
                    box_column = st.selectbox("Select column for box plot:", numeric_columns)
                    group_by = st.selectbox("Group by (optional):", ["None"] + categorical_columns)
                    
                    if box_column:
                        group_col = None if group_by == "None" else group_by
                        fig = create_box_plot(df, box_column, group_col)
                        st.plotly_chart(fig, width='stretch')
                
                elif viz_type == "Scatter Plot":
                    if len(numeric_columns) >= 2:
                        col1, col2 = st.columns(2)
                        with col1:
                            x_column = st.selectbox("X-axis:", numeric_columns)
                        with col2:
                            y_columns = [col for col in numeric_columns if col != x_column]
                            y_column = st.selectbox("Y-axis:", y_columns)
                        
                        color_by = st.selectbox("Color by (optional):", ["None"] + categorical_columns)
                        
                        if x_column and y_column:
                            color_col = None if color_by == "None" else color_by
                            fig = create_scatter_plot(df, x_column, y_column, color_col)
                            st.plotly_chart(fig, width='stretch')
                    else:
                        st.info("Need at least 2 numeric columns for scatter plot.")
                
                elif viz_type == "Distribution Plot":
                    dist_column = st.selectbox("Select column for distribution plot:", numeric_columns)
                    
                    if dist_column:
                        fig = create_distribution_plot(df, dist_column)
                        st.plotly_chart(fig, width='stretch')
            
            with tab4:
                st.subheader("🔗 Correlation Analysis")
                
                if len(numeric_columns) >= 2:
                    # Select columns for correlation
                    corr_columns = st.multiselect(
                        "Select columns for correlation analysis:",
                        numeric_columns,
                        default=numeric_columns[:min(10, len(numeric_columns))]
                    )
                    
                    if len(corr_columns) >= 2:
                        # Calculate correlation matrix
                        corr_matrix = calculate_correlation_matrix(df[corr_columns])
                        
                        # Display correlation matrix
                        st.write("**Correlation Matrix**")
                        st.dataframe(corr_matrix, width='stretch')
                        
                        # Correlation heatmap
                        fig = create_correlation_heatmap(corr_matrix)
                        st.plotly_chart(fig, width='stretch')
                        
                        # Strongest correlations
                        st.write("**Strongest Correlations**")
                        # Get upper triangle of correlation matrix
                        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
                        corr_pairs = []
                        
                        for i in range(len(corr_matrix.columns)):
                            for j in range(i+1, len(corr_matrix.columns)):
                                corr_pairs.append({
                                    'Variable 1': corr_matrix.columns[i],
                                    'Variable 2': corr_matrix.columns[j],
                                    'Correlation': corr_matrix.iloc[i, j]
                                })
                        
                        corr_df = pd.DataFrame(corr_pairs)
                        corr_df = corr_df.sort_values('Correlation', key=abs, ascending=False).reset_index(drop=True)
                        st.dataframe(corr_df.head(10), width='stretch')
                    else:
                        st.info("Select at least 2 columns for correlation analysis.")
                else:
                    st.info("Need at least 2 numeric columns for correlation analysis.")
            
            with tab5:
                st.subheader("📋 Analysis Summary Report")
                
                # Generate comprehensive summary
                st.write("**Dataset Overview**")
                overview_data = {
                    'Metric': ['Total Rows', 'Total Columns', 'Numeric Columns', 'Categorical Columns', 'Missing Values'],
                    'Value': [
                        df.shape[0],
                        df.shape[1],
                        len(numeric_columns),
                        len(categorical_columns),
                        df.isnull().sum().sum()
                    ]
                }
                overview_df = pd.DataFrame(overview_data)
                st.dataframe(overview_df, width='stretch')
                
                # Summary statistics for all numeric columns
                if numeric_columns:
                    st.write("**Complete Descriptive Statistics**")
                    full_desc_stats = calculate_descriptive_stats(df[numeric_columns])
                    st.dataframe(full_desc_stats, width='stretch')
                    
                    # Download button for summary
                    csv_buffer = io.StringIO()
                    full_desc_stats.to_csv(csv_buffer)
                    csv_data = csv_buffer.getvalue()
                    
                    st.download_button(
                        label="📥 Download Summary Statistics (CSV)",
                        data=csv_data,
                        file_name="restat_ai_summary.csv",
                        mime="text/csv"
                    )
        
        except Exception as e:
            st.error(f"Error processing the Excel file: {str(e)}")
            st.info("Please ensure your Excel file contains valid data and try again.")

    else:
        st.divider()
        
        # Features overview when no file is uploaded
        st.markdown("## ✨ What You Can Do With Restat.AI")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 📊 **Descriptive Statistics**
            - Mean, Median, Mode
            - Standard Deviation, Variance, Range
            - Quartiles and IQR
            - Skewness and Kurtosis
            
            ### 🧪 **Inferential Statistics**
            - One-sample T-tests
            - **Paired Sample T-tests**
            - One-way & Two-way ANOVA
            - P-value calculations
            """)
        
        with col2:
            st.markdown("""
            ### 📈 **Advanced Analysis**
            - Chi-square tests
            - Correlation analysis
            - Interactive visualizations
            
            ### 📊 **Visual Analytics**
            - Histograms & Box plots
            - Scatter plots & Distribution plots
            - Correlation heatmaps
            - Statistical summary charts
            """)
        
        st.markdown("### 📋 **Export & Reports**")
        st.markdown("- Downloadable CSV summary statistics")
        st.markdown("- Interactive charts and visualizations")
        st.markdown("- Comprehensive analysis reports")
        
        st.divider()
        
        st.markdown("### 📁 **Supported Formats**")
        st.markdown("- Excel files (.xlsx, .xls)")
        st.markdown("- Multiple sheet support")
        st.markdown("- Automatic data type detection")

# Main application logic
if st.session_state.logged_in:
    show_main_app()
else:
    show_login()