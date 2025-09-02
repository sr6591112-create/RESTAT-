import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import mode
import warnings
warnings.filterwarnings('ignore')

def calculate_descriptive_stats(df):
    """
    Calculate comprehensive descriptive statistics for numeric columns.
    
    Parameters:
    df (pd.DataFrame): Input dataframe with numeric columns
    
    Returns:
    pd.DataFrame: Descriptive statistics including mean, median, mode, std, variance, range
    """
    stats_dict = {}
    
    for column in df.columns:
        data = df[column].dropna()
        
        if len(data) == 0:
            stats_dict[column] = {
                'Count': 0,
                'Mean': np.nan,
                'Median': np.nan,
                'Mode': np.nan,
                'Standard Deviation': np.nan,
                'Variance': np.nan,
                'Range': np.nan,
                'Minimum': np.nan,
                'Maximum': np.nan,
                'Q1 (25%)': np.nan,
                'Q3 (75%)': np.nan,
                'IQR': np.nan,
                'Skewness': np.nan,
                'Kurtosis': np.nan
            }
        else:
            # Calculate mode using scipy.stats.mode
            try:
                mode_result = mode(data)
                mode_value = mode_result.mode[0] if len(mode_result.mode) > 0 else np.nan
            except:
                mode_value = np.nan
            
            # Calculate quartiles
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            
            stats_dict[column] = {
                'Count': len(data),
                'Mean': data.mean(),
                'Median': data.median(),
                'Mode': mode_value,
                'Standard Deviation': data.std(),
                'Variance': data.var(),
                'Range': data.max() - data.min(),
                'Minimum': data.min(),
                'Maximum': data.max(),
                'Q1 (25%)': q1,
                'Q3 (75%)': q3,
                'IQR': q3 - q1,
                'Skewness': data.skew(),
                'Kurtosis': data.kurtosis()
            }
    
    return pd.DataFrame(stats_dict).round(4)

def perform_ttest(data, test_value=0.0):
    """
    Perform one-sample t-test.
    
    Parameters:
    data (pd.Series): Numeric data for testing
    test_value (float): Value to test against
    
    Returns:
    dict: T-test results including t-statistic and p-value
    """
    try:
        clean_data = data.dropna()
        if len(clean_data) < 2:
            return {
                't_statistic': np.nan,
                'p_value': np.nan,
                'error': 'Insufficient data for t-test'
            }
        
        t_stat, p_value = stats.ttest_1samp(clean_data, test_value)
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'degrees_of_freedom': len(clean_data) - 1,
            'test_value': test_value,
            'sample_mean': clean_data.mean(),
            'sample_size': len(clean_data)
        }
    except Exception as e:
        return {
            't_statistic': np.nan,
            'p_value': np.nan,
            'error': str(e)
        }

def perform_anova_oneway(df, dependent_var, factor_var):
    """
    Perform one-way ANOVA.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    dependent_var (str): Name of dependent variable (numeric)
    factor_var (str): Name of factor variable (categorical)
    
    Returns:
    dict: ANOVA results including F-statistic and p-value
    """
    try:
        # Clean data - remove rows with missing values
        clean_df = df[[dependent_var, factor_var]].dropna()
        
        if len(clean_df) < 3:
            return {
                'f_statistic': np.nan,
                'p_value': np.nan,
                'error': 'Insufficient data for ANOVA'
            }
        
        # Group data by factor levels
        groups = []
        factor_levels = clean_df[factor_var].unique()
        
        if len(factor_levels) < 2:
            return {
                'f_statistic': np.nan,
                'p_value': np.nan,
                'error': 'Need at least 2 factor levels for ANOVA'
            }
        
        for level in factor_levels:
            group_data = clean_df[clean_df[factor_var] == level][dependent_var]
            if len(group_data) > 0:
                groups.append(group_data)
        
        # Perform ANOVA
        f_stat, p_value = stats.f_oneway(*groups)
        
        return {
            'f_statistic': f_stat,
            'p_value': p_value,
            'factor_levels': len(factor_levels),
            'total_observations': len(clean_df),
            'degrees_of_freedom_between': len(factor_levels) - 1,
            'degrees_of_freedom_within': len(clean_df) - len(factor_levels)
        }
    except Exception as e:
        return {
            'f_statistic': np.nan,
            'p_value': np.nan,
            'error': str(e)
        }

def perform_anova_twoway(df, dependent_var, factor1, factor2):
    """
    Perform two-way ANOVA using statsmodels.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    dependent_var (str): Name of dependent variable (numeric)
    factor1 (str): Name of first factor variable
    factor2 (str): Name of second factor variable
    
    Returns:
    pd.DataFrame: ANOVA table with results
    """
    try:
        import statsmodels.api as sm
        from statsmodels.formula.api import ols
        
        # Clean data
        clean_df = df[[dependent_var, factor1, factor2]].dropna()
        
        if len(clean_df) < 4:
            return pd.DataFrame({'Error': ['Insufficient data for two-way ANOVA']})
        
        # Create formula for ANOVA
        formula = f'{dependent_var} ~ C({factor1}) + C({factor2}) + C({factor1}):C({factor2})'
        
        # Fit model
        model = ols(formula, data=clean_df).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        
        return anova_table.round(6)
    
    except ImportError:
        # Fallback to simplified two-way ANOVA if statsmodels not available
        try:
            # This is a simplified version - full two-way ANOVA requires statsmodels
            clean_df = df[[dependent_var, factor1, factor2]].dropna()
            
            # Calculate group means for main effects
            factor1_groups = []
            for level in clean_df[factor1].unique():
                group_data = clean_df[clean_df[factor1] == level][dependent_var]
                factor1_groups.append(group_data)
            
            factor2_groups = []
            for level in clean_df[factor2].unique():
                group_data = clean_df[clean_df[factor2] == level][dependent_var]
                factor2_groups.append(group_data)
            
            f1_stat, f1_pval = stats.f_oneway(*factor1_groups)
            f2_stat, f2_pval = stats.f_oneway(*factor2_groups)
            
            results = pd.DataFrame({
                'Factor': [factor1, factor2],
                'F-Statistic': [f1_stat, f2_stat],
                'P-Value': [f1_pval, f2_pval],
                'Note': ['Simplified analysis - install statsmodels for full two-way ANOVA'] * 2
            })
            
            return results
        
        except Exception as e:
            return pd.DataFrame({'Error': [str(e)]})
    
    except Exception as e:
        return pd.DataFrame({'Error': [str(e)]})

def perform_chi_square_test(df, var1, var2):
    """
    Perform chi-square test of independence.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    var1 (str): Name of first categorical variable
    var2 (str): Name of second categorical variable
    
    Returns:
    dict: Chi-square test results
    """
    try:
        # Clean data
        clean_df = df[[var1, var2]].dropna()
        
        if len(clean_df) < 2:
            return {
                'chi2': np.nan,
                'p_value': np.nan,
                'dof': np.nan,
                'expected': None,
                'error': 'Insufficient data for chi-square test'
            }
        
        # Create contingency table
        contingency_table = pd.crosstab(clean_df[var1], clean_df[var2])
        
        # Perform chi-square test
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
        
        return {
            'chi2': chi2,
            'p_value': p_value,
            'dof': dof,
            'expected': expected,
            'contingency_table': contingency_table,
            'sample_size': len(clean_df)
        }
    except Exception as e:
        return {
            'chi2': np.nan,
            'p_value': np.nan,
            'dof': np.nan,
            'expected': None,
            'error': str(e)
        }

def calculate_correlation_matrix(df):
    """
    Calculate correlation matrix for numeric columns.
    
    Parameters:
    df (pd.DataFrame): Input dataframe with numeric columns
    
    Returns:
    pd.DataFrame: Correlation matrix
    """
    try:
        # Calculate Pearson correlation matrix
        corr_matrix = df.corr(method='pearson')
        return corr_matrix.round(4)
    except Exception as e:
        print(f"Error calculating correlation matrix: {str(e)}")
        return pd.DataFrame()

def perform_paired_ttest(data1, data2):
    """
    Perform paired sample t-test.
    
    Parameters:
    data1 (pd.Series): First sample data
    data2 (pd.Series): Second sample data
    
    Returns:
    dict: Paired t-test results including t-statistic and p-value
    """
    try:
        # Ensure both series have same length and remove missing values
        df_temp = pd.DataFrame({'data1': data1, 'data2': data2}).dropna()
        
        if len(df_temp) < 2:
            return {
                't_statistic': np.nan,
                'p_value': np.nan,
                'error': 'Insufficient paired data for t-test (need at least 2 complete pairs)'
            }
        
        clean_data1 = df_temp['data1']
        clean_data2 = df_temp['data2']
        
        # Perform paired t-test
        t_stat, p_value = stats.ttest_rel(clean_data1, clean_data2)
        
        # Calculate difference statistics
        differences = clean_data1 - clean_data2
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'degrees_of_freedom': len(clean_data1) - 1,
            'mean_difference': differences.mean(),
            'std_difference': differences.std(),
            'sample_size': len(clean_data1),
            'mean_sample1': clean_data1.mean(),
            'mean_sample2': clean_data2.mean()
        }
    except Exception as e:
        return {
            't_statistic': np.nan,
            'p_value': np.nan,
            'error': str(e)
        }

def calculate_regression_analysis(df, x_var, y_var):
    """
    Perform simple linear regression analysis.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    x_var (str): Independent variable name
    y_var (str): Dependent variable name
    
    Returns:
    dict: Regression results
    """
    try:
        # Clean data
        clean_df = df[[x_var, y_var]].dropna()
        
        if len(clean_df) < 3:
            return {
                'slope': np.nan,
                'intercept': np.nan,
                'r_value': np.nan,
                'p_value': np.nan,
                'std_err': np.nan,
                'error': 'Insufficient data for regression'
            }
        
        # Perform linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(
            clean_df[x_var], clean_df[y_var]
        )
        
        return {
            'slope': slope,
            'intercept': intercept,
            'r_value': r_value,
            'r_squared': r_value**2,
            'p_value': p_value,
            'std_err': std_err,
            'sample_size': len(clean_df)
        }
    except Exception as e:
        return {
            'slope': np.nan,
            'intercept': np.nan,
            'r_value': np.nan,
            'p_value': np.nan,
            'std_err': np.nan,
            'error': str(e)
        }
