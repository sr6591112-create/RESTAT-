import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import seaborn as sns

def create_histogram(df, column, bins=30):
    """
    Create an interactive histogram using Plotly.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    column (str): Column name for histogram
    bins (int): Number of bins
    
    Returns:
    plotly.graph_objects.Figure: Interactive histogram
    """
    try:
        clean_data = df[column].dropna()
        
        fig = px.histogram(
            x=clean_data,
            nbins=bins,
            title=f'Histogram of {column}',
            labels={'x': column, 'y': 'Frequency'},
            marginal='box'  # Add box plot on top
        )
        
        fig.update_layout(
            showlegend=False,
            height=500,
            hovermode='x unified'
        )
        
        return fig
    except Exception as e:
        # Return empty figure with error message
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating histogram: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig

def create_box_plot(df, column, group_by=None):
    """
    Create an interactive box plot using Plotly.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    column (str): Column name for box plot
    group_by (str): Optional grouping variable
    
    Returns:
    plotly.graph_objects.Figure: Interactive box plot
    """
    try:
        if group_by:
            clean_df = df[[column, group_by]].dropna()
            fig = px.box(
                clean_df,
                x=group_by,
                y=column,
                title=f'Box Plot of {column} by {group_by}',
                points='outliers'  # Show outliers
            )
        else:
            clean_data = df[column].dropna()
            fig = px.box(
                y=clean_data,
                title=f'Box Plot of {column}',
                points='outliers'
            )
            fig.update_xaxes(showticklabels=False)
        
        fig.update_layout(
            height=500,
            showlegend=False
        )
        
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating box plot: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig

def create_scatter_plot(df, x_column, y_column, color_by=None):
    """
    Create an interactive scatter plot using Plotly.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    x_column (str): X-axis column name
    y_column (str): Y-axis column name
    color_by (str): Optional column for color coding
    
    Returns:
    plotly.graph_objects.Figure: Interactive scatter plot
    """
    try:
        if color_by:
            clean_df = df[[x_column, y_column, color_by]].dropna()
            fig = px.scatter(
                clean_df,
                x=x_column,
                y=y_column,
                color=color_by,
                title=f'Scatter Plot: {y_column} vs {x_column}',
                trendline="ols"  # Add trend line
            )
        else:
            clean_df = df[[x_column, y_column]].dropna()
            fig = px.scatter(
                clean_df,
                x=x_column,
                y=y_column,
                title=f'Scatter Plot: {y_column} vs {x_column}',
                trendline="ols"
            )
        
        # Calculate and display correlation
        correlation = clean_df[x_column].corr(clean_df[y_column])
        
        fig.add_annotation(
            text=f"Correlation: {correlation:.4f}",
            xref="paper", yref="paper",
            x=0.02, y=0.98,
            showarrow=False,
            bgcolor="white",
            bordercolor="black",
            borderwidth=1
        )
        
        fig.update_layout(height=500)
        
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating scatter plot: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig

def create_correlation_heatmap(corr_matrix):
    """
    Create a correlation heatmap using Plotly.
    
    Parameters:
    corr_matrix (pd.DataFrame): Correlation matrix
    
    Returns:
    plotly.graph_objects.Figure: Correlation heatmap
    """
    try:
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            aspect="auto",
            title="Correlation Heatmap",
            color_continuous_scale='RdBu_r',
            zmin=-1,
            zmax=1
        )
        
        fig.update_layout(
            height=600,
            width=800
        )
        
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating heatmap: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig

def create_distribution_plot(df, column):
    """
    Create a distribution plot with histogram and KDE.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    column (str): Column name for distribution plot
    
    Returns:
    plotly.graph_objects.Figure: Distribution plot
    """
    try:
        clean_data = df[column].dropna()
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Histogram with Normal Curve', 'Box Plot'),
            vertical_spacing=0.12,
            row_heights=[0.7, 0.3]
        )
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=clean_data,
                name='Data',
                opacity=0.7,
                nbinsx=30
            ),
            row=1, col=1
        )
        
        # Normal distribution overlay
        mu = clean_data.mean()
        sigma = clean_data.std()
        x_norm = np.linspace(clean_data.min(), clean_data.max(), 100)
        y_norm = ((1 / (sigma * np.sqrt(2 * np.pi))) * 
                  np.exp(-0.5 * ((x_norm - mu) / sigma) ** 2)) * len(clean_data) * (clean_data.max() - clean_data.min()) / 30
        
        fig.add_trace(
            go.Scatter(
                x=x_norm,
                y=y_norm,
                mode='lines',
                name='Normal Distribution',
                line=dict(color='red', width=2)
            ),
            row=1, col=1
        )
        
        # Box plot
        fig.add_trace(
            go.Box(
                x=clean_data,
                name='',
                showlegend=False
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            title=f'Distribution Analysis of {column}',
            height=700,
            showlegend=True
        )
        
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating distribution plot: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig

def create_statistical_summary_plot(stats_df, columns):
    """
    Create a summary visualization of descriptive statistics.
    
    Parameters:
    stats_df (pd.DataFrame): Descriptive statistics dataframe
    columns (list): List of column names
    
    Returns:
    plotly.graph_objects.Figure: Statistical summary plot
    """
    try:
        # Create subplots for different statistics
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Mean vs Median', 'Standard Deviation', 'Range (Max - Min)', 'Skewness'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Mean vs Median
        fig.add_trace(
            go.Bar(x=columns, y=stats_df.loc['Mean', columns], name='Mean', marker_color='blue'),
            row=1, col=1
        )
        fig.add_trace(
            go.Bar(x=columns, y=stats_df.loc['Median', columns], name='Median', marker_color='red', opacity=0.7),
            row=1, col=1
        )
        
        # Standard Deviation
        fig.add_trace(
            go.Bar(x=columns, y=stats_df.loc['Standard Deviation', columns], 
                   name='Std Dev', marker_color='green', showlegend=False),
            row=1, col=2
        )
        
        # Range
        fig.add_trace(
            go.Bar(x=columns, y=stats_df.loc['Range', columns], 
                   name='Range', marker_color='orange', showlegend=False),
            row=2, col=1
        )
        
        # Skewness
        fig.add_trace(
            go.Bar(x=columns, y=stats_df.loc['Skewness', columns], 
                   name='Skewness', marker_color='purple', showlegend=False),
            row=2, col=2
        )
        
        fig.update_layout(
            title='Statistical Summary Overview',
            height=700,
            showlegend=True
        )
        
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating summary plot: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig

def create_violin_plot(df, column, group_by=None):
    """
    Create a violin plot for distribution analysis.
    
    Parameters:
    df (pd.DataFrame): Input dataframe
    column (str): Column name for violin plot
    group_by (str): Optional grouping variable
    
    Returns:
    plotly.graph_objects.Figure: Violin plot
    """
    try:
        if group_by:
            clean_df = df[[column, group_by]].dropna()
            fig = px.violin(
                clean_df,
                x=group_by,
                y=column,
                title=f'Violin Plot of {column} by {group_by}',
                box=True,
                points='outliers'
            )
        else:
            clean_data = df[column].dropna()
            fig = go.Figure()
            fig.add_trace(go.Violin(
                y=clean_data,
                name=column,
                box_visible=True,
                line_color='blue',
                points='outliers'
            ))
            fig.update_layout(title=f'Violin Plot of {column}')
        
        fig.update_layout(height=500)
        
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating violin plot: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )
        return fig
