"""
Visualization components for TariffSense Pro.

This module provides Plotly-based visualization functions for the dashboard.
"""

from typing import Optional, Dict, Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .logging_config import get_logger
from .config import REGION_COORDS

logger = get_logger(__name__)


# Color schemes for consistent visualization
IMPACT_COLORS = {
    'CRITICAL': '#dc3545',  # Red
    'HIGH': '#fd7e14',      # Orange
    'MEDIUM': '#ffc107',    # Yellow
    'LOW': '#28a745'        # Green
}

SENTIMENT_COLORSCALE = 'RdYlBu'


def create_business_world_map(df: pd.DataFrame) -> go.Figure:
    """
    Create business-focused world map with regional risk visualization.

    Args:
        df: DataFrame with analysis results

    Returns:
        Plotly figure object
    """
    if df.empty:
        logger.warning("Empty dataframe for world map")
        fig = go.Figure()
        fig.update_layout(title="No data available for map visualization")
        return fig

    try:
        # Group by region with business metrics
        region_data = df.groupby('region').agg({
            'sentiment_score': 'mean',
            'urgency_score': 'mean',
            'business_impact': lambda x: x.value_counts().index[0],
            'title': 'count'
        }).round(3)

        region_data.columns = ['avg_sentiment', 'avg_urgency', 'primary_impact', 'article_count']
        region_data = region_data.reset_index()

        # Add coordinates
        region_data['lat'] = region_data['region'].map(
            lambda x: REGION_COORDS.get(x, REGION_COORDS['Global'])['lat']
        )
        region_data['lon'] = region_data['region'].map(
            lambda x: REGION_COORDS.get(x, REGION_COORDS['Global'])['lon']
        )

        # Create map
        fig = px.scatter_geo(
            region_data,
            lat='lat',
            lon='lon',
            size='article_count',
            color='avg_sentiment',
            hover_name='region',
            hover_data={
                'article_count': True,
                'avg_sentiment': ':.3f',
                'avg_urgency': ':.2f',
                'primary_impact': True,
                'lat': False,
                'lon': False
            },
            color_continuous_scale=SENTIMENT_COLORSCALE,
            size_max=60,
            title="Global Business Risk Assessment"
        )

        fig.update_layout(
            geo=dict(
                showland=True,
                landcolor='lightgray',
                showocean=True,
                oceancolor='lightblue',
                showcountries=True,
                countrycolor='white'
            ),
            height=500,
            margin=dict(l=0, r=0, t=40, b=0)
        )

        logger.info(f"World map created with {len(region_data)} regions")
        return fig

    except Exception as e:
        logger.error(f"Error creating world map: {str(e)}")
        fig = go.Figure()
        fig.update_layout(title=f"Error creating visualization: {str(e)}")
        return fig


def create_sector_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Create sector impact heatmap.

    Args:
        df: DataFrame with analysis results

    Returns:
        Plotly figure object
    """
    if df.empty:
        logger.warning("Empty dataframe for sector heatmap")
        return px.imshow([[0]], title="No data available")

    try:
        sector_impact = df.groupby(['sector', 'business_impact']).size().unstack(fill_value=0)

        # Ensure all impact levels are present
        for impact in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']:
            if impact not in sector_impact.columns:
                sector_impact[impact] = 0

        # Reorder columns
        sector_impact = sector_impact[['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']]

        fig = px.imshow(
            sector_impact.values,
            x=sector_impact.columns,
            y=sector_impact.index,
            color_continuous_scale='Reds',
            title="Sector Risk Assessment Matrix",
            labels={'x': 'Business Impact', 'y': 'Market Sector', 'color': 'Article Count'}
        )

        fig.update_layout(height=400)
        logger.info("Sector heatmap created")
        return fig

    except Exception as e:
        logger.error(f"Error creating sector heatmap: {str(e)}")
        return px.imshow([[0]], title=f"Error: {str(e)}")


def create_sector_sentiment_bar(df: pd.DataFrame) -> go.Figure:
    """
    Create sector sentiment rankings bar chart.

    Args:
        df: DataFrame with analysis results

    Returns:
        Plotly figure object
    """
    if df.empty:
        logger.warning("Empty dataframe for sector sentiment")
        return px.bar(title="No data available")

    try:
        sector_sentiment = df.groupby('sector')['sentiment_score'].mean().sort_values()

        fig = px.bar(
            x=sector_sentiment.values,
            y=sector_sentiment.index,
            orientation='h',
            title="Sector Sentiment Rankings",
            color=sector_sentiment.values,
            color_continuous_scale=SENTIMENT_COLORSCALE,
            labels={'x': 'Average Sentiment', 'y': 'Sector', 'color': 'Sentiment'}
        )

        fig.add_vline(x=0, line_dash="dash", line_color="black", opacity=0.5)
        fig.update_layout(height=400, showlegend=False)

        logger.info("Sector sentiment bar chart created")
        return fig

    except Exception as e:
        logger.error(f"Error creating sector sentiment chart: {str(e)}")
        return px.bar(title=f"Error: {str(e)}")


def create_region_pie_chart(df: pd.DataFrame) -> go.Figure:
    """
    Create regional risk distribution pie chart.

    Args:
        df: DataFrame with analysis results

    Returns:
        Plotly figure object
    """
    if df.empty:
        logger.warning("Empty dataframe for region pie chart")
        return px.pie(title="No data available")

    try:
        region_counts = df['region'].value_counts()

        fig = px.pie(
            values=region_counts.values,
            names=region_counts.index,
            title="Geographic Risk Distribution",
            hole=0.3
        )

        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)

        logger.info("Region pie chart created")
        return fig

    except Exception as e:
        logger.error(f"Error creating region pie chart: {str(e)}")
        return px.pie(title=f"Error: {str(e)}")


def create_risk_sentiment_scatter(df: pd.DataFrame) -> go.Figure:
    """
    Create regional risk-sentiment scatter plot.

    Args:
        df: DataFrame with analysis results

    Returns:
        Plotly figure object
    """
    if df.empty:
        logger.warning("Empty dataframe for scatter plot")
        return px.scatter(title="No data available")

    try:
        region_data = df.groupby('region').agg({
            'sentiment_score': 'mean',
            'urgency_score': 'mean'
        }).reset_index()

        fig = px.scatter(
            region_data,
            x='sentiment_score',
            y='urgency_score',
            text='region',
            title="Regional Risk-Sentiment Matrix",
            labels={
                'sentiment_score': 'Sentiment Score',
                'urgency_score': 'Urgency Score'
            },
            color='urgency_score',
            color_continuous_scale='YlOrRd'
        )

        fig.add_hline(
            y=0.5,
            line_dash="dash",
            line_color="gray",
            annotation_text="High Urgency Threshold"
        )
        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="gray",
            annotation_text="Neutral"
        )

        fig.update_traces(textposition='top center')
        fig.update_layout(height=400)

        logger.info("Risk-sentiment scatter plot created")
        return fig

    except Exception as e:
        logger.error(f"Error creating scatter plot: {str(e)}")
        return px.scatter(title=f"Error: {str(e)}")


def create_sentiment_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Create sentiment distribution histogram.

    Args:
        df: DataFrame with analysis results

    Returns:
        Plotly figure object
    """
    if df.empty:
        logger.warning("Empty dataframe for sentiment distribution")
        return px.histogram(title="No data available")

    try:
        fig = px.histogram(
            df,
            x='sentiment_score',
            nbins=30,
            title="Sentiment Score Distribution",
            labels={'sentiment_score': 'Sentiment Score', 'count': 'Article Count'},
            color_discrete_sequence=['#3498db']
        )

        fig.add_vline(
            x=df['sentiment_score'].mean(),
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {df['sentiment_score'].mean():.3f}"
        )

        fig.update_layout(height=300)
        logger.info("Sentiment distribution created")
        return fig

    except Exception as e:
        logger.error(f"Error creating sentiment distribution: {str(e)}")
        return px.histogram(title=f"Error: {str(e)}")


def create_impact_breakdown(df: pd.DataFrame) -> go.Figure:
    """
    Create business impact breakdown chart.

    Args:
        df: DataFrame with analysis results

    Returns:
        Plotly figure object
    """
    if df.empty:
        logger.warning("Empty dataframe for impact breakdown")
        return px.bar(title="No data available")

    try:
        impact_counts = df['business_impact'].value_counts()

        # Ensure correct order
        ordered_impacts = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
        impact_data = {imp: impact_counts.get(imp, 0) for imp in ordered_impacts}

        fig = go.Figure(data=[
            go.Bar(
                x=list(impact_data.keys()),
                y=list(impact_data.values()),
                marker_color=[IMPACT_COLORS[imp] for imp in ordered_impacts]
            )
        ])

        fig.update_layout(
            title="Business Impact Distribution",
            xaxis_title="Impact Level",
            yaxis_title="Article Count",
            height=300
        )

        logger.info("Impact breakdown chart created")
        return fig

    except Exception as e:
        logger.error(f"Error creating impact breakdown: {str(e)}")
        return px.bar(title=f"Error: {str(e)}")
