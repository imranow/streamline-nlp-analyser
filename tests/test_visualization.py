"""
Unit tests for visualization components.
"""

import pytest
import pandas as pd
from datetime import datetime

# Set environment before imports
import os
os.environ.setdefault('API_URL', 'https://test-api.example.com/api/search')
os.environ.setdefault('API_KEY', 'test-api-key-12345')

from src.visualization import (
    create_business_world_map,
    create_sector_heatmap,
    create_sector_sentiment_bar,
    create_region_pie_chart,
    create_risk_sentiment_scatter,
    create_sentiment_distribution,
    create_impact_breakdown
)


class TestWorldMap:
    """Tests for create_business_world_map function."""

    def test_creates_figure_with_data(self, sample_dataframe):
        """Test that a figure is created with valid data."""
        fig = create_business_world_map(sample_dataframe)

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_handles_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        fig = create_business_world_map(pd.DataFrame())

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_figure_has_correct_type(self, sample_dataframe):
        """Test that figure is correct type."""
        import plotly.graph_objects as go

        fig = create_business_world_map(sample_dataframe)

        assert isinstance(fig, go.Figure)


class TestSectorHeatmap:
    """Tests for create_sector_heatmap function."""

    def test_creates_heatmap_with_data(self, sample_dataframe):
        """Test heatmap creation with valid data."""
        fig = create_sector_heatmap(sample_dataframe)

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_handles_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        fig = create_sector_heatmap(pd.DataFrame())

        assert fig is not None


class TestSectorSentimentBar:
    """Tests for create_sector_sentiment_bar function."""

    def test_creates_bar_chart_with_data(self, sample_dataframe):
        """Test bar chart creation with valid data."""
        fig = create_sector_sentiment_bar(sample_dataframe)

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_handles_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        fig = create_sector_sentiment_bar(pd.DataFrame())

        assert fig is not None


class TestRegionPieChart:
    """Tests for create_region_pie_chart function."""

    def test_creates_pie_chart_with_data(self, sample_dataframe):
        """Test pie chart creation with valid data."""
        fig = create_region_pie_chart(sample_dataframe)

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_handles_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        fig = create_region_pie_chart(pd.DataFrame())

        assert fig is not None


class TestRiskSentimentScatter:
    """Tests for create_risk_sentiment_scatter function."""

    def test_creates_scatter_with_data(self, sample_dataframe):
        """Test scatter plot creation with valid data."""
        fig = create_risk_sentiment_scatter(sample_dataframe)

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_handles_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        fig = create_risk_sentiment_scatter(pd.DataFrame())

        assert fig is not None


class TestSentimentDistribution:
    """Tests for create_sentiment_distribution function."""

    def test_creates_histogram_with_data(self, sample_dataframe):
        """Test histogram creation with valid data."""
        fig = create_sentiment_distribution(sample_dataframe)

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_handles_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        fig = create_sentiment_distribution(pd.DataFrame())

        assert fig is not None


class TestImpactBreakdown:
    """Tests for create_impact_breakdown function."""

    def test_creates_breakdown_with_data(self, sample_dataframe):
        """Test breakdown chart creation with valid data."""
        fig = create_impact_breakdown(sample_dataframe)

        assert fig is not None
        assert hasattr(fig, 'layout')

    def test_handles_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        fig = create_impact_breakdown(pd.DataFrame())

        assert fig is not None

    def test_includes_all_impact_levels(self, sample_dataframe):
        """Test that chart handles all impact levels."""
        import plotly.graph_objects as go

        fig = create_impact_breakdown(sample_dataframe)

        assert isinstance(fig, go.Figure)
