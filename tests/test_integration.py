"""
Integration tests for TariffSense Pro.

These tests verify that components work together correctly.
"""

import pytest
from unittest.mock import MagicMock, patch, Mock
import pandas as pd

# Set environment before imports
import os
os.environ.setdefault('API_URL', 'https://test-api.example.com/api/search')
os.environ.setdefault('API_KEY', 'test-api-key-12345')


class TestAnalysisPipeline:
    """Integration tests for the analysis pipeline."""

    def test_full_analysis_pipeline(self, mock_settings, sample_api_response):
        """Test complete analysis from API response to summary."""
        from src.analyzer import (
            BusinessIntelligenceAnalyzer,
            generate_business_summary,
            calculate_revenue_impact
        )

        with patch('src.analyzer.get_settings', return_value=mock_settings):
            with patch('src.analyzer.setup_nltk') as mock_setup:
                # Setup mock sentiment analyzer
                mock_sia = MagicMock()
                mock_sia.polarity_scores.side_effect = [
                    {'compound': -0.5, 'pos': 0.1, 'neg': 0.6, 'neu': 0.3},
                    {'compound': 0.4, 'pos': 0.5, 'neg': 0.1, 'neu': 0.4},
                    {'compound': -0.3, 'pos': 0.2, 'neg': 0.4, 'neu': 0.4},
                    {'compound': -0.2, 'pos': 0.2, 'neg': 0.3, 'neu': 0.5},
                    {'compound': 0.1, 'pos': 0.3, 'neg': 0.2, 'neu': 0.5},
                ]
                mock_setup.return_value = mock_sia

                # Run analysis
                analyzer = BusinessIntelligenceAnalyzer(mock_settings)
                df = analyzer.analyze_articles(sample_api_response)

                # Verify DataFrame structure
                assert isinstance(df, pd.DataFrame)
                assert len(df) == len(sample_api_response['results'])
                assert 'sentiment_score' in df.columns
                assert 'sector' in df.columns
                assert 'region' in df.columns
                assert 'business_impact' in df.columns
                assert 'investment_signal' in df.columns

                # Generate summary
                summary = generate_business_summary(df)
                assert 'risk_level' in summary
                assert 'total_articles' in summary
                assert summary['total_articles'] == len(df)

                # Calculate revenue impact
                impact = calculate_revenue_impact(df, 1_000_000)
                assert 'risk_percentage' in impact
                assert 'potential_loss' in impact

    def test_api_to_visualization_pipeline(self, mock_settings, sample_api_response):
        """Test from API response to visualization."""
        from src.analyzer import BusinessIntelligenceAnalyzer
        from src.visualization import (
            create_business_world_map,
            create_sector_heatmap,
            create_region_pie_chart
        )
        import plotly.graph_objects as go

        with patch('src.analyzer.get_settings', return_value=mock_settings):
            with patch('src.analyzer.setup_nltk') as mock_setup:
                mock_sia = MagicMock()
                mock_sia.polarity_scores.return_value = {
                    'compound': 0.0, 'pos': 0.33, 'neg': 0.33, 'neu': 0.34
                }
                mock_setup.return_value = mock_sia

                # Analyze articles
                analyzer = BusinessIntelligenceAnalyzer(mock_settings)
                df = analyzer.analyze_articles(sample_api_response)

                # Create visualizations
                world_map = create_business_world_map(df)
                heatmap = create_sector_heatmap(df)
                pie_chart = create_region_pie_chart(df)

                # Verify visualizations are created
                assert isinstance(world_map, go.Figure)
                assert isinstance(heatmap, go.Figure)
                assert isinstance(pie_chart, go.Figure)


class TestAPIClientIntegration:
    """Integration tests for API client with analyzer."""

    @patch('src.api_client.requests.Session.request')
    def test_api_client_to_analyzer_flow(
        self, mock_request, mock_settings, sample_api_response
    ):
        """Test data flow from API client to analyzer."""
        from src.api_client import NewsAPIClient
        from src.analyzer import BusinessIntelligenceAnalyzer

        # Mock API response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = sample_api_response
        mock_request.return_value = mock_response

        # Create client and fetch data
        client = NewsAPIClient(
            base_url='https://test-api.example.com',
            api_key='test-key'
        )
        response = client.search("test query")

        # Verify response matches expected format
        assert 'results' in response
        assert len(response['results']) == len(sample_api_response['results'])

        # Analyze the response
        with patch('src.analyzer.get_settings', return_value=mock_settings):
            with patch('src.analyzer.setup_nltk') as mock_setup:
                mock_sia = MagicMock()
                mock_sia.polarity_scores.return_value = {
                    'compound': 0.0, 'pos': 0.33, 'neg': 0.33, 'neu': 0.34
                }
                mock_setup.return_value = mock_sia

                analyzer = BusinessIntelligenceAnalyzer(mock_settings)
                df = analyzer.analyze_articles(response)

                assert len(df) == len(sample_api_response['results'])


class TestConfigurationIntegration:
    """Integration tests for configuration loading."""

    def test_settings_loads_from_environment(self):
        """Test that settings are loaded from environment variables."""
        from src.config import get_settings

        # Clear cache to force reload
        get_settings.cache_clear()

        with patch.dict(os.environ, {
            'API_URL': 'https://custom-api.example.com',
            'API_KEY': 'custom-key',
            'LOG_LEVEL': 'DEBUG',
            'ENVIRONMENT': 'testing'
        }):
            settings = get_settings()

            assert settings.api.url == 'https://custom-api.example.com'
            assert settings.api.key == 'custom-key'
            assert settings.app.log_level == 'DEBUG'
            assert settings.app.environment == 'testing'

        # Clear cache for other tests
        get_settings.cache_clear()


class TestErrorHandling:
    """Integration tests for error handling across components."""

    def test_analyzer_handles_malformed_api_response(self, mock_settings):
        """Test analyzer handles malformed API responses gracefully."""
        from src.analyzer import BusinessIntelligenceAnalyzer

        with patch('src.analyzer.get_settings', return_value=mock_settings):
            with patch('src.analyzer.setup_nltk') as mock_setup:
                mock_setup.return_value = MagicMock()

                analyzer = BusinessIntelligenceAnalyzer(mock_settings)

                # Test with missing 'results' key
                df = analyzer.analyze_articles({})
                assert df.empty

                # Test with None
                df = analyzer.analyze_articles(None)
                assert df.empty

                # Test with empty results
                df = analyzer.analyze_articles({'results': []})
                assert df.empty

    def test_visualization_handles_missing_columns(self):
        """Test visualizations handle DataFrames with missing columns."""
        from src.visualization import create_business_world_map

        # DataFrame missing expected columns
        incomplete_df = pd.DataFrame({
            'title': ['Test'],
            'sentiment_score': [0.5]
            # Missing 'region', 'urgency_score', 'business_impact'
        })

        # Should not raise exception, may return empty/error figure
        fig = create_business_world_map(incomplete_df)
        assert fig is not None


class TestDataConsistency:
    """Tests for data consistency across the pipeline."""

    def test_article_count_consistency(self, mock_settings, sample_api_response):
        """Test that article counts are consistent through pipeline."""
        from src.analyzer import (
            BusinessIntelligenceAnalyzer,
            generate_business_summary
        )

        with patch('src.analyzer.get_settings', return_value=mock_settings):
            with patch('src.analyzer.setup_nltk') as mock_setup:
                mock_sia = MagicMock()
                mock_sia.polarity_scores.return_value = {
                    'compound': 0.0, 'pos': 0.33, 'neg': 0.33, 'neu': 0.34
                }
                mock_setup.return_value = mock_sia

                analyzer = BusinessIntelligenceAnalyzer(mock_settings)
                df = analyzer.analyze_articles(sample_api_response)

                input_count = len(sample_api_response['results'])
                output_count = len(df)
                summary = generate_business_summary(df)

                # All counts should match
                assert output_count == input_count
                assert summary['total_articles'] == output_count

    def test_impact_level_validity(self, mock_settings, sample_api_response):
        """Test that all impact levels are valid."""
        from src.analyzer import BusinessIntelligenceAnalyzer

        valid_impacts = {'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'}

        with patch('src.analyzer.get_settings', return_value=mock_settings):
            with patch('src.analyzer.setup_nltk') as mock_setup:
                mock_sia = MagicMock()
                mock_sia.polarity_scores.return_value = {
                    'compound': 0.0, 'pos': 0.33, 'neg': 0.33, 'neu': 0.34
                }
                mock_setup.return_value = mock_sia

                analyzer = BusinessIntelligenceAnalyzer(mock_settings)
                df = analyzer.analyze_articles(sample_api_response)

                for impact in df['business_impact']:
                    assert impact in valid_impacts
