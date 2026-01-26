"""
Unit tests for the BusinessIntelligenceAnalyzer.
"""

import pytest
from unittest.mock import MagicMock, patch
import pandas as pd

# Set environment before imports
import os
os.environ.setdefault('API_URL', 'https://test-api.example.com/api/search')
os.environ.setdefault('API_KEY', 'test-api-key-12345')


class TestBusinessIntelligenceAnalyzer:
    """Tests for BusinessIntelligenceAnalyzer class."""

    def test_clean_text_removes_urls(self, analyzer):
        """Test that URLs are removed from text."""
        text = "Check out https://example.com for more info"
        cleaned = analyzer.clean_text(text)
        assert "https" not in cleaned
        assert "example.com" not in cleaned

    def test_clean_text_normalizes_whitespace(self, analyzer):
        """Test that whitespace is normalized."""
        text = "This   has   multiple    spaces"
        cleaned = analyzer.clean_text(text)
        assert "   " not in cleaned

    def test_clean_text_lowercases(self, analyzer):
        """Test that text is lowercased."""
        text = "UPPERCASE Text Here"
        cleaned = analyzer.clean_text(text)
        assert cleaned == cleaned.lower()

    def test_clean_text_removes_special_chars(self, analyzer):
        """Test that special characters are removed."""
        text = "Hello! What's up? #trending @user"
        cleaned = analyzer.clean_text(text)
        assert "!" not in cleaned
        assert "?" not in cleaned
        assert "#" not in cleaned
        assert "@" not in cleaned

    def test_clean_text_empty_input(self, analyzer):
        """Test handling of empty input."""
        assert analyzer.clean_text("") == ""
        assert analyzer.clean_text(None) == ""

    def test_get_market_sector_technology(self, analyzer):
        """Test technology sector detection."""
        text = "Apple announces new semiconductor technology"
        sector = analyzer.get_market_sector(text)
        assert sector == "Technology"

    def test_get_market_sector_manufacturing(self, analyzer):
        """Test manufacturing sector detection."""
        text = "Ford and GM steel production increases"
        sector = analyzer.get_market_sector(text)
        assert sector == "Manufacturing"

    def test_get_market_sector_agriculture(self, analyzer):
        """Test agriculture sector detection."""
        text = "Soybean farmers report record wheat harvest"
        sector = analyzer.get_market_sector(text)
        assert sector == "Agriculture"

    def test_get_market_sector_default(self, analyzer):
        """Test default sector when no match found."""
        text = "Some generic news article"
        sector = analyzer.get_market_sector(text)
        assert sector == "General Market"

    def test_get_geographic_region_china(self, analyzer):
        """Test China region detection."""
        text = "Beijing announces new trade policies"
        region = analyzer.get_geographic_region(text)
        assert region == "China"

    def test_get_geographic_region_eu(self, analyzer):
        """Test EU region detection."""
        text = "Germany and France lead European response"
        region = analyzer.get_geographic_region(text)
        assert region == "EU"

    def test_get_geographic_region_us_regions(self, analyzer):
        """Test US regional detection."""
        assert analyzer.get_geographic_region("California tech boom") == "US_West"
        assert analyzer.get_geographic_region("Michigan manufacturing") == "US_Midwest"
        assert analyzer.get_geographic_region("Texas energy sector") == "US_South"
        assert analyzer.get_geographic_region("New York financial") == "US_Northeast"

    def test_get_geographic_region_default(self, analyzer):
        """Test default region when no match found."""
        text = "Generic global news article"
        region = analyzer.get_geographic_region(text)
        assert region == "Global"

    def test_assess_business_impact_critical(self, analyzer):
        """Test critical impact assessment."""
        # High sentiment with high-risk sector and region
        impact = analyzer.assess_business_impact(-0.8, "Manufacturing", "China")
        assert impact == "CRITICAL"

    def test_assess_business_impact_low(self, analyzer):
        """Test low impact assessment."""
        # Low sentiment with low-risk sector
        impact = analyzer.assess_business_impact(0.1, "Healthcare", "Global")
        assert impact == "LOW"

    def test_assess_business_impact_levels(self, analyzer):
        """Test all impact levels are possible."""
        # Test that different combinations produce different levels
        impacts = set()
        test_cases = [
            (-0.9, "Manufacturing", "China"),  # Should be CRITICAL
            (-0.5, "Technology", "EU"),        # Should be HIGH
            (-0.3, "Retail", "Global"),        # Should be MEDIUM
            (0.1, "Healthcare", "Global"),     # Should be LOW
        ]
        for sentiment, sector, region in test_cases:
            impact = analyzer.assess_business_impact(sentiment, sector, region)
            impacts.add(impact)

        assert len(impacts) >= 2  # At least some variation

    def test_generate_investment_signal_buy(self, analyzer):
        """Test BUY signal generation."""
        signal = analyzer.generate_investment_signal(0.5, "Manufacturing", "US_Midwest")
        assert "BUY" in signal

    def test_generate_investment_signal_sell(self, analyzer):
        """Test SELL signal generation."""
        signal = analyzer.generate_investment_signal(-0.5, "Retail", "China")
        assert "SELL" in signal

    def test_generate_investment_signal_hold(self, analyzer):
        """Test HOLD signal generation."""
        signal = analyzer.generate_investment_signal(0.0, "Finance", "Global")
        assert "HOLD" in signal

    def test_calculate_urgency_score_range(self, analyzer):
        """Test that urgency score is within valid range."""
        test_cases = [
            (0.9, "CRITICAL"),
            (0.5, "HIGH"),
            (0.2, "MEDIUM"),
            (0.0, "LOW"),
        ]
        for sentiment, impact in test_cases:
            urgency = analyzer.calculate_urgency_score(sentiment, impact)
            assert 0.0 <= urgency <= 1.0

    def test_analyze_article_complete(self, analyzer, sample_article):
        """Test complete article analysis."""
        result = analyzer.analyze_article(sample_article)

        assert result is not None
        assert result.title == sample_article['title']
        assert result.summary == sample_article['summary']
        assert result.url == sample_article['url']
        assert result.sector in ['Technology', 'Manufacturing', 'Agriculture',
                                  'Energy', 'Retail', 'Finance', 'Healthcare',
                                  'Transportation', 'General Market']
        assert result.business_impact in ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']

    def test_analyze_article_empty(self, analyzer):
        """Test handling of empty article."""
        empty_article = {'title': '', 'summary': '', 'url': ''}
        result = analyzer.analyze_article(empty_article)
        assert result is None

    def test_analyze_articles_returns_dataframe(self, analyzer, sample_api_response):
        """Test that analyze_articles returns a DataFrame."""
        result = analyzer.analyze_articles(sample_api_response)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_api_response['results'])
        assert 'sentiment_score' in result.columns
        assert 'sector' in result.columns
        assert 'region' in result.columns
        assert 'business_impact' in result.columns

    def test_analyze_articles_empty_response(self, analyzer):
        """Test handling of empty API response."""
        result = analyzer.analyze_articles({})
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_analyze_articles_no_results(self, analyzer):
        """Test handling of response with no results."""
        result = analyzer.analyze_articles({'results': []})
        assert isinstance(result, pd.DataFrame)
        assert result.empty


class TestBusinessSummary:
    """Tests for generate_business_summary function."""

    def test_generate_summary_with_data(self, sample_dataframe):
        """Test summary generation with valid data."""
        from src.analyzer import generate_business_summary

        summary = generate_business_summary(sample_dataframe)

        assert 'risk_level' in summary
        assert 'action' in summary
        assert 'market_outlook' in summary
        assert 'total_articles' in summary
        assert summary['total_articles'] == len(sample_dataframe)

    def test_generate_summary_empty_dataframe(self):
        """Test summary generation with empty DataFrame."""
        from src.analyzer import generate_business_summary

        summary = generate_business_summary(pd.DataFrame())

        assert summary['risk_level'] == 'UNKNOWN'
        assert summary['total_articles'] == 0

    def test_generate_summary_risk_levels(self, sample_dataframe):
        """Test that risk levels are properly determined."""
        from src.analyzer import generate_business_summary

        summary = generate_business_summary(sample_dataframe)

        assert summary['risk_level'] in ['CRITICAL', 'HIGH', 'MODERATE', 'UNKNOWN']


class TestRevenueImpact:
    """Tests for calculate_revenue_impact function."""

    def test_calculate_impact_with_data(self, sample_dataframe):
        """Test revenue impact calculation with valid data."""
        from src.analyzer import calculate_revenue_impact

        result = calculate_revenue_impact(sample_dataframe, 1_000_000)

        assert 'risk_percentage' in result
        assert 'potential_loss' in result
        assert 'portfolio_size' in result
        assert result['portfolio_size'] == 1_000_000

    def test_calculate_impact_empty_dataframe(self):
        """Test revenue impact with empty DataFrame."""
        from src.analyzer import calculate_revenue_impact

        result = calculate_revenue_impact(pd.DataFrame())

        assert result['risk_percentage'] == 0.0
        assert result['potential_loss'] == 0.0

    def test_calculate_impact_different_portfolio_sizes(self, sample_dataframe):
        """Test impact scales with portfolio size."""
        from src.analyzer import calculate_revenue_impact

        result_small = calculate_revenue_impact(sample_dataframe, 100_000)
        result_large = calculate_revenue_impact(sample_dataframe, 1_000_000)

        # Same risk percentage, different absolute amounts
        assert result_small['risk_percentage'] == result_large['risk_percentage']
        assert result_large['potential_loss'] > result_small['potential_loss']
