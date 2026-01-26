"""
Pytest configuration and fixtures for TariffSense Pro tests.
"""

import os
import pytest
from unittest.mock import MagicMock, patch

# Set test environment variables before importing modules
os.environ['API_URL'] = 'https://test-api.example.com/api/search'
os.environ['API_KEY'] = 'test-api-key-12345'
os.environ['ENVIRONMENT'] = 'test'
os.environ['DEBUG'] = 'true'
os.environ['LOG_LEVEL'] = 'DEBUG'


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    from src.config import Settings, APIConfig, NLPConfig, AppConfig

    return Settings(
        api=APIConfig(
            url='https://test-api.example.com/api/search',
            key='test-api-key-12345',
            timeout=30,
            max_retries=3,
            retry_delay=1.0
        ),
        nlp=NLPConfig(
            max_text_length=10000,
            sentiment_threshold_positive=0.05,
            sentiment_threshold_negative=-0.05,
            urgency_multiplier=2.0
        ),
        app=AppConfig(
            debug=True,
            log_level='DEBUG',
            environment='test'
        )
    )


@pytest.fixture
def sample_api_response():
    """Sample API response for testing."""
    return {
        'results': [
            {
                'title': 'Trump tariffs impact China technology sector',
                'summary': 'New tariffs on Chinese goods affect semiconductor imports.',
                'url': 'https://example.com/article1'
            },
            {
                'title': 'Manufacturing boost expected from domestic policies',
                'summary': 'US manufacturing sector sees positive outlook amid policy changes.',
                'url': 'https://example.com/article2'
            },
            {
                'title': 'Agricultural exports face challenges',
                'summary': 'Farmers concerned about retaliatory tariffs affecting soybean exports.',
                'url': 'https://example.com/article3'
            },
            {
                'title': 'Retail prices may rise due to import costs',
                'summary': 'Consumer goods expected to see price increases.',
                'url': 'https://example.com/article4'
            },
            {
                'title': 'European markets react to trade tensions',
                'summary': 'EU considers response to ongoing trade disputes.',
                'url': 'https://example.com/article5'
            }
        ]
    }


@pytest.fixture
def sample_article():
    """Sample single article for testing."""
    return {
        'title': 'Trump tariffs impact China technology sector',
        'summary': 'New tariffs on Chinese goods affect semiconductor imports significantly.',
        'url': 'https://example.com/article1'
    }


@pytest.fixture
def mock_sentiment_analyzer():
    """Mock NLTK sentiment analyzer."""
    mock_sia = MagicMock()
    mock_sia.polarity_scores.return_value = {
        'compound': -0.5,
        'pos': 0.1,
        'neg': 0.6,
        'neu': 0.3
    }
    return mock_sia


@pytest.fixture
def analyzer(mock_settings):
    """Create analyzer instance for testing."""
    with patch('src.analyzer.get_settings', return_value=mock_settings):
        with patch('src.analyzer.setup_nltk') as mock_setup:
            mock_sia = MagicMock()
            mock_sia.polarity_scores.return_value = {
                'compound': 0.0,
                'pos': 0.33,
                'neg': 0.33,
                'neu': 0.34
            }
            mock_setup.return_value = mock_sia

            from src.analyzer import BusinessIntelligenceAnalyzer
            return BusinessIntelligenceAnalyzer(mock_settings)


@pytest.fixture
def sample_dataframe():
    """Create sample DataFrame for testing."""
    import pandas as pd
    from datetime import datetime

    return pd.DataFrame([
        {
            'title': 'Article 1',
            'summary': 'Summary 1',
            'url': 'https://example.com/1',
            'sentiment_score': -0.5,
            'sentiment_label': 'Negative',
            'sector': 'Technology',
            'region': 'China',
            'business_impact': 'CRITICAL',
            'investment_signal': 'SELL - High tariff exposure risk',
            'urgency_score': 0.9,
            'timestamp': datetime.now(),
            'pos': 0.1,
            'neg': 0.6,
            'neu': 0.3
        },
        {
            'title': 'Article 2',
            'summary': 'Summary 2',
            'url': 'https://example.com/2',
            'sentiment_score': 0.3,
            'sentiment_label': 'Positive',
            'sector': 'Manufacturing',
            'region': 'US_Midwest',
            'business_impact': 'HIGH',
            'investment_signal': 'HOLD - Cautiously optimistic',
            'urgency_score': 0.6,
            'timestamp': datetime.now(),
            'pos': 0.5,
            'neg': 0.2,
            'neu': 0.3
        },
        {
            'title': 'Article 3',
            'summary': 'Summary 3',
            'url': 'https://example.com/3',
            'sentiment_score': 0.0,
            'sentiment_label': 'Neutral',
            'sector': 'Finance',
            'region': 'Global',
            'business_impact': 'LOW',
            'investment_signal': 'HOLD - Mixed signals',
            'urgency_score': 0.3,
            'timestamp': datetime.now(),
            'pos': 0.33,
            'neg': 0.33,
            'neu': 0.34
        }
    ])
