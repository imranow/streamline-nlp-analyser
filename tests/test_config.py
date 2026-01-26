"""
Unit tests for configuration management.
"""

import os
import pytest
from unittest.mock import patch
from pathlib import Path


class TestConfigFunctions:
    """Tests for configuration helper functions."""

    def test_get_env_returns_value(self):
        """Test get_env returns environment variable value."""
        from src.config import get_env

        with patch.dict(os.environ, {'TEST_VAR': 'test_value'}):
            assert get_env('TEST_VAR') == 'test_value'

    def test_get_env_returns_default(self):
        """Test get_env returns default when variable not set."""
        from src.config import get_env

        with patch.dict(os.environ, {}, clear=True):
            assert get_env('NONEXISTENT_VAR', 'default') == 'default'

    def test_get_env_required_raises(self):
        """Test get_env raises for missing required variable."""
        from src.config import get_env

        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Required environment variable"):
                get_env('REQUIRED_VAR', required=True)

    def test_get_env_int_returns_integer(self):
        """Test get_env_int returns integer."""
        from src.config import get_env_int

        with patch.dict(os.environ, {'INT_VAR': '42'}):
            assert get_env_int('INT_VAR', 0) == 42

    def test_get_env_int_returns_default(self):
        """Test get_env_int returns default for missing variable."""
        from src.config import get_env_int

        with patch.dict(os.environ, {}, clear=True):
            assert get_env_int('NONEXISTENT_VAR', 10) == 10

    def test_get_env_int_invalid_raises(self):
        """Test get_env_int raises for non-integer value."""
        from src.config import get_env_int

        with patch.dict(os.environ, {'INT_VAR': 'not_an_int'}):
            with pytest.raises(ValueError, match="must be an integer"):
                get_env_int('INT_VAR', 0)

    def test_get_env_float_returns_float(self):
        """Test get_env_float returns float."""
        from src.config import get_env_float

        with patch.dict(os.environ, {'FLOAT_VAR': '3.14'}):
            assert get_env_float('FLOAT_VAR', 0.0) == 3.14

    def test_get_env_float_returns_default(self):
        """Test get_env_float returns default for missing variable."""
        from src.config import get_env_float

        with patch.dict(os.environ, {}, clear=True):
            assert get_env_float('NONEXISTENT_VAR', 1.5) == 1.5

    def test_get_env_bool_true_values(self):
        """Test get_env_bool recognizes true values."""
        from src.config import get_env_bool

        for value in ['true', 'True', 'TRUE', '1', 'yes', 'YES', 'on', 'ON']:
            with patch.dict(os.environ, {'BOOL_VAR': value}):
                assert get_env_bool('BOOL_VAR', False) is True

    def test_get_env_bool_false_values(self):
        """Test get_env_bool recognizes false values."""
        from src.config import get_env_bool

        for value in ['false', 'False', 'FALSE', '0', 'no', 'off', 'anything']:
            with patch.dict(os.environ, {'BOOL_VAR': value}):
                assert get_env_bool('BOOL_VAR', True) is False

    def test_get_env_bool_returns_default(self):
        """Test get_env_bool returns default for missing variable."""
        from src.config import get_env_bool

        with patch.dict(os.environ, {}, clear=True):
            assert get_env_bool('NONEXISTENT_VAR', True) is True
            assert get_env_bool('NONEXISTENT_VAR', False) is False


class TestAPIConfig:
    """Tests for APIConfig dataclass."""

    def test_api_config_creation(self):
        """Test APIConfig can be created with required fields."""
        from src.config import APIConfig

        config = APIConfig(
            url='https://api.example.com',
            key='test-key'
        )

        assert config.url == 'https://api.example.com'
        assert config.key == 'test-key'
        assert config.timeout == 30  # default
        assert config.max_retries == 3  # default

    def test_api_config_immutable(self):
        """Test APIConfig is immutable (frozen)."""
        from src.config import APIConfig

        config = APIConfig(url='https://api.example.com', key='test-key')

        with pytest.raises(Exception):  # FrozenInstanceError
            config.url = 'new-url'


class TestNLPConfig:
    """Tests for NLPConfig dataclass."""

    def test_nlp_config_defaults(self):
        """Test NLPConfig has correct defaults."""
        from src.config import NLPConfig

        config = NLPConfig()

        assert config.max_text_length == 10000
        assert config.sentiment_threshold_positive == 0.05
        assert config.sentiment_threshold_negative == -0.05
        assert config.urgency_multiplier == 2.0


class TestAppConfig:
    """Tests for AppConfig dataclass."""

    def test_app_config_defaults(self):
        """Test AppConfig has correct defaults."""
        from src.config import AppConfig

        config = AppConfig()

        assert config.debug is False
        assert config.log_level == 'INFO'
        assert config.environment == 'development'
        assert config.default_num_articles == 50


class TestSettings:
    """Tests for Settings dataclass."""

    def test_settings_creation(self):
        """Test Settings can be created with all configs."""
        from src.config import Settings, APIConfig, NLPConfig, AppConfig

        settings = Settings(
            api=APIConfig(url='https://api.example.com', key='test-key'),
            nlp=NLPConfig(),
            app=AppConfig()
        )

        assert settings.api.url == 'https://api.example.com'
        assert settings.nlp.max_text_length == 10000
        assert settings.app.debug is False

    def test_settings_has_sector_multipliers(self):
        """Test Settings includes sector multipliers."""
        from src.config import Settings, APIConfig, NLPConfig, AppConfig

        settings = Settings(
            api=APIConfig(url='https://api.example.com', key='test-key'),
            nlp=NLPConfig(),
            app=AppConfig()
        )

        assert 'Technology' in settings.sector_multipliers
        assert 'Manufacturing' in settings.sector_multipliers
        assert settings.sector_multipliers['Manufacturing'] == 1.5

    def test_settings_has_region_risk_factors(self):
        """Test Settings includes region risk factors."""
        from src.config import Settings, APIConfig, NLPConfig, AppConfig

        settings = Settings(
            api=APIConfig(url='https://api.example.com', key='test-key'),
            nlp=NLPConfig(),
            app=AppConfig()
        )

        assert 'China' in settings.region_risk_factors
        assert settings.region_risk_factors['China'] == 1.5


class TestRegionCoords:
    """Tests for REGION_COORDS constant."""

    def test_region_coords_has_all_regions(self):
        """Test REGION_COORDS has all expected regions."""
        from src.config import REGION_COORDS

        expected_regions = [
            'China', 'EU', 'Canada', 'Mexico', 'Japan',
            'South Korea', 'US_West', 'US_Midwest',
            'US_South', 'US_Northeast', 'Agricultural_Belt', 'Global'
        ]

        for region in expected_regions:
            assert region in REGION_COORDS
            assert 'lat' in REGION_COORDS[region]
            assert 'lon' in REGION_COORDS[region]

    def test_region_coords_valid_coordinates(self):
        """Test REGION_COORDS has valid lat/lon values."""
        from src.config import REGION_COORDS

        for region, coords in REGION_COORDS.items():
            assert -90 <= coords['lat'] <= 90, f"Invalid lat for {region}"
            assert -180 <= coords['lon'] <= 180, f"Invalid lon for {region}"


class TestSectorKeywords:
    """Tests for SECTOR_KEYWORDS constant."""

    def test_sector_keywords_has_all_sectors(self):
        """Test SECTOR_KEYWORDS has all expected sectors."""
        from src.config import SECTOR_KEYWORDS

        expected_sectors = [
            'Technology', 'Manufacturing', 'Agriculture',
            'Energy', 'Retail', 'Finance', 'Healthcare', 'Transportation'
        ]

        for sector in expected_sectors:
            assert sector in SECTOR_KEYWORDS
            assert isinstance(SECTOR_KEYWORDS[sector], list)
            assert len(SECTOR_KEYWORDS[sector]) > 0


class TestRegionKeywords:
    """Tests for REGION_KEYWORDS constant."""

    def test_region_keywords_has_all_regions(self):
        """Test REGION_KEYWORDS has all expected regions."""
        from src.config import REGION_KEYWORDS

        expected_regions = [
            'China', 'EU', 'Canada', 'Mexico', 'Japan',
            'South Korea', 'US_West', 'US_Midwest',
            'US_South', 'US_Northeast', 'Agricultural_Belt'
        ]

        for region in expected_regions:
            assert region in REGION_KEYWORDS
            assert isinstance(REGION_KEYWORDS[region], list)
            assert len(REGION_KEYWORDS[region]) > 0
