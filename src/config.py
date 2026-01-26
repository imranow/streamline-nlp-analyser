"""
Configuration management for TariffSense Pro.

This module handles all configuration settings, including environment variables,
default values, and validation.
"""

import os
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
from functools import lru_cache


def get_env(key: str, default: Optional[str] = None, required: bool = False) -> Optional[str]:
    """
    Get environment variable with validation.

    Args:
        key: Environment variable name
        default: Default value if not set
        required: Whether the variable is required

    Returns:
        Environment variable value or default

    Raises:
        ValueError: If required variable is not set
    """
    value = os.environ.get(key, default)
    if required and value is None:
        raise ValueError(f"Required environment variable '{key}' is not set")
    return value


def get_env_int(key: str, default: int) -> int:
    """Get environment variable as integer."""
    value = os.environ.get(key)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"Environment variable '{key}' must be an integer, got '{value}'")


def get_env_float(key: str, default: float) -> float:
    """Get environment variable as float."""
    value = os.environ.get(key)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"Environment variable '{key}' must be a float, got '{value}'")


def get_env_bool(key: str, default: bool = False) -> bool:
    """Get environment variable as boolean."""
    value = os.environ.get(key)
    if value is None:
        return default
    return value.lower() in ('true', '1', 'yes', 'on')


@dataclass(frozen=True)
class APIConfig:
    """API configuration settings."""
    url: str
    key: str
    timeout: int = 30
    max_retries: int = 3
    retry_delay: float = 1.0


@dataclass(frozen=True)
class NLPConfig:
    """NLP processing configuration."""
    max_text_length: int = 10000
    sentiment_threshold_positive: float = 0.05
    sentiment_threshold_negative: float = -0.05
    urgency_multiplier: float = 2.0


@dataclass(frozen=True)
class AppConfig:
    """Application configuration settings."""
    debug: bool = False
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    environment: str = "development"

    # Analysis settings
    default_num_articles: int = 50
    max_num_articles: int = 100
    min_num_articles: int = 10

    # Portfolio settings
    default_portfolio_size: int = 1_000_000
    min_portfolio_size: int = 100_000
    max_portfolio_size: int = 10_000_000


@dataclass(frozen=True)
class Settings:
    """Main settings class combining all configurations."""
    api: APIConfig
    nlp: NLPConfig
    app: AppConfig

    # Sector impact multipliers
    sector_multipliers: dict = field(default_factory=lambda: {
        'Technology': 1.3,
        'Manufacturing': 1.5,
        'Agriculture': 1.4,
        'Retail': 1.2,
        'Finance': 0.8,
        'Energy': 1.1,
        'Healthcare': 0.9,
        'Transportation': 1.2,
        'General Market': 1.0
    })

    # Region risk factors
    region_risk_factors: dict = field(default_factory=lambda: {
        'China': 1.5,
        'EU': 1.2,
        'Mexico': 1.3,
        'Canada': 1.1,
        'US_Midwest': 1.4,
        'Agricultural_Belt': 1.3,
        'Japan': 1.0,
        'South Korea': 1.0,
        'US_West': 1.0,
        'US_South': 1.0,
        'US_Northeast': 1.0,
        'Global': 1.0
    })


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Get application settings from environment variables.

    Uses lru_cache to ensure settings are only loaded once.

    Returns:
        Settings instance with all configurations

    Raises:
        ValueError: If required environment variables are missing
    """
    # Load .env file if it exists
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        _load_env_file(env_path)

    api_config = APIConfig(
        url=get_env('API_URL', required=True),
        key=get_env('API_KEY', required=True),
        timeout=get_env_int('API_TIMEOUT', 30),
        max_retries=get_env_int('API_MAX_RETRIES', 3),
        retry_delay=get_env_float('API_RETRY_DELAY', 1.0)
    )

    nlp_config = NLPConfig(
        max_text_length=get_env_int('NLP_MAX_TEXT_LENGTH', 10000),
        sentiment_threshold_positive=get_env_float('NLP_SENTIMENT_POSITIVE', 0.05),
        sentiment_threshold_negative=get_env_float('NLP_SENTIMENT_NEGATIVE', -0.05),
        urgency_multiplier=get_env_float('NLP_URGENCY_MULTIPLIER', 2.0)
    )

    app_config = AppConfig(
        debug=get_env_bool('DEBUG', False),
        log_level=get_env('LOG_LEVEL', 'INFO'),
        log_format=get_env(
            'LOG_FORMAT',
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ),
        environment=get_env('ENVIRONMENT', 'development'),
        default_num_articles=get_env_int('DEFAULT_NUM_ARTICLES', 50),
        max_num_articles=get_env_int('MAX_NUM_ARTICLES', 100),
        min_num_articles=get_env_int('MIN_NUM_ARTICLES', 10),
        default_portfolio_size=get_env_int('DEFAULT_PORTFOLIO_SIZE', 1_000_000),
        min_portfolio_size=get_env_int('MIN_PORTFOLIO_SIZE', 100_000),
        max_portfolio_size=get_env_int('MAX_PORTFOLIO_SIZE', 10_000_000)
    )

    return Settings(
        api=api_config,
        nlp=nlp_config,
        app=app_config
    )


def _load_env_file(path: Path) -> None:
    """
    Load environment variables from a .env file.

    Args:
        path: Path to the .env file
    """
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, _, value = line.partition('=')
                key = key.strip()
                value = value.strip()
                # Remove quotes if present
                if value and value[0] in ('"', "'") and value[-1] == value[0]:
                    value = value[1:-1]
                if key not in os.environ:
                    os.environ[key] = value


# Region coordinates for visualization
REGION_COORDS = {
    'China': {'lat': 35.8617, 'lon': 104.1954},
    'EU': {'lat': 54.5260, 'lon': 15.2551},
    'Canada': {'lat': 56.1304, 'lon': -106.3468},
    'Mexico': {'lat': 23.6345, 'lon': -102.5528},
    'Japan': {'lat': 36.2048, 'lon': 138.2529},
    'South Korea': {'lat': 35.9078, 'lon': 127.7669},
    'US_West': {'lat': 37.7749, 'lon': -122.4194},
    'US_Midwest': {'lat': 41.8781, 'lon': -87.6298},
    'US_South': {'lat': 32.7767, 'lon': -96.7970},
    'US_Northeast': {'lat': 40.7128, 'lon': -74.0060},
    'Agricultural_Belt': {'lat': 41.2033, 'lon': -96.0922},
    'Global': {'lat': 39.8283, 'lon': -98.5795}
}

# Sector keywords for classification
SECTOR_KEYWORDS = {
    'Technology': ['tech', 'technology', 'semiconductor', 'chip', 'apple', 'google', 'microsoft'],
    'Manufacturing': ['manufacturing', 'steel', 'aluminum', 'automotive', 'ford', 'gm'],
    'Agriculture': ['agriculture', 'farm', 'soybean', 'corn', 'wheat', 'food'],
    'Energy': ['oil', 'gas', 'energy', 'renewable', 'solar', 'wind'],
    'Retail': ['retail', 'walmart', 'target', 'consumer', 'shopping'],
    'Finance': ['bank', 'financial', 'jpmorgan', 'goldman', 'credit'],
    'Healthcare': ['healthcare', 'pharma', 'medical', 'drug'],
    'Transportation': ['shipping', 'logistics', 'airlines', 'transport']
}

# Region keywords for classification
REGION_KEYWORDS = {
    'China': ['china', 'chinese', 'beijing', 'shanghai'],
    'EU': ['europe', 'european', 'eu', 'germany', 'france', 'italy'],
    'Canada': ['canada', 'canadian', 'toronto'],
    'Mexico': ['mexico', 'mexican', 'nafta'],
    'Japan': ['japan', 'japanese', 'tokyo'],
    'South Korea': ['korea', 'korean', 'seoul'],
    'US_West': ['california', 'seattle', 'oregon', 'silicon valley'],
    'US_Midwest': ['midwest', 'michigan', 'ohio', 'illinois', 'chicago'],
    'US_South': ['texas', 'florida', 'georgia', 'atlanta'],
    'US_Northeast': ['new york', 'boston', 'philadelphia'],
    'Agricultural_Belt': ['iowa', 'nebraska', 'kansas', 'farming'],
}
