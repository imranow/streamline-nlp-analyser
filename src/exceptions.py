"""
Custom exceptions for TariffSense Pro.

This module defines domain-specific exceptions for better error handling
and debugging.
"""


class TariffSenseError(Exception):
    """Base exception for TariffSense Pro."""

    def __init__(self, message: str, details: dict = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


class ConfigurationError(TariffSenseError):
    """Raised when there's a configuration problem."""
    pass


class APIError(TariffSenseError):
    """Raised when API communication fails."""

    def __init__(
        self,
        message: str,
        status_code: int = None,
        response_body: str = None,
        details: dict = None
    ):
        self.status_code = status_code
        self.response_body = response_body
        super().__init__(message, details)


class APIConnectionError(APIError):
    """Raised when unable to connect to the API."""
    pass


class APITimeoutError(APIError):
    """Raised when API request times out."""
    pass


class APIRateLimitError(APIError):
    """Raised when API rate limit is exceeded."""
    pass


class APIAuthenticationError(APIError):
    """Raised when API authentication fails."""
    pass


class DataValidationError(TariffSenseError):
    """Raised when data validation fails."""

    def __init__(self, message: str, field: str = None, value=None, details: dict = None):
        self.field = field
        self.value = value
        super().__init__(message, details)


class NLPProcessingError(TariffSenseError):
    """Raised when NLP processing fails."""
    pass


class AnalysisError(TariffSenseError):
    """Raised when analysis fails."""
    pass
