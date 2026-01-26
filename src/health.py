"""
Health check and monitoring utilities for TariffSense Pro.

This module provides health check endpoints and monitoring capabilities
for production deployments.
"""

import time
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, Any, Optional

from .logging_config import get_logger
from .config import get_settings
from .api_client import NewsAPIClient
from .exceptions import APIError

logger = get_logger(__name__)


@dataclass
class HealthStatus:
    """Health check status response."""
    status: str  # "healthy", "degraded", "unhealthy"
    timestamp: str
    version: str
    environment: str
    checks: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class HealthChecker:
    """
    Health checker for monitoring application status.

    Performs various health checks including:
    - API connectivity
    - NLTK availability
    - Configuration validity
    """

    def __init__(self):
        """Initialize health checker."""
        self._settings = None
        self._last_check: Optional[HealthStatus] = None
        self._check_interval = 60  # seconds

    def _get_settings(self):
        """Get settings lazily to avoid initialization issues."""
        if self._settings is None:
            try:
                self._settings = get_settings()
            except Exception as e:
                logger.error(f"Failed to load settings: {e}")
                return None
        return self._settings

    def check_api_connectivity(self) -> Dict[str, Any]:
        """
        Check API connectivity.

        Returns:
            Dictionary with check results
        """
        settings = self._get_settings()
        if not settings:
            return {
                "status": "unhealthy",
                "message": "Settings not available",
                "latency_ms": None
            }

        try:
            start_time = time.time()
            client = NewsAPIClient(
                base_url=settings.api.url,
                api_key=settings.api.key,
                timeout=10,  # Short timeout for health check
                max_retries=1
            )
            is_healthy = client.health_check()
            latency = (time.time() - start_time) * 1000

            client.close()

            return {
                "status": "healthy" if is_healthy else "unhealthy",
                "message": "API reachable" if is_healthy else "API unreachable",
                "latency_ms": round(latency, 2)
            }
        except Exception as e:
            logger.warning(f"API health check failed: {e}")
            return {
                "status": "unhealthy",
                "message": str(e),
                "latency_ms": None
            }

    def check_nltk(self) -> Dict[str, Any]:
        """
        Check NLTK availability.

        Returns:
            Dictionary with check results
        """
        try:
            import nltk
            from nltk.sentiment.vader import SentimentIntensityAnalyzer

            # Try to initialize sentiment analyzer
            sia = SentimentIntensityAnalyzer()
            test_result = sia.polarity_scores("test")

            if 'compound' in test_result:
                return {
                    "status": "healthy",
                    "message": "NLTK VADER available"
                }
            else:
                return {
                    "status": "degraded",
                    "message": "NLTK VADER returned unexpected format"
                }
        except LookupError as e:
            return {
                "status": "unhealthy",
                "message": f"NLTK data not found: {e}"
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "message": f"NLTK error: {e}"
            }

    def check_configuration(self) -> Dict[str, Any]:
        """
        Check configuration validity.

        Returns:
            Dictionary with check results
        """
        try:
            settings = self._get_settings()

            if not settings:
                return {
                    "status": "unhealthy",
                    "message": "Configuration not loaded"
                }

            # Validate required settings
            issues = []
            if not settings.api.url:
                issues.append("API_URL not set")
            if not settings.api.key:
                issues.append("API_KEY not set")

            if issues:
                return {
                    "status": "unhealthy",
                    "message": f"Configuration issues: {', '.join(issues)}"
                }

            return {
                "status": "healthy",
                "message": "Configuration valid",
                "environment": settings.app.environment
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "message": f"Configuration error: {e}"
            }

    def get_health_status(self, include_api_check: bool = False) -> HealthStatus:
        """
        Get comprehensive health status.

        Args:
            include_api_check: Whether to include API connectivity check
                              (can be slow, disabled by default for fast checks)

        Returns:
            HealthStatus with all check results
        """
        from . import __version__

        checks = {}

        # Always run fast checks
        checks["configuration"] = self.check_configuration()
        checks["nltk"] = self.check_nltk()

        # Optionally run slow checks
        if include_api_check:
            checks["api"] = self.check_api_connectivity()

        # Determine overall status
        statuses = [c["status"] for c in checks.values()]
        if all(s == "healthy" for s in statuses):
            overall_status = "healthy"
        elif any(s == "unhealthy" for s in statuses):
            overall_status = "unhealthy"
        else:
            overall_status = "degraded"

        settings = self._get_settings()
        environment = settings.app.environment if settings else "unknown"

        health = HealthStatus(
            status=overall_status,
            timestamp=datetime.utcnow().isoformat() + "Z",
            version=__version__,
            environment=environment,
            checks=checks
        )

        self._last_check = health
        return health

    def is_healthy(self) -> bool:
        """
        Quick health check for liveness probes.

        Returns:
            True if application is healthy
        """
        status = self.get_health_status(include_api_check=False)
        return status.status == "healthy"

    def is_ready(self) -> bool:
        """
        Readiness check including API connectivity.

        Returns:
            True if application is ready to serve traffic
        """
        status = self.get_health_status(include_api_check=True)
        return status.status in ("healthy", "degraded")


# Global health checker instance
_health_checker: Optional[HealthChecker] = None


def get_health_checker() -> HealthChecker:
    """Get or create the global health checker instance."""
    global _health_checker
    if _health_checker is None:
        _health_checker = HealthChecker()
    return _health_checker


def get_health_status(include_api_check: bool = False) -> Dict[str, Any]:
    """
    Convenience function to get health status.

    Args:
        include_api_check: Whether to include API check

    Returns:
        Health status as dictionary
    """
    checker = get_health_checker()
    return checker.get_health_status(include_api_check).to_dict()
