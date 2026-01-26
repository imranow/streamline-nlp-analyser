"""
API client for TariffSense Pro.

This module handles all API communication with proper error handling,
retry logic, and logging.
"""

import json
import time
from typing import Optional, Dict, Any, List

import requests
from requests.exceptions import (
    RequestException,
    Timeout,
    ConnectionError as RequestsConnectionError
)

from .logging_config import get_logger
from .exceptions import (
    APIError,
    APIConnectionError,
    APITimeoutError,
    APIRateLimitError,
    APIAuthenticationError
)

logger = get_logger(__name__)


class NewsAPIClient:
    """
    Client for interacting with the news search API.

    Attributes:
        base_url: API base URL
        api_key: API authentication key
        timeout: Request timeout in seconds
        max_retries: Maximum number of retry attempts
        retry_delay: Base delay between retries (exponential backoff)
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: int = 30,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        """
        Initialize the API client.

        Args:
            base_url: API base URL
            api_key: API authentication key
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            retry_delay: Base delay between retries
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self._session = requests.Session()
        self._session.headers.update({
            "Content-Type": "application/json",
            "x-api-key": self.api_key
        })

        logger.info(
            "NewsAPIClient initialized",
            extra={"base_url": self.base_url, "timeout": timeout}
        )

    def search(
        self,
        query: str,
        result_size: int = 50,
        include_highlights: bool = True
    ) -> Dict[str, Any]:
        """
        Search for news articles.

        Args:
            query: Search query string
            result_size: Number of results to return (max 100)
            include_highlights: Whether to include search highlights

        Returns:
            API response as dictionary

        Raises:
            APIError: When API request fails
            APITimeoutError: When request times out
            APIConnectionError: When unable to connect
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty")

        result_size = min(max(1, result_size), 100)

        payload = {
            "query_text": query.strip(),
            "result_size": result_size,
            "include_highlights": include_highlights
        }

        logger.debug(f"Searching with query: '{query}', size: {result_size}")

        return self._make_request("POST", "", payload)

    def _make_request(
        self,
        method: str,
        endpoint: str,
        data: Optional[Dict] = None,
        params: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Make an HTTP request with retry logic.

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            data: Request body data
            params: Query parameters

        Returns:
            Response data as dictionary

        Raises:
            APIError: When request fails after all retries
        """
        url = f"{self.base_url}/{endpoint}" if endpoint else self.base_url
        last_exception = None

        for attempt in range(self.max_retries):
            try:
                logger.debug(
                    f"API request attempt {attempt + 1}/{self.max_retries}",
                    extra={"url": url, "method": method}
                )

                response = self._session.request(
                    method=method,
                    url=url,
                    json=data,
                    params=params,
                    timeout=self.timeout
                )

                return self._handle_response(response)

            except Timeout as e:
                last_exception = APITimeoutError(
                    f"Request timed out after {self.timeout}s",
                    details={"url": url, "timeout": self.timeout}
                )
                logger.warning(
                    f"Request timeout (attempt {attempt + 1})",
                    extra={"url": url}
                )

            except RequestsConnectionError as e:
                last_exception = APIConnectionError(
                    f"Failed to connect to API: {str(e)}",
                    details={"url": url}
                )
                logger.warning(
                    f"Connection error (attempt {attempt + 1}): {str(e)}",
                    extra={"url": url}
                )

            except RequestException as e:
                last_exception = APIError(
                    f"Request failed: {str(e)}",
                    details={"url": url}
                )
                logger.warning(
                    f"Request error (attempt {attempt + 1}): {str(e)}",
                    extra={"url": url}
                )

            # Exponential backoff
            if attempt < self.max_retries - 1:
                delay = self.retry_delay * (2 ** attempt)
                logger.info(f"Retrying in {delay:.1f}s...")
                time.sleep(delay)

        # All retries exhausted
        logger.error(
            f"All {self.max_retries} retry attempts failed",
            extra={"url": url}
        )
        raise last_exception

    def _handle_response(self, response: requests.Response) -> Dict[str, Any]:
        """
        Handle API response and raise appropriate exceptions.

        Args:
            response: HTTP response object

        Returns:
            Response data as dictionary

        Raises:
            APIError: When response indicates an error
        """
        # Log response status
        logger.debug(
            f"API response received",
            extra={"status_code": response.status_code}
        )

        # Handle specific status codes
        if response.status_code == 401:
            raise APIAuthenticationError(
                "API authentication failed - check your API key",
                status_code=401,
                response_body=response.text
            )

        if response.status_code == 429:
            raise APIRateLimitError(
                "API rate limit exceeded - please wait before retrying",
                status_code=429,
                response_body=response.text
            )

        if response.status_code >= 500:
            raise APIError(
                f"API server error: {response.status_code}",
                status_code=response.status_code,
                response_body=response.text
            )

        if response.status_code >= 400:
            raise APIError(
                f"API client error: {response.status_code}",
                status_code=response.status_code,
                response_body=response.text
            )

        # Parse JSON response
        try:
            data = response.json()
            logger.debug(
                "Response parsed successfully",
                extra={"result_count": len(data.get("results", []))}
            )
            return data
        except json.JSONDecodeError as e:
            raise APIError(
                f"Failed to parse API response: {str(e)}",
                status_code=response.status_code,
                response_body=response.text
            )

    def health_check(self) -> bool:
        """
        Check if the API is accessible.

        Returns:
            True if API is accessible, False otherwise
        """
        try:
            # Make a minimal request to check connectivity
            self.search("test", result_size=1)
            return True
        except APIError as e:
            logger.warning(f"API health check failed: {e.message}")
            return False

    def close(self) -> None:
        """Close the API client session."""
        self._session.close()
        logger.debug("API client session closed")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False
