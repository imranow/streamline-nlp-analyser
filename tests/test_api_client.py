"""
Unit tests for the NewsAPIClient.
"""

import pytest
from unittest.mock import MagicMock, patch, Mock
import json

# Set environment before imports
import os
os.environ.setdefault('API_URL', 'https://test-api.example.com/api/search')
os.environ.setdefault('API_KEY', 'test-api-key-12345')

from src.api_client import NewsAPIClient
from src.exceptions import (
    APIError,
    APIConnectionError,
    APITimeoutError,
    APIAuthenticationError,
    APIRateLimitError
)


class TestNewsAPIClient:
    """Tests for NewsAPIClient class."""

    @pytest.fixture
    def api_client(self):
        """Create API client instance for testing."""
        return NewsAPIClient(
            base_url='https://test-api.example.com/api/search',
            api_key='test-api-key',
            timeout=30,
            max_retries=3,
            retry_delay=0.1  # Short delay for faster tests
        )

    def test_init_sets_headers(self, api_client):
        """Test that initialization sets correct headers."""
        assert 'x-api-key' in api_client._session.headers
        assert api_client._session.headers['x-api-key'] == 'test-api-key'
        assert api_client._session.headers['Content-Type'] == 'application/json'

    def test_init_strips_trailing_slash(self):
        """Test that trailing slash is removed from base URL."""
        client = NewsAPIClient(
            base_url='https://test-api.example.com/',
            api_key='test-key'
        )
        assert not client.base_url.endswith('/')

    def test_search_empty_query_raises_error(self, api_client):
        """Test that empty query raises ValueError."""
        with pytest.raises(ValueError, match="cannot be empty"):
            api_client.search("")

        with pytest.raises(ValueError, match="cannot be empty"):
            api_client.search("   ")

    def test_search_limits_result_size(self, api_client):
        """Test that result size is limited to valid range."""
        with patch.object(api_client, '_make_request') as mock_request:
            mock_request.return_value = {'results': []}

            # Test max limit
            api_client.search("test", result_size=200)
            call_args = mock_request.call_args
            assert call_args[1]['data']['result_size'] == 100

            # Test min limit
            api_client.search("test", result_size=0)
            call_args = mock_request.call_args
            assert call_args[1]['data']['result_size'] == 1

    @patch('src.api_client.requests.Session.request')
    def test_search_success(self, mock_request, api_client):
        """Test successful search request."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            'results': [{'title': 'Test Article'}]
        }
        mock_request.return_value = mock_response

        result = api_client.search("test query", result_size=10)

        assert 'results' in result
        assert len(result['results']) == 1

    @patch('src.api_client.requests.Session.request')
    def test_handle_401_raises_auth_error(self, mock_request, api_client):
        """Test that 401 response raises authentication error."""
        mock_response = Mock()
        mock_response.status_code = 401
        mock_response.text = 'Unauthorized'
        mock_request.return_value = mock_response

        with pytest.raises(APIAuthenticationError):
            api_client.search("test query")

    @patch('src.api_client.requests.Session.request')
    def test_handle_429_raises_rate_limit_error(self, mock_request, api_client):
        """Test that 429 response raises rate limit error."""
        mock_response = Mock()
        mock_response.status_code = 429
        mock_response.text = 'Too Many Requests'
        mock_request.return_value = mock_response

        with pytest.raises(APIRateLimitError):
            api_client.search("test query")

    @patch('src.api_client.requests.Session.request')
    def test_handle_500_raises_api_error(self, mock_request, api_client):
        """Test that 5xx responses raise API error."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = 'Internal Server Error'
        mock_request.return_value = mock_response

        with pytest.raises(APIError) as exc_info:
            api_client.search("test query")

        assert exc_info.value.status_code == 500

    @patch('src.api_client.requests.Session.request')
    def test_retry_on_timeout(self, mock_request, api_client):
        """Test that timeout triggers retry."""
        from requests.exceptions import Timeout

        # First two calls timeout, third succeeds
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'results': []}

        mock_request.side_effect = [
            Timeout(),
            Timeout(),
            mock_response
        ]

        result = api_client.search("test query")
        assert result == {'results': []}
        assert mock_request.call_count == 3

    @patch('src.api_client.requests.Session.request')
    def test_max_retries_exhausted(self, mock_request, api_client):
        """Test that max retries being exhausted raises error."""
        from requests.exceptions import Timeout

        mock_request.side_effect = Timeout()

        with pytest.raises(APITimeoutError):
            api_client.search("test query")

        assert mock_request.call_count == api_client.max_retries

    @patch('src.api_client.requests.Session.request')
    def test_connection_error_handling(self, mock_request, api_client):
        """Test handling of connection errors."""
        from requests.exceptions import ConnectionError

        mock_request.side_effect = ConnectionError("Connection refused")

        with pytest.raises(APIConnectionError):
            api_client.search("test query")

    @patch('src.api_client.requests.Session.request')
    def test_invalid_json_response(self, mock_request, api_client):
        """Test handling of invalid JSON response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
        mock_response.text = "Not JSON"
        mock_request.return_value = mock_response

        with pytest.raises(APIError, match="Failed to parse"):
            api_client.search("test query")

    def test_health_check_success(self, api_client):
        """Test successful health check."""
        with patch.object(api_client, 'search') as mock_search:
            mock_search.return_value = {'results': []}
            assert api_client.health_check() is True

    def test_health_check_failure(self, api_client):
        """Test failed health check."""
        with patch.object(api_client, 'search') as mock_search:
            mock_search.side_effect = APIError("Connection failed")
            assert api_client.health_check() is False

    def test_context_manager(self, api_client):
        """Test context manager closes session."""
        with patch.object(api_client._session, 'close') as mock_close:
            with api_client:
                pass
            mock_close.assert_called_once()

    def test_close(self, api_client):
        """Test explicit close method."""
        with patch.object(api_client._session, 'close') as mock_close:
            api_client.close()
            mock_close.assert_called_once()
