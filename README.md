# TariffSense Pro

A production-grade Business Intelligence Platform for real-time policy impact analysis using NLP.

## Overview

TariffSense Pro analyzes news articles to provide actionable investment signals based on tariff and trade policy developments. The platform uses sentiment analysis, sector classification, and geographic detection to assess business impact and generate investment recommendations.

## Features

- **Real-time Policy Analysis**: Analyze news articles for policy impact in seconds
- **Sentiment Analysis**: VADER-based sentiment scoring with business context
- **Sector Classification**: Automatic detection of affected market sectors
- **Geographic Risk Assessment**: Regional impact analysis with risk multipliers
- **Investment Signals**: Actionable BUY/HOLD/SELL recommendations
- **Interactive Dashboard**: Rich visualizations with Plotly
- **Portfolio Impact**: Calculate potential revenue exposure
- **Export Capabilities**: Generate executive reports and CSV exports

## Quick Start

### Prerequisites

- Python 3.11+
- Docker (optional)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-org/streamline-nlp-analyser.git
   cd streamline-nlp-analyser
   ```

2. **Set up environment**
   ```bash
   cp .env.example .env
   # Edit .env with your API credentials
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run src/app.py
   ```

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up -d

# Or build manually
docker build -t tariffsense-pro .
docker run -p 8501:8501 --env-file .env tariffsense-pro
```

## Configuration

Configuration is managed through environment variables. See `.env.example` for all available options.

### Required Variables

| Variable | Description |
|----------|-------------|
| `API_URL` | News API endpoint URL |
| `API_KEY` | API authentication key |

### Optional Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ENVIRONMENT` | `development` | Environment name |
| `LOG_LEVEL` | `INFO` | Logging level |
| `DEBUG` | `false` | Enable debug mode |
| `API_TIMEOUT` | `30` | API request timeout (seconds) |
| `API_MAX_RETRIES` | `3` | Max retry attempts |

## Project Structure

```
streamline-nlp-analyser/
├── src/
│   ├── __init__.py         # Package initialization
│   ├── app.py              # Main Streamlit application
│   ├── analyzer.py         # NLP analysis engine
│   ├── api_client.py       # API client with retry logic
│   ├── config.py           # Configuration management
│   ├── exceptions.py       # Custom exceptions
│   ├── logging_config.py   # Logging setup
│   └── visualization.py    # Plotly visualizations
├── tests/
│   ├── conftest.py         # Test fixtures
│   ├── test_analyzer.py    # Analyzer tests
│   ├── test_api_client.py  # API client tests
│   ├── test_config.py      # Configuration tests
│   ├── test_integration.py # Integration tests
│   └── test_visualization.py # Visualization tests
├── .github/workflows/
│   ├── ci.yml              # CI pipeline
│   └── deploy.yml          # Deployment pipeline
├── .streamlit/
│   └── config.toml         # Streamlit configuration
├── Dockerfile              # Production Docker image
├── Dockerfile.dev          # Development Docker image
├── docker-compose.yml      # Docker Compose config
├── requirements.txt        # Production dependencies
├── requirements-dev.txt    # Development dependencies
├── .env.example            # Environment template
└── README.md               # This file
```

## Development

### Setup Development Environment

```bash
# Install all dependencies including dev tools
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_analyzer.py -v
```

### Code Quality

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint
flake8 src/ tests/

# Type checking
mypy src/
```

### Security Scanning

```bash
# Scan for security issues
bandit -r src/

# Check dependencies
safety check
```

## API Reference

### BusinessIntelligenceAnalyzer

Main analysis class for processing news articles.

```python
from src.analyzer import BusinessIntelligenceAnalyzer

analyzer = BusinessIntelligenceAnalyzer()
df = analyzer.analyze_articles(api_response)
```

### NewsAPIClient

HTTP client with retry logic and error handling.

```python
from src.api_client import NewsAPIClient

with NewsAPIClient(base_url, api_key) as client:
    response = client.search("tariffs trade", result_size=50)
```

## Deployment

### Production Checklist

- [ ] Set `ENVIRONMENT=production` in `.env`
- [ ] Set `DEBUG=false`
- [ ] Configure proper `LOG_LEVEL` (INFO or WARNING)
- [ ] Set secure API credentials
- [ ] Enable HTTPS (via reverse proxy)
- [ ] Configure resource limits in docker-compose.yml
- [ ] Set up monitoring and alerting
- [ ] Configure backup procedures

### Health Checks

The application exposes a health endpoint at `/_stcore/health` for container orchestration.

## Architecture

```
┌─────────────────────────────────────┐
│         Streamlit Dashboard         │
│   (Interactive UI & Visualization)  │
└────────────────┬────────────────────┘
                 │
         ┌───────▼────────┐
         │   Analyzer     │
         │   (NLP Engine) │
         └───────┬────────┘
                 │
         ┌───────▼─────────────┐
         │   API Client        │
         │   (Retry & Caching) │
         └───────┬─────────────┘
                 │
         ┌───────▼─────────────┐
         │   External API      │
         │   (News Source)     │
         └─────────────────────┘
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is proprietary software. All rights reserved.

## Support

For support and questions, please contact the development team or open an issue.
