"""
Business Intelligence Analyzer for TariffSense Pro.

This module contains the core NLP analysis logic including sentiment analysis,
sector classification, geographic detection, and business impact assessment.
"""

import re
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from .logging_config import get_logger
from .exceptions import NLPProcessingError, DataValidationError
from .config import (
    SECTOR_KEYWORDS,
    REGION_KEYWORDS,
    get_settings
)

logger = get_logger(__name__)


@dataclass
class SentimentResult:
    """Container for sentiment analysis results."""
    compound: float
    positive: float
    negative: float
    neutral: float
    label: str


@dataclass
class AnalysisResult:
    """Container for complete article analysis."""
    title: str
    summary: str
    url: str
    sentiment: SentimentResult
    sector: str
    region: str
    business_impact: str
    investment_signal: str
    urgency_score: float
    timestamp: datetime


def setup_nltk() -> Optional[SentimentIntensityAnalyzer]:
    """
    Initialize NLTK with required resources.

    Returns:
        Initialized SentimentIntensityAnalyzer or None if setup fails
    """
    try:
        nltk.download('vader_lexicon', quiet=True)
        sia = SentimentIntensityAnalyzer()
        logger.info("NLTK sentiment analyzer initialized successfully")
        return sia
    except Exception as e:
        logger.error(f"Failed to initialize NLTK: {str(e)}")
        return None


class BusinessIntelligenceAnalyzer:
    """
    Analyzer for extracting business intelligence from news articles.

    This class provides comprehensive NLP analysis including:
    - Sentiment analysis using VADER
    - Market sector classification
    - Geographic region detection
    - Business impact assessment
    - Investment signal generation
    """

    def __init__(self, settings=None):
        """
        Initialize the analyzer.

        Args:
            settings: Optional settings override
        """
        self._settings = settings or get_settings()
        self._sia = setup_nltk()

        if self._sia is None:
            logger.warning("Sentiment analyzer not available - using neutral defaults")

        logger.info("BusinessIntelligenceAnalyzer initialized")

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text for analysis.

        Args:
            text: Raw text input

        Returns:
            Cleaned and normalized text
        """
        if not text:
            return ""

        # Truncate if too long
        max_length = self._settings.nlp.max_text_length
        if len(text) > max_length:
            text = text[:max_length]
            logger.debug(f"Text truncated to {max_length} characters")

        # Remove URLs
        text = re.sub(r"http\S+", "", str(text))

        # Remove special characters, keep only letters and spaces
        text = re.sub(r"[^a-zA-Z\s]", " ", text.lower())

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def get_sentiment(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of text using VADER.

        Args:
            text: Text to analyze

        Returns:
            SentimentResult with scores and label
        """
        if not self._sia or not text:
            return SentimentResult(
                compound=0.0,
                positive=0.0,
                negative=0.0,
                neutral=1.0,
                label="Neutral"
            )

        cleaned_text = self.clean_text(text)
        scores = self._sia.polarity_scores(cleaned_text)

        # Determine label based on compound score
        compound = scores['compound']
        threshold_pos = self._settings.nlp.sentiment_threshold_positive
        threshold_neg = self._settings.nlp.sentiment_threshold_negative

        if compound > threshold_pos:
            label = "Positive"
        elif compound < threshold_neg:
            label = "Negative"
        else:
            label = "Neutral"

        return SentimentResult(
            compound=compound,
            positive=scores['pos'],
            negative=scores['neg'],
            neutral=scores['neu'],
            label=label
        )

    def get_market_sector(self, text: str) -> str:
        """
        Identify affected market sector based on keywords.

        Args:
            text: Text to analyze

        Returns:
            Identified sector name
        """
        text_lower = text.lower()

        for sector, keywords in SECTOR_KEYWORDS.items():
            if any(keyword in text_lower for keyword in keywords):
                logger.debug(f"Sector identified: {sector}")
                return sector

        return "General Market"

    def get_geographic_region(self, text: str) -> str:
        """
        Detect geographic region mentioned in text.

        Args:
            text: Text to analyze

        Returns:
            Identified region name
        """
        text_lower = text.lower()

        for region, keywords in REGION_KEYWORDS.items():
            if any(keyword in text_lower for keyword in keywords):
                logger.debug(f"Region identified: {region}")
                return region

        return "Global"

    def assess_business_impact(
        self,
        sentiment_score: float,
        sector: str,
        region: str
    ) -> str:
        """
        Generate business impact assessment.

        Args:
            sentiment_score: Compound sentiment score
            sector: Market sector
            region: Geographic region

        Returns:
            Impact level: CRITICAL, HIGH, MEDIUM, or LOW
        """
        sector_multipliers = self._settings.sector_multipliers
        region_risk = self._settings.region_risk_factors

        # Calculate combined risk score
        sector_mult = sector_multipliers.get(sector, 1.0)
        region_mult = region_risk.get(region, 1.0)

        risk_score = abs(sentiment_score) * sector_mult * region_mult

        if risk_score > 0.8:
            return "CRITICAL"
        elif risk_score > 0.5:
            return "HIGH"
        elif risk_score > 0.3:
            return "MEDIUM"
        else:
            return "LOW"

    def generate_investment_signal(
        self,
        sentiment_score: float,
        sector: str,
        region: str
    ) -> str:
        """
        Generate actionable investment signal.

        Args:
            sentiment_score: Compound sentiment score
            sector: Market sector
            region: Geographic region

        Returns:
            Investment signal with recommendation
        """
        if sentiment_score > 0.3:
            if sector in ['Manufacturing', 'Technology'] and region.startswith('US'):
                return "BUY - Domestic production benefits expected"
            else:
                return "HOLD - Cautiously optimistic, monitor developments"
        elif sentiment_score < -0.3:
            if region == 'China' or sector in ['Retail', 'Agriculture']:
                return "SELL - High tariff exposure risk"
            else:
                return "HOLD - Defensive positioning recommended"
        else:
            return "HOLD - Mixed signals, await clarity"

    def calculate_urgency_score(
        self,
        sentiment_score: float,
        impact: str
    ) -> float:
        """
        Calculate urgency score for prioritizing alerts.

        Args:
            sentiment_score: Compound sentiment score
            impact: Business impact level

        Returns:
            Urgency score between 0 and 1
        """
        urgency_mult = self._settings.nlp.urgency_multiplier

        impact_bonus = {
            "CRITICAL": 1.5,
            "HIGH": 1.0,
            "MEDIUM": 0.5,
            "LOW": 0.0
        }

        urgency = min(
            1.0,
            abs(sentiment_score) * urgency_mult + impact_bonus.get(impact, 0.0)
        )

        return round(urgency, 3)

    def analyze_article(self, article: Dict[str, Any]) -> Optional[AnalysisResult]:
        """
        Analyze a single article.

        Args:
            article: Article data dictionary

        Returns:
            AnalysisResult or None if analysis fails
        """
        try:
            title = article.get('title', '')
            summary = article.get('summary', '')
            text = f"{title} {summary}"

            if not text.strip():
                logger.warning("Empty article content, skipping")
                return None

            # Perform analysis
            sentiment = self.get_sentiment(text)
            sector = self.get_market_sector(text)
            region = self.get_geographic_region(text)
            impact = self.assess_business_impact(sentiment.compound, sector, region)
            signal = self.generate_investment_signal(sentiment.compound, sector, region)
            urgency = self.calculate_urgency_score(sentiment.compound, impact)

            return AnalysisResult(
                title=title,
                summary=summary,
                url=article.get('url', ''),
                sentiment=sentiment,
                sector=sector,
                region=region,
                business_impact=impact,
                investment_signal=signal,
                urgency_score=urgency,
                timestamp=datetime.now()
            )

        except Exception as e:
            logger.error(f"Error analyzing article: {str(e)}")
            return None

    def analyze_articles(
        self,
        api_response: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Analyze multiple articles from API response.

        Args:
            api_response: API response containing articles

        Returns:
            DataFrame with analysis results
        """
        if not api_response or 'results' not in api_response:
            logger.warning("No results in API response")
            return pd.DataFrame()

        results = api_response['results']
        logger.info(f"Analyzing {len(results)} articles")

        analyzed_articles = []
        for article in results:
            result = self.analyze_article(article)
            if result:
                analyzed_articles.append({
                    'title': result.title,
                    'summary': result.summary,
                    'url': result.url,
                    'sentiment_score': result.sentiment.compound,
                    'sentiment_label': result.sentiment.label,
                    'sector': result.sector,
                    'region': result.region,
                    'business_impact': result.business_impact,
                    'investment_signal': result.investment_signal,
                    'urgency_score': result.urgency_score,
                    'timestamp': result.timestamp,
                    'pos': result.sentiment.positive,
                    'neg': result.sentiment.negative,
                    'neu': result.sentiment.neutral
                })

        df = pd.DataFrame(analyzed_articles)
        logger.info(f"Analysis complete: {len(df)} articles processed")

        return df


def generate_business_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate business-focused executive summary.

    Args:
        df: DataFrame with analysis results

    Returns:
        Dictionary with summary statistics and insights
    """
    if df.empty:
        return {
            "risk_level": "UNKNOWN",
            "action": "No data available",
            "market_outlook": "Unable to determine",
            "total_articles": 0,
            "critical_alerts": 0,
            "high_alerts": 0,
            "top_sector": "N/A",
            "avg_sentiment": 0.0
        }

    total = len(df)
    avg_sentiment = df['sentiment_score'].mean()
    critical_alerts = len(df[df['business_impact'] == 'CRITICAL'])
    high_alerts = len(df[df['business_impact'] == 'HIGH'])
    top_sector = df['sector'].value_counts().index[0] if len(df) > 0 else "N/A"

    # Risk assessment
    if critical_alerts > 0:
        risk_level = "CRITICAL"
        action = "immediate hedging strategies"
    elif high_alerts > total * 0.3:
        risk_level = "HIGH"
        action = "defensive positioning"
    else:
        risk_level = "MODERATE"
        action = "continued monitoring"

    # Market direction
    if avg_sentiment > 0.1:
        market_outlook = "BULLISH on domestic sectors"
    elif avg_sentiment < -0.1:
        market_outlook = "BEARISH on trade-exposed sectors"
    else:
        market_outlook = "MIXED signals across markets"

    return {
        "risk_level": risk_level,
        "action": action,
        "market_outlook": market_outlook,
        "total_articles": total,
        "critical_alerts": critical_alerts,
        "high_alerts": high_alerts,
        "top_sector": top_sector,
        "avg_sentiment": round(avg_sentiment, 3)
    }


def calculate_revenue_impact(
    df: pd.DataFrame,
    portfolio_size: int = 1_000_000
) -> Dict[str, Any]:
    """
    Calculate potential revenue impact for portfolio.

    Args:
        df: DataFrame with analysis results
        portfolio_size: Portfolio size in dollars

    Returns:
        Dictionary with impact calculations
    """
    if df.empty:
        return {
            "risk_percentage": 0.0,
            "potential_loss": 0.0,
            "portfolio_size": portfolio_size,
            "message": "No data for revenue calculation"
        }

    avg_urgency = df['urgency_score'].mean()
    critical_count = len(df[df['business_impact'] == 'CRITICAL'])

    # Calculate risk percentage
    risk_percentage = min(20, critical_count * 2 + avg_urgency * 10)
    potential_loss = portfolio_size * (risk_percentage / 100)

    return {
        "risk_percentage": round(risk_percentage, 1),
        "potential_loss": round(potential_loss, 2),
        "portfolio_size": portfolio_size,
        "message": f"Portfolio at risk: ${potential_loss:,.0f} ({risk_percentage:.1f}% of ${portfolio_size:,.0f})"
    }
