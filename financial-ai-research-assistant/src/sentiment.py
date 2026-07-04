"""
sentiment.py
============
Extension beyond the core document Q&A system: scores real financial news
headlines about the company for sentiment, as a lightweight signal that
could sit alongside the retrieval system (for example, to flag "the tone of
recent coverage has turned negative" as a prompt to go check what changed).

Two layers are combined:

  VADER (Valence Aware Dictionary and sEntiment Reasoner): a general-purpose,
  well-established lexicon and rule-based sentiment engine that works well
  on short, informal text like headlines, and, importantly for this
  project, ships with its own bundled word list, so it requires no internet
  access or model download to run.

  A small finance-specific lexicon overlay: general-purpose sentiment
  engines like VADER are tuned on everyday language and can misread finance
  vocabulary. The word "aggressive" reads as negative in everyday English
  but "aggressive buyback program" is good news for shareholders.
  Conversely a technically neutral-sounding word like "downgrade" is
  unambiguously bad news in a financial headline, but VADER's general
  lexicon does not necessarily weight it that way. This project layers on
  a small, explicit dictionary of finance-specific terms (upgrade,
  downgrade, beat, miss, record, buyback, redemption, overvalued, and
  similar) with hand-assigned scores, added to VADER's compound score
  before final classification. This is a simplified, illustrative version
  of the same idea behind the Loughran-McDonald financial sentiment
  dictionary widely used in academic finance and NLP research, not a
  reproduction of that specific licensed word list.

The headlines analyzed below are this project's own paraphrased summaries
of real, publicly reported news events about Goldman Sachs from late June
and early July 2026 (analyst rating changes, capital return announcements,
stress test results, and similar), not verbatim quotations from any single
news article, consistent with this project's citation and copyright
practices elsewhere.

Run:
    python src/sentiment.py
"""
import os
import json
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FINANCE_LEXICON = {
    "downgrade": -0.35, "downgraded": -0.35, "underperform": -0.30,
    "upgrade": 0.35, "upgraded": 0.35, "outperform": 0.30, "buy rating": 0.25,
    "overvalued": -0.30, "undervalued": 0.30,
    "beat": 0.25, "miss": -0.25, "missed": -0.25,
    "record": 0.25, "record pace": 0.30,
    "redemption": -0.20, "redeem": -0.15,
    "buyback": 0.20, "repurchase": 0.15, "dividend increase": 0.30, "raised its dividend": 0.30,
    "well positioned": 0.25, "well-positioned": 0.25,
    "price target raised": 0.30, "price target cut": -0.30,
}

HEADLINES_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "news_headlines.json")


def score_headline(text: str, analyzer: SentimentIntensityAnalyzer) -> dict:
    vader_scores = analyzer.polarity_scores(text)
    vader_compound = vader_scores["compound"]

    text_lower = text.lower()
    finance_adjustment = 0.0
    matched_terms = []
    for term, weight in FINANCE_LEXICON.items():
        if term in text_lower:
            finance_adjustment += weight
            matched_terms.append(term)

    combined = max(-1.0, min(1.0, vader_compound + finance_adjustment))
    if combined >= 0.15:
        label = "Positive"
    elif combined <= -0.15:
        label = "Negative"
    else:
        label = "Neutral"

    return dict(text=text, vader_compound=vader_compound, finance_adjustment=finance_adjustment,
                combined_score=combined, label=label, matched_finance_terms=matched_terms)


def analyze_headlines(headlines: list) -> list:
    analyzer = SentimentIntensityAnalyzer()
    return [score_headline(h, analyzer) for h in headlines]


DEFAULT_HEADLINES = [
    "Oppenheimer downgraded Goldman Sachs to Underperform from Perform, citing valuation concerns "
    "heading into the Q2 bank group preview.",
    "Morgan Stanley raised its price target on Goldman Sachs to $1,099 from $1,021 while keeping "
    "an Equal Weight rating.",
    "Goldman Sachs crossed more than $1 trillion in announced M&A advisory volume in the first half "
    "of 2026, the fastest pace ever recorded by an investment bank over a six-month period.",
    "Goldman Sachs increased its common dividend after the Federal Reserve's annual stress test "
    "confirmed large banks are well positioned for a severe recession scenario.",
    "Goldman Sachs' private credit fund said investors sought to redeem roughly 3.24 percent of "
    "total shares in the second quarter, extending a streak of elevated redemption requests.",
    "An independent valuation analysis suggested Goldman Sachs shares may be overvalued by "
    "roughly 10 percent relative to an intrinsic value estimate based on excess returns on equity.",
    "Goldman Sachs stock is trading near the top of its 52-week range and above its 200-day "
    "moving average.",
    "Barclays reiterated a Buy rating on Goldman Sachs Group.",
    "Goldman Sachs increased its share of mergers and acquisitions advisory work in Europe, the "
    "Middle East and Africa, capturing the largest share of the regional market in the first half of 2026.",
    "Goldman Sachs reported first quarter 2026 earnings per common share of $17.55 and an "
    "annualized return on common equity of 19.8 percent.",
    "Goldman Sachs and Morgan Stanley are forming separate deal teams to prevent information "
    "sharing ahead of the anticipated dueling IPOs of two major AI companies.",
    "Hedge funds sold technology stocks at their fastest pace in weeks, according to data compiled "
    "by Goldman Sachs' prime brokerage desk.",
    "Wall Street analysts showed a mixed reaction to Goldman Sachs heading into earnings season, "
    "with some downgrades offset by other firms maintaining bullish price targets.",
    "Goldman Sachs announced a matching $1,000 contribution to a new children's savings program "
    "for eligible children of its employees.",
]


if __name__ == "__main__":
    results = analyze_headlines(DEFAULT_HEADLINES)

    with open(HEADLINES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    label_counts = {}
    for r in results:
        label_counts[r["label"]] = label_counts.get(r["label"], 0) + 1

    print(f"Analyzed {len(results)} headlines. Distribution: {label_counts}\n")
    for r in results:
        print(f"[{r['label']:>8}] (score={r['combined_score']:+.2f})  {r['text'][:90]}...")
        if r["matched_finance_terms"]:
            print(f"           finance-lexicon terms matched: {r['matched_finance_terms']}")
    print(f"\nSaved to {HEADLINES_PATH}")
