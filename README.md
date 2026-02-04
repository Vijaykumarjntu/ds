# Trader Sentiment Analysis

Analyzes relationship between trader performance and Bitcoin Fear & Greed Index.

## Quick Start
1. Install: `pip install pandas numpy matplotlib seaborn`
2. Place files in `data/` folder:
   - `historical_data.csv` (Hyperliquid trades)
   - `fear_greed_index.csv` (Fear & Greed Index)
3. Run: `python analyze_trader1.py`

## Output
- Charts: `performance_by_sentiment.png`, `sentiment_vs_pnl.png`, `cumulative_pnl.png`, `sentiment_time_heatmap.png`
- Report: `analysis_summary.txt`
- Console insights with key findings

## Files
- `analyze_trader.py` - Main analysis script
- `requirements.txt` - Python dependencies
- `data/` - Your CSV files go here
- `outputs/` - Generated charts and reports
