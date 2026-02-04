"""
Trader Performance vs Market Sentiment Analysis
Assignment Solution - Single File
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIG ====================
TRADES_FILE = "data/historical_data.csv"
SENTIMENT_FILE = "data/fear_greed_index.csv"

# ==================== LOAD DATA ====================
print("Loading data...")
# Load trades (adjust column names as needed)
trades = pd.read_csv(TRADES_FILE, header=None)
trades.columns = [
    'account', 'symbol', 'price', 'size', 'value', 'side', 'time',
    'start_pos', 'event', 'pnl', 'col1', 'hash', 'col2', 'flag', 
    'col3', 'leverage'
]

# Load sentiment
sentiment = pd.read_csv(SENTIMENT_FILE)

# S0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9769,986.87,7872.16,BUY,02-12-2024 22:50,0,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.34540448,8.95E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.98,16,127.68,BUY,02-12-2024 22:50,986.5245955,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.0056,4.43E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9855,144.09,1150.63,BUY,02-12-2024 22:50,1002.518996,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.0504314,6.60E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9874,142.98,1142.04,BUY,02-12-2024 22:50,1146.558564,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.05004294,1.08E+15,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9894,8.73,69.75,BUY,02-12-2024 22:50,1289.488521,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.00305542,1.05E+15,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.99,1.41,11.27,BUY,02-12-2024 22:50,1298.215466,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.00049349,7.33E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9934,144.09,1151.77,BUY,02-12-2024 22:50,1299.624972,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.05043148,9.06E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,8,34,272,BUY,02-12-2024 22:50,1443.664541,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.0119,3.96E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,8,46,368,BUY,02-12-2024 22:50,1477.652641,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.0161,9.46E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,8,12.5,100,BUY,02-12-2024 22:50,1523.636541,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.004375,3.47E+13,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,8,1463.33,11706.64,BUY,02-12-2024 22:50,1536.132166,Buy,0,0xec09451986a1874e3a980418412fcd0201f500c95bac0f37caef8a734502ec49,52017706630,TRUE,0.5121655,9.44E+13,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9457,7.27,57.77,BUY,02-12-2024 22:51,2998.95,Buy,0,0x21b8b230ad8a3e9ae1bb041841332f02028300681b0dd484959026f37947df17,52018049026,TRUE,0.00254439,9.38E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9487,100,794.87,BUY,02-12-2024 22:51,3006.217456,Buy,0,0x21b8b230ad8a3e9ae1bb041841332f02028300681b0dd484959026f37947df17,52018049026,TRUE,0.03499993,1.01E+15,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9499,28.62,227.53,BUY,02-12-2024 22:51,3106.182456,Buy,0,0x21b8b230ad8a3e9ae1bb041841332f02028300681b0dd484959026f37947df17,52018049026,TRUE,0.01001698,1.23E+14,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.95,1866.11,14835.57,BUY,02-12-2024 22:51,3134.792439,Buy,0,0x21b8b230ad8a3e9ae1bb041841332f02028300681b0dd484959026f37947df17,52018049026,TRUE,0.65313849,7.78E+13,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9271,100,792.71,BUY,02-12-2024 22:54,5000.249301,Buy,0,0xef8b5ed662586d4455030418413ecd01f3009832c599baba9307c5e77a0a81f3,52019096364,TRUE,0.03499993,3.50E+13,1.73E+12
# 0xae5eacaf9c6b9111fd53034a602c192a04e082ed,@107,7.9271,98,776.86,BUY,02-12-2024 22:54,5100.214301,Buy,0,0xef8b5ed662586d4455030418413ecd01f3009832c599baba9307c5e77a0a81f3,52019096364,TRUE,0.03429993,1.04E+15,1.73E+12


# ==================== CLEAN DATA ====================
print(sentiment.head())
print("Cleaning data...")
# Clean trades
trades['time'] = pd.to_datetime(trades['time'], format='%d-%m-%Y %H:%M')
trades['date'] = trades['time'].dt.date
trades['pnl'] = pd.to_numeric(trades['pnl'], errors='coerce')
trades['size'] = pd.to_numeric(trades['size'], errors='coerce')
trades['side_num'] = np.where(trades['side'] == 'BUY', 1, -1)

# Clean sentiment
sentiment['date'] = pd.to_datetime(sentiment['timestamp'], unit='s').dt.date

# Categorize sentiment
def get_sentiment_zone(value):
    if value <= 25: return 'Extreme Fear'
    elif value <= 45: return 'Fear'
    elif value <= 55: return 'Neutral'
    elif value <= 75: return 'Greed'
    else: return 'Extreme Greed'

sentiment['zone'] = sentiment['value'].apply(get_sentiment_zone)

# ==================== MERGE DATA ====================
print("Merging data...")
trades['date'] = pd.to_datetime(trades['date'])
sentiment['date'] = pd.to_datetime(sentiment['date'])

merged = pd.merge(
    trades,
    sentiment[['date', 'value', 'zone']],
    on='date',
    how='left'
)

# ==================== ANALYSIS 1: BASIC METRICS ====================
print("\n=== BASIC TRADER METRICS ===")
print(f"Total trades: {len(merged)}")
print(f"Total P&L: ${merged['pnl'].sum():,.2f}")
print(f"Average P&L per trade: ${merged['pnl'].mean():.2f}")
print(f"Win rate: {(merged['pnl'] > 0).sum() / len(merged) * 100:.1f}%")

# ==================== ANALYSIS 2: BY SENTIMENT ZONE ====================
print("\n=== PERFORMANCE BY SENTIMENT ZONE ===")
zone_perf = merged.groupby('zone').agg({
    'pnl': ['count', 'sum', 'mean'],
    'size': 'mean'
}).round(2)
print(zone_perf)

# Find best/worst zones
best_zone = zone_perf[('pnl', 'mean')].idxmax()
worst_zone = zone_perf[('pnl', 'mean')].idxmin()
print(f"\nBest performing: {best_zone} (${zone_perf.loc[best_zone, ('pnl', 'mean')]:.2f} avg)")
print(f"Worst performing: {worst_zone} (${zone_perf.loc[worst_zone, ('pnl', 'mean')]:.2f} avg)")

# ==================== ANALYSIS 3: CONTRARIAN TRADING ====================
print("\n=== CONTRARIAN ANALYSIS ===")
buy_fear = merged[(merged['side'] == 'BUY') & 
                  (merged['zone'].isin(['Fear', 'Extreme Fear']))]
sell_greed = merged[(merged['side'] == 'SELL') & 
                    (merged['zone'].isin(['Greed', 'Extreme Greed']))]

contrarian_trades = len(buy_fear) + len(sell_greed)
contrarian_ratio = contrarian_trades / len(merged) * 100

print(f"Buy in Fear/Extreme Fear: {len(buy_fear)} trades")
print(f"Sell in Greed/Extreme Greed: {len(sell_greed)} trades")
print(f"Contrarian ratio: {contrarian_ratio:.1f}% of all trades")

# ==================== ANALYSIS 4: OPTIMAL SENTIMENT RANGE ====================
print("\n=== OPTIMAL SENTIMENT RANGE ===")
merged['sentiment_bin'] = pd.cut(merged['value'], bins=5, labels=['VLow', 'Low', 'Mid', 'High', 'VHigh'])
bin_perf = merged.groupby('sentiment_bin')['pnl'].mean().sort_values(ascending=False)
best_bin = bin_perf.index[0]
print(f"Best sentiment range: {best_bin}")
print("Performance by sentiment level:")
print(bin_perf.round(2))

# ==================== VISUALIZATIONS ====================
print("\nCreating visualizations...")

# 1. Performance by sentiment zone
plt.figure(figsize=(10, 6))
zone_perf[('pnl', 'mean')].plot(kind='bar', color='skyblue')
plt.title('Average P&L by Sentiment Zone')
plt.xlabel('Sentiment Zone')
plt.ylabel('Average P&L ($)')
plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('performance_by_sentiment.png', dpi=150)
plt.show()

# 2. Sentiment vs P&L scatter
plt.figure(figsize=(10, 6))
plt.scatter(merged['value'], merged['pnl'], alpha=0.3, s=10)
plt.title('Sentiment vs Trade P&L')
plt.xlabel('Fear & Greed Index Value')
plt.ylabel('P&L ($)')
plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('sentiment_vs_pnl.png', dpi=150)
plt.show()

# 3. Cumulative P&L
merged_sorted = merged.sort_values('time')
merged_sorted['cumulative_pnl'] = merged_sorted['pnl'].cumsum()

plt.figure(figsize=(12, 6))
plt.plot(merged_sorted['time'], merged_sorted['cumulative_pnl'], linewidth=2)
plt.title('Cumulative P&L Over Time')
plt.xlabel('Time')
plt.ylabel('Cumulative P&L ($)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('cumulative_pnl.png', dpi=150)
plt.show()

# ==================== KEY INSIGHTS ====================
print("\n" + "="*50)
print("KEY INSIGHTS FOR ASSIGNMENT:")
print("="*50)

insights = [
    f"1. Overall Performance: {merged['pnl'].sum():,.2f} total P&L with {(merged['pnl'] > 0).sum() / len(merged) * 100:.1f}% win rate",
    f"2. Best Sentiment Zone: {best_zone} (${zone_perf.loc[best_zone, ('pnl', 'mean')]:.2f} avg P&L)",
    f"3. Worst Sentiment Zone: {worst_zone} (${zone_perf.loc[worst_zone, ('pnl', 'mean')]:.2f} avg P&L)",
    f"4. Trading Style: {contrarian_ratio:.1f}% contrarian trades",
    f"5. Optimal Range: Trades perform best in {best_bin} sentiment range"
]

for insight in insights:
    print(f"• {insight}")

print("\n" + "="*50)
print("ANALYSIS COMPLETE!")
print(f"Charts saved as PNG files")
print("="*50)