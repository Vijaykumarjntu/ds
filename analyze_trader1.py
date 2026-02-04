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
    'account', 'symbol', 'price', 'size', 'total_value', 'side', 'time',
    'start_pos', 'event', 'pnl', 'col1', 'hash', 'col2', 'flag', 
    'col3', 'leverage'
]

# Load sentiment
sentiment = pd.read_csv(SENTIMENT_FILE)

# ==================== CLEAN DATA ====================
print("Cleaning data...")
print(f"Trades shape: {trades.shape}")
print(f"Sentiment shape: {sentiment.shape}")

# Clean trades
trades['time'] = pd.to_datetime(trades['time'], format='%d-%m-%Y %H:%M')
trades['date'] = trades['time'].dt.date
trades['pnl'] = pd.to_numeric(trades['pnl'], errors='coerce')
trades['size'] = pd.to_numeric(trades['size'], errors='coerce')
trades['side_num'] = np.where(trades['side'] == 'BUY', 1, -1)

# Clean sentiment
print(f"\nSentiment columns: {sentiment.columns.tolist()}")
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
print("\nMerging data...")
print(f"Trades date range: {trades['date'].min()} to {trades['date'].max()}")
print(f"Sentiment date range: {sentiment['date'].min()} to {sentiment['date'].max()}")

# Convert to datetime for merging
trades['date'] = pd.to_datetime(trades['date'])
sentiment['date'] = pd.to_datetime(sentiment['date'])

# Merge on date
merged = pd.merge(
    trades,
    sentiment[['date', 'value', 'zone', 'classification']],
    on='date',
    how='left'
)

print(f"\nAfter merge shape: {merged.shape}")
print(f"Missing sentiment values: {merged['value'].isna().sum()} trades")

# Fill forward missing sentiment values (for same day trades)
merged['value'] = merged['value'].ffill()
merged['zone'] = merged['zone'].ffill()
merged['classification'] = merged['classification'].ffill()

print(f"After forward fill - Missing values: {merged['value'].isna().sum()}")

# ==================== ANALYSIS 1: BASIC METRICS ====================
print("\n" + "="*60)
print("BASIC TRADER METRICS")
print("="*60)
print(f"Total trades: {len(merged):,}")
print(f"Total P&L: ${merged['pnl'].sum():,.2f}")
print(f"Average P&L per trade: ${merged['pnl'].mean():.2f}")
print(f"Win rate: {(merged['pnl'] > 0).sum() / len(merged) * 100:.1f}%")
print(f"Average trade size: ${merged['size'].mean():,.2f}")
print(f"Total trading volume: ${merged['size'].sum():,.2f}")

# ==================== ANALYSIS 2: BY SENTIMENT ZONE ====================
print("\n" + "="*60)
print("PERFORMANCE BY SENTIMENT ZONE")
print("="*60)

# Group by sentiment zone
zone_perf = merged.groupby('zone').agg({
    'pnl': ['count', 'sum', 'mean', 'std'],
    'size': ['mean', 'sum']
}).round(2)

print(zone_perf)

# Find best/worst zones
best_zone = zone_perf[('pnl', 'mean')].idxmax()
worst_zone = zone_perf[('pnl', 'mean')].idxmin()
best_count = zone_perf.loc[best_zone, ('pnl', 'count')]
worst_count = zone_perf.loc[worst_zone, ('pnl', 'count')]

print(f"\n📈 Best performing: {best_zone}")
print(f"   • Average P&L: ${zone_perf.loc[best_zone, ('pnl', 'mean')]:.2f}")
print(f"   • Total P&L: ${zone_perf.loc[best_zone, ('pnl', 'sum')]:,.2f}")
print(f"   • Number of trades: {best_count:,}")

print(f"\n📉 Worst performing: {worst_zone}")
print(f"   • Average P&L: ${zone_perf.loc[worst_zone, ('pnl', 'mean')]:.2f}")
print(f"   • Total P&L: ${zone_perf.loc[worst_zone, ('pnl', 'sum')]:,.2f}")
print(f"   • Number of trades: {worst_count:,}")

# ==================== ANALYSIS 3: CONTRARIAN TRADING ====================
print("\n" + "="*60)
print("CONTRARIAN TRADING ANALYSIS")
print("="*60)

buy_fear = merged[(merged['side'] == 'BUY') & 
                  (merged['zone'].isin(['Fear', 'Extreme Fear']))]
sell_greed = merged[(merged['side'] == 'SELL') & 
                    (merged['zone'].isin(['Greed', 'Extreme Greed']))]

contrarian_trades = len(buy_fear) + len(sell_greed)
contrarian_ratio = contrarian_trades / len(merged) * 100

print(f"✅ Buy in Fear/Extreme Fear: {len(buy_fear):,} trades")
print(f"✅ Sell in Greed/Extreme Greed: {len(sell_greed):,} trades")
print(f"\n🎯 Contrarian trading ratio: {contrarian_ratio:.1f}% of all trades")

# Calculate contrarian performance
if len(buy_fear) > 0:
    buy_fear_pnl = buy_fear['pnl'].mean()
    print(f"   • Avg P&L for buying in fear: ${buy_fear_pnl:.2f}")

if len(sell_greed) > 0:
    sell_greed_pnl = sell_greed['pnl'].mean()
    print(f"   • Avg P&L for selling in greed: ${sell_greed_pnl:.2f}")

# ==================== ANALYSIS 4: OPTIMAL SENTIMENT RANGE ====================
print("\n" + "="*60)
print("OPTIMAL SENTIMENT RANGE ANALYSIS")
print("="*60)

# Bin sentiment values into 5 categories
merged['sentiment_bin'] = pd.cut(
    merged['value'], 
    bins=5, 
    labels=['Very Low (0-20)', 'Low (20-40)', 'Medium (40-60)', 'High (60-80)', 'Very High (80-100)']
)

bin_perf = merged.groupby('sentiment_bin').agg({
    'pnl': ['mean', 'count', 'sum'],
    'size': 'mean'
}).round(2)

print(bin_perf)

best_bin = bin_perf[('pnl', 'mean')].idxmax()
worst_bin = bin_perf[('pnl', 'mean')].idxmin()

print(f"\n🎯 Best sentiment range: {best_bin}")
print(f"   • Average P&L: ${bin_perf.loc[best_bin, ('pnl', 'mean')]:.2f}")
print(f"   • Number of trades: {bin_perf.loc[best_bin, ('pnl', 'count')]:,}")

print(f"\n⚠️ Worst sentiment range: {worst_bin}")
print(f"   • Average P&L: ${bin_perf.loc[worst_bin, ('pnl', 'mean')]:.2f}")
print(f"   • Number of trades: {bin_perf.loc[worst_bin, ('pnl', 'count')]:,}")

# ==================== ANALYSIS 5: RISK ANALYSIS ====================
print("\n" + "="*60)
print("RISK ANALYSIS (Volatility by Sentiment)")
print("="*60)

# Calculate Sharpe Ratio (simplified) for each zone
risk_metrics = []
for zone in merged['zone'].unique():
    zone_data = merged[merged['zone'] == zone]
    if len(zone_data) > 10:  # Need enough data
        avg_return = zone_data['pnl'].mean()
        std_return = zone_data['pnl'].std()
        if std_return > 0:
            sharpe = avg_return / std_return
        else:
            sharpe = 0
        risk_metrics.append({
            'Zone': zone,
            'Avg P&L': avg_return,
            'Std Dev': std_return,
            'Sharpe Ratio': sharpe,
            'Trades': len(zone_data)
        })

risk_df = pd.DataFrame(risk_metrics).round(3)
print(risk_df.sort_values('Sharpe Ratio', ascending=False))

# ==================== VISUALIZATIONS ====================
print("\n" + "="*60)
print("CREATING VISUALIZATIONS")
print("="*60)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. Performance by sentiment zone
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Average P&L by zone
axes[0, 0].bar(zone_perf.index, zone_perf[('pnl', 'mean')])
axes[0, 0].set_title('Average P&L by Sentiment Zone', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Average P&L ($)')
axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
axes[0, 0].tick_params(axis='x', rotation=45)

# Number of trades by zone
axes[0, 1].bar(zone_perf.index, zone_perf[('pnl', 'count')], color='skyblue')
axes[0, 1].set_title('Number of Trades by Sentiment Zone', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Number of Trades')
axes[0, 1].tick_params(axis='x', rotation=45)

# Total P&L by zone
axes[1, 0].bar(zone_perf.index, zone_perf[('pnl', 'sum')], color='lightgreen')
axes[1, 0].set_title('Total P&L by Sentiment Zone', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Total P&L ($)')
axes[1, 0].tick_params(axis='x', rotation=45)

# Average position size by zone
axes[1, 1].bar(zone_perf.index, zone_perf[('size', 'mean')], color='orange')
axes[1, 1].set_title('Average Position Size by Sentiment Zone', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('Average Size ($)')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.suptitle('Trader Performance Analysis by Market Sentiment', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('performance_by_sentiment.png', dpi=150, bbox_inches='tight')
plt.show()

# 2. Sentiment vs P&L scatter plot
plt.figure(figsize=(12, 6))
plt.scatter(merged['value'], merged['pnl'], alpha=0.3, s=10)
plt.title('Sentiment Value vs Trade P&L', fontsize=14, fontweight='bold')
plt.xlabel('Fear & Greed Index Value (0-100)')
plt.ylabel('P&L ($)')
plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
plt.grid(True, alpha=0.3)

# Add trend line
try:
    z = np.polyfit(merged['value'].dropna(), merged['pnl'].dropna(), 1)
    p = np.poly1d(z)
    plt.plot(merged['value'].sort_values(), p(merged['value'].sort_values()), 
             color='red', linewidth=2, alpha=0.7, label='Trend line')
    plt.legend()
except:
    pass

plt.tight_layout()
plt.savefig('sentiment_vs_pnl.png', dpi=150, bbox_inches='tight')
plt.show()

# 3. Cumulative P&L over time
merged_sorted = merged.sort_values('time')
merged_sorted['cumulative_pnl'] = merged_sorted['pnl'].cumsum()

plt.figure(figsize=(14, 7))
plt.plot(merged_sorted['time'], merged_sorted['cumulative_pnl'], linewidth=2, color='green')
plt.title('Cumulative P&L Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Time')
plt.ylabel('Cumulative P&L ($)')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('cumulative_pnl.png', dpi=150, bbox_inches='tight')
plt.show()

# 4. Sentiment distribution heatmap
plt.figure(figsize=(12, 8))
heatmap_data = merged.pivot_table(
    values='pnl',
    index='zone',
    columns=pd.cut(merged['time'].dt.hour, bins=6, labels=['Night', 'Early', 'Morning', 'Afternoon', 'Evening', 'Late']),
    aggfunc='mean',
    fill_value=0
)
sns.heatmap(heatmap_data, cmap='RdYlGn', center=0, annot=True, fmt='.0f', linewidths=0.5)
plt.title('Average P&L Heatmap: Sentiment Zone vs Time of Day', fontsize=14, fontweight='bold')
plt.xlabel('Time of Day')
plt.ylabel('Sentiment Zone')
plt.tight_layout()
plt.savefig('sentiment_time_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()

# ==================== KEY INSIGHTS ====================
print("\n" + "="*70)
print("KEY INSIGHTS FOR ASSIGNMENT")
print("="*70)

insights = [
    f"📊 OVERALL PERFORMANCE:",
    f"   • Total P&L: ${merged['pnl'].sum():,.2f}",
    f"   • Win Rate: {(merged['pnl'] > 0).sum() / len(merged) * 100:.1f}%",
    f"   • Average Trade P&L: ${merged['pnl'].mean():.2f}",
    
    f"\n🎭 SENTIMENT-BASED PERFORMANCE:",
    f"   • Best Zone: {best_zone} (${zone_perf.loc[best_zone, ('pnl', 'mean')]:.2f} avg)",
    f"   • Worst Zone: {worst_zone} (${zone_perf.loc[worst_zone, ('pnl', 'mean')]:.2f} avg)",
    
    f"\n🎯 TRADING STYLE ANALYSIS:",
    f"   • Contrarian Trades: {contrarian_ratio:.1f}% of all trades",
    f"   • Trend: {'Contrarian' if contrarian_ratio > 50 else 'Trend-following'} dominant",
    
    f"\n📈 OPTIMAL TRADING CONDITIONS:",
    f"   • Best Sentiment Range: {best_bin}",
    f"   • Worst Sentiment Range: {worst_bin}",
    
    f"\n⚖️ RISK MANAGEMENT:",
    f"   • Highest Volatility: {risk_df.loc[risk_df['Std Dev'].idxmax(), 'Zone']} zone",
    f"   • Best Risk-Adjusted: {risk_df.loc[risk_df['Sharpe Ratio'].idxmax(), 'Zone']} zone",
    
    f"\n💡 RECOMMENDATIONS:",
    f"   1. Increase trading during {best_zone} periods",
    f"   2. Reduce exposure during {worst_zone} periods",
    f"   3. {'Maintain' if contrarian_ratio > 50 else 'Consider'} contrarian strategy",
    f"   4. Focus on sentiment range: {best_bin}"
]

for insight in insights:
    print(insight)

# ==================== SAVE RESULTS ====================
print("\n" + "="*60)
print("SAVING ANALYSIS RESULTS")
print("="*60)

# Save summary to file
with open('analysis_summary.txt', 'w', encoding='utf-8') as f:
    f.write("TRADER SENTIMENT ANALYSIS - COMPREHENSIVE REPORT\n")
    f.write("="*70 + "\n\n")
    
    f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Total Trades Analyzed: {len(merged):,}\n")
    f.write(f"Time Period: {merged['time'].min().strftime('%Y-%m-%d')} to {merged['time'].max().strftime('%Y-%m-%d')}\n")
    f.write(f"Total P&L: ${merged['pnl'].sum():,.2f}\n\n")
    
    f.write("PERFORMANCE BY SENTIMENT ZONE:\n")
    f.write("-" * 40 + "\n")
    f.write(zone_perf.to_string() + "\n\n")
    
    f.write("OPTIMAL SENTIMENT RANGES:\n")
    f.write("-" * 40 + "\n")
    f.write(bin_perf.to_string() + "\n\n")
    
    f.write("KEY INSIGHTS:\n")
    f.write("-" * 40 + "\n")
    for insight in insights[1:]:  # Skip first header
        if insight.strip():
            f.write(insight + "\n")

print("📁 Files created:")
print("   • performance_by_sentiment.png")
print("   • sentiment_vs_pnl.png")
print("   • cumulative_pnl.png")
print("   • sentiment_time_heatmap.png")
print("   • analysis_summary.txt")

print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE!")
print("="*70)