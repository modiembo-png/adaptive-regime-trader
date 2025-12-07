# src/strategies/session/ny_london_overlap_gk.py
# NY/London Overlap Breakout Strategy - Enhanced with trade management features
# Trading window: 12:00-16:00 UTC
# Pre-session range breakout with ATR-based risk management

from dataclasses import dataclass
from typing import List, Dict, Set, Tuple
from datetime import date
import numpy as np
import pandas as pd

from src.core.signal import Signal, SignalType


@dataclass
class NYLondonOverlapParams:
    name: str = "NY_London_Overlap"
    symbol: str = "EURUSD"

    # Session times (UTC)
    session_start_hour: int = 12
    session_end_hour: int = 16
    session_filter_enabled: bool = True

    # Breakout logic
    lookback_bars: int = 20
    breakout_threshold_atr: float = 0.1

    # Risk – HARD BOUNDS
    atr_period: int = 14
    atr_sl_multiplier: float = 1.5
    atr_tp_multiplier: float = 3.0
    min_sl_pips: float = 8.0
    max_sl_pips: float = 50.0

    # Safety
    min_atr_pips: float = 5.0
    max_news_atr_pips: float = 50.0
    pip_value: float = 0.0001

    # Regime filter
    adx_period: int = 14
    adx_threshold: float = 20.0

    # Time-based exit and trade management
    max_bars_held: int = 180
    max_trades_per_day: int = 1
    cooldown_bars: int = 30

    def __post_init__(self):
        if self.min_sl_pips >= self.max_sl_pips:
            raise ValueError("min_sl_pips must be < max_sl_pips")


class NYLondonOverlapStrategy:
    def __init__(self, params: NYLondonOverlapParams):
        self.p = params
        self.name = params.name
        
        # State tracking for trade limits and cooldowns
        self._signals_today: Dict[date, Dict[str, int]] = {}
        self._last_signal_bar: Dict[Tuple[date, str], int] = {}
        self._processed_timestamps: Set[pd.Timestamp] = set()

    def _apply_sl_bounds(self, entry: float, raw_sl: float, is_long: bool) -> float:
        """Apply min/max bounds to stop loss distance"""
        distance_pips = abs(entry - raw_sl) / self.p.pip_value
        distance_pips = np.clip(distance_pips, self.p.min_sl_pips, self.p.max_sl_pips)
        if is_long:
            return entry - distance_pips * self.p.pip_value
        else:
            return entry + distance_pips * self.p.pip_value

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators (ATR, ADX, DI)"""
        # ATR
        tr = pd.concat([
            df['high'] - df['low'],
            (df['high'] - df['close'].shift()).abs(),
            (df['low'] - df['close'].shift()).abs()
        ], axis=1).max(axis=1)
        df['atr'] = tr.ewm(span=self.p.atr_period, min_periods=self.p.atr_period).mean()

        # ADX/DI with division by zero protection
        plus_dm = df['high'].diff()
        minus_dm = df['low'].diff()
        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm > 0] = 0

        tr_adx = tr.ewm(span=self.p.adx_period, min_periods=self.p.adx_period).mean()
        plus_di = 100 * plus_dm.ewm(span=self.p.adx_period, min_periods=self.p.adx_period).mean() / (tr_adx + 1e-10)
        minus_di = 100 * (-minus_dm).ewm(span=self.p.adx_period, min_periods=self.p.adx_period).mean() / (tr_adx + 1e-10)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        df['adx'] = dx.ewm(span=self.p.adx_period, min_periods=self.p.adx_period).mean()
        df['plus_di'] = plus_di
        df['minus_di'] = minus_di

        return df

    def _ensure_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Public method to ensure indicators are calculated (used by tests)"""
        return self._calculate_indicators(df)

    def _is_in_session(self, timestamp: pd.Timestamp) -> bool:
        """Check if timestamp is within trading session"""
        if not self.p.session_filter_enabled:
            return True
        
        hour = timestamp.hour
        return self.p.session_start_hour <= hour < self.p.session_end_hour

    def _can_trade_direction(self, trade_date: date, direction: str) -> bool:
        """Check if we can trade this direction today"""
        if trade_date not in self._signals_today:
            self._signals_today[trade_date] = {"LONG": 0, "SHORT": 0}
        
        return self._signals_today[trade_date][direction] < self.p.max_trades_per_day

    def _is_in_cooldown(self, trade_date: date, direction: str, current_bar_idx: int) -> bool:
        """Check if we're in cooldown period for this direction"""
        key = (trade_date, direction)
        if key not in self._last_signal_bar:
            return False
        
        bars_since_last = current_bar_idx - self._last_signal_bar[key]
        return bars_since_last < self.p.cooldown_bars

    def _record_signal(self, trade_date: date, direction: str, timestamp: pd.Timestamp, bar_idx: int):
        """Record that a signal was generated"""
        if trade_date not in self._signals_today:
            self._signals_today[trade_date] = {"LONG": 0, "SHORT": 0}
        self._signals_today[trade_date][direction] += 1
        
        self._last_signal_bar[(trade_date, direction)] = bar_idx
        self._processed_timestamps.add(timestamp)

    def generate_signals(self, df: pd.DataFrame) -> List[Signal]:
        """Generate trading signals based on session breakout logic"""
        if len(df) < self.p.lookback_bars + self.p.atr_period:
            return []

        # Calculate indicators if not already present
        if 'atr' not in df.columns:
            df = self._calculate_indicators(df)
        
        signals = []
        
        # Process each bar to find valid signals
        for idx in range(len(df)):
            bar = df.iloc[idx]
            ts = bar.name
            
            # Skip if already processed (duplicate prevention)
            if ts in self._processed_timestamps:
                continue
            
            # Session filter
            if not self._is_in_session(ts):
                continue
            
            atr = bar['atr']
            if pd.isna(atr) or atr <= 0:
                continue
            
            atr_pips = atr / self.p.pip_value
            
            # Minimum volatility check
            if atr_pips < self.p.min_atr_pips:
                continue
            
            # News spike filter
            if atr_pips > self.p.max_news_atr_pips:
                continue
            
            # Regime filter
            adx = bar['adx']
            plus_di = bar['plus_di']
            minus_di = bar['minus_di']
            
            if pd.isna(adx) or adx < self.p.adx_threshold:
                continue
            
            di_alignment_long = plus_di > minus_di
            di_alignment_short = minus_di > plus_di
            
            # Pre-session range (before today's session start)
            session_start_today = ts.normalize() + pd.Timedelta(hours=self.p.session_start_hour)
            pre_session = df[df.index < session_start_today].tail(self.p.lookback_bars)
            
            if len(pre_session) < self.p.lookback_bars // 2:
                continue
            
            range_high = pre_session['high'].max()
            range_low = pre_session['low'].min()
            range_pips = (range_high - range_low) / self.p.pip_value
            
            if range_pips / atr_pips < self.p.breakout_threshold_atr:
                continue
            
            price = bar['close']
            trade_date = ts.date()
            
            metadata_base = {
                "strategy": self.p.name,
                "trade_date": str(trade_date),
                "max_trades_per_day": self.p.max_trades_per_day,
                "session_range_high": range_high,
                "session_range_low": range_low,
                "atr_pips": round(atr_pips, 1),
                "max_bars_held": self.p.max_bars_held,
                "adx": round(adx, 2),
                "plus_di": round(plus_di, 2),
                "minus_di": round(minus_di, 2),
            }
            
            # Long breakout
            if price > range_high and di_alignment_long:
                direction = "LONG"
                
                # Check trade limits and cooldown
                if not self._can_trade_direction(trade_date, direction):
                    continue
                if self._is_in_cooldown(trade_date, direction, idx):
                    continue
                
                sl = self._apply_sl_bounds(price, price - self.p.atr_sl_multiplier * atr, is_long=True)
                tp = price + self.p.atr_tp_multiplier * atr
                
                signal = Signal(
                    strategy_name=self.name,
                    timestamp=ts,
                    symbol=self.p.symbol,
                    signal_type=SignalType.LONG,
                    entry_price=price,
                    stop_loss=sl,
                    take_profit=tp,
                    metadata={**metadata_base,
                              "reason": f"NY-London overlap upside breakout ({range_pips/atr_pips:.1f}×ATR)",
                              "breakout_distance_pips": round((price - range_high)/self.p.pip_value, 1)}
                )
                signals.append(signal)
                self._record_signal(trade_date, direction, ts, idx)
            
            # Short breakout
            elif price < range_low and di_alignment_short:
                direction = "SHORT"
                
                # Check trade limits and cooldown
                if not self._can_trade_direction(trade_date, direction):
                    continue
                if self._is_in_cooldown(trade_date, direction, idx):
                    continue
                
                sl = self._apply_sl_bounds(price, price + self.p.atr_sl_multiplier * atr, is_long=False)
                tp = price - self.p.atr_tp_multiplier * atr
                
                signal = Signal(
                    strategy_name=self.name,
                    timestamp=ts,
                    symbol=self.p.symbol,
                    signal_type=SignalType.SHORT,
                    entry_price=price,
                    stop_loss=sl,
                    take_profit=tp,
                    metadata={**metadata_base,
                              "reason": f"NY-London overlap downside breakout ({range_pips/atr_pips:.1f}×ATR)",
                              "breakout_distance_pips": round((range_low - price)/self.p.pip_value, 1)}
                )
                signals.append(signal)
                self._record_signal(trade_date, direction, ts, idx)
        
        return signals