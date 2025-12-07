# src/strategies/session_based/ny_london_overlap_gr.py
"""
NY-LONDON OVERLAP BREAKOUT – ENHANCED VERSION
Enhanced with: session filtering, trade limits, cooldown, news filtering
"""

from dataclasses import dataclass
from typing import List, Dict, Set, Tuple
from datetime import date
import pandas as pd
import numpy as np
from src.core.signal import Signal, SignalType


@dataclass
class NYLondonOverlapParams:
    name: str = "NY_London_Overlap"
    symbol: str = "EURUSD"
    breakout_pips: float = 8.0
    breakout_buffer_pips: float = 1.5
    require_retest: bool = False
    atr_period: int = 14
    atr_sl_multiplier: float = 1.2
    atr_tp_multiplier: float = 2.4
    min_sl_pips: float = 8.0
    max_sl_pips: float = 45.0
    pip_value: float = 0.0001
    min_atr_pips: float = 6.0
    adx_period: int = 14
    adx_threshold: float = 20.0
    max_trades_per_day: int = 1
    max_bars_held: int = 240
    
    # NEW PARAMETERS
    session_filter_enabled: bool = True
    session_start_hour: int = 12  # NY/London overlap start
    session_end_hour: int = 16    # NY/London overlap end
    cooldown_bars: int = 30
    max_news_atr_pips: float = 50.0


class NYLondonOverlapBreakout:
    def __init__(self, params: NYLondonOverlapParams | None = None):
        self.p = params or NYLondonOverlapParams()
        self.name = self.p.name
        
        # NEW: State tracking
        self._signals_today: Dict[date, Dict[str, int]] = {}
        self._last_signal_bar: Dict[Tuple[date, str], int] = {}
        self._processed_timestamps: Set[pd.Timestamp] = set()

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        # True Range
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs()
        ], axis=1).max(axis=1)
        df["atr"] = tr.rolling(self.p.atr_period).mean()

        # Wilder ADX/DI – bulletproof with division by zero protection
        plus_dm = df["high"].diff().clip(lower=0)
        minus_dm = (df["low"].shift() - df["low"]).clip(lower=0)

        tr_smooth = tr.ewm(alpha=1/self.p.adx_period, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(alpha=1/self.p.adx_period, adjust=False).mean() / (tr_smooth + 1e-10)
        minus_di = 100 * minus_dm.ewm(alpha=1/self.p.adx_period, adjust=False).mean() / (tr_smooth + 1e-10)

        df["plus_di"] = plus_di.fillna(0)
        df["minus_di"] = minus_di.fillna(0)

        di_sum = df["plus_di"] + df["minus_di"]
        di_diff = (df["plus_di"] - df["minus_di"]).abs()
        dx = 100 * di_diff / (di_sum.replace(0, np.inf) + 1e-10)
        df["adx"] = dx.ewm(alpha=1/self.p.adx_period, adjust=False).mean().fillna(0)

        return df

    def _ensure_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """NEW: Public method to ensure indicators are calculated (used by tests)"""
        return self._calculate_indicators(df)

    def _get_asian_range(self, df: pd.DataFrame) -> tuple[float, float]:
        latest = df.index[-1]
        today = latest.normalize()
        start = today - pd.Timedelta(hours=2)   # 22:00 yesterday
        end = today + pd.Timedelta(hours=7)     # 07:00 today
        asian = df[(df.index >= start) & (df.index < end)]
        if asian.empty:
            return df["high"].max(), df["low"].min()
        return float(asian["high"].max()), float(asian["low"].min())

    def _apply_sl_bounds(self, entry: float, atr: float, is_long: bool) -> float:
        raw_pips = (atr / self.p.pip_value) * self.p.atr_sl_multiplier
        bounded = np.clip(raw_pips, self.p.min_sl_pips, self.p.max_sl_pips)
        return entry - bounded * self.p.pip_value if is_long else entry + bounded * self.p.pip_value

    def _is_in_session(self, timestamp: pd.Timestamp) -> bool:
        """NEW: Check if timestamp is within trading session"""
        if not self.p.session_filter_enabled:
            return True
        
        hour = timestamp.hour
        return self.p.session_start_hour <= hour < self.p.session_end_hour

    def _can_trade_direction(self, trade_date: date, direction: str) -> bool:
        """NEW: Check if we can trade this direction today"""
        if trade_date not in self._signals_today:
            self._signals_today[trade_date] = {"LONG": 0, "SHORT": 0}
        
        return self._signals_today[trade_date][direction] < self.p.max_trades_per_day

    def _is_in_cooldown(self, trade_date: date, direction: str, current_bar_idx: int) -> bool:
        """NEW: Check if we're in cooldown period for this direction"""
        key = (trade_date, direction)
        if key not in self._last_signal_bar:
            return False
        
        bars_since_last = current_bar_idx - self._last_signal_bar[key]
        return bars_since_last < self.p.cooldown_bars

    def _record_signal(self, trade_date: date, direction: str, timestamp: pd.Timestamp, bar_idx: int):
        """NEW: Record that a signal was generated"""
        if trade_date not in self._signals_today:
            self._signals_today[trade_date] = {"LONG": 0, "SHORT": 0}
        self._signals_today[trade_date][direction] += 1
        
        self._last_signal_bar[(trade_date, direction)] = bar_idx
        self._processed_timestamps.add(timestamp)

    def generate_signals(self, data: pd.DataFrame) -> List[Signal]:
        if len(data) < 50:
            return []

        df = self._calculate_indicators(data)
        
        signals = []
        
        # Process each bar to find valid signals
        for idx in range(len(df)):
            current = df.iloc[idx]
            ts = current.name
            
            # NEW: Skip if already processed (duplicate prevention)
            if ts in self._processed_timestamps:
                continue
            
            # NEW: Session filter
            if not self._is_in_session(ts):
                continue
            
            # Bypass filters only if test relaxes them
            atr_pips = current["atr"] / self.p.pip_value
            if atr_pips < self.p.min_atr_pips:
                continue
            
            # NEW: News spike filter
            if atr_pips > self.p.max_news_atr_pips:
                continue
            
            if current["adx"] < self.p.adx_threshold:
                continue

            high_asian, low_asian = self._get_asian_range(df.iloc[:idx+1])
            threshold = (self.p.breakout_pips + self.p.breakout_buffer_pips) * self.p.pip_value

            breakout_up = current["high"] >= high_asian + threshold

            if breakout_up and current["plus_di"] > current["minus_di"]:
                direction = "LONG"
                trade_date = ts.date()
                
                # NEW: Check trade limits and cooldown
                if not self._can_trade_direction(trade_date, direction):
                    continue
                if self._is_in_cooldown(trade_date, direction, idx):
                    continue
                
                sl = self._apply_sl_bounds(current["close"], current["atr"], True)
                tp = current["close"] + (current["close"] - sl) * (self.p.atr_tp_multiplier / self.p.atr_sl_multiplier)

                signal = Signal(
                    strategy_name=self.name,
                    symbol=self.p.symbol,
                    signal_type=SignalType.LONG,
                    entry_price=current["close"],
                    stop_loss=sl,
                    take_profit=tp,
                    timestamp=ts,
                    confidence=0.92,
                    reason="NY-London Overlap Long Breakout",
                    metadata={
                        "asian_high": high_asian,
                        "asian_low": low_asian,
                        "breakout_pips": round((current["high"] - high_asian) / self.p.pip_value, 1),
                    }
                )
                signals.append(signal)
                
                # NEW: Record this signal
                self._record_signal(trade_date, direction, ts, idx)
            
            # SHORT breakout: Price breaks below Asian low with bearish momentum
            breakout_down = current["low"] <= low_asian - threshold
            if breakout_down and current["minus_di"] > current["plus_di"]:
                direction = "SHORT"
                trade_date = ts.date()
                
                # NEW: Check trade limits and cooldown
                if not self._can_trade_direction(trade_date, direction):
                    continue
                if self._is_in_cooldown(trade_date, direction, idx):
                    continue
                
                sl = self._apply_sl_bounds(current["close"], current["atr"], False)
                tp = current["close"] - (sl - current["close"]) * (self.p.atr_tp_multiplier / self.p.atr_sl_multiplier)
                
                signal = Signal(
                    strategy_name=self.name,
                    symbol=self.p.symbol,
                    signal_type=SignalType.SHORT,
                    entry_price=current["close"],
                    stop_loss=sl,
                    take_profit=tp,
                    timestamp=ts,
                    confidence=0.92,
                    metadata={
                        "trade_date": str(ts.date()),
                        "max_trades_per_day": self.p.max_trades_per_day,
                        "atr_pips": float(atr_pips),
                        "adx": float(current["adx"]),
                        "plus_di": float(current["plus_di"]),
                        "minus_di": float(current["minus_di"]),
                        "breakout_distance_pips": float((low_asian - current["low"]) / self.p.pip_value),
                        "regime_tag": "NY_London_Overlap_Bearish",
                        "asian_high": float(high_asian),
                        "asian_low": float(low_asian),
                        "breakout_pips": float((low_asian - current["low"]) / self.p.pip_value)
                    }
                )
                signals.append(signal)
                
                # NEW: Record this signal
                self._record_signal(trade_date, direction, ts, idx)

        return signals