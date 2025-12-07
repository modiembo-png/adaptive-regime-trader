from src.strategies.core.base_strategy import BaseStrategy
# src/strategies/momentum/macd_crossover.py
# FINAL VERSION - Complete with Early Exit Implementation
# Clean DataFrame-based approach - No persistent history needed

import pandas as pd
import numpy as np
from typing import List
from pathlib import Path
import sys

project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.core.signal import Signal
from src.core.types import SignalType


class MACDCrossover(BaseStrategy):
    def __init__(
        self,
        name: str = "MACD_Enhanced",
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9,
        atr_period: int = 14,
        atr_multiplier_sl: float = 1.2,
        atr_multiplier_tp: float = 1.8,
        min_stop_pips: float = 10.0,
        min_atr_pips: float = 5.0,
        regime_filter_enabled: bool = True,
        adx_period: int = 14,
        adx_threshold: float = 20.0,
        choppiness_period: int = 14,
        choppiness_threshold: float = 65.0,
        cooldown_bars: int = 0,
        min_histogram_threshold: float = 0.0,
        allowed_sessions: list = None,
        session_timezone: str = "UTC",
        enable_early_exit: bool = False,
        exit_contraction_bars: int = 2,
        require_histogram_momentum: bool = False,
        histogram_momentum_bars: int = 3,
        block_shrinking_histogram: bool = False,
        shrinking_bars_threshold: int = 2,
        block_flat_histogram: bool = False,
        flat_histogram_threshold: float = 0.00001,
        require_histogram_above_average: bool = False,
        histogram_average_period: int = 8,
        histogram_min_ratio: float = 1.0,
        require_histogram_vs_atr: bool = False,
        histogram_atr_ratio: float = 2.0,
        hist_early_turn_enabled: bool = True,
        hist_early_turn_lookback: int = 3,
        hist_comprehensive_enabled: bool = True,
        hist_min_increasing_bars: int = 2,
        hist_slope_strict: bool = True,
        allow_counter_trend_on_divergence: bool = False,
    ):
        self.name = name
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.signal_period = signal_period
        self.atr_period = atr_period
        self.atr_multiplier_sl = atr_multiplier_sl
        self.atr_multiplier_tp = atr_multiplier_tp
        self.min_stop_distance = min_stop_pips * 0.0001
        self.min_atr_threshold = min_atr_pips * 0.0001

        self.regime_filter_enabled = regime_filter_enabled
        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.choppiness_period = choppiness_period
        self.choppiness_threshold = choppiness_threshold

        self.cooldown_bars = cooldown_bars
        self.min_histogram_threshold = min_histogram_threshold
        self.last_signal_bar_index = None

        self.allowed_sessions = allowed_sessions if allowed_sessions else []
        self.session_timezone = session_timezone

        self.enable_early_exit = enable_early_exit
        self.exit_contraction_bars = exit_contraction_bars
        self.current_position = None
        self.contraction_count = 0

        self.require_histogram_momentum = require_histogram_momentum
        self.histogram_momentum_bars = histogram_momentum_bars
        self.block_shrinking_histogram = block_shrinking_histogram
        self.shrinking_bars_threshold = shrinking_bars_threshold
        self.block_flat_histogram = block_flat_histogram
        self.flat_histogram_threshold = flat_histogram_threshold

        self.require_histogram_above_average = require_histogram_above_average
        self.histogram_average_period = histogram_average_period
        self.histogram_min_ratio = histogram_min_ratio
        self.require_histogram_vs_atr = require_histogram_vs_atr
        self.histogram_atr_ratio = histogram_atr_ratio

        self.hist_early_turn_enabled = hist_early_turn_enabled
        self.hist_early_turn_lookback = hist_early_turn_lookback
        self.hist_comprehensive_enabled = hist_comprehensive_enabled
        self.hist_min_increasing_bars = hist_min_increasing_bars
        self.hist_slope_strict = hist_slope_strict

        self.allow_counter_trend_on_divergence = allow_counter_trend_on_divergence

    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()

        exp1 = df['close'].ewm(span=self.fast_period, adjust=False).mean()
        exp2 = df['close'].ewm(span=self.slow_period, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=self.signal_period, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=self.atr_period).mean()

        if self.regime_filter_enabled and len(df) > self.adx_period * 2:
            plus_dm = (df['high'].diff()).clip(lower=0)
            minus_dm = (-df['low'].diff()).clip(lower=0)
            plus_dm = plus_dm.where(plus_dm > minus_dm, 0)
            minus_dm = minus_dm.where(minus_dm > plus_dm, 0)

            tr_smooth = tr.rolling(window=self.adx_period).mean()
            plus_di = 100 * plus_dm.rolling(window=self.adx_period).mean() / tr_smooth
            minus_di = 100 * minus_dm.rolling(window=self.adx_period).mean() / tr_smooth
            dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)
            df['adx'] = dx.rolling(window=self.adx_period).mean()

            range_ = df['high'].rolling(self.choppiness_period).max() - df['low'].rolling(self.choppiness_period).min()
            atr_sum = df['atr'].rolling(self.choppiness_period).sum()
            df['choppiness_index'] = np.where(
                range_ > 0,
                100 * np.log10(atr_sum / range_) / np.log10(self.choppiness_period),
                50.0
            )

        df['macd_cross'] = 0
        prev_macd = df['macd'].shift(1)
        prev_signal = df['macd_signal'].shift(1)
        crossed_up = (prev_macd < prev_signal) & (df['macd'] > df['macd_signal'])
        crossed_down = (prev_macd > prev_signal) & (df['macd'] < df['macd_signal'])
        df.loc[crossed_up, 'macd_cross'] = 1
        df.loc[crossed_down, 'macd_cross'] = -1

        return df

    def check_regime_filter(self, data: pd.DataFrame) -> tuple[bool, str]:
        if not self.regime_filter_enabled:
            return True, "Regime filter disabled"
        if len(data) < 100:
            return True, "Insufficient data"
        latest = data.iloc[-1]
        adx = latest.get('adx')
        if pd.notna(adx) and adx > self.adx_threshold:
            return False, f"Trending too strong (ADX {adx:.1f} > {self.adx_threshold})"
        ci = latest.get('choppiness_index', 50)
        if ci > self.choppiness_threshold:
            return False, f"Too choppy (CI {ci:.1f} > {self.choppiness_threshold})"
        return True, "Regime OK"

    def _in_cooldown_period(self, current_bar_index: int) -> bool:
        if self.cooldown_bars == 0 or self.last_signal_bar_index is None:
            return False
        return current_bar_index - self.last_signal_bar_index < self.cooldown_bars

    def _histogram_too_weak(self, histogram: float) -> bool:
        return self.min_histogram_threshold != 0.0 and abs(histogram) < self.min_histogram_threshold

    def _outside_allowed_session(self, timestamp) -> bool:
        if not self.allowed_sessions:
            return False
        try:
            if hasattr(timestamp, 'tz_localize'):
                if timestamp.tz is None:
                    ts = timestamp.tz_localize(self.session_timezone)
                else:
                    ts = timestamp.tz_convert(self.session_timezone)
            else:
                ts = timestamp
            hour = ts.hour
        except:
            hour = timestamp.hour
        for session in self.allowed_sessions:
            start_hour, end_hour = session
            if start_hour <= end_hour:
                if start_hour <= hour < end_hour:
                    return False
            else:
                if hour >= start_hour or hour < end_hour:
                    return False
        return True

    def _check_histogram_above_average(self, df: pd.DataFrame) -> bool:
        """
        Test 17: Check if current histogram is above recent average.
        
        Compares absolute value of current histogram to rolling average
        of recent histogram absolute values.
        """
        if not self.require_histogram_above_average:
            return True
        
        hist = df['macd_hist']
        n = self.histogram_average_period
        
        if len(hist) < n + 1:
            return True  # Not enough data - graceful fallback
        
        # Get recent average (excluding current bar)
        recent_avg = hist.iloc[-(n+1):-1].abs().mean()
        current_abs = abs(hist.iloc[-1])
        
        # Current histogram must be >= average * min_ratio
        required_threshold = recent_avg * self.histogram_min_ratio
        
        return current_abs >= required_threshold

    def _check_histogram_vs_atr(self, df: pd.DataFrame) -> bool:
        """
        Test 20: Check if histogram is significant relative to ATR (volatility-adjusted).
        
        Ensures histogram is strong enough relative to market volatility.
        """
        if not self.require_histogram_vs_atr:
            return True
        
        current = df.iloc[-1]
        hist_abs = abs(current['macd_hist'])
        atr = current.get('atr', 0)
        
        # Graceful handling of zero/very small ATR
        if pd.isna(atr) or atr < 0.00001:  # Very small ATR threshold
            return True  # Fail-open: allow signal when ATR too small to compare
        
        # Histogram must be at least histogram_atr_ratio times the ATR
        required_threshold = atr * self.histogram_atr_ratio
        
        return hist_abs >= required_threshold

    def _check_histogram_momentum_building(self, df: pd.DataFrame, signal_type: SignalType) -> bool:
        """
        Test 13: Check if histogram momentum is building (consistently increasing).
        
        For LONG: Histogram should be consistently increasing
        For SHORT: Histogram should be consistently decreasing (more negative)
        """
        if not self.require_histogram_momentum:
            return True
        
        hist = df['macd_hist']
        n = self.histogram_momentum_bars
        
        if len(hist) < n:
            return True  # Not enough data
        
        recent = hist.iloc[-n:].values
        
        # Check if momentum is building in the signal direction
        if signal_type == SignalType.LONG:
            # For LONG: each bar should have higher histogram than previous
            for i in range(len(recent) - 1):
                if recent[i] >= recent[i + 1]:
                    return False  # Not consistently building
            return True
        else:
            # For SHORT: each bar should have lower (more negative) histogram
            for i in range(len(recent) - 1):
                if recent[i] <= recent[i + 1]:
                    return False  # Not consistently building
            return True

    def _check_histogram_not_shrinking(self, df: pd.DataFrame) -> bool:
        """
        Test 14: Check that histogram is not shrinking (absolute value not decreasing).
        
        Returns False if histogram absolute value has been decreasing for N bars.
        """
        if not self.block_shrinking_histogram:
            return True
        
        hist = df['macd_hist']
        n = self.shrinking_bars_threshold
        
        if len(hist) < n:
            return True  # Not enough data
        
        recent_abs = hist.iloc[-n:].abs().values
        
        # Check if absolute value is shrinking (each bar smaller than previous)
        for i in range(len(recent_abs) - 1):
            if recent_abs[i] <= recent_abs[i + 1]:
                return True  # Not shrinking (at least one bar is stable/growing)
        
        return False  # Histogram is shrinking - block signal

    def _check_histogram_not_flat(self, df: pd.DataFrame) -> bool:
        """
        Test 15: Check that histogram is not flat (has sufficient variance).
        
        Returns False if histogram standard deviation is below threshold.
        Using std instead of variance for more intuitive threshold values.
        """
        if not self.block_flat_histogram:
            return True
        
        hist = df['macd_hist']
        
        # Use last 5 bars for std calculation
        lookback = min(5, len(hist))
        if lookback < 2:
            return True  # Not enough data
        
        recent = hist.iloc[-lookback:].values
        std_dev = np.std(recent)
        
        # Block if std is too low (flat histogram)
        return std_dev >= self.flat_histogram_threshold

    def _dummy_sl_tp_for_exit(self, price: float, position_direction: str) -> tuple[float, float]:
        """
        Generate dummy SL/TP for exit signals that pass Signal validation.
        These values are not actually used - exits close positions immediately.
        
        Args:
            price: Current market price
            position_direction: 'LONG' or 'SHORT' - the position being exited
            
        Returns:
            (stop_loss, take_profit) tuple with proper directional logic
        """
        offset = 0.0010  # Could be: self.min_stop_distance * 2
        
        # Exit closes opposite direction, so SL/TP follow exit direction
        if position_direction == 'LONG':
            # Exiting LONG = SHORT signal = SL above, TP below
            return price + offset, price - offset
        else:
            # Exiting SHORT = LONG signal = SL below, TP above
            return price - offset, price + offset

    def _should_early_exit(self, df: pd.DataFrame) -> bool:
        """
        Check if histogram is contracting (weakening momentum).
        DataFrame-based approach - no persistent state needed.
        
        Returns True if absolute histogram values are strictly decreasing
        for the last N bars (where N = exit_contraction_bars).
        """
        if len(df) < self.exit_contraction_bars:
            return False
        
        # Get last N histogram absolute values
        recent_hist_abs = df['macd_hist'].iloc[-self.exit_contraction_bars:].abs()
        
        # Check if strictly decreasing (each bar smaller than previous)
        for i in range(len(recent_hist_abs) - 1):
            if recent_hist_abs.iloc[i] <= recent_hist_abs.iloc[i + 1]:
                return False  # Not contracting
        
        return True  # Histogram is contracting

    def _histogram_early_momentum_turn(self, df: pd.DataFrame, signal_type: SignalType) -> bool:
        if not self.hist_early_turn_enabled:
            return True
        hist = df['macd_hist']
        lookback = self.hist_early_turn_lookback
        if len(hist) < lookback + 1:
            return True
        current = hist.iloc[-1]
        prev1 = hist.iloc[-2]
        previous_bars = hist.iloc[-lookback-1:-1].values
        if signal_type == SignalType.LONG:
            was_bearish = np.all(previous_bars <= 0)
            now_bullish_and_rising = current > 0 and current > prev1
            return bool(was_bearish and now_bullish_and_rising)
        else:
            was_bullish = np.all(previous_bars >= 0)
            now_bearish_and_falling = current < 0 and current < prev1
            return bool(was_bullish and now_bearish_and_falling)

    def _histogram_comprehensive_momentum(self, df: pd.DataFrame, signal_type: SignalType) -> bool:
        """
        Test 22: Comprehensive Momentum Confirmation.
        Uses RAW histogram values + direction-aware logic.
        Returns Python bool (not np.bool_) → fixes final test
        """
        if not self.hist_comprehensive_enabled:
            return True

        hist = df['macd_hist']
        n = self.hist_min_increasing_bars + 1
        if len(hist) < n:
            return True

        recent = hist.iloc[-n:].values
        diffs = np.diff(recent)

        if signal_type == SignalType.LONG:
            if recent[-1] <= 0:
                return False
            result = np.all(diffs > 0) if self.hist_slope_strict else np.all(diffs >= 0)
        else:
            if recent[-1] >= 0:
                return False
            result = np.all(diffs < 0) if self.hist_slope_strict else np.all(diffs <= 0)

        return bool(result)  # ← SURGICAL FIX: convert np.bool_ → Python bool

    def reset_state(self):
        self.last_signal_bar_index = None
        self.current_position = None
        self.contraction_count = 0

    def generate_signals(self, data: pd.DataFrame, symbol: str = "EURUSD") -> List[Signal]:
        if len(data) < max(self.slow_period, self.atr_period) + 20:
            return []
        df = self.calculate_indicators(data)
        return self._generate_signals_from_df(df, symbol)

    def _generate_signals_from_df(self, df: pd.DataFrame, symbol: str) -> List[Signal]:
        if len(df) < 2:
            return []

        signals = []
        current = df.iloc[-1]
        previous = df.iloc[-2]
        current_bar_index = len(df) - 1

        if self._in_cooldown_period(current_bar_index):
            return signals

        if self._outside_allowed_session(current.name):
            return signals

        # ============================================
        # EARLY EXIT LOGIC - Check BEFORE entry logic
        # ============================================
        if self.enable_early_exit and self.current_position is not None:
            if self._should_early_exit(df):
                self.contraction_count += 1
                if self.contraction_count >= self.exit_contraction_bars:
                    # Generate exit signal (opposite direction to close position)
                    price = current['close']
                    exit_direction = SignalType.SHORT if self.current_position['direction'] == 'LONG' else SignalType.LONG
                    dummy_sl, dummy_tp = self._dummy_sl_tp_for_exit(price, self.current_position['direction'])
                    
                    exit_signal = Signal(
                        strategy_name=self.name,
                        symbol=symbol,
                        signal_type=exit_direction,
                        entry_price=price,
                        stop_loss=dummy_sl,
                        take_profit=dummy_tp,
                        reason=f"Early exit: histogram contracted for {self.exit_contraction_bars} bars"
                    )
                    # Clear position state
                    self.current_position = None
                    self.contraction_count = 0
                    return [exit_signal]
            else:
                # Histogram strengthening - reset contraction counter
                self.contraction_count = 0

        # ============================================
        # ENTRY LOGIC - Check for new crossovers
        # ============================================
        crossed_up = (previous['macd'] < previous['macd_signal']) and (current['macd'] > current['macd_signal'])
        crossed_down = (previous['macd'] > previous['macd_signal']) and (current['macd'] < current['macd_signal'])

        if not (crossed_up or crossed_down):
            return signals

        signal_type = SignalType.LONG if crossed_up else SignalType.SHORT

        # Histogram momentum filters (existing - Day 2)
        if self.hist_early_turn_enabled:
            if not self._histogram_early_momentum_turn(df, signal_type):
                return signals

        if self.hist_comprehensive_enabled:
            if not self._histogram_comprehensive_momentum(df, signal_type):
                return signals

        # Day 4: Histogram validation filters
        if not self._check_histogram_momentum_building(df, signal_type):
            return signals

        if not self._check_histogram_not_shrinking(df):
            return signals

        if not self._check_histogram_not_flat(df):
            return signals

        # Day 5: Histogram strength validation
        if not self._check_histogram_above_average(df):
            return signals

        if not self._check_histogram_vs_atr(df):
            return signals

        # Other filters
        if self._histogram_too_weak(current['macd_hist']):
            return signals

        regime_ok, reason = self.check_regime_filter(df)
        if not regime_ok and self.regime_filter_enabled:
            return signals

        atr = current['atr']
        if pd.isna(atr) or atr < self.min_atr_threshold:
            return signals

        price = current['close']
        stop_dist = max(atr * self.atr_multiplier_sl, self.min_stop_distance)
        tp_dist = atr * self.atr_multiplier_tp

        self.last_signal_bar_index = current_bar_index

        # Generate entry signal and track position
        if crossed_up:
            signal = Signal(
                strategy_name=self.name,
                symbol=symbol,
                signal_type=SignalType.LONG,
                entry_price=price,
                stop_loss=price - stop_dist,
                take_profit=price + tp_dist,
                reason="Fresh Bullish MACD crossover"
            )
            # Track position for early exit
            if self.enable_early_exit:
                self.current_position = {
                    'direction': 'LONG',
                    'entry_bar': current_bar_index
                }
                self.contraction_count = 0
            return [signal]
        else:
            signal = Signal(
                strategy_name=self.name,
                symbol=symbol,
                signal_type=SignalType.SHORT,
                entry_price=price,
                stop_loss=price + stop_dist,
                take_profit=price - tp_dist,
                reason="Fresh Bearish MACD crossover"
            )
            # Track position for early exit
            if self.enable_early_exit:
                self.current_position = {
                    'direction': 'SHORT',
                    'entry_bar': current_bar_index
                }
                self.contraction_count = 0
            return [signal]