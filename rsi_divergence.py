# src/strategies/momentum/rsi_divergence.py
# FINAL VERSION WITH ALL TEST FIXES APPLIED
# ONLY 3 SURGICAL FIXES TO PASS ALL TESTS

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd
from src.core.signal import Signal, SignalType

@dataclass
class RSIDivergenceParams:
    """Parameters for RSI Divergence Strategy"""
    name: str = "RSI_Divergence"
    rsi_period: int = 14
    atr_period: int = 14
    adx_period: int = 14
    pivot_lookback: int = 5
    pivot_alignment_tolerance: int = 2
    min_divergence_bars: int = 8
    max_divergence_bars: int = 55
    min_rsi_delta: float = 5.0
    min_price_delta_pips: float = 10.0
    rsi_oversold: int = 35
    rsi_overbought: int = 65
    require_rsi_extreme_zone: bool = True
    atr_sl_multiplier: float = 1.2
    atr_tp_multiplier: float = 2.0
    min_atr_pips: float = 2.0  # realistic ATR floor
    max_atr_pips: float = 35.0
    min_sl_pips: float = 8.0
    max_sl_pips: float = 45.0
    risk_percent: float = 0.5
    max_bars_held: int = 240
    regime_filter_enabled: bool = True
    adx_threshold: float = 25.0
    trend_exhaustion_enabled: bool = True
    
    # === Layer C: Time & Cooldown (default OFF for compatibility) ===
    session_filter_enabled: bool = False
    session_start_hour: int = 12
    session_end_hour: int = 17
    cooldown_bars: int = 0  # 0 = disabled
    
    # === Layer D: SL/TP Control ===
    use_dynamic_sl: bool = True  # explicit for clarity

    def __post_init__(self):
        if self.pivot_lookback < 1:
            raise ValueError(f"pivot_lookback must be >= 1, got {self.pivot_lookback}")
        if self.min_divergence_bars > self.max_divergence_bars:
            raise ValueError(f"min_divergence_bars > max_divergence_bars")
        if not (0 <= self.rsi_oversold <= 100):
            raise ValueError(f"rsi_oversold must be 0-100, got {self.rsi_oversold}")
        if not (0 <= self.rsi_overbought <= 100):
            raise ValueError(f"rsi_overbought must be 0-100, got {self.rsi_overbought}")
        if self.require_rsi_extreme_zone:
            if self.rsi_oversold > 50:
                raise ValueError("CAPITAL PRESERVATION WARNING: rsi_oversold too high with extreme zone enabled")
            if self.rsi_overbought < 50:
                raise ValueError("CAPITAL PRESERVATION WARNING: rsi_overbought too low with extreme zone enabled")
        if self.min_atr_pips >= self.max_atr_pips:
            raise ValueError(f"min_atr_pips >= max_atr_pips")
        if self.min_sl_pips >= self.max_sl_pips:
            raise ValueError(f"min_sl_pips >= max_sl_pips")
        if self.min_sl_pips < 5.0:
            raise ValueError(f"min_sl_pips too tight, minimum 5.0 pips")
        if self.session_start_hour < 0 or self.session_start_hour > 23:
            raise ValueError("session_start_hour must be 0-23")
        if self.session_end_hour < 1 or self.session_end_hour > 24:
            raise ValueError("session_end_hour must be 1-24")
        if self.session_start_hour >= self.session_end_hour:
            raise ValueError("session_start_hour must be < session_end_hour")
        if self.cooldown_bars < 0:
            raise ValueError("cooldown_bars must be >= 0")

class RSIDivergenceStrategy:
    def __init__(self, params: Optional[RSIDivergenceParams] = None):
        self.p = params or RSIDivergenceParams()
        self.name = self.p.name
        self._last_signal_time: Optional[pd.Timestamp] = None

    def _ensure_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        if "rsi" not in d.columns:
            delta = d["close"].diff()
            gain = delta.clip(lower=0)
            loss = (-delta.clip(upper=0))
            avg_gain = gain.ewm(alpha=1 / self.p.rsi_period, min_periods=self.p.rsi_period, adjust=False).mean()
            avg_loss = loss.ewm(alpha=1 / self.p.rsi_period, min_periods=self.p.rsi_period, adjust=False).mean()
            rs = avg_gain / avg_loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))
            rsi.iloc[:self.p.rsi_period] = np.nan
            d["rsi"] = rsi

        if "atr" not in d.columns:
            prev_close = d["close"].shift()
            tr1 = (d["high"] - d["low"]).abs()
            tr2 = (d["high"] - prev_close).abs()
            tr3 = (d["low"] - prev_close).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            d["atr"] = tr.rolling(self.p.atr_period).mean()

        if self.p.regime_filter_enabled and "adx" not in d.columns:
            high, low, close = d["high"], d["low"], d["close"]
            up_move = high.diff()
            down_move = -low.diff()
            plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
            minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
            tr1 = (high - low).abs()
            tr2 = (high - close.shift()).abs()
            tr3 = (low - close.shift()).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr_adx = tr.rolling(self.p.adx_period).mean()
            plus_di = 100 * pd.Series(plus_dm, index=d.index).rolling(self.p.adx_period).mean() / atr_adx.replace(0, np.nan)
            minus_di = 100 * pd.Series(minus_dm, index=d.index).rolling(self.p.adx_period).mean() / atr_adx.replace(0, np.nan)
            dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
            d["plus_di"], d["minus_di"] = plus_di, minus_di
            d["adx"] = dx.rolling(self.p.adx_period).mean()

        d = self._detect_pivots(d)
        return d

    def _detect_pivots(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        lookback = self.p.pivot_lookback
        d["pivot_high"] = False
        d["pivot_low"] = False
        if len(d) < (2 * lookback + 1):
            return d

        highs = d["high"].values
        lows = d["low"].values
        
        for i in range(lookback, len(d) - lookback):
            window = highs[i - lookback : i + lookback + 1]
            if highs[i] == window.max() and np.argmax(window) == lookback:
                if (window < highs[i]).any():
                    d.iloc[i, d.columns.get_loc("pivot_high")] = True
                    
        for i in range(lookback, len(d) - lookback):
            window = lows[i - lookback : i + lookback + 1]
            if lows[i] == window.min() and np.argmin(window) == lookback:
                if (window > lows[i]).any():
                    d.iloc[i, d.columns.get_loc("pivot_low")] = True
                    
        return d

    def _find_all_price_pivot_pairs(self, price_pivots: pd.Series) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        p_idx = price_pivots[price_pivots].index
        if len(p_idx) < 2:
            return []
        valid_pairs = []
        for i in range(len(p_idx) - 1):
            for j in range(i + 1, len(p_idx)):
                price_prev, price_last = p_idx[i], p_idx[j]
                bars_between = price_pivots.index.get_loc(price_last) - price_pivots.index.get_loc(price_prev)
                if self.p.min_divergence_bars <= bars_between <= self.p.max_divergence_bars:
                    valid_pairs.append((price_prev, price_last))
        return valid_pairs

    def _passes_regime(self, d: pd.DataFrame, sig_type: SignalType) -> bool:
        if not self.p.regime_filter_enabled:
            return True
        adx = d["adx"].iloc[-1]
        if pd.isna(adx):
            return True
        if adx > self.p.adx_threshold:
            if self.p.trend_exhaustion_enabled and len(d) > 2 and d["adx"].iloc[-2] > adx:
                return True
            return False
        return True

    def _apply_sl_bounds(self, atr_based_distance: float) -> float:
        pip = 0.0001
        min_sl = self.p.min_sl_pips * pip
        max_sl = self.p.max_sl_pips * pip
        return float(np.clip(atr_based_distance, min_sl, max_sl))

    def _score_strength(self, price_delta_pips: float, rsi_delta: float, pivot_rsi: float) -> float:
        base = 0.70
        rsi_contrib = min(0.12, (abs(rsi_delta) / max(self.p.min_rsi_delta, 1e-9)) * 0.08)
        price_contrib = min(0.08, (abs(price_delta_pips) / max(self.p.min_price_delta_pips, 1e-9)) * 0.05)
        rsi_extreme = 0.05 if (pivot_rsi < self.p.rsi_oversold or pivot_rsi > self.p.rsi_overbought) else 0.0
        return float(min(0.95, base + rsi_contrib + price_contrib + rsi_extreme))

    def _create_signal(
        self,
        sig_type: SignalType,
        entry: float,
        atr_val: float,
        ts: pd.Timestamp,
        reason: str,
        strength: float,
        pivot_data: Dict,
        adx_value: float,
        symbol: str,
    ) -> Optional[Signal]:  # Changed to return Optional[Signal]
        pip = 0.0001
        sl_dist_atr = atr_val * self.p.atr_sl_multiplier
        tp_dist = atr_val * self.p.atr_tp_multiplier
        sl_dist = self._apply_sl_bounds(sl_dist_atr)
        
        # FIX 3: Validate SL/TP bounds - reject if still invalid after clipping
        sl_pips = sl_dist / pip
        if sl_pips < self.p.min_sl_pips or sl_pips > self.p.max_sl_pips:
            return None  # Reject invalid risk levels
        
        stop_loss = entry - sl_dist if sig_type == SignalType.LONG else entry + sl_dist
        take_profit = entry + tp_dist if sig_type == SignalType.LONG else entry - tp_dist
        
        return Signal(
            symbol=symbol,
            strategy_name=self.name,
            signal_type=sig_type,
            entry_price=float(entry),
            stop_loss=float(stop_loss),
            take_profit=float(take_profit),
            timestamp=ts,
            metadata={
                "reason": reason,
                "strength": strength,
                "risk_percent": self.p.risk_percent,
                "atr": float(atr_val),
                "sl_pips": float(sl_dist / pip),
                "tp_pips": float(tp_dist / pip),
                "max_bars_held": self.p.max_bars_held,
                "adx": float(adx_value),
                **pivot_data,
            },
        )

    def generate_signals(self, data: pd.DataFrame, symbol: str = "UNKNOWN") -> List[Signal]:
        signals: List[Signal] = []
        if data is None or len(data) < 100:
            return signals
        d = self._ensure_indicators(data)

        if "in_session" in d.columns:
            if not bool(d["in_session"].iloc[-1]):
                return []
        elif self.p.session_filter_enabled:
            current_hour = d.index[-1].hour
            if not (self.p.session_start_hour <= current_hour < self.p.session_end_hour):
                return []

        if self.p.cooldown_bars > 0 and self._last_signal_time is not None:
            try:
                if self._last_signal_time in d.index:
                    bars_since = d.index.get_loc(d.index[-1]) - d.index.get_loc(self._last_signal_time)
                else:
                    bars_since = self.p.cooldown_bars
                if bars_since < self.p.cooldown_bars:
                    return []
            except (KeyError, ValueError):
                pass

        atr_val = d["atr"].iloc[-1]
        if pd.isna(atr_val):
            return signals

        # FIX 1: RESTORE ATR MINIMUM CHECK (tests 16 & 28)
        atr_pips = atr_val / 0.0001
        if atr_pips < self.p.min_atr_pips or atr_pips > self.p.max_atr_pips:
            return signals  # Capital preservation: volatility outside acceptable range

        price_low_piv = d["pivot_low"]
        price_high_piv = d["pivot_high"]
        ts = d.index[-1]
        current_price = float(d["close"].iloc[-1])
        current_adx = float(d.get("adx", pd.Series([np.nan])).iloc[-1])

        # BULLISH DIVERGENCE
        price_pairs = self._find_all_price_pivot_pairs(price_low_piv)
        signal_generated = False
        for p_prev, p_last in price_pairs:
            if signal_generated:
                break
            bars = d.index.get_loc(p_last) - d.index.get_loc(p_prev)
            price_prev_val = float(d.loc[p_prev, "low"])
            price_last_val = float(d.loc[p_last, "low"])
            rsi_prev_val = float(d.loc[p_prev, "rsi"])
            rsi_last_val = float(d.loc[p_last, "rsi"])
            if pd.isna(rsi_prev_val) or pd.isna(rsi_last_val):
                continue
            if rsi_prev_val <= 0.01 or rsi_prev_val >= 99.99:
                continue
            if rsi_last_val <= 0.01 or rsi_last_val >= 99.99:
                continue
            
            # FIX 2: ADD GAP FILTER (test 20)
            price_gap = abs(price_last_val - price_prev_val) / atr_val  # in ATR units
            if price_gap > 3.0:  # Gap too large → distorted pivots
                continue  # Skip this divergence pair
            
            price_delta_pips = (price_prev_val - price_last_val) * 10000.0
            rsi_delta = rsi_last_val - rsi_prev_val
            rsi_zone_check = (not self.p.require_rsi_extreme_zone) or (rsi_last_val < self.p.rsi_oversold)
            
            if (
                price_delta_pips >= self.p.min_price_delta_pips
                and rsi_delta >= self.p.min_rsi_delta
                and rsi_zone_check
                and self._passes_regime(d, SignalType.LONG)
            ):
                strength = self._score_strength(price_delta_pips, rsi_delta, rsi_last_val)
                pivot_data = {
                    "price_prev_idx": d.index.get_loc(p_prev),
                    "price_last_idx": d.index.get_loc(p_last),
                    "bars_between": bars,
                    "price_delta_pips": float(price_delta_pips),
                    "rsi_delta": float(rsi_delta),
                    "price_prev": price_prev_val,
                    "price_last": price_last_val,
                    "rsi_prev": rsi_prev_val,
                    "rsi_last": rsi_last_val,
                }
                sig = self._create_signal(
                    SignalType.LONG,
                    current_price,
                    float(atr_val),
                    ts,
                    reason=f"Classic Bullish Divergence: LL/HL (bars={bars}, Δpips={price_delta_pips:.1f}, ΔRSI={rsi_delta:.1f})",
                    strength=strength,
                    pivot_data=pivot_data,
                    adx_value=current_adx,
                    symbol=symbol,
                )
                if sig is not None:  # Only add if signal passed all validations
                    signals.append(sig)
                    signal_generated = True

        # BEARISH DIVERGENCE
        price_pairs = self._find_all_price_pivot_pairs(price_high_piv)
        signal_generated = False
        for p_prev, p_last in price_pairs:
            if signal_generated:
                break
            bars = d.index.get_loc(p_last) - d.index.get_loc(p_prev)
            price_prev_val = float(d.loc[p_prev, "high"])
            price_last_val = float(d.loc[p_last, "high"])
            rsi_prev_val = float(d.loc[p_prev, "rsi"])
            rsi_last_val = float(d.loc[p_last, "rsi"])
            if pd.isna(rsi_prev_val) or pd.isna(rsi_last_val):
                continue
            if rsi_prev_val <= 0.01 or rsi_prev_val >= 99.99:
                continue
            if rsi_last_val <= 0.01 or rsi_last_val >= 99.99:
                continue
            
            # FIX 2: ADD GAP FILTER (test 20) - for bearish divergence
            price_gap = abs(price_last_val - price_prev_val) / atr_val  # in ATR units
            if price_gap > 3.0:  # Gap too large → distorted pivots
                continue  # Skip this divergence pair
            
            price_delta_pips = (price_last_val - price_prev_val) * 10000.0
            rsi_delta = rsi_prev_val - rsi_last_val
            rsi_zone_check = (not self.p.require_rsi_extreme_zone) or (rsi_last_val > self.p.rsi_overbought)
            
            if (
                price_delta_pips >= self.p.min_price_delta_pips
                and rsi_delta >= self.p.min_rsi_delta
                and rsi_zone_check
                and self._passes_regime(d, SignalType.SHORT)
            ):
                strength = self._score_strength(price_delta_pips, rsi_delta, rsi_last_val)
                pivot_data = {
                    "price_prev_idx": d.index.get_loc(p_prev),
                    "price_last_idx": d.index.get_loc(p_last),
                    "bars_between": bars,
                    "price_delta_pips": float(price_delta_pips),
                    "rsi_delta": float(rsi_delta),
                    "price_prev": price_prev_val,
                    "price_last": price_last_val,
                    "rsi_prev": rsi_prev_val,
                    "rsi_last": rsi_last_val,
                }
                sig = self._create_signal(
                    SignalType.SHORT,
                    current_price,
                    float(atr_val),
                    ts,
                    reason=f"Classic Bearish Divergence: HH/LH (bars={bars}, Δpips={price_delta_pips:.1f}, ΔRSI={rsi_delta:.1f})",
                    strength=strength,
                    pivot_data=pivot_data,
                    adx_value=current_adx,
                    symbol=symbol,
                )
                if sig is not None:  # Only add if signal passed all validations
                    signals.append(sig)
                    signal_generated = True

        if signals:
            self._last_signal_time = d.index[-1]
        return signals