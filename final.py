import pandas as pd
import numpy as np
from numba import jit, prange
import warnings
import logging
import time
import os
from typing import Dict, List, Tuple, Optional, Iterable
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp
import argparse
import csv
import json
import platform
import subprocess
from pathlib import Path
try:
    import matplotlib.pyplot as plt  # type: ignore
except Exception:
    plt = None

# Cache manager
from preprocess_cache import PreprocessCacheManager

# Global config
warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Resolve base directory (for local datasets)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from contextlib import contextmanager


@contextmanager
def timer(name: str, rec: Dict[str, float]):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        rec[name] = rec.get(name, 0.0) + (time.perf_counter() - t0)


class PhaseTimers:
    def __init__(self):
        self.rec: Dict[str, float] = {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def set_numba_threads(num_threads: int) -> int:
    """Best-effort set Numba threads without mutating environment at runtime.
    Returns the actual number of threads reported by Numba if available, otherwise the requested value.
    """
    try:
        from numba import set_num_threads, get_num_threads  # type: ignore
        # Only use API; do NOT change NUMBA_NUM_THREADS env after import to avoid RuntimeError
        set_num_threads(int(num_threads))
        return int(get_num_threads())
    except Exception:
        return int(num_threads)


def log_metrics_csv(outdir: str, record: Dict[str, object]) -> str:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "metrics.csv")
    fieldnames = sorted(record.keys())
    is_new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            w.writeheader()
        w.writerow({k: record.get(k) for k in fieldnames})
    return path


def write_env_snapshot(outdir: str, cmd_argv: Optional[Iterable[str]] = None) -> str:
    os.makedirs(outdir, exist_ok=True)
    data = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numba_threads": os.environ.get("NUMBA_NUM_THREADS"),
        "cmd": " ".join(cmd_argv or os.sys.argv),
        "pip_freeze": [],
    }
    try:
        proc = subprocess.run(["python", "-m", "pip", "freeze"], capture_output=True, text=True, check=False)
        data["pip_freeze"] = proc.stdout.splitlines()
    except Exception as e:
        data["pip_freeze_error"] = str(e)
    path = os.path.join(outdir, "env.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def write_config_yaml(outdir: str, cfg: Dict[str, object]) -> str:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "config.yaml")
    def to_yaml(d: Dict[str, object], indent: int = 0) -> str:
        lines: List[str] = []
        for k, v in d.items():
            if isinstance(v, dict):
                lines.append(" " * indent + f"{k}:")
                lines.append(to_yaml(v, indent + 2))
            elif isinstance(v, (list, tuple)):
                lines.append(" " * indent + f"{k}:")
                for it in v:
                    lines.append(" " * (indent + 2) + f"- {it}")
            else:
                lines.append(" " * indent + f"{k}: {v}")
        return "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_yaml(cfg) + "\n")
    return path


def save_table_tex(df: pd.DataFrame, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(df.to_latex(index=False, float_format=lambda x: f"{x:.4g}"))
    return path


def load_stock_dir_dataset(stock_dir: str, pattern: str = "*.csv", limit: Optional[int] = None) -> pd.DataFrame:
    """Load and concatenate multiple stock CSV files from a directory.
    - Ensures required columns exist; derives `股票代码` from filename if missing.
    - Parses `交易日期` as datetime.
    - Computes `涨跌幅` when price columns are available.
    """
    p = Path(stock_dir)
    if not p.exists() or not p.is_dir():
        raise FileNotFoundError(f"stock_dir not found: {stock_dir}")
    files = sorted(p.glob(pattern))
    if limit is not None:
        files = files[: int(limit)]
    frames: List[pd.DataFrame] = []
    for f in files:
        df = None
        enc_candidates = ['utf-8', 'gb18030', 'gbk', 'cp936']
        last_err: Optional[Exception] = None
        for enc in enc_candidates:
            try:
                df = pd.read_csv(f, encoding=enc, parse_dates=['交易日期'], low_memory=False)
                break
            except Exception as e:
                last_err = e
                try:
                    tmp = pd.read_csv(f, encoding=enc, low_memory=False)
                    if '交易日期' in tmp.columns:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            tmp['交易日期'] = pd.to_datetime(tmp['交易日期'], errors='coerce')
                    df = tmp
                    break
                except Exception as e2:
                    last_err = e2
                    continue
        if df is None:
            raise last_err or RuntimeError(f"Failed to read CSV: {f}")
        code = f.stem
        if '股票代码' not in df.columns:
            df['股票代码'] = code
        # Compute returns if possible
        if '涨跌幅' not in df.columns and {'收盘价', '前收盘价'} <= set(df.columns):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                df['涨跌幅'] = df['收盘价'] / df['前收盘价'] - 1
        frames.append(df)
    if not frames:
        raise RuntimeError(f"No CSV files matched in {stock_dir} with pattern {pattern}")
    combo = pd.concat(frames, ignore_index=True, copy=False)
    # Minimal sanity sort
    if {'股票代码', '交易日期'} <= set(combo.columns):
        combo = combo.sort_values(['股票代码', '交易日期'])
    return combo


class CachedProductionEngine:
    """Production engine using preprocessed caches for acceleration."""
    
    def __init__(self, n_workers=None, cache_dir: Optional[str] = None):
        self.n_workers = n_workers or min(mp.cpu_count(), 8)
        self.cache_manager = PreprocessCacheManager(cache_dir)
        self.data_loaded = False
        self._has_warm_run = False
        
        # 缓存的数据
        self.stock_concepts_dict = None
        self.concept_returns_matrix = None
        self.date_to_idx = None
        self.idx_to_date = None
        self.concept_to_idx = None
        self.idx_to_concept = None
        
    def load_data(self):
        """Load data from cache (very fast)."""
        if self.data_loaded:
            return
            
        logger.info("📂 Loading preprocessed cache...")
        start_time = time.time()
        
        # Check cache metadata
        cache_info = self.cache_manager.get_cache_info()
        
        if cache_info is None:
            # First run: build cache once
            logger.info("⚠️ First run: building preprocessed cache (one-time)...")
            self.cache_manager.build_and_save_all_caches()
            cache_info = self.cache_manager.get_cache_info()
        else:
            logger.info(f"📅 Cache age: {cache_info['days_old']} days")
            if cache_info['needs_update']:
                logger.warning("⚠️ Cache may need update")
        
        # Load cache content
        cache_data = self.cache_manager.load_caches()
        
        # Unpack
        self.stock_concepts_dict = cache_data['stock_concepts_dict']
        self.concept_returns_matrix = cache_data['concept_returns_matrix']
        
        indices = cache_data['indices']
        self.date_to_idx = indices['date_to_idx']
        self.idx_to_date = indices['idx_to_date']
        self.concept_to_idx = indices['concept_to_idx']
        self.idx_to_concept = indices['idx_to_concept']
        
        self.data_loaded = True
        logger.info(f"✅ Cache loaded in {time.time() - start_time:.2f}s")
        
        # Stats
        metadata = cache_data['metadata']
        logger.info(f"📊 Data stats:")
        logger.info(f"   Stock-concept mappings: {metadata['data_stats']['n_stock_concept_mappings']:,}")
        logger.info(f"   Date range (days): {metadata['data_stats']['n_dates']}")
        logger.info(f"   Concept count: {metadata['data_stats']['n_concepts']}")
    
    def add_factor(self, df: pd.DataFrame, param=None, **kwargs) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
        """High-performance factor computation using cache. Returns (factor_df, merged_df, metrics)."""
        col_name = kwargs.get('col_name', 'ConceptCorrelationV3')
        n = int(kwargs.get('n', param))
        use_parallel = bool(kwargs.get('use_parallel', True))
        requested_workers = int(kwargs.get('n_workers', self.n_workers))
        stock_frac = float(kwargs.get('stock_frac', 1.0))
        concept_frac = float(kwargs.get('concept_frac', 1.0))
        numba_threads = int(kwargs.get('numba_threads', requested_workers))

        logger.info(f"🚀 Start computation: {col_name}, window={n} days")
        logger.info(f"   Parallel: {'Yes' if use_parallel else 'No'} (requested workers={requested_workers})")

        metrics: Dict[str, object] = {
            "n": n,
            "col_name": col_name,
            "requested_workers": requested_workers,
            "stock_frac": stock_frac,
            "concept_frac": concept_frac,
        }

        with PhaseTimers() as T:
            with timer("set_threads_s", T.rec):
                # If already warmed, avoid changing numba thread count to prevent RuntimeError
                if not self._has_warm_run:
                    actual_threads = set_numba_threads(numba_threads)
                else:
                    try:
                        from numba import get_num_threads  # type: ignore
                        actual_threads = int(get_num_threads())
                    except Exception:
                        actual_threads = numba_threads
                self.n_workers = requested_workers
                metrics["numba_threads"] = actual_threads

            with timer("cache_load_s", T.rec):
                self.load_data()

            with timer("prep_input_s", T.rec):
                stock_data_dict, stock_list = self._prepare_stock_arrays(df, stock_frac)

            with timer("compute_s", T.rec):
                results, pairs_processed, valid_flags = self._compute_all(stock_list, stock_data_dict, n, use_parallel, concept_frac)

            with timer("assemble_s", T.rec):
                if results:
                    results_df = pd.DataFrame(results)
                else:
                    results_df = pd.DataFrame(columns=['交易日期', '股票代码', 'MaxRelatedConceptName', 'MaxRelatedConceptCorr'])
                merged_df = df.merge(results_df, on=['交易日期', '股票代码'], how='left')
                # Backward compatibility for previous column names
                corr_col = 'MaxRelatedConceptCorr' if 'MaxRelatedConceptCorr' in merged_df.columns else '最大相关性概念系数'
                factor_df = pd.DataFrame({col_name: merged_df[corr_col]}, index=merged_df.index)

        windows_processed = int(sum(len(v['indices']) for v in stock_data_dict.values()))
        total_records = int(len(factor_df))
        valid_records = int(factor_df[col_name].notna().sum())
        coverage_rate = (valid_records / total_records * 100.0) if total_records > 0 else 0.0

        metrics.update({
            "total_time_s": float(sum(T.rec.values())),
            **{k: float(v) for k, v in T.rec.items()},
            "windows_processed": windows_processed,
            "pairs_processed": int(pairs_processed),
            "coverage_rate": float(coverage_rate),
            "valid_flags_total": int(np.asarray(valid_flags, dtype=bool).size),
            "valid_flags_true": int(np.asarray(valid_flags, dtype=bool).sum()),
            "warm_run": bool(self._has_warm_run),
        })

        logger.info(f"✅ Completed | total time: {metrics['total_time_s']:.2f}s | coverage: {coverage_rate:.1f}% ({valid_records:,}/{total_records:,})")
        self._has_warm_run = True
        return factor_df, merged_df, metrics

    def _prepare_stock_arrays(self, df: pd.DataFrame, stock_frac: float = 1.0):
        stock_list_all = sorted(df['股票代码'].unique().tolist())
        if stock_frac < 1.0:
            k = max(1, int(len(stock_list_all) * stock_frac))
            stock_list = stock_list_all[:k]
        else:
            stock_list = stock_list_all
        df_sorted = df.sort_values('交易日期').copy()
        stock_data_dict: Dict[str, Dict[str, np.ndarray]] = {}
        for stock_code in stock_list:
            stock_df = df_sorted[df_sorted['股票代码'] == stock_code].copy()
            stock_data_dict[stock_code] = {
                'dates': stock_df['交易日期'].values,
                'returns': stock_df['涨跌幅'].values.astype(np.float32),
                'indices': stock_df.index.values
            }
        return stock_data_dict, stock_list
    
    def _compute_sequential(self, stock_list, stock_data_dict, n, concept_frac):
        """串行计算，返回列表[(res_list, pairs, flags), ...] 以便累计统计"""
        results = []
        for stock_code in stock_list:
            res = self._compute_stock_cached(stock_code, stock_data_dict[stock_code], n, concept_frac)
            results.append(res)
        return results
    
    def _compute_parallel(self, stock_list, stock_data_dict, n, concept_frac):
        """并行计算"""
        all_results: List[Dict[str, object]] = []
        pairs_processed = 0
        valid_flags_all: List[bool] = []
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            futures = {
                executor.submit(self._compute_stock_cached, stock_code, stock_data_dict[stock_code], n, concept_frac): stock_code
                for stock_code in stock_list
            }
            for future in as_completed(futures):
                try:
                    stock_results, stock_pairs, stock_valid_flags = future.result()
                    all_results.extend(stock_results)
                    pairs_processed += int(stock_pairs)
                    valid_flags_all.extend(stock_valid_flags)
                except Exception as e:
                    stock_code = futures[future]
                    logger.error(f"❌ 股票 {stock_code} 计算失败: {str(e)}")
        return all_results, pairs_processed, valid_flags_all
    
    def _compute_stock_cached(self, stock_code, stock_data, n, concept_frac=1.0):
        """Compute a single stock (using cached data)."""
        results = []
        dates = stock_data['dates']
        returns = stock_data['returns']
        pairs_processed = 0
        valid_flags: List[bool] = []
        
        for i in range(len(dates)):
            current_date = dates[i]
            
            # 确定窗口
            start_idx = max(0, i - n + 1)
            window_dates = dates[start_idx:i + 1]
            
            if len(window_dates) < n:
                results.append({
                    '交易日期': current_date,
                    '股票代码': stock_code,
                    'MaxRelatedConceptName': np.nan,
                    'MaxRelatedConceptCorr': np.nan
                })
                valid_flags.append(False)
                continue
            
            # 从缓存获取概念列表（O(1)查询）
            key = (stock_code, current_date)
            concepts = self.stock_concepts_dict.get(key, [])
            
            if not concepts:
                results.append({
                    '交易日期': current_date,
                    '股票代码': stock_code,
                    'MaxRelatedConceptName': np.nan,
                    'MaxRelatedConceptCorr': np.nan
                })
                valid_flags.append(False)
                continue
            
            if concept_frac < 1.0 and len(concepts) > 1:
                k = max(1, int(len(concepts) * concept_frac))
                concepts = concepts[:k]

            # 获取窗口数据
            window_returns = returns[start_idx:i + 1]
            
            # 计算相关性
            best_concept, best_corr, num_pairs, any_valid = self._compute_best_correlation_cached(
                window_returns, window_dates, concepts
            )
            pairs_processed += int(num_pairs)
            valid_flags.append(bool(any_valid))
            
            results.append({
                '交易日期': current_date,
                '股票代码': stock_code,
                'MaxRelatedConceptName': best_concept,
                'MaxRelatedConceptCorr': best_corr
            })
        
        return results, pairs_processed, valid_flags
    
    def _compute_best_correlation_cached(self, stock_returns, window_dates, concepts):
        """Compute best correlation using cached matrix; returns (best_concept, corr, pairs_processed, any_valid)."""
        # 获取日期索引
        date_indices = []
        for date in window_dates:
            if date in self.date_to_idx:
                date_indices.append(self.date_to_idx[date])
            else:
                return np.nan, np.nan, 0, False
        
        # 批量获取概念数据
        valid_concepts = []
        concept_returns_list = []
        
        for concept in concepts:
            if concept in self.concept_to_idx:
                concept_idx = self.concept_to_idx[concept]
                # 从预计算的矩阵中直接提取（超快）
                concept_returns = self.concept_returns_matrix[date_indices, concept_idx]
                
                if not np.isnan(concept_returns).any() and not np.isnan(stock_returns).any():
                    valid_concepts.append(concept)
                    concept_returns_list.append(concept_returns)
        
        if not valid_concepts:
            return np.nan, np.nan, 0, False
        
        # 使用Numba加速计算
        concept_matrix = np.array(concept_returns_list, dtype=np.float32)
        correlations = self._batch_correlations_numba(stock_returns.astype(np.float32), concept_matrix)
        # 找最大值（按原始值），并确定下标以实现确定性
        best_idx = -1
        best_val = np.nan
        for i, corr in enumerate(correlations):
            if not np.isnan(corr):
                if np.isnan(best_val) or corr > best_val:
                    best_val = float(corr)
                    best_idx = i
        if best_idx >= 0:
            return valid_concepts[best_idx], best_val, int(len(valid_concepts)), True
        return np.nan, np.nan, int(len(valid_concepts)), False
    
    @staticmethod
    @jit(nopython=True, parallel=True, cache=True)
    def _batch_correlations_numba(stock_returns, concept_matrix):
        """Batch correlation with Numba acceleration."""
        n_concepts = concept_matrix.shape[0]
        correlations = np.empty(n_concepts, dtype=np.float32)
        
        stock_mean = np.mean(stock_returns)
        stock_std = np.std(stock_returns)
        
        if stock_std == 0:
            return np.full(n_concepts, np.nan, dtype=np.float32)
        
        for i in prange(n_concepts):
            concept_returns = concept_matrix[i]
            concept_mean = np.mean(concept_returns)
            concept_std = np.std(concept_returns)
            
            if concept_std == 0:
                correlations[i] = np.nan
            else:
                covariance = np.mean((stock_returns - stock_mean) * (concept_returns - concept_mean))
                correlations[i] = covariance / (stock_std * concept_std)
        
        return correlations

    def _compute_all(self, stock_list, stock_data_dict, n, use_parallel: bool, concept_frac: float):
        if use_parallel and len(stock_list) > 1:
            results, pairs_processed, valid_flags = self._compute_parallel(stock_list, stock_data_dict, n, concept_frac)
        else:
            grouped = self._compute_sequential(stock_list, stock_data_dict, n, concept_frac)
            pairs_processed = 0
            valid_flags: List[bool] = []
            flat: List[Dict[str, object]] = []
            for res_list, pairs, flags in grouped:
                flat.extend(res_list)
                pairs_processed += int(pairs)
                valid_flags.extend(flags)
            results = flat
        return results, pairs_processed, valid_flags

    def engine_batch_corr(self, r_window: np.ndarray, Xw_window: np.ndarray) -> np.ndarray:
        r = r_window.astype(np.float32)
        X = Xw_window.astype(np.float32)
        return np.asarray(self._batch_correlations_numba(r, X), dtype=np.float32)

    def iter_windows_for_baseline(self, stock_data_dict: Dict[str, Dict[str, np.ndarray]], n: int, sample_cap: int = 1000):
        yielded = 0
        for stock_code, data in stock_data_dict.items():
            dates = data['dates']
            returns = data['returns']
            for i in range(len(dates)):
                if yielded >= sample_cap:
                    return
                start_idx = max(0, i - n + 1)
                window_dates = dates[start_idx:i + 1]
                if len(window_dates) < n:
                    continue
                key = (stock_code, dates[i])
                concepts = self.stock_concepts_dict.get(key, [])
                if not concepts:
                    continue
                # 日期索引
                date_indices = []
                ok = True
                for d in window_dates:
                    if d in self.date_to_idx:
                        date_indices.append(self.date_to_idx[d])
                    else:
                        ok = False
                        break
                if not ok:
                    continue
                valid_concepts = []
                concept_returns_list = []
                for concept in concepts:
                    if concept in self.concept_to_idx:
                        ci = self.concept_to_idx[concept]
                        cseries = self.concept_returns_matrix[date_indices, ci]
                        if not np.isnan(cseries).any():
                            valid_concepts.append(concept)
                            concept_returns_list.append(cseries)
                if not concept_returns_list:
                    continue
                X = np.array(concept_returns_list, dtype=np.float32)
                r = returns[start_idx:i + 1]
                if np.isnan(r).any():
                    continue
                yielded += 1
                yield r, X


# Quick test
def quick_test():
    """Quick performance test for cached version using local codebase data."""
    logger.info("🚀 Testing cached version performance...")
    
    stock_path = os.path.join(BASE_DIR, 'sz000902.csv')
    df = pd.read_csv(stock_path, encoding='utf-8', parse_dates=['交易日期'])
    
    # Adjusted prices
    df['复权因子'] = (df['收盘价'] / df['前收盘价']).cumprod()
    df['收盘价_复权'] = df['复权因子'] * (df.iloc[0]['收盘价'] / df.iloc[0]['复权因子'])
    df['涨跌幅'] = df['收盘价'] / df['前收盘价'] - 1
    
    # Date filter
    df = df[df['交易日期'] >= '20210520']
    df = df[df['交易日期'] <= '20250626']
    
    # Create engine
    engine = CachedProductionEngine(n_workers=8)
    
    # Run 5 times
    times = []
    for i in range(5):
        start = time.time()
        factor_df, updated_df, metrics = engine.add_factor(
            df.copy(), 
            param=5, 
            col_name='同花顺概念相关性V3',
            use_parallel=True
        )
        elapsed = time.time() - start
        times.append(elapsed)
        logger.info(f"  Run {i+1}: {elapsed:.2f}s")
    
    # Stats
    logger.info("\n📊 Performance stats:")
    logger.info(f"   mean: {np.mean(times):.2f}s")
    logger.info(f"   min: {np.min(times):.2f}s")
    logger.info(f"   max: {np.max(times):.2f}s")
    
    # Save results
    output_path = os.path.join(BASE_DIR, 'sz000902_cached_results.csv')
    updated_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"\n✅ Results saved to: {output_path}")

def corr_loop_baseline(r: np.ndarray, X: np.ndarray) -> np.ndarray:
    r = r.astype(np.float64)
    T = r.size
    mu_r = r.mean()
    std_r = r.std(ddof=1)
    out = np.empty(X.shape[1], dtype=np.float64)
    for j in range(X.shape[1]):
        x = X[:, j].astype(np.float64)
        mu_x = x.mean()
        std_x = x.std(ddof=1)
        if std_r == 0.0 or std_x == 0.0:
            out[j] = np.nan
        else:
            cov = ((r - mu_r) * (x - mu_x)).sum() / (T - 1)
            out[j] = cov / (std_r * std_x)
    return out


def ab_test_sample(engine: CachedProductionEngine, stock_data_dict: Dict[str, Dict[str, np.ndarray]], n: int, sample_cap: int = 1000):
    errs: List[float] = []
    match = 0
    total = 0
    for r, X_nc in engine.iter_windows_for_baseline(stock_data_dict, n, sample_cap=sample_cap):
        a = corr_loop_baseline(r, X_nc.T)
        b = engine.engine_batch_corr(r, X_nc).astype(np.float64)
        mask = ~(np.isnan(a) | np.isnan(b))
        if mask.any():
            errs.extend(np.abs(a[mask] - b[mask]))
            try:
                if np.nanargmax(a) == np.nanargmax(b):
                    match += 1
            except ValueError:
                pass
            total += 1
        if total >= sample_cap:
            break
    if total == 0:
        return {"error_mean": np.nan, "error_p99": np.nan, "error_max": np.nan, "argmax_match": np.nan, "samples": 0}
    errs_arr = np.array(errs, dtype=np.float64)
    return {
        "error_mean": float(np.mean(errs_arr)) if errs else np.nan,
        "error_p99": float(np.quantile(errs_arr, 0.99)) if errs else np.nan,
        "error_max": float(np.max(errs_arr)) if errs else np.nan,
        "argmax_match": float(match / total) if total else np.nan,
        "samples": int(total),
    }


def aggregate_summary(metrics_csv: str, outdir: str) -> Tuple[str, str]:
    df = pd.read_csv(metrics_csv)
    group_cols = [c for c in ["n", "requested_workers"] if c in df.columns]
    if not group_cols:
        group_cols = ["n"] if "n" in df.columns else []
    agg = df.groupby(group_cols).agg(
        runs=("total_time_s", "count"),
        total_time_s_mean=("total_time_s", "mean"),
        total_time_s_min=("total_time_s", "min"),
        total_time_s_max=("total_time_s", "max"),
        coverage_rate_mean=("coverage_rate", "mean"),
        windows_processed_sum=("windows_processed", "sum"),
        pairs_processed_sum=("pairs_processed", "sum"),
    ).reset_index()
    os.makedirs(outdir, exist_ok=True)
    summary_csv = os.path.join(outdir, "summary.csv")
    agg.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    save_table_tex(agg, os.path.join(outdir, "summary.tex"))
    return summary_csv, os.path.join(outdir, "summary.tex")


def make_plots(outdir: str):
    if plt is None:
        logger.warning("matplotlib not installed; skip plotting")
        return
    path = os.path.join(outdir, "metrics.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    os.makedirs(outdir, exist_ok=True)

    try:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(np.arange(len(df)), df["total_time_s"])  # type: ignore
        ax.set_title("Runtime per run")
        ax.set_xlabel("Run")
        ax.set_ylabel("Seconds")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "runtime_per_run.pdf"))
        plt.close(fig)
    except Exception:
        pass

    if "pairs_processed" in df.columns and "compute_s" in df.columns:
        try:
            pairs_per_s = df["pairs_processed"] / df["compute_s"].replace(0, np.nan)
            fig, ax = plt.subplots(figsize=(6, 4))
            if "requested_workers" in df.columns:
                ax.plot(df["requested_workers"], pairs_per_s, "o-")
                ax.set_xlabel("Threads")
            else:
                ax.plot(np.arange(len(df)), pairs_per_s, "o-")
                ax.set_xlabel("Run")
            ax.set_ylabel("Pairs/sec")
            ax.set_title("Throughput vs C")
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, "throughput_vs_C.pdf"))
            plt.close(fig)
        except Exception:
            pass

    if "requested_workers" in df.columns:
        try:
            fig, ax = plt.subplots(figsize=(6, 4))
            if "n" in df.columns:
                for n, g in df.groupby("n"):
                    x = g["requested_workers"]
                    y = g["total_time_s"]
                    ax.plot(x, y, "o-", label=f"n={n}")
            else:
                ax.plot(df["requested_workers"], df["total_time_s"], "o-")
            ax.set_xlabel("Threads")
            ax.set_ylabel("Seconds")
            ax.set_title("Scaling (runtime vs threads)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, "scaling_threads.pdf"))
            plt.close(fig)
        except Exception:
            pass


def run_scaling(engine: CachedProductionEngine, df: pd.DataFrame, n_list: List[int], threads_list: List[int], runs: int, outdir: str, stock_frac: float, concept_frac: float):
    metrics_path = None
    for n in n_list:
        for th in threads_list:
            for _ in range(runs):
                _, _, metrics = engine.add_factor(
                    df.copy(),
                    n=n,
                    col_name='同花顺概念相关性V3',
                    use_parallel=True,
                    n_workers=th,
                    stock_frac=stock_frac,
                    concept_frac=concept_frac,
                    numba_threads=th,
                )
                metrics["n"] = int(n)
                metrics["requested_workers"] = int(th)
                metrics_path = log_metrics_csv(outdir, metrics)
    if metrics_path:
        aggregate_summary(metrics_path, outdir)
        make_plots(outdir)


def main_cli():
    parser = argparse.ArgumentParser(description="Experiment harness for CachedProductionEngine")
    parser.add_argument("--experiment", choices=["scaling", "baseline", "coverage", "coldwarm"], default="scaling")
    parser.add_argument("--n-list", type=str, default="5,10,20")
    parser.add_argument("--threads-list", type=str, default="1,2,4,8")
    parser.add_argument("--stock-frac", type=float, default=1.0)
    parser.add_argument("--concept-frac", type=float, default=1.0)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--outdir", type=str, default=os.path.join(BASE_DIR, "results/exp"))
    parser.add_argument("--stock-path", type=str, default=os.path.join(BASE_DIR, 'sz000902.csv'))
    parser.add_argument("--stock-dir", type=str, default=None, help="Directory with multiple stock CSV files to combine")
    parser.add_argument("--stock-dir-limit", type=int, default=None, help="Optional limit on number of CSV files to load from stock-dir")
    args = parser.parse_args()

    outdir = args.outdir
    Path(outdir).mkdir(parents=True, exist_ok=True)
    cfg = {
        "experiment": args.experiment,
        "n_list": [int(x) for x in args.n_list.split(",") if x],
        "threads_list": [int(x) for x in args.threads_list.split(",") if x],
        "stock_frac": args.stock_frac,
        "concept_frac": args.concept_frac,
        "runs": args.runs,
        "stock_path": args.stock_path,
    }
    write_config_yaml(outdir, cfg)
    write_env_snapshot(outdir, os.sys.argv)

    if args.stock_dir:
        df = load_stock_dir_dataset(args.stock_dir, pattern='*.csv', limit=args.stock_dir_limit)
    else:
        df = pd.read_csv(args.stock_path, encoding='utf-8', parse_dates=['交易日期'])
    # Compute basic fields for single-file path if available
    if {'收盘价', '前收盘价'} <= set(df.columns):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            df['复权因子'] = (df['收盘价'] / df['前收盘价']).cumprod()
            df['收盘价_复权'] = df['复权因子'] * (df.iloc[0]['收盘价'] / df.iloc[0].get('复权因子', df['复权因子']))
            df['涨跌幅'] = df['收盘价'] / df['前收盘价'] - 1

    engine = CachedProductionEngine(n_workers=max(cfg["threads_list"]))

    if args.experiment == "scaling":
        run_scaling(engine, df, cfg["n_list"], cfg["threads_list"], args.runs, outdir, args.stock_frac, args.concept_frac)
    elif args.experiment == "baseline":
        stock_data_dict, _ = engine._prepare_stock_arrays(df, stock_frac=args.stock_frac)
        metrics = ab_test_sample(engine, stock_data_dict, n=cfg["n_list"][0], sample_cap=1000)
        log_metrics_csv(outdir, metrics)
        pd.DataFrame([metrics]).to_csv(os.path.join(outdir, "errors.csv"), index=False, encoding="utf-8-sig")
        save_table_tex(pd.DataFrame([metrics]), os.path.join(outdir, "errors.tex"))
        make_plots(outdir)
    else:
        run_scaling(engine, df, cfg["n_list"], cfg["threads_list"], args.runs, outdir, args.stock_frac, args.concept_frac)


if __name__ == "__main__":
    if len(os.sys.argv) == 1:
        quick_test()
    else:
        main_cli()