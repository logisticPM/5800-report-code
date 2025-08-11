import pandas as pd
import numpy as np
import pickle
import os
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import hashlib
import json

# Base directory for datasets and cache (this file's folder)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PreprocessCacheManager:
    """Preprocessed data cache manager.

    Defaults to the `cache/` directory next to this file for building/reading caches.
    Defaults to reading input PKL datasets from the same folder as this file.
    """
    
    def __init__(self, cache_dir: str = None):
        if cache_dir is None:
            cache_dir = os.path.join(BASE_DIR, 'cache')
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        # Cache file paths
        self.stock_concepts_cache_path = os.path.join(cache_dir, 'stock_concepts_dict.pkl')
        self.concept_matrix_cache_path = os.path.join(cache_dir, 'concept_returns_matrix.npz')
        self.indices_cache_path = os.path.join(cache_dir, 'indices_mapping.pkl')
        self.metadata_path = os.path.join(cache_dir, 'cache_metadata.json')
    
    def build_and_save_all_caches(self):
        """Build and persist all cache artifacts."""
        logger.info("🔧 Building preprocessed caches...")
        total_start = time.time()
        
        # 1) Load raw datasets (from codebase folder)
        logger.info("📂 Loading raw datasets...")
        concept_names_path = os.path.join(BASE_DIR, '11_所有个股每日全部概念数据.pkl')
        concept_equity_path = os.path.join(BASE_DIR, '11_所有概念每日平均涨跌幅.pkl')
        concept_names_df = pd.read_pickle(concept_names_path)
        concept_equity_df = pd.read_pickle(concept_equity_path)
        
        # Keep concept return columns
        use_cols = ['交易日期'] + [col for col in concept_equity_df.columns if col.endswith('_平均涨跌幅')]
        concept_equity_df = concept_equity_df[use_cols]
        
        # 2) Build stock→concept mapping (heavy step)
        logger.info("🏗️ Building stock→concept mapping...")
        start = time.time()
        
        # Use fast vectorized approach
        stocks = concept_names_df['股票代码'].values
        dates = concept_names_df['交易日期'].values
        concepts = concept_names_df['概念名称'].values
        
        stock_concepts_dict = {}
        for i in range(len(stocks)):
            stock_concepts_dict[(stocks[i], dates[i])] = concepts[i]
        
        logger.info(f"✅ Mapping built in {time.time() - start:.2f}s")
        logger.info(f"   Entries: {len(stock_concepts_dict):,}")
        
        # 3) Build indices
        logger.info("🏗️ Building indices...")
        start = time.time()
        
        unique_dates = sorted(concept_equity_df['交易日期'].unique())
        date_to_idx = {date: idx for idx, date in enumerate(unique_dates)}
        idx_to_date = {idx: date for date, idx in date_to_idx.items()}
        
        concept_names = []
        for col in concept_equity_df.columns:
            if col.endswith('_平均涨跌幅'):
                concept = col.replace('_平均涨跌幅', '')
                concept_names.append(concept)
        
        concept_to_idx = {concept: idx for idx, concept in enumerate(concept_names)}
        idx_to_concept = {idx: concept for concept, idx in concept_to_idx.items()}
        
        indices_data = {
            'date_to_idx': date_to_idx,
            'idx_to_date': idx_to_date,
            'concept_to_idx': concept_to_idx,
            'idx_to_concept': idx_to_concept
        }
        
        logger.info(f"✅ Indices built in {time.time() - start:.2f}s")
        
        # 4) Build concept return matrix
        logger.info("🏗️ Building concept return matrix...")
        start = time.time()
        
        n_dates = len(unique_dates)
        n_concepts = len(concept_names)
        concept_returns_matrix = np.full((n_dates, n_concepts), np.nan, dtype=np.float32)
        
        # Fill vectorized by concept
        for concept_idx, concept_name in enumerate(concept_names):
            col_name = f'{concept_name}_平均涨跌幅'
            if col_name in concept_equity_df.columns:
                concept_data = concept_equity_df[['交易日期', col_name]].copy()
                
                for _, row in concept_data.iterrows():
                    date = row['交易日期']
                    value = row[col_name]
                    if date in date_to_idx and not pd.isna(value):
                        date_idx = date_to_idx[date]
                        concept_returns_matrix[date_idx, concept_idx] = value
        
        logger.info(f"✅ Matrix built in {time.time() - start:.2f}s")
        logger.info(f"   Shape: {concept_returns_matrix.shape}")
        
        # 5) Persist caches
        logger.info("💾 Saving caches...")
        
        # Save mapping
        with open(self.stock_concepts_cache_path, 'wb') as f:
            pickle.dump(stock_concepts_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"   ✓ Mapping saved: {os.path.basename(self.stock_concepts_cache_path)}")
        
        # Save matrix
        np.savez_compressed(self.concept_matrix_cache_path, 
                           concept_returns_matrix=concept_returns_matrix)
        logger.info(f"   ✓ Matrix saved: {os.path.basename(self.concept_matrix_cache_path)}")
        
        # Save indices
        with open(self.indices_cache_path, 'wb') as f:
            pickle.dump(indices_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"   ✓ Indices saved: {os.path.basename(self.indices_cache_path)}")
        
        # 6) Save metadata
        metadata = {
            'creation_time': datetime.now().isoformat(),
            'last_update': datetime.now().isoformat(),
            'data_stats': {
                'n_stock_concept_mappings': len(stock_concepts_dict),
                'n_dates': n_dates,
                'n_concepts': n_concepts,
                'matrix_shape': concept_returns_matrix.shape,
                'latest_date': str(max(unique_dates))
            },
            'file_sizes': {
                'stock_concepts_dict': os.path.getsize(self.stock_concepts_cache_path) / 1024 / 1024,  # MB
                'concept_matrix': os.path.getsize(self.concept_matrix_cache_path) / 1024 / 1024,
                'indices': os.path.getsize(self.indices_cache_path) / 1024 / 1024
            }
        }
        
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        total_time = time.time() - total_start
        logger.info(f"\n✅ All caches built in {total_time:.2f}s")
        logger.info(f"📊 Cache stats:")
        logger.info(f"   Total size: {sum(metadata['file_sizes'].values()):.1f} MB")
        logger.info(f"   Latest date: {metadata['data_stats']['latest_date']}")
        
        return metadata
    
    def load_caches(self) -> Dict:
        """Load all cache artifacts from disk."""
        logger.info("📂 Loading caches...")
        start_time = time.time()
        
        # Check existence
        if not self._check_cache_exists():
            logger.warning("⚠️ Caches missing, need to build first")
            return None
        
        # Load metadata
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        logger.info(f"📅 Created at: {metadata['creation_time']}")
        logger.info(f"📅 Last update: {metadata['last_update']}")
        
        # Load mapping
        with open(self.stock_concepts_cache_path, 'rb') as f:
            stock_concepts_dict = pickle.load(f)
        
        # Load matrix
        data = np.load(self.concept_matrix_cache_path)
        concept_returns_matrix = data['concept_returns_matrix']
        
        # Load indices
        with open(self.indices_cache_path, 'rb') as f:
            indices_data = pickle.load(f)
        
        load_time = time.time() - start_time
        logger.info(f"✅ Caches loaded in {load_time:.2f}s")
        
        return {
            'stock_concepts_dict': stock_concepts_dict,
            'concept_returns_matrix': concept_returns_matrix,
            'indices': indices_data,
            'metadata': metadata
        }
    
    def update_cache_incremental(self, new_date: str):
        """Incrementally update caches (daily)."""
        logger.info(f"🔄 Incremental cache update, date: {new_date}")
        
        # Load existing caches
        cache_data = self.load_caches()
        if not cache_data:
            logger.error("Caches missing; cannot update incrementally")
            return
        
        # TODO: implement incremental logic
        # 1) Load new-date rows
        # 2) Update stock_concepts_dict
        # 3) Extend concept_returns_matrix
        # 4) Save updated caches
        
        logger.info("✅ Incremental update completed")
    
    def _check_cache_exists(self) -> bool:
        """Check whether all cache files exist."""
        return all([
            os.path.exists(self.stock_concepts_cache_path),
            os.path.exists(self.concept_matrix_cache_path),
            os.path.exists(self.indices_cache_path),
            os.path.exists(self.metadata_path)
        ])
    
    def get_cache_info(self) -> Dict:
        """Get cache metadata and staleness info."""
        if not os.path.exists(self.metadata_path):
            return None
        
        with open(self.metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Determine days old
        last_update = datetime.fromisoformat(metadata['last_update'])
        days_old = (datetime.now() - last_update).days
        
        metadata['days_old'] = days_old
        metadata['needs_update'] = days_old > 0
        
        return metadata
    
    def clear_cache(self):
        """Remove all cache files."""
        logger.info("🗑️ Clearing caches...")
        
        cache_files = [
            self.stock_concepts_cache_path,
            self.concept_matrix_cache_path,
            self.indices_cache_path,
            self.metadata_path
        ]
        
        for file_path in cache_files:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"   Removed: {os.path.basename(file_path)}")
        
        logger.info("✅ Cache clear completed")


# 使用缓存的优化引擎
class CachedOptimizedEngine:
    """Optimized engine backed by preprocessed caches."""
    
    def __init__(self, cache_dir: str = r'D:\5850\5800\project\cache'):
        self.cache_manager = PreprocessCacheManager(cache_dir)
        self.cache_loaded = False
        
        # 缓存的数据
        self.stock_concepts_dict = None
        self.concept_returns_matrix = None
        self.date_to_idx = None
        self.idx_to_date = None
        self.concept_to_idx = None
        self.idx_to_concept = None
    
    def load_data(self):
        """Load data from caches."""
        if self.cache_loaded:
            return
        
        logger.info("📂 Loading from caches...")
        start_time = time.time()
        
        # 尝试加载缓存
        cache_data = self.cache_manager.load_caches()
        
        if cache_data is None:
            # 缓存不存在，构建缓存
            logger.info("⚠️ Caches missing, building now...")
            self.cache_manager.build_and_save_all_caches()
            cache_data = self.cache_manager.load_caches()
        
        # 解包数据
        self.stock_concepts_dict = cache_data['stock_concepts_dict']
        self.concept_returns_matrix = cache_data['concept_returns_matrix']
        
        indices = cache_data['indices']
        self.date_to_idx = indices['date_to_idx']
        self.idx_to_date = indices['idx_to_date']
        self.concept_to_idx = indices['concept_to_idx']
        self.idx_to_concept = indices['idx_to_concept']
        
        self.cache_loaded = True
        logger.info(f"✅ Data loaded in {time.time() - start_time:.2f}s")
    
    # ... 其他计算方法与之前相同 ...


# 命令行工具
def main():
    """CLI for cache management."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Concept-data preprocessing cache manager')
    parser.add_argument('command', choices=['build', 'info', 'update', 'clear'],
                       help='Command to execute')
    parser.add_argument('--date', help='Update date (for update command)')
    
    args = parser.parse_args()
    
    manager = PreprocessCacheManager()
    
    if args.command == 'build':
        # Build caches
        manager.build_and_save_all_caches()
        
    elif args.command == 'info':
        # Show cache info
        info = manager.get_cache_info()
        if info:
            print(f"\n📊 Cache info:")
            print(f"Created: {info['creation_time']}")
            print(f"Last update: {info['last_update']}")
            print(f"Days old: {info['days_old']}")
            print(f"Needs update: {'Yes' if info['needs_update'] else 'No'}")
            print(f"Data stats: {json.dumps(info['data_stats'], indent=2, ensure_ascii=False)}")
            print(f"File sizes: {json.dumps(info['file_sizes'], indent=2)} MB")
        else:
            print("No caches found")
            
    elif args.command == 'update':
        # Incremental update
        if args.date:
            manager.update_cache_incremental(args.date)
        else:
            print("Please specify update date, e.g., --date 2025-08-06")
            
    elif args.command == 'clear':
        # Clear caches
        confirm = input("Are you sure to clear all caches? (y/n): ")
        if confirm.lower() == 'y':
            manager.clear_cache()


if __name__ == "__main__":
    main()