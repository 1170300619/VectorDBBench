#!/usr/bin/env python3
"""
VectorDBBench PgVector Comprehensive Test Script
==================================================
支持的索引类型: HNSW, HNSW_SQ, HNSW_PQ, IVFFlat, IVFPQ, IVFSQ
支持的距离度量: L2 和 COSINE(自动从数据集获取)
数据来源: 本地数据集(DATASET_LOCAL_DIR)

使用说明:
1. 确保已将数据集放到 DATASET_LOCAL_DIR 目录
2. 选择要测试的数据集(通过 DATASET_NAME 和 DATASET_SIZE)
3. 配置数据库连接信息
4. 运行脚本: python vectordb_bench_test.py
"""

import sys
import os
import time
import pathlib
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime

# 添加VectorDBBench源码到Python路径
vdb_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, vdb_path)

# 导入VectorDBBench模块
from vectordb_bench import config
from vectordb_bench.backend.clients.pgvector import PgVector
from vectordb_bench.backend.clients.pgvector.config import (
    PgVectorConfig,
    PgVectorHNSWConfig,
    PgVectorIVFFlatConfig,
    PgVectorHNSWSQConfig,
    PgVectorHNSWPQConfig,
    PgVectorIVFPQConfig,
    PgVectorIVFSQConfig,
)
from vectordb_bench.backend.clients.api import MetricType, IndexType
from vectordb_bench.backend.dataset import Dataset
from vectordb_bench.backend.filter import non_filter
from vectordb_bench.metric import calc_recall
from vectordb_bench.backend.cases import metric_type_map
from vectordb_bench.backend.data_source import DatasetSource

print("=" * 100)
print("VectorDBBench PgVector 综合测试脚本")
print("=" * 100)
print()

# ======================== 数据库连接配置 ========================

DB_CONFIG = PgVectorConfig(
    user_name="integraTors",
    password="129212351GTFgtf_",  # ← 修改为你的密码
    host="localhost",
    port=36666,
    db_name="postgres",
    table_name="vdbbench_test_table"
)

# ======================== 数据集配置 ========================

# 数据集选择（从已有数据集中选择）
DATASET_NAME = "OpenAI"  # ← 修改为你要测试的数据集
DATASET_SIZE = 50_000   # ← 数据集大小（100K, 1M, 10M等）

# 数据集本地目录（从环境变量或配置读取）
DATASET_LOCAL_DIR = config.DATASET_LOCAL_DIR
DATASET_SOURCE = config.DATASET_SOURCE  # "Local", "S3", or "AliyunOSS"

# 自定义数据集配置（仅当DATASET_NAME="Custom"时使用）
CUSTOM_DATASET_CONFIG = {
    "name": "MyDataset",
    "dir": "my_dataset_folder",  # 相对于DATASET_LOCAL_DIR的路径
    "size": 100000,
    "dim": 768,
    "metric_type": "COSINE",  # "L2" 或 "COSINE"
    "file_count": 1,
    "use_shuffled": False,
    "with_gt": True,
}

# ======================== 测试控制参数 ========================

# 基本测试参数
K = 100  # 返回结果数（top-k）
QUERY_COUNT = 100  # 查询数量（用于串行测试）

# 测试流程控制
DROP_OLD = True  # 删除旧数据和索引
LOAD_DATA = True  # 加载数据
SEARCH_SERIAL = True  # 进行串行搜索
SEARCH_CONCURRENT = False  # 进行并发搜索（需要额外配置）

# 其他参数
DB_LABEL = f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"  # 数据库标签
DRY_RUN = False  # 干运行（仅打印配置，不执行测试）
MAINTENANCE_WORK_MEM = None # 维护内存（如 '64GB'）
MAX_PARALLEL_WORKERS = None  # 并行worker数

# ======================== 索引配置生成器 ========================

def create_index_configs(metric_type: MetricType) -> Dict[str, Tuple[IndexType, object]]:
    """
        这个函数会根据数据集的metric_type自动创建所有索引配置。
        不需要手动为L2和COSINE分别创建配置，系统会自动适配。
    """
    return {
        # ========== 原始索引 ==========
        "HNSW": (IndexType.HNSW, PgVectorHNSWConfig(
            metric_type=metric_type,
            m=16,
            ef_construction=200,
            ef_search=100,
            maintenance_work_mem=MAINTENANCE_WORK_MEM
        )),
        
        # "IVFFlat": (IndexType.IVFFlat, PgVectorIVFFlatConfig(
        #     metric_type=metric_type,
        #     lists=1000,
        #     probes=50,
        #     maintenance_work_mem=MAINTENANCE_WORK_MEM,
        #     max_parallel_workers=MAX_PARALLEL_WORKERS,
        # )),
        
        # # ========== 量化索引 - HNSW系列 ==========
        # "HNSW_SQ": (IndexType.HNSW_SQ, PgVectorHNSWSQConfig(
        #     metric_type=metric_type,
        #     m=16,
        #     ef_construction=200,
        #     ef_search=100,
        #     quantization_type="halfvec",  # 半精度量化
        #     table_quantization_type="halfvec",
        #     maintenance_work_mem=MAINTENANCE_WORK_MEM,
        #     max_parallel_workers=MAX_PARALLEL_WORKERS,
        # )),
        
        # "HNSW_PQ": (IndexType.HNSW_PQ, PgVectorHNSWPQConfig(
        #     metric_type=metric_type,
        #     m=16,
        #     ef_construction=200,
        #     ef_search=100,
        #     pq_m=128,  # PQ参数：子向量个数
        #     pq_nbits=10,  # PQ参数：每个子向量的比特数
        #     quantization_type="vector",  # 二进制量化
        #     table_quantization_type="vector",
        #     maintenance_work_mem=MAINTENANCE_WORK_MEM,
        #     max_parallel_workers=MAX_PARALLEL_WORKERS,
        # )),
        
        # ========== 量化索引 - IVF系列 ==========
        # "IVFPQ": (IndexType.IVFPQ, PgVectorIVFPQConfig(
        #     metric_type=metric_type,
        #     lists=1000,
        #     probes=50,
        #     pq_m=32,  # PQ参数：子向量个数
        #     pq_nbits=8,  # PQ参数：每个子向量的比特数
        #     quantization_type="bit",
        #     table_quantization_type="bit",
        #     maintenance_work_mem=MAINTENANCE_WORK_MEM,
        #     max_parallel_workers=MAX_PARALLEL_WORKERS,
        # )),
        
        # "IVFSQ": (IndexType.IVFSQ8, PgVectorIVFSQConfig(
        #     metric_type=metric_type,
        #     lists=1000,
        #     probes=50,
        #     quantization_type="halfvec",
        #     table_quantization_type="halfvec",
        #     maintenance_work_mem=MAINTENANCE_WORK_MEM,
        #     max_parallel_workers=MAX_PARALLEL_WORKERS,
        # )),
    }


# ======================== 数据集加载器 ========================

def load_dataset(dataset_name: str, dataset_size: int, custom_config: Optional[dict] = None):
    """
    加载数据集
    
    Args:
        dataset_name: 数据集名称
        dataset_size: 数据集大小
        custom_config: 自定义数据集配置
        
    Returns:
        dataset对象
    """
    
    if dataset_name == "Custom":
        if custom_config is None:
            raise ValueError("Custom dataset requires custom_config")
        
        # 创建自定义数据集
        dataset = CustomDataset(
            name=custom_config["name"],
            dir=custom_config["dir"],
            size=custom_config["size"],
            dim=custom_config["dim"],
            metric_type=metric_type_map(custom_config["metric_type"]),
            file_num=custom_config["file_count"],
            use_shuffled=custom_config["use_shuffled"],
            with_gt=custom_config["with_gt"],
        )
    else:
        # 数据集映射
        dataset_enum_map = {
            "OpenAI": Dataset.OPENAI,
            "GIST": Dataset.GIST,
        }
        # 加载预定义数据集
        if dataset_name not in dataset_map:
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {list(dataset_map.keys())}")
        
        dataset_enum = dataset_enum_map[dataset_name]
        dataset = dataset_enum.get(dataset_size)
    
    return dataset


def load_dataset_files(dataset):
    """
    加载数据集文件到本地
    """
    print(f"\n检查数据集文件...")
    print(f"  数据集: {dataset.full_name}")
    print(f"  维度: {dataset.dim}")
    print(f"  大小: {dataset.size}")
    print(f"  距离度量: {dataset.metric_type.value}")
    print(f"  本地目录: {DATASET_LOCAL_DIR / dataset.dir_name}")
    
    # 获取数据源reader
    if DATASET_SOURCE == "Local":
        reader = DatasetSource.Local.reader()
    elif DATASET_SOURCE == "S3":
        reader = DatasetSource.S3.reader()
    elif DATASET_SOURCE == "AliyunOSS":
        reader = DatasetSource.AliyunOSS.reader()
    else:
        raise ValueError(f"Unknown dataset source: {DATASET_SOURCE}")
    
    # 准备文件列表
    files = dataset.train_files
    if dataset.with_gt:
        files.append(dataset.test_file)
        files.append("neighbors.parquet")
    
    # 读取/验证数据集
    local_ds_root = DATASET_LOCAL_DIR / dataset.dir_name
    reader.read(dataset.dir_name, files, local_ds_root)
    
    print(f"  ✓ 数据集文件检查完成")
    
    return local_ds_root


def load_vectors_from_dataset(dataset, local_ds_root: pathlib.Path, limit: Optional[int] = None):
    """
    从数据集文件加载向量
    
    Args:
        dataset: 数据集对象
        local_ds_root: 本地数据集根目录
        limit: 限制加载的向量数量（用于测试）
        
    Returns:
        (vectors, queries) 元组
    """
    import pyarrow.parquet as pq
    
    print(f"\n加载向量数据...")
    
    # 加载训练向量
    vectors = []
    for train_file in dataset.train_files:
        file_path = local_ds_root / train_file
        print(f"  读取: {file_path}")
        table = pq.read_table(file_path)
        df = table.to_pandas()
        
        # 获取向量列
        vector_col = dataset.train_vector_field
        batch_vectors = df[vector_col].tolist()
        vectors.extend(batch_vectors)
        
        if limit and len(vectors) >= limit:
            vectors = vectors[:limit]
            break
    
    print(f"  ✓ 加载了 {len(vectors)} 个训练向量")
    
    # 加载查询向量
    queries = []
    ground_truth = None
    if dataset.with_gt:
        test_file_path = local_ds_root / dataset.test_file
        print(f"  读取查询: {test_file_path}")
        table = pq.read_table(test_file_path)
        df = table.to_pandas()
        
        vector_col = dataset.test_vector_field
        queries = df[vector_col].tolist()
        
        if QUERY_COUNT and len(queries) > QUERY_COUNT:
            queries = queries[:QUERY_COUNT]
        
        print(f"  ✓ 加载了 {len(queries)} 个查询向量")

        # 加载 ground truth（neighbors.parquet）
        neighbors_file_path = local_ds_root / "neighbors.parquet"
        if neighbors_file_path.exists():
            print(f"  读取 ground truth: {neighbors_file_path}")
            neighbors_table = pq.read_table(neighbors_file_path)
            neighbors_df = neighbors_table.to_pandas()
            
            # neighbors.parquet 通常包含 neighbors 列（列表类型）
            # 每行是一个查询对应的邻居列表
            if dataset.gt_neighbors_field in neighbors_df.columns:
                ground_truth = neighbors_df[dataset.gt_neighbors_field].tolist()
            else:
                # 如果找不到指定的字段，尝试找 'neighbors' 列
                if 'neighbors' in neighbors_df.columns:
                    ground_truth = neighbors_df['neighbors'].tolist()
                else:
                    print(f"  ⚠️ 警告: neighbors.parquet 中找不到邻居列")
                    ground_truth = None
            
            if ground_truth:
                # 确保 ground_truth 的数量与 queries 一致
                if len(ground_truth) > len(queries):
                    ground_truth = ground_truth[:len(queries)]
                print(f"  ✓ 加载了 {len(ground_truth)} 个 ground truth")
        else:
            print(f"  ⚠️ 警告: 未找到 ground truth 文件: {neighbors_file_path}")
    
    return vectors, queries, ground_truth


# ======================== 测试函数 ========================

def measure_index_creation_time(pgvector_client: PgVector) -> float:
    """测量索引创建时间"""
    start = time.time()
    pgvector_client.optimize()
    end = time.time()
    return end - start

def measure_search_with_recall(pgvector_client: PgVector, queries: List[List[float]], 
                               ground_truth: List[List[int]] | None = None) -> Tuple[float, float, List[float], float]:
    """
    测量搜索时间并计算召回率
    返回: (总时间, 平均查询时间, 延迟列表, 平均召回率)
    """
    start = time.time()
    latencies = []
    recalls = []
    
    for i, query in enumerate(queries):
        query_start = time.time()
        results = pgvector_client.search_embedding(query, k=K)
        latencies.append(time.time() - query_start)
        
        # 计算单个查询的召回率
        if ground_truth and i < len(ground_truth):
            recall = calc_recall(K, ground_truth[i], results)
            recalls.append(recall)
    
    end = time.time()
    total_time = end - start
    avg_time = total_time / len(queries) if queries else 0
    avg_recall = np.mean(recalls) if recalls else 0.0
    
    return total_time, avg_time, latencies, avg_recall

def test_index(index_name: str, config_obj: object, vectors: List[List[float]], 
               queries: List[List[float]], dim: int, ground_truth: List[List[int]] | None = None) -> Dict:
    """测试单个索引"""
    
    print(f"\n{'=' * 80}")
    print(f"测试索引: {index_name}")
    print(f"{'=' * 80}")
    
    results = {
        "index_name": index_name,
        "config": config_obj,
        "insert_time": None,
        "index_creation_time": None,
        "search_total_time": None,
        "search_avg_time": None,
        "search_p99": None,
        "search_p95": None,
        "qps": None,
        "recall": None,
        "error": None
    }
    
    try:
        # 1. 创建PgVector客户端
        print(f"[1/5] 创建PgVector客户端...")
        pgvector_client = PgVector(
            dim=dim,
            db_config=DB_CONFIG.to_dict(),
            db_case_config=config_obj,
            drop_old=DROP_OLD,
        )
        print(f"      ✓ 客户端创建成功")
        
        # 2 & 3. 插入向量数据
        if LOAD_DATA:
            print(f"\n[2/5] 插入{len(vectors)}个向量...")
            metadata = list(range(len(vectors)))
            
            with pgvector_client.init():
                insert_start = time.time()
                inserted, error = pgvector_client.insert_embeddings(vectors, metadata)
                insert_time = time.time() - insert_start
                
                if error:
                    print(f"      ⚠️ 插入错误: {error}")
                else:
                    print(f"      ✓ 插入{inserted}个向量，耗时{insert_time:.2f}秒")
                    results["insert_time"] = insert_time
        
                # 创建索引
                print(f"\n[3/5] 创建索引...")
                index_creation_time = measure_index_creation_time(pgvector_client)
                print(f"      ✓ 索引创建耗时{index_creation_time:.2f}秒")
                results["index_creation_time"] = index_creation_time
        
        # 4. 执行串行搜索
        if SEARCH_SERIAL and queries:
            print(f"\n[4/5] 执行{len(queries)}个串行查询...")
            with pgvector_client.init():
                pgvector_client.prepare_filter(non_filter)

                search_total_time, search_avg_time, latencies, avg_recall = measure_search_with_recall(
                    pgvector_client, queries, ground_truth
                )
                
                print(f"      ✓ 总耗时{search_total_time:.2f}秒")
                print(f"      ✓ 平均查询时间{search_avg_time*1000:.2f}ms")
                
                # 计算百分位
                p99 = np.percentile(latencies, 99)
                p95 = np.percentile(latencies, 95)
                qps = len(queries) / search_total_time if search_total_time > 0 else 0
                
                print(f"      ✓ P99延迟: {p99*1000:.2f}ms")
                print(f"      ✓ P95延迟: {p95*1000:.2f}ms")
                print(f"      ✓ QPS: {qps:.2f}")
                print(f"      ✓ 平均召回率: {avg_recall:.4f}")  # ← 添加召回率输出
                
                results["search_total_time"] = search_total_time
                results["search_avg_time"] = search_avg_time
                results["search_p99"] = p99
                results["search_p95"] = p95
                results["qps"] = qps
                results["recall"] = avg_recall
        
        # 5. 并发搜索（可选）
        if SEARCH_CONCURRENT:
            print(f"\n[5/5] 执行并发搜索测试...")
            print(f"      ℹ️ 并发测试需要使用MultiProcessingSearchRunner，可在此添加")
        
        # 6. 打印结果摘要
        print(f"\n[摘要]")
        print(f"  索引类型: {index_name}")
        if results["insert_time"]:
            print(f"  数据插入时间: {results['insert_time']:.2f}s")
        print(f"  索引创建时间: {results['index_creation_time']:.2f}s")
        if results["search_total_time"]:
            print(f"  查询总时间: {results['search_total_time']:.2f}s")
            print(f"  平均查询时间: {results['search_avg_time']*1000:.2f}ms")
            print(f"  QPS: {results['qps']:.2f}")
            print(f"  平均召回率: {results['recall']:.4f}")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        results["error"] = str(e)
    
    return results


# ======================== 主函数 ========================

def main():
    """主函数"""
    
    print(f"\n测试配置:")
    print(f"  数据集: {DATASET_NAME}")
    print(f"  数据集大小: {DATASET_SIZE}")
    print(f"  查询数量: {QUERY_COUNT}")
    print(f"  每个查询返回K值: {K}")
    print(f"  数据库: {DB_CONFIG.host}:{DB_CONFIG.port}/{DB_CONFIG.db_name}")
    print(f"  表名: {DB_CONFIG.table_name}")
    print(f"  DB标签: {DB_LABEL}")
    print(f"  数据源: {DATASET_SOURCE}")
    print(f"  本地目录: {DATASET_LOCAL_DIR}")
    print(f"  测试流程: Drop={DROP_OLD}, Load={LOAD_DATA}, SerialSearch={SEARCH_SERIAL}, ConcurrentSearch={SEARCH_CONCURRENT}")
    
    try:
        # 1. 加载数据集定义
        print(f"\n{'=' * 100}")
        print("步骤1: 加载数据集")
        print(f"{'=' * 100}")
        
        dataset = load_dataset(DATASET_NAME, DATASET_SIZE, CUSTOM_DATASET_CONFIG if DATASET_NAME == "Custom" else None)
        
        print(f"\n数据集信息:")
        print(f"  名称: {dataset.full_name}")
        print(f"  维度: {dataset.dim}")
        print(f"  大小: {dataset.size}")
        print(f"  距离度量: {dataset.metric_type.value}")
        print(f"  目录: {dataset.dir_name}")
        
        # 2. 检查/下载数据集文件
        print(f"\n{'=' * 100}")
        print("步骤2: 检查数据集文件")
        print(f"{'=' * 100}")
        
        local_ds_root = load_dataset_files(dataset)
        
        # 3. 加载向量数据
        print(f"\n{'=' * 100}")
        print("步骤3: 加载向量数据")
        print(f"{'=' * 100}")
        
        vectors, queries, ground_truth = load_vectors_from_dataset(dataset, local_ds_root)
        
        # 4. 根据数据集的metric_type创建索引配置
        print(f"\n{'=' * 100}")
        print("步骤4: 创建索引配置")
        print(f"{'=' * 100}")
        
        print(f"\n根据数据集的距离度量类型({dataset.metric_type.value})创建索引配置...")
        INDEX_CONFIGS = create_index_configs(dataset.metric_type)
        print(f"  ✓ 创建了 {len(INDEX_CONFIGS)} 个索引配置")
        for name in INDEX_CONFIGS.keys():
            print(f"    - {name}")
        
        if DRY_RUN:
            print("\n[干运行模式] 仅打印配置，不执行测试")
            return
        
        # 5. 测试所有索引
        print(f"\n{'=' * 100}")
        print("步骤5: 测试索引")
        print(f"{'=' * 100}")
        
        all_results = []
        for index_name, (index_type, config_obj) in INDEX_CONFIGS.items():
            result = test_index(index_name, config_obj, vectors, queries, ground_truth=ground_truth, dataset.dim)
            all_results.append(result)
        
        # 6. 打印总结
        print(f"\n\n{'=' * 100}")
        print("测试总结")
        print(f"{'=' * 100}\n")
        
        print(f"数据集: {dataset.full_name} ({dataset.metric_type.value})")
        print(f"向量数: {len(vectors)}, 查询数: {len(queries)}, 维度: {dataset.dim}\n")
        
        print(f"{'索引类型':<15} {'插入(s)':<12} {'索引创建(s)':<15} {'查询总时(s)':<15} {'平均查询(ms)':<15} {'P99(ms)':<12} {'P95(ms)':<12} {'QPS':<10}")
        print("-" * 115)
        
        for result in all_results:
            if result["error"]:
                print(f"{result['index_name']:<15} {'FAILED':<12} {'-':<15} {'-':<15} {'-':<15} {'-':<12} {'-':<12} {'-':<10}")
            else:
                insert_time = result['insert_time'] if result['insert_time'] else 0
                search_total = result['search_total_time'] if result['search_total_time'] else 0
                search_avg = result['search_avg_time'] * 1000 if result['search_avg_time'] else 0
                p99 = result['search_p99'] * 1000 if result['search_p99'] else 0
                p95 = result['search_p95'] * 1000 if result['search_p95'] else 0
                qps = result['qps'] if result['qps'] else 0
                
                print(f"{result['index_name']:<15} {insert_time:<12.2f} {result['index_creation_time']:<15.2f} "
                      f"{search_total:<15.2f} {search_avg:<15.2f} "
                      f"{p99:<12.2f} {p95:<12.2f} {qps:<10.2f}")
        
        print(f"\n{'=' * 100}")
        print("✅ 测试完成")
        print(f"{'=' * 100}\n")
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
