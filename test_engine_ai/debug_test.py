import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/engine_ai_project')

import numpy as np
import pandas as pd
from pathlib import Path

# 测试数据加载
print("="*60)
print("1. 测试数据加载")
print("="*60)
from data.io import load_dataset_auto, detect_xy_columns

try:
    df = load_dataset_auto('data/engine_dataset_template.csv')
    print(f"✅ 数据加载成功: {df.shape}")
    print(f"   列名: {df.columns.tolist()}")
except Exception as e:
    print(f"❌ 数据加载失败: {e}")

# 测试列检测
try:
    x_cols, y_cols = detect_xy_columns(df, ['Pcyl', 'HRR', 'BMEP', 'BSFC', 'BTE', 'NOx', 'CO'])
    print(f"✅ 列检测成功")
    print(f"   输入特征: {len(x_cols)} - {x_cols}")
    print(f"   输出目标: {len(y_cols)} - {y_cols}")
except Exception as e:
    print(f"❌ 列检测失败: {e}")

# 测试数据预处理
print("\n" + "="*60)
print("2. 测试数据预处理")
print("="*60)
from data.preprocess import preprocess_pipeline
from utils.config import load_config

try:
    cfg = load_config('config.yaml')
    data_pack = preprocess_pipeline(df, x_cols, y_cols, cfg)
    print(f"✅ 预处理成功")
    print(f"   训练集: X={data_pack.x_train.shape}, y={data_pack.y_train.shape}")
    print(f"   测试集: X={data_pack.x_test.shape}, y={data_pack.y_test.shape}")
    print(f"   X均值: {data_pack.x_train.mean(axis=0)[:3]}...")
    print(f"   y均值: {data_pack.y_train.mean(axis=0)[:3]}...")
except Exception as e:
    print(f"❌ 预处理失败: {e}")

# 测试 sklearn 模型训练和保存
print("\n" + "="*60)
print("3. 测试 sklearn 模型训练和保存")
print("="*60)
from models.model_zoo import build_model_zoo
import joblib

try:
    zoo = build_model_zoo(42)
    print(f"✅ 模型库构建成功: {len(zoo)} 个模型")
    
    model = zoo['RandomForest']
    model.fit(data_pack.x_train, data_pack.y_train)
    pred = model.predict(data_pack.x_test)
    
    from sklearn.metrics import r2_score
    r2 = r2_score(data_pack.y_test, pred, multioutput='uniform_average')
    print(f"✅ RandomForest 训练成功, R2={r2:.4f}")
    
    # 测试模型保存
    model_path = Path('test_models') / 'RandomForest.joblib'
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(model, model_path)
    print(f"✅ 模型保存成功: {model_path}")
    
    # 测试加载
    loaded_model = joblib.load(model_path)
    pred2 = loaded_model.predict(data_pack.x_test)
    r2_loaded = r2_score(data_pack.y_test, pred2, multioutput='uniform_average')
    print(f"✅ 模型加载成功, R2={r2_loaded:.4f}")
    
except Exception as e:
    import traceback
    print(f"❌ sklearn 模型训练失败: {e}")
    traceback.print_exc()

# 测试深度学习模型
print("\n" + "="*60)
print("4. 测试深度学习模型")
print("="*60)
from models.deep_models import MLPRegressorNet, CNN1DRegressorNet, LSTMRegressorNet
from utils.common import get_device

try:
    device = get_device()
    print(f"✅ 设备获取成功: {device}")
    
    mlp = MLPRegressorNet(data_pack.x_train.shape[1], data_pack.y_train.shape[1])
    mlp = mlp.to(device)
    
    import torch
    x_t = torch.tensor(data_pack.x_train[:10], dtype=torch.float32).to(device)
    y_pred = mlp(x_t)
    print(f"✅ MLP 前向传播成功: {y_pred.shape}")
    
    # 检查数据范围
    print(f"\n数据范围检查:")
    print(f"   y_train 最小值: {data_pack.y_train.min(axis=0)[:3]}...")
    print(f"   y_train 最大值: {data_pack.y_train.max(axis=0)[:3]}...")
    print(f"   y_train 标准差: {data_pack.y_train.std(axis=0)[:3]}...")
    
except Exception as e:
    import traceback
    print(f"❌ 深度学习模型测试失败: {e}")
    traceback.print_exc()

# 检查现有输出目录
print("\n" + "="*60)
print("5. 检查输出目录结构")
print("="*60)
output_dir = Path('outputs')
if output_dir.exists():
    print("✅ outputs 目录存在")
    
    # 检查 models 目录
    models_dir = output_dir / 'models'
    if models_dir.exists():
        model_files = list(models_dir.glob('*'))
        print(f"   models 目录: {len(model_files)} 个文件")
        for f in model_files:
            print(f"      - {f.name}")
    else:
        print("   ❌ models 目录不存在")
else:
    print("❌ outputs 目录不存在")

print("\n" + "="*60)
print("测试完成")
print("="*60)