import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/engine_ai_project')

import numpy as np
import pandas as pd
from pathlib import Path

print("="*70)
print("ENGINE AI PROJECT DETAILED TEST")
print("="*70)

# 测试数据加载
print("\n[1/10] 数据加载测试")
print("-"*70)
try:
    from data.io import load_dataset_auto, detect_xy_columns
    df = load_dataset_auto('data/engine_dataset_template.csv')
    print(f"✅ 成功: 数据形状 {df.shape}")
    print(f"   列: {df.columns.tolist()}")
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 测试配置加载
print("\n[2/10] 配置加载测试")
print("-"*70)
try:
    from utils.config import load_config
    cfg = load_config('config.yaml')
    print(f"✅ 成功: 配置加载完成")
    print(f"   输出目录: {cfg['project']['output_dir']}")
    print(f"   目标列: {cfg['data']['target_columns']}")
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 测试数据预处理
print("\n[3/10] 数据预处理测试")
print("-"*70)
try:
    from data.preprocess import preprocess_pipeline
    x_cols = ['Compression Ratio', 'Methanol Injection Quantity', 'Methanol Injection Duration', 'Diesel Injection Duration', 'Injection Interval']
    y_cols = ['Pcyl', 'HRR', 'BMEP', 'BSFC', 'BTE', 'NOx', 'CO']
    data_pack = preprocess_pipeline(df, x_cols, y_cols, cfg)
    
    print(f"✅ 成功")
    print(f"   X_train: {data_pack.x_train.shape}, 均值={data_pack.x_train.mean():.4f}, 标准差={data_pack.x_train.std():.4f}")
    print(f"   y_train: {data_pack.y_train.shape}")
    print(f"   y_train 范围: [{data_pack.y_train.min():.2f}, {data_pack.y_train.max():.2f}]")
    print(f"   y_train 标准差: {data_pack.y_train.std(axis=0)[:3]}...")
    
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 测试模型库构建
print("\n[4/10] 模型库构建测试")
print("-"*70)
try:
    from models.model_zoo import build_model_zoo
    zoo = build_model_zoo(42)
    print(f"✅ 成功: {len(zoo)} 个模型")
    for name in zoo.keys():
        print(f"   - {name}")
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 测试单个 sklearn 模型训练和保存
print("\n[5/10] sklearn 模型训练与保存测试")
print("-"*70)
try:
    import joblib
    from sklearn.metrics import r2_score
    
    model = zoo['RandomForest']
    model.fit(data_pack.x_train, data_pack.y_train)
    pred = model.predict(data_pack.x_test)
    r2 = r2_score(data_pack.y_test, pred, multioutput='uniform_average')
    print(f"✅ 训练成功: R2={r2:.4f}")
    
    # 尝试保存
    model_path = Path('test_output') / 'models' / 'RandomForest.joblib'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    
    if model_path.exists():
        print(f"✅ 保存成功: {model_path} (大小: {model_path.stat().st_size/1024/1024:.2f} MB)")
    else:
        print(f"❌ 保存失败: 文件不存在")
        
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 测试深度学习模型训练
print("\n[6/10] 深度学习模型训练测试")
print("-"*70)
try:
    from models.deep_models import MLPRegressorNet
    from utils.common import get_device
    import torch
    
    device = get_device()
    print(f"✅ 设备: {device}")
    
    model = MLPRegressorNet(data_pack.x_train.shape[1], data_pack.y_train.shape[1])
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    
    x_t = torch.tensor(data_pack.x_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(data_pack.y_train, dtype=torch.float32).to(device)
    
    # 测试训练一轮
    model.train()
    optimizer.zero_grad()
    pred = model(x_t)
    loss = criterion(pred, y_t)
    loss.backward()
    optimizer.step()
    
    print(f"✅ 训练一轮成功: loss={loss.item():.6f}")
    
    # 检查预测范围
    model.eval()
    with torch.no_grad():
        pred_test = model(torch.tensor(data_pack.x_test, dtype=torch.float32).to(device)).cpu().numpy()
        print(f"   预测范围: [{pred_test.min():.2f}, {pred_test.max():.2f}]")
        print(f"   真实范围: [{data_pack.y_test.min():.2f}, {data_pack.y_test.max():.2f}]")
        
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 检查现有输出
print("\n[7/10] 现有输出检查")
print("-"*70)
output_dir = Path('outputs')
if output_dir.exists():
    print(f"✅ outputs 目录存在")
    
    models_dir = output_dir / 'models'
    if models_dir.exists():
        files = list(models_dir.glob('*'))
        print(f"   models 目录: {len(files)} 个文件")
        for f in files:
            print(f"      - {f.name} ({f.stat().st_size/1024:.2f} KB)")
    else:
        print("   ❌ models 目录不存在")
        
    tables_dir = output_dir / 'tables'
    if tables_dir.exists() and (tables_dir / 'model_leaderboard.json').exists():
        import json
        with open(tables_dir / 'model_leaderboard.json', 'r') as f:
            leaderboard = json.load(f)
        print(f"   ✅ leaderboard 存在, {len(leaderboard)} 个模型")
        
        # 找出最差模型
        worst_model = min(leaderboard.items(), key=lambda x: x[1]['R2'])
        print(f"   最差模型: {worst_model[0]} (R2={worst_model[1]['R2']:.4f})")
else:
    print("❌ outputs 目录不存在")

# 测试敏感性分析
print("\n[8/10] 敏感性分析测试")
print("-"*70)
try:
    from sensitivity.analyzer import run_sensitivity_suite
    # 只测试是否能导入
    print("✅ 敏感性分析模块导入成功")
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 测试优化模块
print("\n[9/10] 多目标优化测试")
print("-"*70)
try:
    from optimization.multi_objective import run_multi_objective_optimization
    print("✅ 优化模块导入成功")
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

# 测试 RL 模块
print("\n[10/10] 强化学习测试")
print("-"*70)
try:
    from rl.trainers import run_rl_optimization
    from rl.env import EngineOptimizationEnv
    
    env = EngineOptimizationEnv(n_features=5)
    obs, _ = env.reset()
    print(f"✅ RL 环境创建成功")
    print(f"   状态空间: {env.observation_space.shape}")
    print(f"   动作空间: {env.action_space.shape}")
    print(f"   初始状态: {obs[:3]}...")
    
except Exception as e:
    print(f"❌ 失败: {e}")
    traceback.print_exc()

print("\n" + "="*70)
print("测试完成")
print("="*70)