import sys
import os
import traceback
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/engine_ai_project')

results = []

# 测试数据加载
print("[1/10] 数据加载测试")
try:
    from data.io import load_dataset_auto, detect_xy_columns
    df = load_dataset_auto('data/engine_dataset_template.csv')
    results.append({
        "test": "数据加载",
        "success": True,
        "details": f"数据形状 {df.shape}, 列数={len(df.columns)}"
    })
except Exception as e:
    results.append({
        "test": "数据加载",
        "success": False,
        "details": str(e)
    })

# 测试配置加载
print("[2/10] 配置加载测试")
try:
    from utils.config import load_config
    cfg = load_config('config.yaml')
    results.append({
        "test": "配置加载",
        "success": True,
        "details": f"输出目录={cfg['project']['output_dir']}"
    })
except Exception as e:
    results.append({
        "test": "配置加载",
        "success": False,
        "details": str(e)
    })

# 测试数据预处理
print("[3/10] 数据预处理测试")
try:
    from data.preprocess import preprocess_pipeline
    x_cols = ['Compression Ratio', 'Methanol Injection Quantity', 'Methanol Injection Duration', 'Diesel Injection Duration', 'Injection Interval']
    y_cols = ['Pcyl', 'HRR', 'BMEP', 'BSFC', 'BTE', 'NOx', 'CO']
    data_pack = preprocess_pipeline(df, x_cols, y_cols, cfg)
    results.append({
        "test": "数据预处理",
        "success": True,
        "details": f"X_train={data_pack.x_train.shape}, y_train={data_pack.y_train.shape}"
    })
except Exception as e:
    results.append({
        "test": "数据预处理",
        "success": False,
        "details": str(e)
    })

# 测试模型库构建
print("[4/10] 模型库构建测试")
try:
    from models.model_zoo import build_model_zoo
    zoo = build_model_zoo(42)
    results.append({
        "test": "模型库构建",
        "success": True,
        "details": f"{len(zoo)} 个模型: {list(zoo.keys())}"
    })
except Exception as e:
    results.append({
        "test": "模型库构建",
        "success": False,
        "details": str(e)
    })

# 测试 sklearn 模型训练和保存
print("[5/10] sklearn 模型训练与保存测试")
try:
    import joblib
    from sklearn.metrics import r2_score
    from pathlib import Path
    
    model = zoo['RandomForest']
    model.fit(data_pack.x_train, data_pack.y_train)
    pred = model.predict(data_pack.x_test)
    r2 = r2_score(data_pack.y_test, pred, multioutput='uniform_average')
    
    model_path = Path('test_output') / 'models' / 'RandomForest.joblib'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    
    saved = model_path.exists()
    results.append({
        "test": "sklearn模型训练与保存",
        "success": True,
        "details": f"R2={r2:.4f}, 模型保存={saved}"
    })
except Exception as e:
    results.append({
        "test": "sklearn模型训练与保存",
        "success": False,
        "details": str(e)
    })

# 测试深度学习模型训练
print("[6/10] 深度学习模型训练测试")
try:
    from models.deep_models import MLPRegressorNet
    from utils.common import get_device
    import torch
    
    device = get_device()
    model = MLPRegressorNet(data_pack.x_train.shape[1], data_pack.y_train.shape[1])
    model = model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    
    x_t = torch.tensor(data_pack.x_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(data_pack.y_train, dtype=torch.float32).to(device)
    
    model.train()
    optimizer.zero_grad()
    pred = model(x_t)
    loss = criterion(pred, y_t)
    loss.backward()
    optimizer.step()
    
    results.append({
        "test": "深度学习模型训练",
        "success": True,
        "details": f"设备={device}, loss={loss.item():.6f}"
    })
except Exception as e:
    results.append({
        "test": "深度学习模型训练",
        "success": False,
        "details": str(e)
    })

# 检查现有输出
print("[7/10] 现有输出检查")
try:
    from pathlib import Path
    output_dir = Path('outputs')
    
    if output_dir.exists():
        models_dir = output_dir / 'models'
        model_files = []
        if models_dir.exists():
            model_files = [f.name for f in models_dir.glob('*')]
        
        tables_dir = output_dir / 'tables'
        leaderboard_exists = (tables_dir / 'model_leaderboard.json').exists()
        
        results.append({
            "test": "现有输出检查",
            "success": True,
            "details": f"模型文件={model_files}, leaderboard={leaderboard_exists}"
        })
    else:
        results.append({
            "test": "现有输出检查",
            "success": False,
            "details": "outputs目录不存在"
        })
except Exception as e:
    results.append({
        "test": "现有输出检查",
        "success": False,
        "details": str(e)
    })

# 测试敏感性分析
print("[8/10] 敏感性分析测试")
try:
    from sensitivity.analyzer import run_sensitivity_suite
    results.append({
        "test": "敏感性分析模块",
        "success": True,
        "details": "模块导入成功"
    })
except Exception as e:
    results.append({
        "test": "敏感性分析模块",
        "success": False,
        "details": str(e)
    })

# 测试优化模块
print("[9/10] 多目标优化测试")
try:
    from optimization.multi_objective import run_multi_objective_optimization
    results.append({
        "test": "多目标优化模块",
        "success": True,
        "details": "模块导入成功"
    })
except Exception as e:
    results.append({
        "test": "多目标优化模块",
        "success": False,
        "details": str(e)
    })

# 测试 RL 模块
print("[10/10] 强化学习测试")
try:
    from rl.env import EngineOptimizationEnv
    env = EngineOptimizationEnv(n_features=5)
    obs, _ = env.reset()
    results.append({
        "test": "强化学习模块",
        "success": True,
        "details": f"状态空间={env.observation_space.shape}, 动作空间={env.action_space.shape}"
    })
except Exception as e:
    results.append({
        "test": "强化学习模块",
        "success": False,
        "details": str(e)
    })

# 生成报告
print("\n" + "="*50)
print("测试报告")
print("="*50)

passed = sum(1 for r in results if r["success"])
total = len(results)

print(f"\n总体结果: {passed}/{total} ({passed/total*100:.1f}%)")

print("\n详细结果:")
for r in results:
    status = "✅" if r["success"] else "❌"
    print(f"  {status} {r['test']}: {r['details']}")

# 保存报告
with open('test_report.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n报告已保存到 test_report.json")