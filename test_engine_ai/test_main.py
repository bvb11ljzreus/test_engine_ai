import os
import sys
import subprocess
import time
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "engine_ai_project"))

from data.io import load_dataset_auto, detect_xy_columns
from data.doe import generate_doe
from data.preprocess import preprocess_pipeline
from models.trainer import train_all_models, train_stacking_model
from models.surrogate import run_surrogate_benchmark
from models.automl import run_optuna_search
from rl.trainers import run_rl_optimization
from optimization.multi_objective import run_multi_objective_optimization
from sensitivity.analyzer import run_sensitivity_suite
from reports.report_generator import build_report
from visualization.plotter import plot_prediction_scatter, plot_residuals
from utils.config import load_config
from utils.common import ensure_dirs, save_json
from utils.real_params import export_real_params

TEST_OUT_DIR = Path(__file__).parent / "test_outputs"
ENGINE_PROJECT_DIR = Path(__file__).parent.parent / "engine_ai_project"

def run_command(cmd, cwd=None):
    """运行命令并捕获输出和错误"""
    try:
        result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=600)
        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "stdout": "", "stderr": "Command timed out", "returncode": -1}
    except Exception as e:
        return {"success": False, "stdout": "", "stderr": str(e), "returncode": -1}

def test_data_module():
    """测试数据模块"""
    results = []
    
    try:
        print("[DATA TEST] 测试 CSV 加载")
        df = load_dataset_auto(str(ENGINE_PROJECT_DIR / "data" / "engine_dataset_template.csv"))
        results.append({"test": "CSV加载", "success": True, "dim": df.shape, "msg": ""})
    except Exception as e:
        results.append({"test": "CSV加载", "success": False, "dim": None, "msg": str(e)})
    
    try:
        print("[DATA TEST] 测试列检测")
        df = load_dataset_auto(str(ENGINE_PROJECT_DIR / "data" / "engine_dataset_template.csv"))
        x_cols, y_cols = detect_xy_columns(df, None)
        results.append({"test": "列检测", "success": True, "x_cols": len(x_cols), "y_cols": len(y_cols), "msg": ""})
    except Exception as e:
        results.append({"test": "列检测", "success": False, "x_cols": None, "y_cols": None, "msg": str(e)})
    
    try:
        print("[DATA TEST] 测试 DOE (LHS)")
        df = load_dataset_auto(str(ENGINE_PROJECT_DIR / "data" / "engine_dataset_template.csv"))
        x_cols, _ = detect_xy_columns(df, None)
        design_df = generate_doe(df[x_cols], method="lhs", n_samples=50)
        results.append({"test": "DOE_LHS", "success": True, "dim": design_df.shape, "msg": ""})
    except Exception as e:
        results.append({"test": "DOE_LHS", "success": False, "dim": None, "msg": str(e)})
    
    try:
        print("[DATA TEST] 测试 DOE (Sobol)")
        df = load_dataset_auto(str(ENGINE_PROJECT_DIR / "data" / "engine_dataset_template.csv"))
        x_cols, _ = detect_xy_columns(df, None)
        design_df = generate_doe(df[x_cols], method="sobol", n_samples=50)
        results.append({"test": "DOE_Sobol", "success": True, "dim": design_df.shape, "msg": ""})
    except Exception as e:
        results.append({"test": "DOE_Sobol", "success": False, "dim": None, "msg": str(e)})
    
    try:
        print("[DATA TEST] 测试 DOE (full_factorial)")
        df = load_dataset_auto(str(ENGINE_PROJECT_DIR / "data" / "engine_dataset_template.csv"))
        x_cols, _ = detect_xy_columns(df, None)
        design_df = generate_doe(df[x_cols], method="full_factorial", n_samples=50)
        results.append({"test": "DOE_FullFactorial", "success": True, "dim": design_df.shape, "msg": ""})
    except Exception as e:
        results.append({"test": "DOE_FullFactorial", "success": False, "dim": None, "msg": str(e)})
    
    return results

def test_model_training():
    """测试模型训练模块"""
    results = []
    
    try:
        cfg = load_config(str(ENGINE_PROJECT_DIR / "config.yaml"))
        df = load_dataset_auto(cfg["data"]["file_path"])
        x_cols, y_cols = detect_xy_columns(df, cfg["data"].get("target_columns"))
        data_pack = preprocess_pipeline(df, x_cols, y_cols, cfg)
        
        print(f"[MODEL TEST] 训练数据: {data_pack.x_train.shape} -> {data_pack.y_train.shape}")
        
        t0 = time.time()
        train_result = train_all_models(data_pack, cfg, TEST_OUT_DIR)
        dt = time.time() - t0
        
        leaderboard = train_result.get("leaderboard", {})
        best_model = train_result.get("best_model", {})
        
        results.append({
            "test": "模型训练",
            "success": True,
            "n_models": len(leaderboard),
            "best_model": best_model.get("name"),
            "best_r2": best_model.get("score"),
            "time": f"{dt:.2f}s",
            "msg": ""
        })
        
        if cfg["training"].get("enable_stacking", True):
            try:
                print("[MODEL TEST] 测试 Stacking")
                stack_res = train_stacking_model(data_pack, train_result, TEST_OUT_DIR)
                results.append({"test": "Stacking", "success": True, "metrics": stack_res.get("metrics"), "msg": ""})
            except Exception as e:
                results.append({"test": "Stacking", "success": False, "msg": str(e)})
        
        if cfg["training"].get("enable_automl", True):
            try:
                print("[MODEL TEST] 测试 AutoML")
                automl_res = run_optuna_search(data_pack, cfg, TEST_OUT_DIR)
                results.append({"test": "AutoML", "success": True, "r2": automl_res.get("metrics", {}).get("R2"), "msg": ""})
            except Exception as e:
                results.append({"test": "AutoML", "success": False, "msg": str(e)})
        
        try:
            print("[MODEL TEST] 测试 Surrogate")
            sur_res = run_surrogate_benchmark(data_pack, cfg, TEST_OUT_DIR)
            results.append({"test": "Surrogate", "success": True, "best": sur_res.get("best_model"), "msg": ""})
        except Exception as e:
            results.append({"test": "Surrogate", "success": False, "msg": str(e)})
        
    except Exception as e:
        results.append({"test": "模型训练", "success": False, "msg": str(e)})
    
    return results

def test_sensitivity():
    """测试敏感性分析模块"""
    results = []
    
    try:
        cfg = load_config(str(ENGINE_PROJECT_DIR / "config.yaml"))
        t0 = time.time()
        run_sensitivity_suite(cfg, TEST_OUT_DIR)
        dt = time.time() - t0
        
        results.append({
            "test": "敏感性分析",
            "success": True,
            "time": f"{dt:.2f}s",
            "msg": ""
        })
    except Exception as e:
        results.append({"test": "敏感性分析", "success": False, "msg": str(e)})
    
    return results

def test_optimization():
    """测试多目标优化模块"""
    results = []
    
    try:
        cfg = load_config(str(ENGINE_PROJECT_DIR / "config.yaml"))
        t0 = time.time()
        run_multi_objective_optimization(cfg, TEST_OUT_DIR)
        dt = time.time() - t0
        
        results.append({
            "test": "多目标优化",
            "success": True,
            "time": f"{dt:.2f}s",
            "msg": ""
        })
    except Exception as e:
        results.append({"test": "多目标优化", "success": False, "msg": str(e)})
    
    return results

def test_rl():
    """测试强化学习模块"""
    results = []
    
    try:
        cfg = load_config(str(ENGINE_PROJECT_DIR / "config.yaml"))
        t0 = time.time()
        run_rl_optimization(cfg, TEST_OUT_DIR)
        dt = time.time() - t0
        
        results.append({
            "test": "强化学习",
            "success": True,
            "time": f"{dt:.2f}s",
            "msg": ""
        })
    except Exception as e:
        results.append({"test": "强化学习", "success": False, "msg": str(e)})
    
    return results

def test_report():
    """测试报告生成模块"""
    results = []
    
    try:
        cfg = load_config(str(ENGINE_PROJECT_DIR / "config.yaml"))
        build_report(cfg, TEST_OUT_DIR)
        results.append({"test": "报告生成", "success": True, "msg": ""})
    except Exception as e:
        results.append({"test": "报告生成", "success": False, "msg": str(e)})
    
    return results

def test_command_line():
    """测试命令行接口"""
    results = []
    commands = [
        ("--train", "训练命令"),
        ("--sensitivity", "敏感性分析命令"),
        ("--optimize", "优化命令"),
        ("--rl", "强化学习命令"),
        ("--report", "报告命令"),
    ]
    
    for cmd_arg, desc in commands:
        print(f"[CMD TEST] 测试 {cmd_arg}")
        result = run_command(f"python main.py {cmd_arg}", cwd=ENGINE_PROJECT_DIR)
        results.append({
            "test": desc,
            "command": f"python main.py {cmd_arg}",
            "success": result["success"],
            "stdout": result["stdout"][-500:] if len(result["stdout"]) > 500 else result["stdout"],
            "stderr": result["stderr"][-500:] if len(result["stderr"]) > 500 else result["stderr"],
            "returncode": result["returncode"]
        })
    
    return results

def check_output_structure():
    """检查输出目录结构"""
    expected_dirs = [
        "models",
        "figures",
        "tables",
        "optimization",
        "sensitivity",
        "rl",
        "reports",
    ]
    
    results = []
    out_dir = ENGINE_PROJECT_DIR / "outputs"
    
    for dir_name in expected_dirs:
        dir_path = out_dir / dir_name
        exists = dir_path.exists()
        n_files = len(list(dir_path.glob("*"))) if exists else 0
        results.append({
            "dir": dir_name,
            "exists": exists,
            "file_count": n_files,
            "files": [f.name for f in dir_path.glob("*")][:5] if exists else []
        })
    
    return results

def generate_test_report(all_results):
    """生成测试报告"""
    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {},
        "details": all_results
    }
    
    total_tests = 0
    passed_tests = 0
    
    for module, tests in all_results.items():
        module_passed = sum(1 for t in tests if t.get("success", False))
        module_total = len(tests)
        total_tests += module_total
        passed_tests += module_passed
        
        report["summary"][module] = {
            "passed": module_passed,
            "total": module_total,
            "percentage": f"{(module_passed/module_total)*100:.1f}%"
        }
    
    report["summary"]["overall"] = {
        "passed": passed_tests,
        "total": total_tests,
        "percentage": f"{(passed_tests/total_tests)*100:.1f}%"
    }
    
    return report

def print_report(report):
    """打印格式化报告"""
    print("\n" + "="*80)
    print("ENGINE AI PROJECT TEST REPORT")
    print("="*80)
    
    print(f"\n测试时间: {report['timestamp']}")
    
    print("\n【测试摘要】")
    print("-" * 40)
    for module, stats in report["summary"].items():
        if module == "overall":
            continue
        status = "✅" if stats["passed"] == stats["total"] else "⚠️"
        print(f"{status} {module}: {stats['passed']}/{stats['total']} ({stats['percentage']})")
    
    overall = report["summary"]["overall"]
    status = "✅" if overall["passed"] == overall["total"] else "❌"
    print(f"\n{status} 总体: {overall['passed']}/{overall['total']} ({overall['percentage']})")
    
    print("\n【详细结果】")
    print("-" * 40)
    for module, tests in report["details"].items():
        print(f"\n{module}:")
        for test in tests:
            status = "✅" if test.get("success") else "❌"
            msg = test.get("msg", "")
            if msg:
                msg = f" | {msg[:100]}..." if len(msg) > 100 else f" | {msg}"
            print(f"  {status} {test.get('test', 'Unknown')}{msg}")

def main():
    ensure_dirs([TEST_OUT_DIR])
    
    print("="*80)
    print("ENGINE AI PROJECT 自动化测试套件")
    print("="*80)
    
    all_results = {}
    
    print("\n--- 1. 数据模块测试 ---")
    all_results["数据模块"] = test_data_module()
    
    print("\n--- 2. 模型训练测试 ---")
    all_results["模型训练"] = test_model_training()
    
    print("\n--- 3. 敏感性分析测试 ---")
    all_results["敏感性分析"] = test_sensitivity()
    
    print("\n--- 4. 多目标优化测试 ---")
    all_results["多目标优化"] = test_optimization()
    
    print("\n--- 5. 强化学习测试 ---")
    all_results["强化学习"] = test_rl()
    
    print("\n--- 6. 报告生成测试 ---")
    all_results["报告生成"] = test_report()
    
    print("\n--- 7. 命令行测试 ---")
    all_results["命令行"] = test_command_line()
    
    print("\n--- 8. 输出结构检查 ---")
    all_results["输出结构"] = check_output_structure()
    
    report = generate_test_report(all_results)
    
    with open(TEST_OUT_DIR / "test_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print_report(report)
    
    print(f"\n完整报告已保存至: {TEST_OUT_DIR / 'test_report.json'}")

if __name__ == "__main__":
    main()