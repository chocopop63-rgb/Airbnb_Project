# -*- coding: utf-8 -*-
# =============================================================================
# Settings.py
# 用途：讀取 config/inference.json 與 config/model_registry.json，解析 TrainingRoot 路徑，
#       並把 Airbnb_DataCleaning 加入 sys.path（joblib 反序列化自訂類別時才找得到模組）
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.4 Step 5/6 整合規則）
# 原則：TrainingRoot 唯讀；路徑只在伺服器端使用，不回傳給呼叫端
# =============================================================================

# 匯入 json，用於讀取設定檔
import json
# 匯入 os，用於讀取環境變數覆寫設定路徑
import os
# 匯入 sys，用於把訓練專案加入模組搜尋路徑
import sys
# 匯入 Path，用於組合跨平台路徑
from pathlib import Path

# 推論專案根目錄（本檔位於 services/ 之下，往上一層）
PROJECT_DIR = Path(__file__).resolve().parent.parent
# 預設推論設定檔路徑（可用環境變數 AIRBNB_INFERENCE_CONFIG 覆寫）
DEFAULT_CONFIG = PROJECT_DIR / "config" / "inference.json"
# 預設模型註冊表路徑（可用環境變數 AIRBNB_MODEL_REGISTRY 覆寫）
DEFAULT_REGISTRY = PROJECT_DIR / "config" / "model_registry.json"


class Settings:
    """推論服務設定：原始設定字典、TrainingRoot、固定 run_id 與路徑解析函式。"""

    def __init__(self, config_path=None, registry_path=None):
        """讀取兩份設定檔並解析 TrainingRoot。"""
        # 決定推論設定檔路徑（參數 → 環境變數 → 預設）
        self.config_path = Path(config_path or os.environ.get("AIRBNB_INFERENCE_CONFIG") or DEFAULT_CONFIG)
        # 決定模型註冊表路徑（參數 → 環境變數 → 預設）
        self.registry_path = Path(registry_path or os.environ.get("AIRBNB_MODEL_REGISTRY") or DEFAULT_REGISTRY)
        # 讀取推論設定
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        # 讀取模型註冊表
        self.registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        # TrainingRoot 相對於推論專案根目錄解析（環境變數 AIRBNB_TRAINING_ROOT 可覆寫）
        root = os.environ.get("AIRBNB_TRAINING_ROOT") or self.config["training_root"]
        # 轉為絕對路徑
        self.training_root = (PROJECT_DIR / root).resolve() if not Path(root).is_absolute() else Path(root)
        # 固定批次 run_id
        self.run_id = self.config["run_id"]
        # 註冊表的 run_id 必須與推論設定一致（避免混用不同批次）
        if self.registry.get("run_id") != self.run_id:
            # 設定錯誤直接停止啟動
            raise ValueError("inference.json 與 model_registry.json 的 run_id 不一致")
        # 預設模型 ID
        self.default_experiment = self.config["default_experiment"]

    def path(self, key):
        """依 paths 鍵取得 TrainingRoot 下的絕對路徑（{run_id} 會被替換）。"""
        # 取出相對路徑樣板並替換 run_id
        rel = self.config["paths"][key].format(run_id=self.run_id)
        # 回傳絕對路徑
        return self.training_root / rel

    def limit(self, key):
        """取得 limits 區段的數值上限。"""
        # 回傳設定值
        return self.config["limits"][key]


def attach_training_root(training_root):
    """把 TrainingRoot 附加到 sys.path 尾端（不覆蓋本專案的 main.py 等同名模組）。"""
    # 轉為字串路徑
    root = str(training_root)
    # 只在尚未加入時附加
    if root not in sys.path:
        # 附加在尾端，本專案模組優先
        sys.path.append(root)


# 模組匯入時即建立全域設定（其他服務模組匯入本檔即可保證 TrainingRoot 已在搜尋路徑）
SETTINGS = Settings()
# 立即附加 TrainingRoot，讓 ModelPrediction / ModelTraining / FeatureTransformers 可被 import
attach_training_root(SETTINGS.training_root)
