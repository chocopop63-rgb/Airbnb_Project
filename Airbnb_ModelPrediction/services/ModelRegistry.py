# -*- coding: utf-8 -*-
# =============================================================================
# ModelRegistry.py
# 用途：啟動時預載並校驗所有核准模型；依 experiment_id / run_id 查找模型
# 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.4、7.5 模型註冊及推論 Pipeline）
# 原則：驗證失敗的模型不可選用；預設模型失敗 → readiness 不通過（503）；
#       每次請求自行指定模型，註冊表載入後唯讀，多使用者同時選不同模型互不干擾
# =============================================================================

# 匯入 Settings（確保 TrainingRoot 已加入 sys.path）
from services.Settings import SETTINGS
# 匯入 Bundle 載入與驗證函式
from services.BundleLoader import BundleError, load_candidate, load_selected, load_step5_transformer
# 匯入錯誤建構函式
from services.Errors import not_found, not_ready, version_conflict
# 匯入參考資料類別
from services.InputValidation import ReferenceProfile


class RegisteredModel:
    """單一已註冊模型：註冊表資訊、載入狀態與 SelectedBundle。"""

    def __init__(self, entry):
        """entry：model_registry.json 的單一模型設定。"""
        # 註冊表設定
        self.entry = entry
        # 實驗 ID
        self.experiment_id = entry["experiment_id"]
        # 載入後的 SelectedBundle（失敗為 None）
        self.bundle = None
        # 狀態：pending / ready / failed
        self.status = "pending"
        # 失敗原因（不含路徑）
        self.error = None

    def info(self, registry, default_id):
        """回傳 /api/v1/models 使用的公開資訊。"""
        # 組合資訊字典
        return {
            "experiment_id": self.experiment_id,                         # 模型 ID
            "model_name": self.entry["model_name"],                      # 演算法
            "display_name": self.entry["display_name"],                  # 顯示名稱
            "weight_strategy": self.entry["weight_strategy"],            # 類別權重
            "calibration": self.entry["calibration"],                    # 校準方式
            "threshold_low": float(self.entry["threshold_low"]),         # 低分閾值
            "validation_macro_f1": float(self.entry["validation_macro_f1"]),  # Validation Macro F1
            "source": self.entry["source"],                              # selected / candidate
            "is_default": self.experiment_id == default_id,              # 是否為預設模型
            "status": self.status,                                       # 載入狀態
            "error": self.error,                                         # 失敗原因
            "run_id": registry["run_id"],                                # 版本
            "schema_hash": registry["schema_hash"],                      # schema 指紋
        }  # 結束字典


class ModelRegistry:
    """模型註冊表：啟動時載入、之後唯讀。"""

    def __init__(self, settings=SETTINGS):
        """settings：推論設定（預設為全域設定）。"""
        # 保存設定
        self.settings = settings
        # 註冊表原始內容
        self.registry = settings.registry
        # 依 ID 保存模型（維持註冊表順序）
        self.models = {e["experiment_id"]: RegisteredModel(e) for e in self.registry["models"]}
        # 推論參考資料（載入後建立）
        self.profile = None
        # 啟動層級錯誤（例如 Step 5 轉換器缺檔）
        self.startup_error = None

    def load(self):
        """載入 Step 5 轉換器、所有模型與參考資料；單一模型失敗只標記不可用。"""
        # 嘗試載入共用的 Step 5 轉換器
        try:
            # 載入並核對雜湊
            transformer, step5_schema = load_step5_transformer(self.settings.path("step5_dir"), self.registry["step5_preprocessor_sha256"])
        # 轉換器失敗 → 所有候選都不可用
        except (BundleError, OSError, ValueError) as err:
            # 記錄啟動錯誤
            self.startup_error = str(err)
            # 轉換器設為 None（候選載入會失敗）
            transformer, step5_schema = None, None
        # 逐一模型載入
        for model in self.models.values():
            # 嘗試載入
            try:
                # Selected 使用既有 load_bundle
                if model.entry["source"] == "selected":
                    # 載入 Selected
                    model.bundle = load_selected(self.settings.path("selected_dir"), model.entry, self.registry)
                # 候選需要 Step 5 轉換器
                else:
                    # 轉換器不可用時直接失敗
                    if transformer is None:
                        # 拋出錯誤
                        raise BundleError("Step5/A1 轉換器不可用")
                    # 重建候選
                    model.bundle = load_candidate(self.settings.path("candidates_dir") / model.experiment_id,
                                                  model.entry, self.registry, transformer, step5_schema)
                # 標記可用
                model.status = "ready"
            # 任一檢查失敗 → 標記不可用（不回退到其他模型）
            except (BundleError, OSError, ValueError, AttributeError) as err:
                # 標記失敗
                model.status = "failed"
                # 保存原因
                model.error = str(err)
                # 清空 bundle
                model.bundle = None
        # 參考資料使用預設模型的轉換器截尾上界（任何可用模型皆同一 Step 5 轉換器）
        ready = [m for m in self.models.values() if m.status == "ready"]
        # 至少一個可用模型才建立參考資料
        if ready:
            # 建立參考資料
            self.profile = ReferenceProfile(self.settings.path("train_split"), self.settings.path("cleaned_csv"),
                                            ready[0].bundle.transformer.cap_upper_, self.settings.config["warnings"])  # 結束建構
        # 回傳自身
        return self

    @property
    def default_id(self):
        """預設模型 ID。"""
        # 回傳設定值
        return self.settings.default_experiment

    def is_ready(self):
        """readiness：預設模型可用且參考資料已建立。"""
        # 取得預設模型
        model = self.models.get(self.default_id)
        # 判斷
        return model is not None and model.status == "ready" and self.profile is not None

    def get(self, experiment_id=None, run_id=None):
        """依請求取得可用模型；版本不符 409、不存在 404、未就緒 503。"""
        # 服務未就緒
        if not self.is_ready():
            # 503
            raise not_ready("預設模型未就緒，請檢查模型註冊與 artifact")
        # 請求的 run_id 必須是固定批次
        if run_id is not None and run_id != self.registry["run_id"]:
            # 409
            raise version_conflict(run_id, self.registry["run_id"])
        # 省略時使用預設模型
        experiment_id = experiment_id or self.default_id
        # 查找模型
        model = self.models.get(experiment_id)
        # 不存在
        if model is None:
            # 404
            raise not_found(experiment_id)
        # 存在但驗證失敗
        if model.status != "ready":
            # 503（該模型不可選用）
            raise not_ready(f"模型 {experiment_id} 驗證失敗，目前不可選用")
        # 回傳
        return model

    def list_models(self):
        """回傳全部模型資訊（含失敗狀態）。"""
        # 逐一轉為公開資訊
        return [m.info(self.registry, self.default_id) for m in self.models.values()]
