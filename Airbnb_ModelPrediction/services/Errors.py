# -*- coding: utf-8 -*-
# =============================================================================
# Errors.py
# 用途：統一 API 錯誤類別與錯誤代碼（依 08 文件 7.8：400 / 404 / 409 / 413 / 422 / 503）
# 原則：錯誤訊息不得外洩伺服器路徑；回應固定含 error_code、message、field_errors、request_id
# =============================================================================


class ApiError(Exception):
    """可直接轉成 JSON 錯誤回應的例外。"""

    def __init__(self, status_code, error_code, message, field_errors=None):
        """status_code：HTTP 狀態碼；error_code：固定代碼；message：中文說明；field_errors：欄位錯誤清單。"""
        # 呼叫父類別建構子，保留訊息
        super().__init__(message)
        # HTTP 狀態碼
        self.status_code = status_code
        # 錯誤代碼（例如 MODEL_NOT_FOUND）
        self.error_code = error_code
        # 錯誤說明
        self.message = message
        # 欄位錯誤（沒有則為空清單）
        self.field_errors = list(field_errors or [])


def bad_request(message):
    """400：請求格式錯誤。"""
    # 建立例外
    return ApiError(400, "BAD_REQUEST", message)


def not_found(experiment_id):
    """404：模型不存在或未核准。"""
    # 建立例外
    return ApiError(404, "MODEL_NOT_FOUND", f"模型 {experiment_id} 不存在或未核准上架")


def version_conflict(requested, expected):
    """409：請求的 run_id 與服務固定版本不符。"""
    # 建立例外
    return ApiError(409, "RUN_ID_CONFLICT", f"run_id {requested} 與服務版本 {expected} 不符")


def too_large(message):
    """413：超出筆數或大小限制。"""
    # 建立例外
    return ApiError(413, "PAYLOAD_TOO_LARGE", message)


def invalid_fields(field_errors, message="欄位不合法"):
    """422：欄位內容不合法（含跨欄位檢查）。"""
    # 建立例外
    return ApiError(422, "VALIDATION_ERROR", message, field_errors)


def not_ready(message):
    """503：模型未就緒。"""
    # 建立例外
    return ApiError(503, "MODEL_NOT_READY", message)
