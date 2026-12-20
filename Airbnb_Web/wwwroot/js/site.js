// =============================================================================
// site.js
// 用途：共用前端行為：防止重複送出、行政區 → 社區連動下拉、Studio 時停用臥室數
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.7 共用 UX：防重複送出、保留表單）
// =============================================================================

(function () { // 立即執行函式，避免污染全域
    "use strict"; // 嚴格模式

    // ---- 防止重複送出：送出後停用按鈕並顯示處理中 ----
    document.querySelectorAll("form.js-once").forEach(function (form) { // 逐一標記的表單
        form.addEventListener("submit", function (e) { // 監聽送出
            if (form.dataset.submitted === "1") { e.preventDefault(); return; } // 已送出則阻擋
            if (window.jQuery && jQuery(form).valid && !jQuery(form).valid()) { return; } // 前端驗證未過時不鎖定
            form.dataset.submitted = "1"; // 標記已送出
            form.querySelectorAll("button[type=submit]").forEach(function (b) { // 逐一送出鈕
                b.disabled = true; // 停用
                b.dataset.text = b.textContent; // 保存原文字
                b.textContent = "處理中…"; // 顯示處理中
            }); // 結束逐一
        }); // 結束監聽
    }); // 結束逐一表單

    // ---- 行政區 → 社區連動 ----
    document.querySelectorAll(".listing-fields").forEach(function (box) { // 逐一 14 欄群組
        var hoods = {}; // 社區對照
        try { hoods = JSON.parse(box.dataset.hoods || "{}"); } catch (err) { hoods = {}; } // 解析對照 JSON
        var group = box.querySelector(".js-group"); // 行政區下拉
        var hood = box.querySelector(".js-hood"); // 社區下拉
        function fill() { // 依行政區填入社區
            var list = hoods[group.value] || []; // 該行政區的社區
            var keep = hood.value || hood.dataset.selected; // 目前值
            hood.innerHTML = ""; // 清空
            list.forEach(function (name) { // 逐一社區
                var opt = document.createElement("option"); // 建立選項
                opt.value = name; // 值
                opt.textContent = name; // 文字
                if (name === keep) { opt.selected = true; } // 保留原選擇
                hood.appendChild(opt); // 加入
            }); // 結束逐一
        } // 結束 fill
        if (group && hood && Object.keys(hoods).length > 0) { // 有對照才啟用
            fill(); // 初始化
            group.addEventListener("change", function () { hood.dataset.selected = ""; fill(); }); // 切換行政區時重填
        } // 結束判斷

        // ---- Studio 時臥室數留空並停用 ----
        var studio = box.querySelector(".js-studio"); // Studio 下拉
        var bedrooms = box.querySelector(".js-bedrooms"); // 臥室欄
        function syncStudio() { // 同步狀態
            var isStudio = studio.value === "1"; // 是否 Studio
            bedrooms.disabled = isStudio; // 停用臥室欄
            if (isStudio) { bedrooms.value = ""; } // 清空臥室數
        } // 結束 syncStudio
        if (studio && bedrooms) { // 兩者都存在
            syncStudio(); // 初始化
            studio.addEventListener("change", syncStudio); // 監聽變更
        } // 結束判斷
    }); // 結束逐一群組
})(); // 執行
