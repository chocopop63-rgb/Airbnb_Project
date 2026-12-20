// =============================================================================
// charts.js
// 用途：Chart.js 圖表：模型比較、校準曲線、閾值曲線、SHAP 業務欄位聚合（資料來自 canvas 的 data-points）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.11 儀表板、7.10 XAI）
// =============================================================================

(function () { // 立即執行函式
    "use strict"; // 嚴格模式
    if (typeof Chart === "undefined") { return; } // Chart.js 未載入（離線）時略過
    function data(id) { // 讀取 canvas 資料
        var el = document.getElementById(id); // 取得元素
        if (!el) { return null; } // 不存在
        try { return { el: el, points: JSON.parse(el.dataset.points || "[]") }; } catch (e) { return null; } // 解析 JSON
    } // 結束 data

    var cmp = data("cmpChart"); // 模型比較
    if (cmp) { // 有資料
        new Chart(cmp.el, { // 建立長條圖
            type: "bar", // 長條
            data: { // 資料
                labels: cmp.points.map(function (p) { return p.id; }), // 模型 ID
                datasets: [ // 指標
                    { label: "Macro F1", data: cmp.points.map(function (p) { return p.f1; }), backgroundColor: "#0d6efd" }, // Macro F1
                    { label: "AP（低分）", data: cmp.points.map(function (p) { return p.ap; }), backgroundColor: "#fd7e14" }, // AP
                    { label: "ROC AUC", data: cmp.points.map(function (p) { return p.auc; }), backgroundColor: "#6c757d" }, // AUC
                    { label: "Brier", data: cmp.points.map(function (p) { return p.brier; }), backgroundColor: "#20c997" } // Brier
                ] // 結束指標
            }, // 結束資料
            options: { scales: { y: { beginAtZero: true, max: 1 } } } // 0–1 尺度
        }); // 結束建立
    } // 結束判斷

    var cal = data("calChart"); // 校準曲線
    if (cal) { // 有資料
        var methods = Array.from(new Set(cal.points.map(function (p) { return p.method; }))); // 校準方式（raw / sigmoid）
        var colors = ["#0d6efd", "#dc3545", "#198754"]; // 顏色
        var sets = methods.map(function (m, i) { // 每種方式一條線
            return { label: m, data: cal.points.filter(function (p) { return p.method === m; }).map(function (p) { return { x: p.x, y: p.y }; }), borderColor: colors[i % 3], backgroundColor: colors[i % 3], showLine: true }; // 資料點
        }); // 結束 map
        sets.push({ label: "完美校準", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: "#adb5bd", borderDash: [4, 4], pointRadius: 0, showLine: true }); // 對角線
        new Chart(cal.el, { type: "scatter", data: { datasets: sets }, options: { scales: { x: { min: 0, max: 1, title: { display: true, text: "平均預測低分機率" } }, y: { min: 0, max: 1, title: { display: true, text: "實際低分比例" } } } } }); // 建立散佈圖
    } // 結束判斷

    var sweep = data("sweepChart"); // 閾值曲線
    if (sweep) { // 有資料
        var t = sweep.points.map(function (p) { return p.t; }); // 閾值
        new Chart(sweep.el, { // 建立折線圖
            type: "line", // 折線
            data: { // 資料
                labels: t, // X 軸
                datasets: [ // 指標
                    { label: "Macro F1", data: sweep.points.map(function (p) { return p.f1; }), borderColor: "#0d6efd", pointRadius: 0 }, // F1
                    { label: "低分 Recall", data: sweep.points.map(function (p) { return p.rl; }), borderColor: "#dc3545", pointRadius: 0 }, // Recall
                    { label: "低分 Precision", data: sweep.points.map(function (p) { return p.pl; }), borderColor: "#198754", pointRadius: 0 } // Precision
                ] // 結束指標
            }, // 結束資料
            options: { scales: { x: { type: "linear", min: 0, max: 1, title: { display: true, text: "低分閾值（選定 " + (sweep.el.dataset.threshold || "") + "）" } }, y: { min: 0, max: 1 } } } // 座標軸
        }); // 結束建立
    } // 結束判斷

    var grouped = data("groupedChart"); // SHAP 聚合
    if (grouped) { // 有資料
        var pts = grouped.points.slice(0, 14); // 最多 14 個業務欄位
        new Chart(grouped.el, { // 建立水平長條圖
            type: "bar", // 長條
            data: { // 資料
                labels: pts.map(function (p) { return p.name; }), // 業務欄位
                datasets: [{ label: "SHAP（低分方向 log-odds）", data: pts.map(function (p) { return p.value; }), backgroundColor: pts.map(function (p) { return p.value > 0 ? "#dc3545" : "#198754"; }) }] // 正紅負綠
            }, // 結束資料
            options: { indexAxis: "y", plugins: { legend: { display: false } } } // 水平、不顯示圖例
        }); // 結束建立
    } // 結束判斷
})(); // 執行
