// =============================================================================
// map.js
// 用途：房源分布地圖：向 /Map/Data 取得點位，以 Leaflet + MarkerCluster 顯示實際評分與預測（分開樣式）
// 依據：08_Airbnb_Step7_網頁應用Pipeline流程框架（7.9 房源分布地圖）
// =============================================================================

(function () { // 立即執行函式
    "use strict"; // 嚴格模式
    var form = document.getElementById("mapFilter"); // 篩選表單
    var status = document.getElementById("mapStatus"); // 狀態列
    if (!form || typeof L === "undefined") { if (status) { status.textContent = "地圖套件載入失敗（需要網路連線載入 Leaflet）"; } return; } // 套件未載入
    var map = L.map("map").setView([40.7128, -73.95], 11); // 以紐約為中心
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { // 底圖
        maxZoom: 19, // 最大縮放
        attribution: "&copy; OpenStreetMap contributors" // 版權
    }).addTo(map); // 加入地圖
    var cluster = L.markerClusterGroup({ chunkedLoading: true, maxClusterRadius: 50 }); // 群集圖層（分段載入兩萬點）
    map.addLayer(cluster); // 加入地圖

    function esc(s) { // HTML 跳脫（防 XSS）
        return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) { // 替換特殊字元
            return { "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]; // 對應實體
        }); // 結束替換
    } // 結束 esc

    function style(p) { // 依類別決定樣式
        if (p.a === "high") { return { color: "#198754", fillColor: "#198754", fillOpacity: 0.8, radius: 5, weight: 1 }; } // 實際高分（實心綠）
        if (p.a === "low") { return { color: "#dc3545", fillColor: "#dc3545", fillOpacity: 0.8, radius: 5, weight: 1 }; } // 實際低分（實心紅）
        if (p.pc === "high") { return { color: "#0d6efd", fillColor: "#ffffff", fillOpacity: 0.6, radius: 5, weight: 2 }; } // 預測高分（藍框）
        if (p.pc === "low") { return { color: "#fd7e14", fillColor: "#ffffff", fillOpacity: 0.6, radius: 5, weight: 2 }; } // 預測低分（橘框）
        return { color: "#adb5bd", fillColor: "#adb5bd", fillOpacity: 0.6, radius: 4, weight: 1 }; // 未評分且未預測（灰）
    } // 結束 style

    function popup(p) { // 彈出視窗內容
        var lines = ["<strong>" + esc(p.n) + "</strong>（" + esc(p.g) + "）", esc(p.rt) + "｜$" + esc(p.p)]; // 地區、房型、價格
        if (p.a !== "none") { lines.push("實際評分 " + esc(p.r) + "（" + (p.a === "high" ? "高分" : "低分") + "）"); } // 實際評分
        else if (p.pl != null) { lines.push("預測低分機率 " + (p.pl * 100).toFixed(1) + "%（" + (p.pc === "low" ? "低分" : "高分") + "）"); } // 預測
        else { lines.push("未評分、無預測"); } // 無資料
        var key = encodeURIComponent(p.k); // 房源鍵
        lines.push("<a href=\"/Prediction/Single?listingKey=" + key + "\">預測</a> · <a href=\"/Simulation?listingKey=" + key + "\">模擬</a> · <a href=\"/History?ListingKey=" + key + "\">歷史</a>"); // 連結
        return lines.join("<br>"); // 組合
    } // 結束 popup

    function load() { // 載入點位
        var qs = new URLSearchParams(new FormData(form)).toString(); // 篩選條件
        status.textContent = "載入中…（選擇非預設模型時，第一次需重新推論未評分房源）"; // 提示
        fetch(form.dataset.url + "?" + qs, { headers: { "Accept": "application/json" } }) // 呼叫 /Map/Data
            .then(function (r) { return r.json().then(function (j) { if (!r.ok) { throw new Error(j.message || r.statusText); } return j; }); }) // 解析回應
            .then(function (d) { // 成功
                cluster.clearLayers(); // 清除舊點
                var markers = d.points.map(function (p) { return L.circleMarker([p.lat, p.lon], style(p)).bindPopup(popup(p)); }); // 建立標記
                cluster.addLayers(markers); // 批次加入
                status.textContent = "共 " + d.total + " 筆｜實際評分 " + d.rated + "｜模型預測 " + d.predicted + "｜未預測 " + d.unpredicted + "｜預測來源：" + d.predictionSource; // 統計
            }) // 結束成功
            .catch(function (err) { status.textContent = "載入失敗：" + err.message; }); // 失敗
    } // 結束 load

    form.addEventListener("submit", function (e) { e.preventDefault(); load(); }); // 套用篩選
    load(); // 初始載入
})(); // 執行
