# Cliff Walking RL 比較網頁

本專案以 Flask 建置一個可互動的 Cliff Walking 比較介面。使用者可以自訂網格大小、訓練參數，並透過後端驗證後執行 Q-learning 或 SARSA。

## 使用方式

1. 在專案資料夾 `d:\Class\強化學習\DRL_HW2` 中安裝依賴：
   ```bash
   pip install -r requirements.txt
   ```
2. 啟動 Flask 應用：
   ```bash
   python app.py
   ```
3. 開啟瀏覽器後前往 `http://127.0.0.1:5000/`。
4. 調整網格尺寸、回合數、ε、α、γ，按下訓練按鈕。

## 功能說明

- 後端驗證：`rows`, `cols`, `episodes`, `epsilon`, `alpha`, `gamma`, `method`
- 網格尺寸可自訂，最小 4×4、最大 20×30
- 使用相同參數比較 Q-learning vs SARSA
- 顯示累積獎勵曲線、移動平均曲線、策略路徑視覺化
- 可觀察兩種演算法在 Cliff Walking 的收斂與穩定性差異
