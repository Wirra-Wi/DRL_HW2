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
- 網格尺寸可自訂，最小 4×4、最大 8×15
- 使用相同參數比較 Q-learning vs SARSA
- 顯示累積獎勵曲線、移動平均曲線、策略路徑視覺化
- 策略路徑顯示基於訓練後的最終 greedy policy
- 若網格尺寸變大，請適當增加 `episodes` 或降低 `epsilon`，以改善 SARSA 收斂效果
- 預設回合數設為 1500，最大允許 2500。

## 理論比較與討論

- Q-learning 為離策略（Off-policy）方法，其更新基於「下一狀態的最佳可能行動」，即使該行動未實際執行。
- SARSA 為同策略（On-policy）方法，其更新基於「實際採取的行動」，因此會反映探索策略的影響。
- 一般而言：
  - Q-learning 傾向學習到理論上的最優策略，但在訓練過程中可能較具風險。
  - SARSA 則傾向學習在實際探索策略下較安全、穩定的行為。

## 結論要求

- 在本實驗中，Q-learning 與 SARSA 的主要差異在於更新方式與探索行為的反映。
- Q-learning 通常能學到更偏離策略探索時的理論最優策略，因此收斂時可能會出現較高波動和冒險路徑。
- SARSA 則會把實際探索過程納入更新，因此其路徑較為保守、穩定，對懸崖環境的風險反應較直接。
- 如果要追求理論最優且可容忍較高風險，應選擇 Q-learning。
- 如果希望策略在探索過程中更安全、收斂更穩定，則應選擇 SARSA。
