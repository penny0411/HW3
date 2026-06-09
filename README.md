# 智慧物聯網作業 HW3 - 多元線性回歸分析

## 專案簡介
本專案為智慧物聯網作業三，主要透過機器學習模型（多元線性回歸）來分析及預測「Adult Census Income」資料集中的「每週工作時數」(hours-per-week)。專案中實作了完整的 CRISP-DM 流程（包含資料庫清理、特徵選擇、模型建立與評估），並包含了對其他進階模型的優劣分析。

## 主要檔案與功能說明
* **`4112056033_hw3.py`**: 核心 Python 程式碼，執行以下步驟：
  * **資料預處理**：載入 adult.csv、處理缺失值 (`?`)、對類別特徵進行 Label Encoding。
  * **特徵工程**：使用 `SelectKBest` 篩選出與目標最相關的前 10 個特徵，並對資料進行 StandardScaler 標準化。
  * **模型訓練**：使用 `LinearRegression` (多元線性回歸) 模型預測 `hours.per.week`。
  * **模型評估**：計算出 MSE 與 R2 Score。
  * **視覺化輸出**：自動生成包括預測結果、殘差分佈以及特徵信賴係數等視覺化圖表。

* **`4112056033_hw3_report.md` / 各項 PDF 報告**: 詳細紀錄了 CRISP-DM 的各階段分析結果與 AI 輔助開發的對話紀錄。
  * `全部合併的文件報告.pdf`
  * `CRISP-DM 流程.pdf`
  * `ChatGPT 小對話過程.pdf`
  * [NotebookLM 線上筆記](https://notebooklm.google.com/notebook/21d09e99-7203-43c8-abfe-e0a1cd8dfb50) (備份: `NotebookLM.pdf`)
  * `網路上主流或較優解法之比較與說明.pdf`

* **視覺化圖表**:
  * `prediction_plot.png`: 散佈圖顯示預測值與實際值的關連以及 95% 信賴區間。
  * `residuals_plot.png`: 殘差分佈。
  * `coefficients_plot.png`: 模型內各特徵的重要性長條圖。

## 模型結果摘要
* **最終特徵選用**: 年齡 (age), 教育程度 (education.num), 性別 (sex), 收入等級 (income), 職業 (occupation) 等核心特徵。
* **評估指標**:
  * **MSE (Mean Squared Error)**: 126.02
  * **R2 Score**: 0.12
* **成效分析**: 從係數的重要度可以發現，收入 (`income`) 與性別 (`sex`) 對預估工時具有最強烈的正向影響。線性回歸模型具備極高的解釋性，雖然受限於未處理極度非線性關係致使 R2 分數偏低，但仍提供了強大的初步分析基礎及趨勢參考。

## 環境需求
- Python 3.x
- pandas, numpy, matplotlib, seaborn, scikit-learn, scipy
