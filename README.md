# AI Slide Presenter

AI Slide Presenter 是一個 Gradio 工具，可以讀取 PowerPoint 投影片與備忘稿，使用 VoxCPM2 產生旁白，並輸出帶有字幕的簡報影片。

## 功能

- 匯入 `.pptx`，將每頁投影片匯出成圖片。
- 讀取每頁 PowerPoint 備忘稿作為旁白文字，並在換頁前後加入短暫停頓。
- 上傳或錄製參考音訊，使用 VoxCPM2 產生相似聲線的旁白。
- 可用 SenseVoice 自動辨識參考音訊的逐字稿。
- 可用 HY-MT 將備忘稿翻譯成其他語言後再配音，翻成中文時會轉為台灣正體。
- 可用 WhisperX 產生 `.srt` 字幕，並可用 ffmpeg 燒錄到影片。

## 系統需求

- Windows
- Python 3.10
- Conda / Anaconda / Miniconda
- NVIDIA GPU 與可用的 CUDA 版 PyTorch，建議顯存 10GB 以上
- Microsoft PowerPoint
- ffmpeg，需加入 `PATH`

第一次執行時會下載模型，請確認網路與硬碟空間足夠。

## 安裝

```bat
conda create -n ai-slide-presenter python=3.10 -y
conda activate ai-slide-presenter
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
```

最後一行是為了避免安裝其他套件後 PyTorch 被換成非 CUDA 版本。如果你的 CUDA 版本不是 `cu130`，請到 PyTorch 官網換成對應的安裝指令。

## 執行

直接執行：

```bat
run.bat
```

或手動執行：

```bat
conda activate ai-slide-presenter
python app.py --port 8808
# 啟動後開啟瀏覽器：http://localhost:8808
```

`run.bat` 會先嘗試使用 PATH 裡的 `conda`，找不到時會搜尋常見 Anaconda / Miniconda 路徑。如果你的安裝位置不同，請在 `run.bat` 裡設定：

```bat
set "CONDA_ACTIVATE=C:\你的路徑\Scripts\activate.bat"
```

## 使用方式

1. 上傳 `.pptx` 檔案，並確認每頁備忘稿已填好旁白內容。
2. 上傳或錄製一段參考音訊，長度請控制在 45 秒內，超過的部分不會被使用。
3. 填入參考音訊的逐字稿，或按「自動辨識參考音訊」。逐字稿必須與音訊內容完全一致，否則音色複製會失準。
4. 需要翻譯時選擇「翻譯目標語言」；旁白參數、換頁停頓與字幕選項在「進階設定」裡。
5. 按「製作影片」。

輸出檔會放在 `outputs/run_*/`。若啟用字幕燒錄，影片為 `video_with_subtitles.mp4`，否則為 `video.mp4`；有開啟「產生字幕檔」時會一併輸出 `subtitles.srt`。
