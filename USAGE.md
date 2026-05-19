# Windows PowerShell 快速上手

## 启动

```powershell
cd D:\Study\OCR-LLM-gpu
conda activate ocr-llm-py310
ollama serve
```

另开一个窗口启动后端：

```powershell
cd D:\Study\OCR-LLM-gpu
conda activate ocr-llm-py310
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

## 第一次运行

PaddleOCR 首次使用某个语言模型时会自动下载模型到 `C:\Users\<用户名>\.paddleocr\whl\`。看到下载进度是正常的，之后会走本地缓存。

如果想先预热缓存：

```powershell
python -c "from paddleocr import PaddleOCR; PaddleOCR(lang='de', use_gpu=True, show_log=False)"
```

## 使用

- 前端：`http://127.0.0.1:8000/`
- API 文档：`http://127.0.0.1:8000/docs`
- 健康检查：

```powershell
$health = Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -UseBasicParsing | ConvertFrom-Json
$health | Select-Object status, ocr_available, llm_available, database_available
```

- 命令行上传：

```powershell
$filePath = "D:\path\to\invoice.pdf"
curl -F "file=@$filePath" "http://127.0.0.1:8000/extract-invoice?user_id=test&batch_id=batch1"
```

## 说明

- 前端已经包含：解释性标签、字段级置信度、AI 推理日志、OCR 预览。
- Windows 下启动后端建议不要加 `--reload`。
- 如果 OCR 不可用，先检查 GPU、Ollama、以及环境 `ocr-llm-py310` 是否激活。

## 停止

在对应窗口按 `Ctrl+C` 停止 `uvicorn` 和 `ollama serve`。
