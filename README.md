# German Invoice OCR + LLM Project (GPU Edition)

此仓库是 `OCR-LLM` 的 GPU 专用分支，核心 OCR 基于 `PaddlePaddle`（PaddleOCR），默认启用 GPU 加速；其余接口和功能与 OCR-LLM 保持一致。

## 主要功能
- 基于 PaddleOCR 的检测与识别（GPU 加速）
- 使用 Ollama + Mistral 进行结构化字段抽取与摘要
- 提供 FastAPI REST 接口：文件上传、提取结果查询、健康检查
- 将提取结果持久化到数据库

---

## 快速使用说明（推荐：Conda）

### 先决条件
- 已安装 Conda（Miniconda / Anaconda）或可用的 Python（建议使用 Conda 以获得二进制依赖）
- NVIDIA 驱动和 CUDA 与 `paddlepaddle-gpu` 相兼容（本仓库在 GPU 上测试通过）
- 已安装 Ollama（用于本地 LLM 服务），或可使用远端 Ollama 服务

### 推荐安装（Conda, Windows 示例）

```powershell
# 进入项目目录
cd D:\Study\OCR-LLM-gpu

# 创建 Python 3.10 环境（与部分二进制包兼容）
conda create -n ocr-llm-py310 python=3.10 -y
conda activate ocr-llm-py310

# 用 conda 安装大体积二进制依赖（poppler/tesseract/opencv/pymupdf）
conda install -c conda-forge pymupdf=1.20.2 opencv=4.6.0 poppler tesseract -y

# 升级 pip 工具并安装 Python 包（部分包从 requirements-pip.txt 安装）
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

# 安装 GPU 版 Paddle（选择与系统 CUDA 版本匹配的 wheel）
python -m pip install paddlepaddle-gpu -f https://www.paddlepaddle.org.cn/whl/windows.html
```

说明：如果你不使用 Conda，也可以用 `venv` 但可能需要手动解决 `PyMuPDF` / `opencv` 等二进制依赖的编译或 wheel 问题。

### 环境变量
复制示例并按需修改：

```powershell
copy .env.example .env
# 编辑 .env 设置：OLLAMA_HOST、DATABASE_URL、OCR_USE_GPU=true 等
```

---

## 启动服务

开发模式：

```bash
uvicorn backend.main:app --reload --port 8000
```

生产模式：

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

服务启动后：
- API 文档：`http://localhost:8000/docs`
- 健康检查：`http://localhost:8000/health`

示例（PowerShell）检查健康：

```powershell
Invoke-WebRequest -Uri "http://127.0.0.1:8000/health" -Method GET | Select-Object StatusCode, Content
```

---

## 常用 API 示例

1) 提交发票进行提取 (`POST /extract-invoice`)

curl 示例（跨平台）：

```bash
curl -F "file=@/path/to/invoice.pdf" "http://127.0.0.1:8000/extract-invoice?user_id=me&batch_id=batch1"
```

Python requests 示例：

```python
import requests
files = {'file': open('invoice.pdf','rb')}
resp = requests.post('http://127.0.0.1:8000/extract-invoice?user_id=me', files=files)
print(resp.json())
```

响应包含 `extraction_id`，可用于查询：

```bash
curl http://127.0.0.1:8000/extraction/<extraction_id>
```

2) 列表查询（分页）：

```bash
curl "http://127.0.0.1:8000/extractions?skip=0&limit=10"
```

3) API 信息：

```bash
curl http://127.0.0.1:8000/api
```

---

## 文件与关键位置

- 后端入口：`backend/main.py`
- OCR 引擎：`backend/ocr_engine.py`
- LLM 客户端：`backend/llm_engine.py`
- LLM 提示词：`prompts/invoice_extraction_prompt.txt`（可直接编辑；也可通过 `LLM_PROMPT_FILE` 环境变量指定自定义文件）
- 数据模型：`backend/models.py`
- 数据库：`backend/database.py`

上传与结果目录：`data/uploads/`、`data/results/`

---

## 故障排查要点

- 如果启动时出现模型下载过程，请耐心等待（首次启动会自动下载 PaddleOCR 模型）。
- 常见安装问题：`PyMuPDF`、`opencv` 等建议使用 Conda 提供的二进制包以避免编译失败。
- numpy ABI 问题：若遇到 `module compiled against ABI` 错误，可尝试调整 `numpy` 版本（示例中使用 `numpy==1.26.4` 与 paddle 兼容）。
- 如果 `paddle` 报告没有 GPU，请确认 `paddlepaddle-gpu` 是否正确安装且 CUDA 驱动与版本匹配。
- Ollama 连接：确认 `ollama serve` 已在 `OLLAMA_HOST` 指定地址运行并且已拉取 `mistral` 模型（`ollama pull mistral`）。

日志位置：`logs/` 下查看应用日志以定位错误。

---

## 运行示例（端到端测试建议流程）
1. 启动 Ollama（若本地运行）：`ollama serve`
2. 启动后端服务：`uvicorn backend.main:app --port 8000`
3. 调用 `POST /extract-invoice` 上传示例发票文件
4. 使用 `GET /extraction/{extraction_id}` 验证提取结果与保存

---

## 备注与建议

- 为了稳定性，生产环境建议通过 Docker/Compose 部署并绑定持久化卷用于模型缓存与数据库。
- 对于大文档或高并发场景，建议使用异步队列（如 Redis + RQ/Celery）来异步处理 OCR 与 LLM 任务。

---

## 许可证
MIT License

---

如需我把 README 中的某一段扩展为独立文档（例如详细的 Docker 部署或调试指南），告诉我我来拆分。 
