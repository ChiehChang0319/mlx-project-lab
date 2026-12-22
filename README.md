# Apple 原生MLX框架 - mlx , mlx-lm , mlx-vlm , mlx-audio


## 一、項目背景

由於 AI 風潮盛行，加上現在NVIDIA GPU顯示卡太貴.....只好盡量找手邊現有資源來滿足需求，尋找免費開源的資源、用最低成本的方式來搭建一個AI開發環境 MVP (Minimum Viable Product，最小可行產品)，學習開源LLM模型、原生MLX框架、推理引擎、AI Agent工作模式，使用本地模型也可以避免AI Agent失控或疏失，將敏感數據資料上傳雲端大模型，這邊 AI agent 選擇開源 Opencode 來接入本地模型（因為 Claude Code 要付費，找開源替代方案）


## 二、項目簡介
### 1. 搭建原生MLX環境 

```bash
# 先安裝 uv 包管理工具

# 同步安裝套件依賴
uv sync

# 啟動 venv 虛擬環境 (避免跟本地環境衝突)
source .venv/bin/activate
```

### 1.1 專案項目虛擬環境

### MLX 底層框架
**｀mlx｀(MLX Core)**
```bash
uv pip show mlx

Name: mlx
Version: 0.32.5
Requires: mlx-metal
Required-by: mlx-audio, mlx-lm, mlx-project-lab, mlx-vlm
```

### 推理引擎 inference engine
**｀mlx-lm｀(Text 純文字/大型語言模型)** 
```bash
uv pip show mlx-lm

Name: mlx-lm
Version: 0.32.2
Requires: jinja2, mlx, numpy, protobuf, pyyaml, sentencepiece, transformers
Required-by: mlx-project-lab
```

**｀mlx-vlm｀(Vision & Multimodal 視頻和多模態語言)**
```bash 
uv pip show mlx-vlm

Name: mlx-vlm
Version: 0.8.5
Requires: cryptography, datasets, fastapi, httpx, jinja2, llguidance, miniaudio, mlx, mlx-audio, numpy, opencv-python, pillow, python-multipart, requests, sentencepiece, starlette, tqdm, transformers, uvicorn, websockets
Required-by: mlx-project-lab
```

**｀mlx-audio｀(Audio-Language 語音和音頻)**
```bash
uv pip show mlx-audio

Name: mlx-audio
Version: 0.6.12
Requires: anyio, certifi, filelock, fsspec, huggingface-hub, jinja2, miniaudio, mlx, numpy, requests, scipy, sentencepiece, sounddevice, tqdm, transformers, urllib3
Required-by: mlx-project-lab, mlx-vlm
```


### 安裝完後，`huggingface-hub` 套件也跟著一併安裝，也包含了 Hugging Face CLI `hf`

**Hugging Face Hub，就是 AI 模型的 GitHub，上面存放了許多的公開的模型**<br>

**默認下載模型放置位置：**
```bash
~/.cache/huggingface/hub/
```




**環境變量：** <br>
很重要！ 當你的本機SSD硬盤不大的時候，可以通過修改環境變量，指定模型下載的存儲位置到外部SSD，模型大小都是GB單位計算

```markdown
# 環境變量（默認預設值）

`HF_HOME` : ~/.cache/huggingface

`HF_HUB_CACHE` : ~/.cache/huggingface/hub
```



**Hugging Face CLI `hf`**
```bash
hf --help
```
![alt text](docs/images/hf.webp)





### 2. `mlx_lm.gernerate` 單次文字生成

**第一次執行會通過`hf download`自動下載 AI model，預設默認LLM模型為 Model ID : "mlx-community/Llama-3.2-3B-Instruct-4bit"**

![alt text](docs/images/download-default-model.webp)

```bash
mlx_lm.gernerate
```
![alt text](docs/images/mlx-lm-generate.webp)



### 2.1 `mlx_lm.gernerate` 指定模型和提示詞

```bash
mlx_lm.generate --model mlx-community/Llama-3.2-3B-Instruct-4bit --prompt "你好"
```

![alt text](docs/images/mlx-lm-generate-prompt.webp)


### 3. `mlx_lm.chat` 互動式聊天 

**同一 Session 保留對話上下文 (Context)**

```bash
mlx_lm.chat
```

![alt text](docs/images/mlx-lm-chat.webp)

### 4.啟動 HTTP Model Server - `mlx_lm-server`

**默認地址：`127.0.0.1`**<br>
**默認端口：`8080`**

```bash
mlx_lm.server --model <模型名稱路徑> --host <監聽地址> --port <監聽端口>
```

### 查詢地端服務器(on-promises server)的LLM模型 - 接口： `/v1/models`

```bash
http://<地端LLM模型機器IP>:<端口號>/v1/models
```

### 搭建在本地local 

一般使用通常都是LLM模型和Agent都搭建在本地，本地模型

```bash
http://127.0.0.1:8080/v1/models
```


### 搭建在地端服務器(on-promises server)上就指定特定網卡IP 

我這邊有用到VM，指定虛擬網卡IP

![alt text](docs/images/api-models.webp)


### 5. AI Agent 接入 LLM模型 - Opencode (Coding Agent)

備註：安裝 Opnecode 和相關依賴包，這邊暫不敘述

### Opencode TUI (Terminal User Interface)

![alt text](docs/images/opencode-tui.webp)


### Opencode.json 配置文件
**新版V2配置** ( `opencode v2.6.4`，注意：Opencode 版本，版本不同配置的參數字段也不同)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "mlx": {
      "name": "MLX (local)",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://172.16.131.1:8080/v1"
      },
      "models": {
        "mlx-community/Llama-3.2-3B-Instruct-4bit": {
          "name": "Llama 3.2 3B Instruct 4-bit"
        }
      }
    }
  }
}

```
> **注意："models" 字段下的要填寫 Model ID**

![alt text](docs/images/opencode-json.webp)


### Opencode TUI 輸入 `/model`，切換選擇要使用的模型（MLX local 成功接入）

![alt text](docs/images/opencode-local-model.webp)




## 三、項目架構

### 1. 開源模型 (on-promises 地端部署)
- Hugging Face Hub
- MLX Community 模型

### 2. MacOS Metal (MLX)
- MLX框架
- HTTP Model Server 提供兼容OpenAI API接口
- **主要提供 GPU 算力的基礎設施infras** 

### 3. AI Agent 
- 開源Opencode
- **Agent 隔離環境工作**























