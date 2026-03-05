## AppAgent + 豆包（火山方舟）实现“广告跳转识别”从 0 到 1

本仓库基于 `TencentQQGYLab/AppAgent`，新增：

- `MODEL: Doubao` 的配置与代码适配（OpenAI 兼容接口）
- `ad_jump_probe.py`：自动点击候选元素，做 A/B/C 截图对比，并结合“包名/Activity 变化 + 视觉判断”输出结论

你也可以不使用新增脚本，只把 `MODEL` 切到 `Doubao`，照原仓库 `learn.py` / `run.py` 使用。

---

## 1. Windows 真机连接（ADB）

### 1.1 手机侧设置

1) 打开 **开发者选项**（不同机型略有差异）  
2) 打开 **USB 调试**  
3) 用数据线连接 PC（建议原装线）  
4) 手机上弹出 “是否允许 USB 调试？” → **允许**（勾选“总是允许”更省事）

### 1.2 PC 安装 ADB（Android Platform-Tools）

1) 下载 Android Platform-Tools（官方）：`https://developer.android.com/tools/releases/platform-tools`  
2) 解压到例如：`C:\Android\platform-tools`  
3) 把 `C:\Android\platform-tools` 加入系统环境变量 PATH  
4) 重新打开 PowerShell，验证：

```powershell
adb version
adb devices
```

如果 `adb devices` 显示：

- `unauthorized`：手机上没点允许，或换线/换口后重新授权
- 空列表：驱动/线/端口问题；也可能是手机没开 USB 调试

---

## 2. Python 环境准备（推荐 venv）

建议 Python 3.10+（因为脚本里用了 `dict | None` 类型标注）。

在本仓库根目录（`AppAgent/`）执行：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

---

## 3. 配置豆包 API（火山方舟 / ARK）

打开 `config.yaml`，把以下字段填好：

- `MODEL: "Doubao"`
- `DOUBAO_API_BASE`: 从方舟控制台复制（OpenAI 兼容的 Chat Completions 地址）
- `DOUBAO_API_KEY`: 你的 API Key（不要提交到仓库）
- `DOUBAO_API_MODEL`: 你开通的 **支持图片输入** 的模型名

提示：

- 由于不同账号/地域的方舟接入点可能不一样，请以你控制台为准
- 如果你确认方舟就是完全 OpenAI 兼容，也可以不使用 `Doubao`，而是把 `MODEL` 设为 `OpenAI`，并把 `OPENAI_API_BASE/KEY/MODEL` 改成方舟的；本仓库提供 `Doubao` 只是为了不混淆字段名

---

## 4. 运行：广告跳转探测脚本

进入你要测试的游戏/广告页后，在 PC 上运行：

```powershell
python .\ad_jump_probe.py --app_package com.your.game.package --max_clicks 10
```

输出内容：

- 会在 `./ad_jump_runs/run_时间戳/` 下生成截图与 `report.jsonl`
- 每一行是一次点击探测的结果（包含：A/B/C 截图文件名、点击坐标、模型输出、包名/Activity 变化、最终判定）

---

## 5. 常见问题排查

### 5.1 `No device found`

- `adb devices` 没看到设备：先把 ADB 连接搞通

### 5.2 截图/导出 XML 失败

- `uiautomator dump` 需要设备授权正常；某些 ROM 可能限制，先确认能手动执行：

```powershell
adb -s <deviceId> shell uiautomator dump /sdcard/test.xml
adb -s <deviceId> pull /sdcard/test.xml .
```

### 5.3 模型返回格式不对 / 报错

- 先确认 `DOUBAO_API_MODEL` 是支持图片输入的模型
- 先用最小请求测试（用 Postman 或写个小 Python）确保你拿到的 endpoint 是 OpenAI 兼容的

