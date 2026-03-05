import time
import os
import sys
from typing import Dict, Optional
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeoutError



def _find_appagent_root(start_dir: str) -> str:
    """从当前脚本目录向上找 AppAgent 根目录（标记：存在 scripts/utils.py）"""
    cur = os.path.abspath(start_dir)
    while True:
        scripts_dir = os.path.join(cur, "scripts")
        if os.path.isdir(scripts_dir) and os.path.isfile(os.path.join(scripts_dir, "utils.py")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            raise RuntimeError("找不到 AppAgent 根目录！请确认脚本在 AppAgent 目录内。")
        cur = parent



APPAGENT_ROOT = _find_appagent_root(os.path.dirname(__file__))
SCRIPTS_DIR = os.path.join(APPAGENT_ROOT, "scripts")


if APPAGENT_ROOT not in sys.path:
    sys.path.insert(0, APPAGENT_ROOT)



from scripts.config import load_config
from scripts.model import OpenAIModel, QwenModel, DoubaoModel
from scripts.utils import print_with_color



def _get_vlm():
    """复用 AppAgent 的配置加载模型"""
    config_path = os.path.join(APPAGENT_ROOT, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到配置文件：{config_path}")

    configs = load_config(config_path)
    model_type = configs.get("MODEL", "Doubao")

    print_with_color(f"正在加载模型：{model_type}", "cyan")


    if model_type == "Doubao":
        return DoubaoModel(
            base_url=configs["DOUBAO_API_BASE"],
            api_key=configs["DOUBAO_API_KEY"],
            model=configs["DOUBAO_API_MODEL"],
            temperature=configs["TEMPERATURE"],
            max_tokens=configs["MAX_TOKENS"],
        )
    if model_type == "Qwen":
        return QwenModel(api_key=configs["DASHSCOPE_API_KEY"], model=configs["QWEN_MODEL"])
    raise RuntimeError(f"config.yaml 中不支持的 MODEL 类型：{model_type}")


def _success_assert_prompt() -> str:
    return (
        "你是广告跳转验证助手。下面给你一张网页截图（点击广告后的当前页面）。\n"
        "请判断是否出现了“验证成功/试玩结束/Success!”结束页。\n"
        "强特征包括：黄色横幅、明显的 'Success!' 文本、以及类似\n"
        "'This page indicates that your creative has correctly setup click-through functionality.' 的说明。\n\n"
        "要求：你只能输出一个单词：PASS 或 FAIL（不要输出任何其它内容）。"
    )


def run_adverify_once(
        url: str,
        click_selector: Optional[str] = None,
        wait_after_click: float = 2.0,
        out_dir: str = "./pc_adverify_runs",
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    screenshot_path = os.path.join(out_dir, f"screenshot_{timestamp}.png")

    with sync_playwright() as p:
        # 注意：如果想看到浏览器过程，把 headless 改成 False
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 720})

        print_with_color(f"正在打开网页...", "blue")
        try:
            page.goto(url, wait_until="networkidle", timeout=30000)
        except PWTimeoutError:
            browser.close()
            return {"status": "ERROR", "detail": "Page load timeout (网页加载超时)"}

        # 执行点击
        try:
            if click_selector:
                print_with_color(f"点击指定元素：{click_selector}", "yellow")
                elem = page.wait_for_selector(click_selector, timeout=5000)
                elem.click()
            else:
                vp = page.viewport_size or {"width": 1280, "height": 720}
                x, y = vp["width"] // 2, vp["height"] // 2
                print_with_color(f"点击屏幕中心：({x}, {y})", "yellow")
                page.mouse.click(x, y)
        except PWTimeoutError:
            browser.close()
            return {"status": "ERROR", "detail": "Click target not found (找不到点击目标)"}

        print_with_color(f"等待 {wait_after_click} 秒后截图...", "yellow")
        page.wait_for_timeout(wait_after_click * 1000)

        page.screenshot(path=screenshot_path, full_page=True)
        current_url = page.url
        browser.close()

    print_with_color(f"截图已保存：{screenshot_path}", "green")

    # 调用模型判断
    print_with_color("正在调用多模态模型进行验证...", "blue")
    try:
        mllm = _get_vlm()
        prompt = _success_assert_prompt()
        ok, rsp = mllm.get_model_response(prompt, [screenshot_path])
    except Exception as e:
        print_with_color(f"模型加载或调用失败：{e}", "red")
        return {"status": "ERROR", "detail": f"Model error: {e}"}

    result = "FAIL"
    if ok and isinstance(rsp, str):
        text = rsp.strip().upper()
        if "PASS" in text:
            result = "PASS"

    passed = (result == "PASS")
    if passed:
        print_with_color("✅ 测试成功：检测到 Success 验证页", "green")
    else:
        print_with_color(f"❌ 测试失败：模型返回 ({result})", "red")

    return {
        "status": "OK",
        "doubao_result": result,
        "pass": passed,
        "url_after_click": current_url,
        "screenshot": screenshot_path,
        "model_raw": rsp,
    }


if __name__ == "__main__":
    with open("urls.txt", "r") as f:
        urls = [line.strip() for line in f if line.strip()]
    for i , url in enumerate(urls):
        print(f"正在测试第{i+1}个")
        run_adverify_once(url,out_dir=f"./results/task_{i}")
    # 测试链接
    test_url = "https://mmp-cdn.rayjump.com/qatask/t470968/v1/m_en_1678_jVe9mY802_p_an_ty/m_en_1678_jVe9mY802_p_an_ty.html?preview=true&itavideo=2&mw_test=0&loading=1"

    print_with_color("=" * 30, "cyan")
    print_with_color("开始执行广告验证", "cyan")
    print_with_color("=" * 30, "cyan")

    try:
        info = run_adverify_once(test_url)
        print("\n[最终结果]:")
        print(info)
    except Exception as e:
        print_with_color(f"\n程序发生致命错误：{e}", "red")
        import traceback

        traceback.print_exc()