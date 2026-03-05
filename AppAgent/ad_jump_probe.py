import argparse
import datetime
import json
import os
import re
import sys
import time

SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import cv2
import numpy as np

from and_controller import AndroidController, list_all_devices, traverse_tree
from config import load_config
from model import OpenAIModel, QwenModel, DoubaoModel
from utils import draw_bbox_multi, print_with_color


def _pick_device() -> str:
    device_list = list_all_devices()
    if not device_list:
        raise RuntimeError("No device found. Make sure `adb devices` shows your phone.")
    print_with_color(f"List of devices attached:\n{str(device_list)}", "yellow")
    if len(device_list) == 1:
        device = device_list[0]
        print_with_color(f"Device selected: {device}", "yellow")
        return device
    print_with_color("Please choose the Android device by entering its ID:", "blue")
    device = input().strip()
    return device


def _extract_first_json(text: str) -> dict | None:
    if not text:
        return None
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _ahash_bits(image_path: str, size: int = 8) -> np.ndarray | None:
    img = cv2.imread(image_path)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    mean = small.mean()
    bits = (small > mean).astype(np.uint8).flatten()
    return bits


def _ahash_distance(a_bits: np.ndarray | None, b_bits: np.ndarray | None) -> int | None:
    if a_bits is None or b_bits is None:
        return None
    if a_bits.shape != b_bits.shape:
        return None
    return int(np.count_nonzero(a_bits != b_bits))


def _best_effort_extract_url_from_xml(xml_path: str) -> str:
    """
    Try to extract current URL text from browser address bar in uiautomator xml.
    Works best for Chrome-like browsers where url_bar is accessible.
    """
    try:
        import xml.etree.ElementTree as ET

        tree = ET.parse(xml_path)
        root = tree.getroot()
        candidates = []
        for node in root.iter():
            rid = node.attrib.get("resource-id", "") or ""
            text = node.attrib.get("text", "") or ""
            desc = node.attrib.get("content-desc", "") or ""
            cls = node.attrib.get("class", "") or ""

            key = (rid + " " + desc).lower()
            if any(k in key for k in ["url_bar", "address", "omnibox", "search_box", "toolbar"]):
                if text:
                    candidates.append(text)
            # some browsers put url/title into content-desc
            if any(k in key for k in ["url_bar", "address", "omnibox"]) and desc:
                candidates.append(desc)

            # fallback: editable text field near top (very heuristic)
            if cls.endswith("EditText") and text and (text.startswith("http") or "." in text):
                candidates.append(text)

        # pick the most url-looking
        for c in candidates:
            if c.startswith("http"):
                return c
        for c in candidates:
            if "." in c:
                return c
    except Exception:
        return ""
    return ""


def _build_prompt(app_package: str) -> str:
    # Keep it simple and strict: ask for JSON only.
    return f"""
你是一个移动端测试分析助手。现在有 3 张截图：
- A：点击前（应用内）
- B：点击后 1 秒
- C：点击后 6 秒

目标：判断这次点击属于哪种“广告跳转行为”。

判定规则（必须选择其一）：
1) JUMP：出现了应用外页面/商店/浏览器/下载页/授权跳转等，或明显进入了与 A 完全不同的外部落地页。
2) DELAYED_JUMP：B 仍在应用内或出现倒计时/“试玩 X 秒后跳转/领取/下载”等提示，但到 C 出现跳转/外部落地页迹象。
3) INTERACTIVE：B/C 仍在应用内，主要是互动/角色移动/特效/关卡变化等，没有明显外部落地页或下载页。
4) NO_CHANGE：B/C 与 A 基本一致（可能只有轻微动画），点击无效或被遮罩拦截。
5) UNKNOWN：无法判断（例如截图模糊、遮罩严重、状态不明确）。

补充信息：期望的“应用内包名”是 `{app_package}`。如果你在截图里看到明显是系统浏览器/应用商店/下载按钮/安装按钮/打开外部应用等，也应倾向于 JUMP/DELAYED_JUMP。
补充提示：如果出现明显的“试玩结束/成功/Success!/已设置 click-through / 将跳转到 destination URL”等结束页，也应判定为 JUMP（或 DELAYED_JUMP，若需要等待才出现）。

请只输出一个 JSON（不要输出任何多余文字），格式如下：
{{
  "result": "JUMP|DELAYED_JUMP|INTERACTIVE|NO_CHANGE|UNKNOWN",
  "reason": "一句话说明关键依据（例如：出现商店/安装按钮/浏览器地址栏/倒计时等）"
}}
""".strip()


def main():
    parser = argparse.ArgumentParser(description="Ad jump probe (AppAgent-based)")
    parser.add_argument("--app_package", required=True, help="Your playable/game package name, e.g. com.xxx.game")
    parser.add_argument("--max_clicks", type=int, default=10, help="How many candidate clicks to probe")
    parser.add_argument("--wait_1", type=float, default=1.0, help="Seconds to wait before screenshot B")
    parser.add_argument("--wait_2", type=float, default=6.0, help="Seconds to wait before screenshot C")
    parser.add_argument("--topk_candidates", type=int, default=10, help="How many clickable elements to consider per screen")
    parser.add_argument("--min_area", type=int, default=2500, help="Minimum bbox area to consider clickable")
    parser.add_argument("--skip_top_ratio", type=float, default=0.08, help="Skip elements too close to top (status bar)")
    parser.add_argument("--skip_bottom_ratio", type=float, default=0.08, help="Skip elements too close to bottom (nav bar)")
    parser.add_argument(
        "--success_ref",
        default="",
        help="Optional reference screenshot path for 'success/end page' detection (e.g. a Success! page). If set, we do ahash matching.",
    )
    parser.add_argument(
        "--success_ahash_max_dist",
        type=int,
        default=8,
        help="Max aHash Hamming distance to treat as success page (smaller = stricter).",
    )
    parser.add_argument(
        "--enable_url_check",
        action="store_true",
        help="Try to extract browser URL from uiautomator XML and mark jump if URL changes significantly.",
    )
    parser.add_argument("--out_dir", default="./ad_jump_runs", help="Output directory")
    args = parser.parse_args()

    configs = load_config("./config.yaml")
    if configs["MODEL"] == "OpenAI":
        mllm = OpenAIModel(
            base_url=configs["OPENAI_API_BASE"],
            api_key=configs["OPENAI_API_KEY"],
            model=configs["OPENAI_API_MODEL"],
            temperature=configs["TEMPERATURE"],
            max_tokens=configs["MAX_TOKENS"],
        )
    elif configs["MODEL"] == "Doubao":
        mllm = DoubaoModel(
            base_url=configs["DOUBAO_API_BASE"],
            api_key=configs["DOUBAO_API_KEY"],
            model=configs["DOUBAO_API_MODEL"],
            temperature=configs["TEMPERATURE"],
            max_tokens=configs["MAX_TOKENS"],
        )
    elif configs["MODEL"] == "Qwen":
        mllm = QwenModel(api_key=configs["DASHSCOPE_API_KEY"], model=configs["QWEN_MODEL"])
    else:
        raise RuntimeError(f"Unsupported model type: {configs['MODEL']}")

    device = _pick_device()
    controller = AndroidController(device)
    width, height = controller.get_device_size()
    if not width or not height:
        raise RuntimeError("Invalid device size. Is ADB authorized?")
    print_with_color(f"Screen resolution of {device}: {width}x{height}", "yellow")

    print_with_color(
        "请先在手机上进入：包含广告/可点击跳转入口的页面。准备好后回车开始。",
        "blue",
    )
    input()

    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(args.out_dir, f"run_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    report_path = os.path.join(run_dir, "report.jsonl")

    prompt = _build_prompt(args.app_package)
    click_count = 0

    success_ref_bits = None
    if args.success_ref:
        success_ref_bits = _ahash_bits(args.success_ref)
        if success_ref_bits is None:
            print_with_color(f"WARNING: failed to read success_ref: {args.success_ref}", "red")
        else:
            print_with_color(f"success_ref loaded: {args.success_ref}", "yellow")

    pkg0, act0, raw0 = controller.get_current_focus()
    print_with_color(f"Initial focus: package={pkg0 or '(unknown)'} activity={act0 or '(unknown)'}", "yellow")
    if raw0:
        print_with_color(f"Initial focus raw: {raw0}", "magenta")

    while click_count < args.max_clicks:
        click_count += 1
        prefix = f"click_{click_count}"

        # A: before click
        ss_a = controller.get_screenshot(prefix + "_A", run_dir)
        xml_a = controller.get_xml(prefix + "_A", run_dir)
        if ss_a == "ERROR" or xml_a == "ERROR":
            print_with_color("ERROR: failed to capture screenshot/xml", "red")
            break

        clickable_list = []
        traverse_tree(xml_a, clickable_list, "clickable", True)

        url_a = _best_effort_extract_url_from_xml(xml_a) if args.enable_url_check else ""

        candidates = []
        for elem in clickable_list:
            (x1, y1), (x2, y2) = elem.bbox
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area < args.min_area:
                continue
            cy = (y1 + y2) // 2
            if cy < int(height * args.skip_top_ratio):
                continue
            if cy > int(height * (1 - args.skip_bottom_ratio)):
                continue
            candidates.append((area, elem))

        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[: args.topk_candidates]

        # Save a labeled screenshot for debugging (shows which element we clicked)
        if chosen:
            elem_list = [e for _, e in chosen]
            labeled_path = os.path.join(run_dir, prefix + "_A_labeled.png")
            draw_bbox_multi(ss_a, labeled_path, elem_list, dark_mode=configs.get("DARK_MODE", False))

        if not chosen:
            # fallback: tap center
            x, y = width // 2, height // 2
            print_with_color(f"[{prefix}] No good clickable found, fallback tap at center: ({x},{y})", "yellow")
        else:
            # tap the biggest candidate
            _, elem = chosen[0]
            (x1, y1), (x2, y2) = elem.bbox
            x, y = (x1 + x2) // 2, (y1 + y2) // 2
            print_with_color(f"[{prefix}] Tap candidate at ({x},{y}) uid={elem.uid}", "yellow")

        ret = controller.tap(x, y)
        if ret == "ERROR":
            print_with_color("ERROR: tap execution failed", "red")
            break

        time.sleep(args.wait_1)
        ss_b = controller.get_screenshot(prefix + "_B", run_dir)
        if ss_b == "ERROR":
            break
        xml_b = controller.get_xml(prefix + "_B", run_dir) if args.enable_url_check else ""

        time.sleep(max(0.0, args.wait_2 - args.wait_1))
        ss_c = controller.get_screenshot(prefix + "_C", run_dir)
        if ss_c == "ERROR":
            break
        xml_c = controller.get_xml(prefix + "_C", run_dir) if args.enable_url_check else ""

        pkg1, act1, raw1 = controller.get_current_focus()

        # Offline success-page detection (useful for web playable: package may not change)
        success_match = False
        success_dist = None
        if success_ref_bits is not None:
            c_bits = _ahash_bits(ss_c)
            success_dist = _ahash_distance(success_ref_bits, c_bits)
            if success_dist is not None and success_dist <= args.success_ahash_max_dist:
                success_match = True

        url_b = _best_effort_extract_url_from_xml(xml_b) if (args.enable_url_check and xml_b) else ""
        url_c = _best_effort_extract_url_from_xml(xml_c) if (args.enable_url_check and xml_c) else ""
        url_changed = False
        if args.enable_url_check and url_a and (url_b or url_c):
            # Very rough: if domain/host-like part changes, treat as jump hint
            def _norm(u: str) -> str:
                return (u or "").strip().lower()

            ua = _norm(url_a)
            ub = _norm(url_b) if url_b else ""
            uc = _norm(url_c) if url_c else ""
            url_changed = (ub and ub != ua) or (uc and uc != ua)

        status, rsp = mllm.get_model_response(prompt, [ss_a, ss_b, ss_c])
        model_json = _extract_first_json(rsp if isinstance(rsp, str) else str(rsp))

        # Dual-check: model + package/activity
        package_changed = bool(pkg0 and pkg1 and pkg0 != pkg1)
        jumped_external = package_changed and (pkg1 != args.app_package)

        final = {
            "step": click_count,
            "tap_xy": [x, y],
            "ss_a": os.path.basename(ss_a),
            "ss_b": os.path.basename(ss_b),
            "ss_c": os.path.basename(ss_c),
            "xml_a": os.path.basename(xml_a) if xml_a else "",
            "xml_b": os.path.basename(xml_b) if xml_b else "",
            "xml_c": os.path.basename(xml_c) if xml_c else "",
            "url_a": url_a,
            "url_b": url_b,
            "url_c": url_c,
            "url_changed": url_changed,
            "focus_before": {"package": pkg0, "activity": act0, "raw": raw0},
            "focus_after": {"package": pkg1, "activity": act1, "raw": raw1},
            "model_status": status,
            "model_raw": rsp,
            "model_json": model_json,
            "package_changed": package_changed,
            "jumped_external_by_focus": jumped_external,
            "success_ref": args.success_ref,
            "success_ahash_dist": success_dist,
            "success_match": success_match,
        }

        # Decide final label
        label = "UNKNOWN"
        if jumped_external:
            label = "JUMP"
        elif success_match:
            label = "JUMP"
            final["override_reason"] = f"success_ref ahash matched (dist={success_dist})"
        elif url_changed and pkg1 == args.app_package:
            # Web playable often stays in same package (browser), URL change still means jump/land.
            label = "JUMP"
            final["override_reason"] = f"url changed within same package (url_a={url_a}, url_c={url_c})"
        elif model_json and model_json.get("result") in {"JUMP", "DELAYED_JUMP", "INTERACTIVE", "NO_CHANGE", "UNKNOWN"}:
            label = model_json["result"]
        final["final_result"] = label

        with open(report_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(final, ensure_ascii=False) + "\n")

        print_with_color(f"[{prefix}] RESULT={label} (package_after={pkg1 or '(unknown)'})", "green" if label == "JUMP" else "cyan")

        # Update baseline focus for next step (so we detect subsequent jumps)
        pkg0, act0, raw0 = pkg1, act1, raw1

        # If we jumped out, try go back once for continued probing
        if label in {"JUMP", "DELAYED_JUMP"}:
            print_with_color(f"[{prefix}] Try KEYCODE_BACK to return.", "yellow")
            controller.back()
            time.sleep(2)
            pkg0, act0, raw0 = controller.get_current_focus()

    print_with_color(f"Done. Report saved to: {report_path}", "yellow")


if __name__ == "__main__":
    main()

