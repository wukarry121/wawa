import os
import sys
import base64
import re
import requests
import dashscope
from abc import ABC, abstractmethod
from typing import List
from http import HTTPStatus
from typing import Optional

# ====================== 1. 路径处理（解决导入问题）======================
# 动态获取根目录路径 (AppAgent 文件夹)
current_dir = os.path.dirname(os.path.abspath(__file__))  # scripts 目录
root_dir = os.path.dirname(current_dir)  # AppAgent 目录

# 将根目录加入 Python 搜索路径
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

# ====================== 2. 导入配置和工具 ======================
try:
    # 注意：secret_config.py 中需要包含 DOUBAO_SK (Secret Key)
    from secret_config import DOUBAO_API_KEY, DOUBAO_SK, DOUBAO_REGION, DOUBAO_ENDPOINT_ID
    from volcengine.visual.VisualService import VisualService
except ImportError as e:
    print(f"[致命错误] 导入失败，请检查 secret_config.py 是否存在或 SDK 是否安装: {e}")
    sys.exit(1)


from .utils import print_with_color, encode_image


class BaseModel(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def get_model_response(self, prompt: str, images: List[str]) -> (bool, str):
        pass



def call_doubao_vision(image_path: str) -> str:
    """
    调用豆包视觉接口，判断截图是否为 Success 结束页。
    返回 'PASS' 或 'FAIL'
    """
    # 1. 读图转 base64
    try:
        with open(image_path, "rb") as f:
            img_base64 = base64.b64encode(f.read()).decode("utf-8")
    except FileNotFoundError:
        print_with_color(f"[错误] 找不到图片文件: {image_path}", "red")
        return "FAIL"


    prompt = (
        "请判断这张图是否为广告验证成功页。"
        "标准特征包括：页面顶部有黄色横幅、出现 'Success!' 文本、"
        "并且文字内容类似 'your creative has correctly setup click-through functionality' 等。\n"
        "如果是，请只返回：PASS\n"
        "如果不是，请只返回：FAIL"
    )


    visual = VisualService(region=DOUBAO_REGION)
    visual.set_ak(DOUBAO_API_KEY)
    visual.set_sk(DOUBAO_SK)  # 【重要】这里必须是 SK，不是 AK！

    # 4. 构造请求体
    body = {
        "req_key": DOUBAO_ENDPOINT_ID,
        "image_base64": img_base64,
        "prompt": prompt,
    }

    try:
        resp = visual.common(body)
    except Exception as e:
        print_with_color(f"Doubao vision request failed: {e}", "red")
        return "FAIL"

    # 5. 解析结果
    try:
        text = resp["data"]["result"]
    except Exception:
        return "FAIL"

    text = str(text).strip().upper()
    if "PASS" in text:
        return "PASS"
    return "FAIL"



class OpenAIModel(BaseModel):
    def __init__(
            self,
            base_url: str,
            api_key: str,
            model: str,
            temperature: float,
            max_tokens: int,
            api_key_header: str = "Authorization",
            extra_headers: Optional[dict] = None,
    ):
        super().__init__()
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key_header = api_key_header
        self.extra_headers = extra_headers or {}

    @staticmethod
    def _infer_image_mime(image_path: str) -> str:
        lower = image_path.lower()
        if lower.endswith(".png"):
            return "image/png"
        if lower.endswith(".webp"):
            return "image/webp"
        if lower.endswith(".gif"):
            return "image/gif"
        return "image/jpeg"

    def get_model_response(self, prompt: str, images: List[str]) -> (bool, str):
        content = [{"type": "text", "text": prompt}]
        for img in images:
            base64_img = encode_image(img)
            mime = self._infer_image_mime(img)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{base64_img}"}
            })

        headers = {
            "Content-Type": "application/json",
            self.api_key_header: f"Bearer {self.api_key}" if self.api_key_header.lower() == "authorization" else self.api_key
        }
        headers.update(self.extra_headers)

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }

        try:
            resp = requests.post(self.base_url, headers=headers, json=payload, timeout=120)
            response = resp.json()
        except Exception as e:
            return False, f"Request failed: {e}"

        if "error" in response:
            err = response["error"]
            msg = err["message"] if isinstance(err, dict) and "message" in err else str(err)
            return False, msg

        usage = response.get("usage")
        if usage:
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            if pt is not None and ct is not None:
                print_with_color(f"Token usage: prompt={pt}, completion={ct}", "yellow")

        try:
            return True, response["choices"][0]["message"]["content"]
        except Exception:
            return False, f"Unexpected response format: {response}"


class DoubaoModel(OpenAIModel):
    """豆包模型（复用 OpenAI 兼容接口）"""
    pass


# ====================== 6. 通义千问模型类 ======================
class QwenModel(BaseModel):
    def __init__(self, api_key: str, model: str):
        super().__init__()
        self.model = model
        dashscope.api_key = api_key

    def get_model_response(self, prompt: str, images: List[str]) -> (bool, str):
        content = [{"text": prompt}]
        for img in images:
            content.append({"image": f"file://{img}"})

        messages = [{"role": "user", "content": content}]
        response = dashscope.MultiModalConversation.call(model=self.model, messages=messages)

        if response.status_code == HTTPStatus.OK:
            return True, response.output.choices[0].message.content[0]["text"]
        else:
            return False, response.message


# ====================== 7. 响应解析函数 ======================
def parse_explore_rsp(rsp):
    try:
        observation = re.findall(r"Observation: (.*?)$", rsp, re.MULTILINE)[0]
        think = re.findall(r"Thought: (.*?)$", rsp, re.MULTILINE)[0]
        act = re.findall(r"Action: (.*?)$", rsp, re.MULTILINE)[0]
        last_act = re.findall(r"Summary: (.*?)$", rsp, re.MULTILINE)[0]

        print_with_color("Observation:", "yellow")
        print_with_color(observation, "magenta")
        print_with_color("Thought:", "yellow")
        print_with_color(think, "magenta")
        print_with_color("Action:", "yellow")
        print_with_color(act, "magenta")
        print_with_color("Summary:", "yellow")
        print_with_color(last_act, "magenta")

        if "FINISH" in act:
            return ["FINISH"]

        act_name = act.split("(")[0]
        if act_name == "tap":
            area = int(re.findall(r"tap\((.*?)\)", act)[0])
            return [act_name, area, last_act]
        elif act_name == "text":
            input_str = re.findall(r"text\((.*?)\)", act)[0][1:-1]
            return [act_name, input_str, last_act]
        elif act_name == "long_press":
            area = int(re.findall(r"long_press\((.*?)\)", act)[0])
            return [act_name, area, last_act]
        elif act_name == "swipe":
            params = re.findall(r"swipe\((.*?)\)", act)[0]
            area, swipe_dir, dist = params.split(",")
            return [act_name, int(area), swipe_dir.strip()[1:-1], dist.strip()[1:-1], last_act]
        elif act_name == "grid":
            return [act_name]
        else:
            print_with_color(f"ERROR: Undefined act {act_name}!", "red")
            return ["ERROR"]
    except Exception as e:
        print_with_color(f"ERROR: parsing explore response failed: {e}", "red")
        print_with_color(rsp, "red")
        return ["ERROR"]


def parse_grid_rsp(rsp):
    try:
        observation = re.findall(r"Observation: (.*?)$", rsp, re.MULTILINE)[0]
        think = re.findall(r"Thought: (.*?)$", rsp, re.MULTILINE)[0]
        act = re.findall(r"Action: (.*?)$", rsp, re.MULTILINE)[0]
        last_act = re.findall(r"Summary: (.*?)$", rsp, re.MULTILINE)[0]

        print_with_color("Observation:", "yellow")
        print_with_color(observation, "magenta")
        print_with_color("Thought:", "yellow")
        print_with_color(think, "magenta")
        print_with_color("Action:", "yellow")
        print_with_color(act, "magenta")
        print_with_color("Summary:", "yellow")
        print_with_color(last_act, "magenta")

        if "FINISH" in act:
            return ["FINISH"]

        act_name = act.split("(")[0]
        if act_name == "tap":
            params = re.findall(r"tap\((.*?)\)", act)[0].split(",")
            return [act_name + "_grid", int(params[0].strip()), params[1].strip()[1:-1], last_act]
        elif act_name == "long_press":
            params = re.findall(r"long_press\((.*?)\)", act)[0].split(",")
            return [act_name + "_grid", int(params[0].strip()), params[1].strip()[1:-1], last_act]
        elif act_name == "swipe":
            params = re.findall(r"swipe\((.*?)\)", act)[0].split(",")
            return [act_name + "_grid", int(params[0].strip()), params[1].strip()[1:-1], int(params[2].strip()),
                    params[3].strip()[1:-1], last_act]
        elif act_name == "grid":
            return [act_name]
        else:
            print_with_color(f"ERROR: Undefined act {act_name}!", "red")
            return ["ERROR"]
    except Exception as e:
        print_with_color(f"ERROR: parsing grid response failed: {e}", "red")
        print_with_color(rsp, "red")
        return ["ERROR"]


def parse_reflect_rsp(rsp):
    try:
        decision = re.findall(r"Decision: (.*?)$", rsp, re.MULTILINE)[0]
        think = re.findall(r"Thought: (.*?)$", rsp, re.MULTILINE)[0]

        print_with_color("Decision:", "yellow")
        print_with_color(decision, "magenta")
        print_with_color("Thought:", "yellow")
        print_with_color(think, "magenta")

        if decision == "INEFFECTIVE":
            return [decision, think]
        elif decision in ["BACK", "CONTINUE", "SUCCESS"]:
            doc = re.findall(r"Documentation: (.*?)$", rsp, re.MULTILINE)[0]
            print_with_color("Documentation:", "yellow")
            print_with_color(doc, "magenta")
            return [decision, think, doc]
        else:
            print_with_color(f"ERROR: Undefined decision {decision}!", "red")
            return ["ERROR"]
    except Exception as e:
        print_with_color(f"ERROR: parsing reflect response failed: {e}", "red")
        print_with_color(rsp, "red")
        return ["ERROR"]