import time
import base64
import json
import os
import requests  # 移到顶部，避免方法内重复导入
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.action_chains import ActionChains
from webdriver_manager.chrome import ChromeDriverManager
from openai import OpenAI  # 只用来调用豆包


class AppAgent:
    def __init__(self):
        self.setup_selenium()
        self.setup_doubao()

        # ================== 你原来的请求配置（请替换为真实值） ==================
        self.sdkurl_url = "/qa/task/detail"  # ←←← 改成真实地址

        # ================== 新增：get_task_id_list 所需配置（请替换为真实值） ==================
        self.PRODUCTION_HOST = "https://你的生产环境域名"  # ←←← 改成真实的生产环境域名
        self.PRODUCTION_HEADERS = {  # ←←← 改成真实的请求头（如token、Cookie等）
            "Content-Type": "application/json",
            # "Authorization": "Bearer your_token",
            # "Cookie": "xxx=xxx"
        }

    def setup_selenium(self):
        options = Options()
        options.add_argument("--start-maximized")
        # options.add_argument("--headless")  # 需要无头就取消注释
        service = Service(ChromeDriverManager().install())
        self.driver = webdriver.Chrome(service=service, options=options)

    def setup_doubao(self):
        self.client = OpenAI(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key=os.getenv("DOUBAO_API_KEY")  # 环境变量名保持和你配置的一致
        )
        self.vision_model = "ep-20240925202857-5j5gq"  # ←←← 改成你自己的豆包视觉模型ID

    # ================== 新增：集成后的 get_task_id_list 类方法 ==================
    def get_task_id_list(self):
        """第一步：获取所有task id列表（复刻原项目逻辑）"""
        search_url = self.PRODUCTION_HOST + '/qa/task/list'  # 使用self访问类内配置
        page = 1
        id_lists = []
        while True:
            source_params = {
                'search_field': 'id',
                'statuses': 7,
                'search_time': 'created_time',
                'page': page,
                'page_size': 50,
                'material_source': 3
            }
            try:
                response = requests.get(
                    url=search_url,
                    params=source_params,
                    headers=self.PRODUCTION_HEADERS,  # 使用self访问类内请求头
                    timeout=30
                )
                response.raise_for_status()
                source_response = response.json()
            except requests.exceptions.RequestException as e:
                print(f" 第{page}页获取id失败：{str(e)}")
                break
            id_list = source_response.get('data', {}).get('list')
            if not id_list:
                break
            id_lists.extend([item['id'] for item in id_list])
            page += 1
        print(f" 共获取到 {len(id_lists)} 个task id")
        return id_lists

    # ================== 你提供的 get_sdk_url（已集成） ==================
    def get_sdk_url(self, task_id):
        sdk_params = {'id': task_id}
        sdk_response = self._request_json('get', self.sdkurl_url, params=sdk_params)
        info = sdk_response.get('data', {}).get('info', {})
        extends = info.get("task_extend_list") or []
        if not extends:
            raise ValueError("未获取到 sdk 测试地址")
        return extends[0].get("test_url", "")

    def _request_json(self, method: str, url: str, **kwargs):
        if method.lower() == 'get':
            response = requests.get(url, **kwargs)
        else:
            response = requests.post(url, **kwargs)
        response.raise_for_status()
        return response.json()

    # ================== 核心测试方法（保持原结构） ==================
    def test_task(self, task_id: str):
        try:
            test_url = self.get_sdk_url(task_id)
            print(f"[+] 开始测试 Task {task_id} → {test_url}")

            self.driver.get(test_url)
            time.sleep(2)  # 进入网页 2 秒后点击（按你要求）

            self.perform_ad_click()
            time.sleep(1.5)

            os.makedirs("screenshots", exist_ok=True)
            screenshot_path = f"screenshots/check_{task_id}.png"
            self.driver.save_screenshot(screenshot_path)

            result = self.judge_with_doubao(screenshot_path, task_id)
            print(f"   豆包判断结果: {'✅ 成功' if result['success'] else '失败'} - {result['reason']}")
            return result
        except Exception as e:
            print(f"Task {task_id} 异常: {e}")
            return {"task_id": task_id, "success": False, "reason": str(e)}

    def perform_ad_click(self):
        w = self.driver.execute_script("return document.documentElement.clientWidth")
        h = self.driver.execute_script("return document.documentElement.clientHeight")
        ActionChains(self.driver).move_by_offset(w // 2, h // 2).click().perform()
        print("   已点击页面中央")

    def judge_with_doubao(self, image_path: str, task_id: str):
        with open(image_path, "rb") as f:
            base64_image = base64.b64encode(f.read()).decode()

        prompt = """你是一个专业的广告SDK点击跳转测试验证员。请严格对比这张截图是否为成功跳转页面（图片1的标准成功画面）。

成功页面必须同时满足：
1. 顶部黄色横幅写着 "Success!"
2. 下面有英文文字："This page indicates that your creative has correctly setup click-through functionality."

完全匹配 → success: true，否则 false。

只返回JSON：{"success": true/false, "reason": "一句话理由"}"""

        response = self.client.chat.completions.create(
            model=self.vision_model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
            ]}],
            temperature=0.0
        )

        try:
            result = json.loads(response.choices[0].message.content.strip())
            result["task_id"] = task_id
            return result
        except:
            content = response.choices[0].message.content
            return {"task_id": task_id, "success": "Success!" in content, "reason": "解析失败，使用关键字判断"}

    def run_all(self):
        from get_task_id_list import get_task_id_list

        task_ids = get_task_id_list(source_type=0)

        if not task_ids:
            print(" 没有获取到任何任务ID")
            return []

        results = []
        for i, tid in enumerate(task_ids, 1):
            print(f"\n=== [{i}/{len(task_ids)}] 开始测试任务 {tid} ===")
            res = self.test_task(tid)
            results.append(res)

        print(f"\n 全部 {len(task_ids)} 个任务测试完成！")
        return results

    def close(self):
        self.driver.quit()

if __name__ == "__main__":
    # 1. 先在PowerShell中设置环境变量（替换为你的真实API Key）
    # $env:DOUBAO_API_KEY = "sk-你的豆包API Key"

    # 2. 实例化并运行
    agent = AppAgent()
    try:
        test_results = agent.run_all()
        # 打印最终结果汇总
        print("\n================== 测试汇总 ==================")
        success_count = sum(1 for res in test_results if res["success"])
        fail_count = len(test_results) - success_count
        print(f"总测试数：{len(test_results)} | 成功：{success_count} | 失败：{fail_count}")
    finally:
        agent.close()  # 确保浏览器正常关闭