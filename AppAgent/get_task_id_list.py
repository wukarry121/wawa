import requests
from typing import List

# ========== 固定配置（无需修改） ==========
PRODUCTION_HOST = "https://creative-api.mintegral.com"
PRODUCTION_HEADERS = {
    'Auth-Token': '1UsBmLfKg8iyQDegREqfxLO0HRdeBxssQ3lrUrkQNgemfO447yy7ocAwLavJVjv5OxvF2v7vdZYpE7lYGC6dVvtCzNWbzKtaTH-ueOJZXikrtY54SMPsxHbb80tI4ySvzE_2USYUdwz0_7qdmeFyHg'
}


def get_task_id_list(source_type: int = 0) -> List[str]:
    """
    完全独立的ID获取函数（模拟公司GUI里的3种来源）
    source_type:
        0 = ss来源（默认）
        1 = internal来源
        2 = notss来源
    """
    search_url = f"{PRODUCTION_HOST}/qa/task/list"
    page = 1
    id_lists = []

    # 根据来源设置 material_source 参数（模拟GUI逻辑）
    material_map = {0: 3, 1: 1, 2: 2}  # 根据你实际API调整（当前默认用3）
    material_source = material_map.get(source_type, 3)

    print(f"正在获取 {['ss来源', 'internal来源', 'notss来源'][source_type]} 的待测ID列表...")

    while True:
        params = {
            'search_field': 'id',
            'statuses': 7,
            'search_time': 'created_time',
            'page': page,
            'page_size': 50,
            'material_source': material_source
        }

        try:
            response = requests.get(search_url, params=params, headers=PRODUCTION_HEADERS, timeout=30)
            response.raise_for_status()
            data = response.json().get('data', {})
            id_list = data.get('list', [])

            if not id_list:
                break

            id_lists.extend([str(item['id']) for item in id_list])
            page += 1
            print(f"  第{page - 1}页获取到 {len(id_list)} 个ID")

        except Exception as e:
            print(f"警告: 第{page}页获取失败: {e}")
            break

    print(f" 获取成功！共 {len(id_lists)} 个待测任务ID (来源: {source_type})")
    return id_lists