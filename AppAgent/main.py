import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from AppAgent import AppAgent


if __name__ == "__main__":
    agent = AppAgent()
    results = agent.run_all()
    print("全部测试完成！结果：", results)
    agent.close()