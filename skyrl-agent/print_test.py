import json
import ast

def parse_clean_log_file(file_path: str):
    """
    从指定文件路径读取日志数据，每行应为一个用单引号表示的 Python 字典。
    返回一个 list，每个元素是一个 dict。

    参数:
        file_path (str): 日志文件的路径。

    返回:
        List[dict]: 解析后的日志条目列表。

    异常:
        ValueError: 当某一行无法被解析为合法字典时抛出。
        FileNotFoundError: 文件不存在时抛出。
    """
    entries = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue  # 跳过空行
            try:
                entry = ast.literal_eval(line)
                entries.append(entry)
            except (SyntaxError, ValueError) as e:
                raise ValueError(f"第 {line_num} 行解析失败: {line[:100]}...\n错误: {e}")
    return entries


def iter_json_objects_from_log(text: str):
    decoder = json.JSONDecoder()
    i, n = 0, len(text)

    while i < n:
        # 找下一个可能的 JSON 对象起始 '{'
        j = text.find("{", i)
        if j == -1:
            break

        try:
            obj, end = decoder.raw_decode(text, j)
            yield obj, j, end
            i = end
        except json.JSONDecodeError:
            # 这个 '{' 不是一个有效 JSON 对象起点，继续往后找
            i = j + 1

def print_fields(path: str):
    data=parse_clean_log_file(path)
    count=0
    for obj in data:
        # 只处理你这种包含 question/response 的记录；否则可按需放开
        count += 1
        print(count)
        print("response:", obj.get("response"))
        print("golden_answer:", obj.get("golden_answer"))
        print("question_type:", obj.get("question_type"))
        print()

    print(f"Total records parsed: {count}")

if __name__ == "__main__":
    print_fields("/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/log/result_pure_llm.log")   # 改成你的文件名
