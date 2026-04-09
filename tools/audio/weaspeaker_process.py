import json
import re


def ultimate_punctuation_fixer(text):
    if not isinstance(text, str):
        return text

    placeholders = {}
    counter = 0

    def protect(val):
        nonlocal counter
        key = f"__PTCT_{counter}__"
        placeholders[key] = val
        counter += 1
        return key

    def protect_match(match):
        return protect(match.group(0))

    # ================= 阶段一：绝对保护区 =================

    # 保护网址 (URL) 和邮箱
    url_pattern = r'https?://[^\s]+|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    text = re.sub(url_pattern, protect_match, text)

    # 规范化省略号
    text = re.sub(r'\.{3,}|。{3,}', '……', text)

    # 规范化双引号与单引号
    while '"' in text:
        text = text.replace('"', '“', 1).replace('"', '”', 1)

    text = re.sub(r'(?<=[a-zA-Z0-9])\'(?=[a-zA-Z0-9])', protect_match, text)
    while "'" in text:
        text = text.replace("'", '‘', 1).replace("'", '’', 1)

    # ================= 阶段二：中英边界智能嗅探 =================

    pattern = r'(?<=[a-zA-Z0-9_])(\s*)([，。！？；：,.\!?;:])(\s*)([a-zA-Z0-9_”’]|$)'

    def boundary_correction(match):
        space_before = match.group(1)
        punct = match.group(2)
        space_after = match.group(3)
        next_char = match.group(4)

        zh_to_en = {'，': ',', '。': '.', '！': '!', '？': '?', '；': ';', '：': ':'}
        en_punct = zh_to_en.get(punct, punct)

        if not next_char:
            return protect(en_punct)

        if en_punct == ',' and re.match(r'[a-zA-Z0-9_]', next_char):
            return protect(en_punct) + next_char

        if next_char in "”’":
            return protect(en_punct) + next_char

        if not space_before and not space_after:
            return protect(en_punct) + next_char

        return protect(en_punct) + " " + next_char

    text = re.sub(pattern, boundary_correction, text)

    # ================= 阶段三：中文语境全角化兜底 =================

    char_map = {
        ',': '，', '.': '。', '?': '？', '!': '！',
        ';': '；', ':': '：', '(': '（', ')': '）'
    }
    for k, v in char_map.items():
        text = text.replace(k, v)

    # ================= 阶段四：占位符还原与排版清理 =================

    for key, val in placeholders.items():
        text = text.replace(key, val)

    text = re.sub(r'\s+([，。！？；：）”’])', r'\1', text)
    text = re.sub(r'([，。！？；：（“‘])\s+', r'\1', text)

    return text


def process_jsonl(input_file, output_file):
    processed_count = 0
    with open(input_file, 'r', encoding='utf-8') as infile, \
            open(output_file, 'w', encoding='utf-8') as outfile:

        for line in infile:
            if not line.strip():
                continue
            try:
                data_obj = json.loads(line)
                for item in data_obj.get("data", []):
                    for content_item in item.get("content", []):
                        if content_item.get("type") == "text" and "text" in content_item:
                            original_string = content_item["text"].get("string", "")
                            content_item["text"]["string"] = ultimate_punctuation_fixer(original_string)

                outfile.write(json.dumps(data_obj, ensure_ascii=False) + '\n')
                processed_count += 1
            except json.JSONDecodeError:
                print("发现无法解析的 JSON 行，已跳过。")

    print(f"处理完毕！共清洗了 {processed_count} 条数据，已保存至 {output_file}。")



if __name__ == "__main__":
    input_filename = "/mnt/data1/xyj/dirization/聚类数据/MRMAudio/000000.jsonl"  # 你的输入文件名
    output_filename = "/mnt/data1/xyj/dirization/聚类数据/MRMAudio/new_000000.jsonl"  # 你的输出文件名

    print("开始执行终极标点清洗规则...")
    process_jsonl(input_filename, output_filename)
    print("清洗完成！新文件已生成。")