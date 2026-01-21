# 【关键修复】必须放在第一行，解决 Windows DLL 初始化失败问题
import torch

import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import os
import sys

# --- 0. 环境与显卡检查 ---
print("正在检查环境...")
try:
    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        print(f"✅ 检测到 GPU: {device_name}")
        print(f"   CUDA 版本: {torch.version.cuda}")
        process_device = "cuda"
    else:
        print("❌ 未检测到 GPU，将使用 CPU (速度会慢)")
        process_device = "cpu"
except Exception as e:
    print(f"显卡检测出错: {e}")
    process_device = "cpu"

# --- 1. 配置参数 ---
CSV_FILE = "01_粗删_danbooru_all_2.csv"  # 你的文件名
DB_PATH = "./my_danbooru_db"  # 数据库保存路径
BATCH_SIZE = 5000  # 批处理大小

# --- 2. 初始化 ChromaDB (带 GPU 设置) ---
print(f"正在加载 Embedding 模型 (设备: {process_device})...")

client = chromadb.PersistentClient(path=DB_PATH)

# build_db.py

# 直接将你的本地路径写成一个字符串
# 注意：Windows 路径中的反斜杠 \ 最好写成双反斜杠 \\ 或者在字符串前加 r
local_m3_path = r"C:\ComfyUI-aki-v2\ComfyUI\custom_nodes\ComfyUI-HP-RAG-Prompt\bge-small-zh-v1.5"
# 或者 local_m3_path = "G:\\AI_Models\\bge-m3"

print(f"正在从本地路径加载 Embedding 模型: {local_m3_path}")

emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=local_m3_path,  # <--- 直接传入路径字符串
    device=process_device,
    normalize_embeddings=True
)


# 重建数据库集合
try:
    client.delete_collection(name="danbooru_tags")
    print("已清除旧数据，准备重新构建...")
except:
    pass

collection = client.create_collection(
    name="danbooru_tags",
    embedding_function=emb_fn
)

# --- 3. 读取 CSV ---
if not os.path.exists(CSV_FILE):
    print(f"错误: 找不到文件 {CSV_FILE}，请确保文件名正确。")
    sys.exit(1)

print(f"正在读取 {CSV_FILE} ...")

# 读取 CSV (无表头模式)
# 列结构: 0=tag, 1=type, 2=count, 3=aliases, 4=trans, 5=cat, 6=subcat
try:
    df = pd.read_csv(CSV_FILE, header=None, on_bad_lines='skip')
    # 重命名列以便操作
    df.columns = ['tag', 'type', 'count', 'alias', 'cn_trans', 'cat', 'subcat']
    # 填充空值，防止报错
    df.fillna("", inplace=True)
except Exception as e:
    print(f"读取 CSV 失败: {e}")
    sys.exit(1)

print(f"原始数据共 {len(df)} 条")

# --- 4. 数据处理与写入 ---
documents = []
metadatas = []
ids = []

print("开始生成向量并写入数据库...")

for index, row in df.iterrows():
    # 获取原始数据
    raw_tag = str(row['tag']).strip()
    cn_text = str(row['cn_trans']).strip()
    alias_text = str(row['alias']).strip()
    category = str(row['cat']).strip()

    # 跳过无效数据
    if not raw_tag:
        continue

    # --- 核心：构造“搜索内容” ---
    # 1. 放入中文翻译 (这是用户主要搜索的)
    # 2. 放入英文原词 (处理过的空格版，方便匹配)
    # 3. 放入别名
    tag_readable = raw_tag.replace('_', ' ')
    search_content = f"{cn_text} {tag_readable} {alias_text} {category}"

    documents.append(search_content)

    # --- Metadata：存入干净数据供 LLM 使用 ---
    metadatas.append({
        "tag": raw_tag,
        "cn": cn_text,
        "count": row['count'],
        "cat": category  # 这里的 category 就是您截图里的 F 列
    })

    ids.append(str(index))

    # 批量写入
    if len(documents) >= BATCH_SIZE:
        collection.add(documents=documents, metadatas=metadatas, ids=ids)
        print(f" -> 已处理 {index + 1} 条数据...")
        documents = []
        metadatas = []
        ids = []

# 写入剩余数据
if documents:
    collection.add(documents=documents, metadatas=metadatas, ids=ids)

print(f"\n✅ 数据库构建完成！保存路径: {os.path.abspath(DB_PATH)}")
print("现在可以使用 query 脚本进行测试了。")