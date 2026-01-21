import chromadb
from chromadb.utils import embedding_functions

# --- 连接数据库 ---
client = chromadb.PersistentClient(path="./my_danbooru_db")
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-zh-v1.5"
)
collection = client.get_collection(name="danbooru_tags", embedding_function=emb_fn)

def get_tags_for_llm(user_input):
    print(f"\n======== 用户输入: {user_input} ========")
    
    # 1. 在向量库中搜索
    results = collection.query(
        query_texts=[user_input],
        n_results=10  # 检索最相关的10个
    )
    
    # 2. 提取 Tag
    retrieved_data = results['metadatas'][0]
    
    # 3. 简单的重排序逻辑（可选）：优先保留热度高的，或者完全信任向量相似度
    # 这里直接按相似度返回即可
    
    # 4. 格式化输出给 LLM 看
    context_list = []
    print("RAG 检索到的参考 Tag:")
    for item in retrieved_data:
        # 输出格式：Tag (中文含义)
        info = f"{item['tag']} ({item['cn']})"
        context_list.append(info)
        print(f" - {info}")
    
    return ", ".join(context_list)

# --- 模拟 LLM 工作流 ---
# 场景 1：普通描述
context1 = get_tags_for_llm("一个穿着水手服的短发女孩，在教室里")

# 场景 2：抽象风格
context2 = get_tags_for_llm("赛博朋克风格，悲伤的表情")

# 场景 3：特定元素（测试你的CSV里的内容）
context3 = get_tags_for_llm("魔瞳，拿着武器，高跟鞋")

# -----------------------------------------
# 这里是发给 LLM 的 Prompt 示例：
# -----------------------------------------
print("\n\n======== 构建 LLM Prompt 示例 ========")
prompt = f"""
你是一个 SDXL 提示词助手。
用户想要画：一个穿着水手服的短发女孩，在教室里。

参考的 Danbooru 标签数据库：
{context1}

请写出英文 Prompt：
"""
print(prompt)