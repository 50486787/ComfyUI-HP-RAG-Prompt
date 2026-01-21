import os
import torch
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# ======================================================
# 【修复 1】使用 Hugging Face 国内镜像站 (解决 timeout 报错)
# 这行代码会让下载/检查模型直接走国内高速节点，不需要梯子
# ======================================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ======================================================
# 【修复 2】绕过本地代理 (解决 502 报错)
# 保证能连上 LM Studio
# ======================================================
os.environ["NO_PROXY"] = "localhost,127.0.0.1,0.0.0.0"

# ... (后面的代码保持不变) ...

# ================= 配置区域 =================
# 1. 向量数据库路径
DB_PATH = "./my_danbooru_db"

# 2. LM Studio 的地址 (注意：必须保留 /v1)
LM_STUDIO_URL = "http://127.0.0.1:1234/v1"

# 3. 每次检索多少个 Tag
TOP_K_TAGS = 20
# ===========================================

# --- 1. 初始化向量数据库 ---
print("正在加载向量数据库...")
# 检查显卡
try:
    process_device = "cuda" if torch.cuda.is_available() else "cpu"
except:
    process_device = "cpu"

emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-small-zh-v1.5",
    device=process_device,
    normalize_embeddings=True
)

client_db = chromadb.PersistentClient(path=DB_PATH)
collection = client_db.get_collection(name="danbooru_tags", embedding_function=emb_fn)

# --- 2. 初始化 LM Studio 连接 ---
client_llm = OpenAI(
    base_url=LM_STUDIO_URL,
    api_key="lm-studio"
)


def query_rag(user_input):
    """ 去数据库查 Tag """
    results = collection.query(
        query_texts=[user_input],
        n_results=TOP_K_TAGS
    )

    tags = []
    # 提取 Tag
    for meta in results['metadatas'][0]:
        tags.append(meta['tag'])

    # 去重并保持顺序
    seen = set()
    unique_tags = [x for x in tags if not (x in seen or seen.add(x))]

    return ", ".join(unique_tags)


def generate_prompt(user_input):
    """ 核心流程 """
    print(f"\n🔍 正在检索 Danbooru 标签: {user_input}...")

    # 1. 检索
    retrieved_tags = query_rag(user_input)
    print(f"✅ 找到参考标签: {retrieved_tags}")

    # 2. 组装给 LLM 的话术 (这是核心修改点！)
    # 我们要求 LLM 必须“严格过滤”，只要用户没提的，坚决不要。
    system_instruction = """
    你是一个 Stable Diffusion XL 提示词专家。你的任务是将用户的中文描述转换为英文 Prompt。

    你拥有一个【参考标签库】，但里面包含大量**错误、不相关、甚至产生幻觉**的标签。

    ⚠️ 严格执行以下过滤规则：
    1. **只保留**用户描述中明确提到的元素对应的标签。
    2. **坚决剔除**用户未提到的细节（例如：如果用户没说有痣，绝对不要写 mole；如果没说穿运动裤，不要写 buruma）。
    3. **动作优先**：SDXL 对自然语言理解很好，请将复杂的动作（如颤抖、缓慢抽出）写在 [Description] 的自然语言句子里，而不要试图用生僻 Tag 拼凑。
    4. **Tag 准确性**：只从参考库中挑选最核心的物体和体位标签。

    输出格式：
    [Description]
    (一段英文自然语言，详细描述动作、光影和氛围，包含 trembling, slowly pulling out 等动态描述)

    [Tags]
    (清洗后的英文标签，逗号分隔。必须包含 masterpiece, best quality)
    """

    user_message = f"""
    用户想要画的画面："{user_input}"

    【检索到的参考标签库】(包含大量干扰项，请仔细甄别)：
    {retrieved_tags}

    请生成：
    """

    print("🤖 正在让 LM Studio 进行清洗和生成...")

    # 3. 发送给 LM Studio
    completion = client_llm.chat.completions.create(
        model="local-model",
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_message}
        ],
        temperature=0.7,  # 把温度调低！让它更理性，更少胡编乱造
    )

    return completion.choices[0].message.content

# --- 主循环 ---
if __name__ == "__main__":
    print("\n✨ SDXL RAG 提示词生成器已启动！(输入 'q' 退出)")
    print(f"🔧 运行模式: {process_device.upper()} | 代理设置: 已绕过本地代理")
    print("------------------------------------------------")

    while True:
        try:
            user_query = input("\n请描述画面 (中文): ").strip()

            if user_query.lower() in ['q', 'exit', 'quit']:
                break

            if not user_query:
                continue

            final_output = generate_prompt(user_query)
            print("\n" + "=" * 20 + " 生成结果 " + "=" * 20)
            print(final_output)
            print("=" * 50)

        except Exception as e:
            print(f"\n❌ 出错了: {e}")
            print("排查：1. LM Studio 是否点了 Start Server？ 2. 模型是否已加载(顶部有蓝条)？")