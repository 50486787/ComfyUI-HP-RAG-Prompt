import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["NO_PROXY"] = "localhost,127.0.0.1,0.0.0.0"

import torch
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import re
import random

# --- 全局设置 ---
NODE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(NODE_DIR, "my_danbooru_db")


# --- 辅助函数 ---
def call_llm(llm_client, system_prompt, user_prompt, temperature):
    """通用LLM调用函数"""
    completion = llm_client.chat.completions.create(
        model="local-model",
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=temperature
    )
    return completion.choices[0].message.content


def clean_llm_output(text):
    """清理LLM输出的标签列表"""
    text = re.sub(r"^\s*`{1,3}(?:[a-zA-Z]*)?\s*|\s*`{1,3}\s*$", "", text)
    tags = [tag.strip() for tag in text.split(',') if tag.strip()]
    return tags


# =================================================================================
# 节点一: RAG Prompt Generator
# =================================================================================
class RAGPromptGenerator:
    """
    核心节点：通过RAG和LLM，将用户描述转换为高质量的结构化Prompt。
    """

    def __init__(self):
        self.collection_cache = None
        self.current_db_path = None
        self.emb_fn_cache = None
        try:
            self.process_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            self.process_device = "cpu"
        print(f"[RAG Prompt Gen] Initialized on device: {self.process_device}")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "user_description": ("STRING", {"multiline": True, "default": "一个女孩，黑色长发"}),
                "forced_tags": ("STRING", {"default": "1girl, solo, masterpiece, best quality", "forceInput": True}),
                "db_path": ("STRING", {"default": DEFAULT_DB_PATH}),
                "llm_api_base": ("STRING", {"default": "http://127.0.0.1:1234/v1"}),
                "initial_pool_size": ("INT", {"default": 50, "min": 10, "max": 200, "step": 5}),
                "final_temperature": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING",)
    RETURN_NAMES = ("final_prompt", "core_tags",)
    FUNCTION = "generate"
    CATEGORY = "HP-自制节点/RAG提词器"

    def get_embedding_function(self):
        if self.emb_fn_cache: return self.emb_fn_cache
        # --- 注意：模型已换回 1.5 版本 ---
        model_name = "BAAI/bge-small-zh-v1.5"
        local_model_path = os.path.join(NODE_DIR, "bge-small-zh-v1.5")
        model_to_load = local_model_path if os.path.isdir(local_model_path) else model_name
        print(f"[RAG Prompt Gen] Loading embedding model ({model_to_load})...")
        self.emb_fn_cache = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=model_to_load, device=self.process_device, normalize_embeddings=True)
        return self.emb_fn_cache

    def get_collection(self, db_path):
        if self.collection_cache and self.current_db_path == db_path: return self.collection_cache
        if not os.path.isdir(db_path): raise FileNotFoundError(f"DB path '{db_path}' not found.")
        print(f"[RAG Prompt Gen] Connecting to ChromaDB at: {db_path}")
        client = chromadb.PersistentClient(path=db_path)
        try:
            emb_fn = self.get_embedding_function()
            collection = client.get_collection(name="danbooru_tags", embedding_function=emb_fn)
            self.collection_cache = collection
            self.current_db_path = db_path
            print("[RAG Prompt Gen] ✅ Database connected successfully.")
            return collection
        except Exception as e:
            raise ValueError(f"Collection 'danbooru_tags' not found. Error: {e}")

    def generate(self, user_description, forced_tags, db_path, llm_api_base, initial_pool_size, final_temperature):
        try:
            llm_client = OpenAI(base_url=llm_api_base, api_key="lm-studio")
            collection = self.get_collection(db_path)

            print(f"\n[RAG Prompt Gen] MAINLINE: Generating Base Prompt...")
            initial_results = collection.query(query_texts=[user_description], n_results=initial_pool_size)
            initial_tags_str = ", ".join([meta['tag'] for meta in initial_results['metadatas'][0]])

            filter_system_prompt = """
你的任务是作为一个标签筛选器。严格根据用户描述，从候补标签列表中，选出最直接相关的标签。
【规则】:
1.  **只输出**一个由英文逗号分隔的标签列表。
2.  **绝对不要**添加任何解释、注释、Markdown标记或任何候补列表之外的词。
3.  如果候补列表中没有相关的，就输出空。

【范例】
用户输入: "用户描述: '一个穿红裙子的女孩', 候补标签: '1girl, red_dress, blue_dress, smile'"
你的输出: "1girl, red_dress, smile"
"""
            filter_user_prompt = f"用户描述: '{user_description}', 候补标签: '{initial_tags_str}'"
            llm_filtered_tags_str = call_llm(llm_client, filter_system_prompt, filter_user_prompt, 0.0)
            llm_filtered_tags = clean_llm_output(llm_filtered_tags_str)

            forced_tags_list = [tag.strip() for tag in forced_tags.split(',') if tag.strip()]
            core_tags = list(dict.fromkeys(forced_tags_list + llm_filtered_tags))
            print(f"✅ Core tags: {', '.join(core_tags)}")

            gen_system_prompt = """
你的任务是作为一个 SDXL Prompt 生成器。根据用户描述和核心标签，生成结构化的 Prompt。
【规则】:
1.  **严格按照**下面的格式输出，不要添加任何额外解释或注释。
2.  `[Description]` 部分是对用户描述的英文自然语言优化。
3.  `[Tags]` 部分必须包含所有核心标签，并可以补充 `masterpiece, best quality`。

【输出格式】
[Description]
<英文自然语言描述>
[Tags]
<逗号分隔的英文标签>
"""
            gen_user_prompt = f"用户描述: '{user_description}', 核心标签: '{', '.join(core_tags)}'"
            final_prompt = call_llm(llm_client, gen_system_prompt, gen_user_prompt, final_temperature)
            print("✅ Base prompt generated.")

            return (final_prompt, ", ".join(core_tags),)
        except Exception as e:
            print(f"\n❌ [RAG Prompt Gen] An error occurred: {e}")
            return (f"ERROR: {e}", f"ERROR: {e}",)


# =================================================================================
# 节点二: Random Inspiration Generator
# =================================================================================
class RandomInspirationGenerator:
    """
    创意辅助节点：从数据库的指定类别中，通过种子随机抽取标签作为灵感建议。
    """

    def __init__(self):
        self.collection_cache = None
        self.current_db_path = None
        print(f"[Inspiration Gen] Initialized.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "db_path": ("STRING", {"default": DEFAULT_DB_PATH}),
                "inspiration_category": ("STRING", {"default": "人物, 服装"}),
                "inspiration_count": ("INT", {"default": 10, "min": 0, "max": 50, "step": 1}),
                "inspiration_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("creative_suggestions (CN)",)
    FUNCTION = "generate"
    CATEGORY = "HP-自制节点/RAG提词器"

    def get_collection(self, db_path):
        if self.collection_cache and self.current_db_path == db_path: return self.collection_cache
        if not os.path.isdir(db_path): raise FileNotFoundError(f"DB path '{db_path}' not found.")
        print(f"[Inspiration Gen] Connecting to ChromaDB at: {db_path}")
        client = chromadb.PersistentClient(path=db_path)
        try:
            # 这个节点不需要 embedding function，所以 get 操作更轻量
            collection = client.get_collection(name="danbooru_tags")
            self.collection_cache = collection
            self.current_db_path = db_path
            print("[Inspiration Gen] ✅ Database connected successfully.")
            return collection
        except Exception as e:
            raise ValueError(f"Collection 'danbooru_tags' not found. Error: {e}")

    def generate(self, db_path, inspiration_category, inspiration_count, inspiration_seed):
        try:
            collection = self.get_collection(db_path)

            print(f"\n[Inspiration Gen] SIDELINE: Random Inspiration Generator...")
            creative_suggestions_with_cn = "Inspiration count is 0 or categories are empty."

            cat_list = [cat.strip() for cat in inspiration_category.split(',') if cat.strip()]

            if inspiration_count > 0 and cat_list:
                print(
                    f"-> Drawing {inspiration_count} samples from categories '{', '.join(cat_list)}' with seed {inspiration_seed}...")

                if len(cat_list) == 1:
                    where_filter = {"cat": cat_list[0]}
                else:
                    where_filter = {"$or": [{"cat": cat} for cat in cat_list]}

                category_data = collection.get(where=where_filter, include=["metadatas"])
                all_tags_in_cat = category_data['metadatas']

                if all_tags_in_cat:
                    random.seed(inspiration_seed)
                    num_to_sample = min(inspiration_count, len(all_tags_in_cat))
                    random_samples = random.sample(all_tags_in_cat, num_to_sample)

                    suggestions = [
                        f"{meta.get('tag', 'N/A')} ({meta.get('cn', '')})" if meta.get('cn') else meta.get('tag', 'N/A')
                        for meta in random_samples]
                    creative_suggestions_with_cn = ", ".join(suggestions)
                    print(f"✅ Creative suggestions generated.")
                else:
                    print(f"-> Warning: No tags found for categories '{', '.join(cat_list)}' in the database.")

            return (creative_suggestions_with_cn,)
        except Exception as e:
            print(f"\n❌ [Inspiration Gen] An error occurred: {e}")
            return (f"ERROR: {e}",)


# --- ComfyUI 注册所有节点 ---
NODE_CLASS_MAPPINGS = {
    "RAGPromptGenerator": RAGPromptGenerator,
    "RandomInspirationGenerator": RandomInspirationGenerator
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RAGPromptGenerator": "HP-nlp2tag提词器",
    "RandomInspirationGenerator": "HP-随机tag发生器"
}