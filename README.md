## 由bge-small-zh-v1.5进行tag索引，然后接llm来挑选，forced-tag为强制添加词，如1girl，bge没法对应到一个女孩上面。
* .\my_danbooru_db文件夹路径
* 输入llm路径来挑选
* 现在只是使用了热度500以上的danbooru表格内容
* 重新生成库：python danbooru_rag/build_db.py
-- --
* 节点2 随机tag发生器，由bge-small-zh-v1.5进行随机挑选分类内的tag，seed用于多次随机
