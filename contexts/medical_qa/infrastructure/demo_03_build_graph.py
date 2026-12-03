# -*- coding: utf-8 -*-
"""
知识图谱构建器：读取 data/medical.json，把种子数据（实体节点 + 关系边）写入 Neo4j。
    1. Cypher 值全部走参数化（``$name`` 等），不再用 ``%r`` 字符串拼接，避免引号/特殊字符导致写入失败；
    2. 复用 ``self.driver``，不再在每个方法里重复 new driver（原版会泄漏连接）；
    3. 数据路径与 RAG 侧对齐，统一从 ``config.MEDICAL_DATA_PATH`` 读取。

用法（在项目根目录运行）： python -m contexts.medical_qa.infrastructure.demo_03_build_graph
"""

# ============================== 依赖导入 ==============================
import json
from typing import Any, List, Tuple

# Neo4j 官方 Python 驱动：用于创建数据库连接，并通过 Cypher 执行节点、关系的增删改查。
from neo4j import GraphDatabase

# 从项目配置文件中读取医疗数据文件路径，以及 Neo4j 的连接参数。
# from config import MEDICAL_DATA_PATH, NEO4J_CONFIG

MEDICAL_DATA_PATH = "./medical.json"
NEO4J_CONFIG = {
    "uri": "neo4j://127.0.0.1:7687",
    "auth": ("neo4j", "12345678"),
    "database": "test",  # 实例中的数据库
    "encrypted": False,  # 传输是否加密,要从磁盘读取数据---->内存---->数据库（学习的时候可以设置为false）
}


# MedicalGraph 是整个知识图谱构建流程的核心类：负责“读取原始数据 -> 整理节点/关系 -> 写入 Neo4j”。
class MedicalGraph:
    """从 data/medical.json 解析疾病数据，并写入 Neo4j 知识图谱。"""

    # data_path 表示待解析的医疗 JSON 数据文件；默认使用项目配置中的标准数据路径。
    def __init__(self, data_path: str = MEDICAL_DATA_PATH):
        # 保存数据文件路径，后续 read_nodes() 会通过该路径打开 JSON 文件。
        self.data_path = data_path
        # 创建并复用一个 Neo4j Driver。Driver 是线程安全的连接管理对象，整个构建器生命周期内复用它。
        self.driver = GraphDatabase.driver(**NEO4J_CONFIG)

    # ----------------------------------------------------------------------
    # 第一步：读取原始医疗数据，并将数据拆分成节点和关系两部分。
    def read_nodes(self) -> Tuple[Any, ...]:
        # 返回值虽然统一封装成 Tuple，但其中既包含去重后的节点集合，也包含保留原始关系的列表。
        """逐行读取 JSON，分类整理出节点集合与关系列表。"""
        # 收集所有药品名称，最终对应 Neo4j 中的 Drug 节点。
        drugs = []  # 药品
        # 收集所有食品名称，最终对应 Neo4j 中的 Food 节点。
        foods = []  # 食品
        # 收集症状名称，最终对应 Neo4j 中的 Symptom 节点。
        symptoms = []  # 症状
        # 收集检查项目名称，最终对应 Neo4j 中的 Check 节点。
        checks = []  # 检查项目
        # 收集科室名称，最终对应 Neo4j 中的 Department 节点。
        departments = []  # 科室
        # 收集药品生产商名称，最终对应 Neo4j 中的 Producer 节点。
        producers = []  # 药品生产商
        # 收集疾病的完整属性字典；与简单的 name 节点不同，这里会保存疾病描述、病因、治疗方式等属性。
        disease_infos = []  # 带属性的疾病节点

        # 保存“疾病 -> 推荐食谱”的原始关系，每一项通常形如 [疾病名称, 食物名称]。
        rels_recommend_eat = []  # 疾病 - 推荐食谱
        # 保存“疾病 -> 推荐药品”的原始关系。
        rels_recommend_drug = []  # 疾病 - 推荐药品
        # 保存“疾病 -> 症状”的原始关系。
        rels_symptom = []  # 疾病 - 症状
        # 保存科室之间的层级关系，例如 [小科室, 大科室]。
        rels_department = []  # 科室层级关系（小科室 -> 大科室）
        # 保存“疾病 -> 忌吃食物”的关系。
        rels_no_eat = []  # 疾病 - 忌吃
        # 保存“疾病 -> 宜吃食物”的关系。
        rels_do_eat = []  # 疾病 - 宜吃
        # 保存“疾病 -> 常用药品”的关系。
        rels_common_drug = []  # 疾病 - 常用药品
        # 保存“疾病 -> 检查项目”的关系。
        rels_check = []  # 疾病 - 检查项目
        # 保存“药品 -> 生产商”的关系，用于建立药品与厂商之间的关联。
        rels_drug_producer = []  # 药品 - 生产商
        # 保存“疾病 -> 并发症疾病”的关系，因此关系两端都是 Disease。
        rels_acompany = []  # 疾病 - 并发症
        # 保存“疾病 -> 所属科室”的关系。
        rels_category = []  # 疾病 - 所属科室

        # count 用于统计已经读取的 JSON 记录数量，同时用于定期输出处理进度。
        count = 0
        # 以 UTF-8 文本方式打开数据文件；医疗数据通常是一行一个 JSON 对象。
        with open(self.data_path, "r", encoding="utf-8") as f:
            # 逐行处理文件，避免一次性把整个数据文件加载到内存中。
            for data in f:
                # 每读取一条疾病记录，计数器加 1。
                count += 1
                # 数据量较大时不必每条都打印日志，这里每处理 500 条输出一次进度。
                if count % 500 == 0:
                    print("count = ", count)

                # 将当前文本行解析成 Python 字典，后续通过字段名读取疾病、症状、药品等信息。
                data_json = json.loads(data)
                # 每条原始记录的 name 字段作为疾病名称，也是 Disease 节点的唯一业务标识。
                disease = data_json["name"]
                # 为当前疾病初始化一个完整的属性字典。先统一设置为空字符串，保证后面写入 Neo4j 时字段存在。
                disease_dict = {
                    # 疾病名称。
                    "name": disease,
                    # 疾病详细描述。
                    "desc": "",
                    # 疾病预防信息。
                    "prevent": "",
                    # 疾病可能的致病原因。
                    "cause": "",
                    # 容易患病的人群或患病倾向描述。
                    "easy_get": "",
                    # 治疗该疾病涉及的科室；后面如果原始数据存在该字段会覆盖这里的默认值。
                    "cure_department": "",
                    # 疾病的治疗方式，例如药物治疗、手术治疗等。
                    "cure_way": "",
                    # 疾病通常需要治疗的持续时间。
                    "cure_lasttime": "",
                    # 疾病对应的症状信息；这里预留字段，具体症状关系仍通过 rels_symptom 单独保存。
                    "symptom": "",
                    # 疾病治愈概率或相关概率字段；写入 Neo4j 时会映射为 cure_prob。
                    "cured_prob": "",
                }

                # 如果原始记录包含 symptom 字段，则把所有症状收集起来，并建立疾病到症状的关系。
                if "symptom" in data_json:
                    # += 会把当前疾病的全部症状追加到总症状列表，最终再通过 set() 去重。
                    symptoms += data_json["symptom"]  # 所有症状名称保存到列表中
                    # 一个疾病可能对应多个症状，因此逐个创建 [疾病, 症状] 关系对。
                    for symptom in data_json["symptom"]:
                        rels_symptom.append([disease, symptom])

                # acomp​​any 表示疾病的并发症；每个并发症会作为另一个 Disease 节点连接。
                if "acompany" in data_json:
                    # 遍历当前疾病的所有并发症名称。
                    for acompany in data_json["acompany"]:
                        # 保存“当前疾病 -> 并发症疾病”的关系。
                        rels_acompany.append([disease, acompany])

                # 下面依次读取疾病的文本属性。使用 if 判断是为了兼容部分记录缺少某些字段的情况。
                if "desc" in data_json:
                    # 如果存在疾病描述，则覆盖初始化时的空字符串。
                    disease_dict["desc"] = data_json["desc"]
                # 如果存在预防信息，则保存到疾病属性中。
                if "prevent" in data_json:
                    # 保存疾病预防相关文本。
                    disease_dict["prevent"] = data_json["prevent"]
                # 如果存在病因信息，则保存到疾病属性中。
                if "cause" in data_json:
                    # 保存疾病病因相关文本。
                    disease_dict["cause"] = data_json["cause"]
                # 如果存在易感人群信息，则保存到疾病属性中。
                if "easy_get" in data_json:
                    # 保存疾病容易患病的人群或条件描述。
                    disease_dict["easy_get"] = data_json["easy_get"]

                # cure_department 表示疾病对应的治疗科室，数据结构可能是一级科室，也可能是“大科室 + 小科室”。
                if "cure_department" in data_json:
                    # 取出当前疾病对应的科室列表，后面根据列表长度判断科室层级。
                    cure_department = data_json["cure_department"]
                    # 只有一个科室时，直接建立“疾病 -> 该科室”的所属关系。
                    if len(cure_department) == 1:
                        # 将单个科室作为疾病的所属科室保存。
                        rels_category.append([disease, cure_department[0]])
                    # 两个科室时，约定第一个为大科室、第二个为小科室。
                    if len(cure_department) == 2:
                        # 拆出大科室和小科室，便于建立科室层级关系以及疾病所属关系。
                        big, small = cure_department[0], cure_department[1]
                        # 建立“小科室 -> 大科室”的层级关系，例如 [心内科, 内科]。
                        rels_department.append([small, big])
                        # 疾病直接归属于更具体的小科室，而不是同时建立到两个科室的所属关系。
                        rels_category.append([disease, small])
                    # 保存原始科室信息到疾病属性中，便于后续查询和展示。
                    disease_dict["cure_department"] = cure_department
                    # 收集当前疾病涉及的所有科室，最终创建 Department 节点。
                    # departments:["内科","外科"....]
                    departments += cure_department

                # 读取治疗方式字段，并保存到疾病属性。
                if "cure_way" in data_json:
                    # 保存治疗方式列表或文本。
                    disease_dict["cure_way"] = data_json["cure_way"]
                # 读取治疗持续时间字段。
                if "cure_lasttime" in data_json:
                    # 保存治疗持续时间。
                    disease_dict["cure_lasttime"] = data_json["cure_lasttime"]
                # 读取治愈概率字段。
                if "cured_prob" in data_json:
                    # 保存治愈概率；后续创建疾病节点时会使用这个值。
                    disease_dict["cured_prob"] = data_json["cured_prob"]

                # common_drug 表示当前疾病的常用药品。
                if "common_drug" in data_json:
                    # 取出常用药品列表。
                    common_drug = data_json["common_drug"]
                    # 一个疾病可能对应多个常用药品，因此逐个生成关系。
                    for drug in common_drug:
                        # 保存“疾病 -> 常用药品”的关系对。
                        rels_common_drug.append([disease, drug])
                    # 收集药品名称，后续统一创建 Drug 节点。
                    drugs += common_drug

                # recommand_drug 表示原始数据中的推荐药品列表。
                if "recommand_drug" in data_json:
                    # 取出当前疾病的推荐药品。
                    recommand_drug = data_json["recommand_drug"]
                    # 将推荐药品加入总药品列表，最终去重后创建 Drug 节点。
                    drugs += recommand_drug
                    # 逐个保存“疾病 -> 推荐药品”的关系。
                    for drug in recommand_drug:
                        rels_recommend_drug.append([disease, drug])

                # not_eat 表示患病后建议避免食用的食物。
                if "not_eat" in data_json:
                    # 取出忌吃食物列表。
                    not_eat = data_json["not_eat"]
                    # 逐个处理当前疾病对应的忌吃食物。
                    for _not in not_eat:
                        # 保存“疾病 -> 忌吃食物”的关系。
                        rels_no_eat.append([disease, _not])
                    # 收集食物名称，后续统一创建 Food 节点。
                    foods += not_eat

                # get() 可以在字段不存在时返回空列表，因此这里兼容没有 do_eat 字段的记录。
                for _do in data_json.get("do_eat", []):
                    # 保存“疾病 -> 宜吃食物”的关系。
                    rels_do_eat.append([disease, _do])
                # 同时收集宜吃食物名称，用于创建 Food 节点。
                foods += data_json.get("do_eat", [])

                # recommand_eat 为推荐食谱；如果字段不存在或值为 None，则使用空列表，避免后续遍历报错。
                recommand_eat = data_json.get("recommand_eat") or []
                # 遍历当前疾病推荐的每一种食谱或食物。
                # rels_recommend_eat = [ [疾病1, 食谱A],[疾病1, 食谱B],[疾病2, 食谱C],...]
                for _recommand in recommand_eat:
                    # 保存“疾病 -> 推荐食谱”的关系。
                    rels_recommend_eat.append([disease, _recommand])
                # 收集推荐食谱名称，后续作为 Food 节点创建。
                foods += recommand_eat

                # check 表示诊断或检查项目。
                if "check" in data_json:
                    # 取出当前疾病对应的检查项目列表。
                    check = data_json["check"]
                    # 逐个检查项目建立疾病到检查项目的关系。
                    for _check in check:
                        # 保存“疾病 -> 检查项目”的关系。
                        rels_check.append([disease, _check])
                    # 收集检查项目名称，后续统一创建 Check 节点。
                    checks += check

                # drug_detail 的典型格式为“药品名 (生产商)”，需要把一条字符串拆成两个实体以及一条关系。
                # 药品详情："药品名 (生产商)" -> [药品名, 生产商]
                # 取出当前疾病关联的药品详情列表。
                if "drug_detail" in data_json:
                    # 当前疾病对应的药品详情数据。
                    drug_detail = data_json["drug_detail"]
                    # split("(")[0] 取左括号前的内容，即药品名称；最终收集生产商节点名称。
                    producers += [i.split("(")[0] for i in drug_detail]
                    # 根据同一份 drug_detail 数据生成“药品 -> 生产商”的关系。
                    rels_drug_producer += [
                        # split("(")[0] 获取药品名，split("(")[-1] 再去掉右括号获取生产商名称。
                        [i.split("(")[0], i.split("(")[-1].replace(")", "")]
                        for i in drug_detail
                    ]

                # 当前疾病的所有字段和关系处理完毕，将完整属性字典加入疾病信息列表，供后续创建 Disease 节点使用。
                disease_infos.append(disease_dict)

        # 将所有节点集合和关系列表一次性返回给主建图方法。
        return (
            # set(drugs)：去除重复药品名称，得到需要创建的 Drug 节点集合。
            set(drugs),
            set(foods),
            set(checks),
            set(departments),
            set(producers),
            set(symptoms),
            disease_infos,
            rels_check,
            rels_recommend_eat,
            rels_no_eat,
            rels_do_eat,
            rels_department,
            rels_common_drug,
            rels_drug_producer,
            rels_recommend_drug,
            rels_symptom,
            rels_acompany,
            rels_category,
        )

    # ============================== 节点创建 ==============================
    # 创建的是普通节点，只有一个name 名字的节点
    def _create_nodes(self, label: str, items) -> Tuple[int, int]:
        # label 是 Neo4j 节点标签，items 是节点名称集合；该方法适用于只有 name 属性的简单实体节点。
        """批量创建简单节点（只有 name 属性）。返回 (总数, 失败数)。"""
        # MERGE 会在节点已存在时复用节点，不存在时创建节点；$name 是参数占位符，实际值通过 session.run() 传入。
        cypher = "MERGE (a:%s {name: $name})" % label
        # count 统计尝试写入的节点数，err 统计执行 Cypher 时发生异常的次数。
        count, err = 0, 0
        # 使用前面初始化并复用的 Neo4j Driver 创建会话；每次调用方法都会使用一个独立 session。
        with self.driver.session() as session:
            # 遍历所有待创建的节点名称。
            for name in items:
                count += 1
                try:
                    session.run(cypher, {"name": name})
                except Exception:
                    err += 1
        print("%s, count=%d, error=%d" % (label, count, err))
        # 返回统计结果，便于调用方进一步处理或记录。
        return count, err

    # 创建 Disease 中心节点。与普通节点不同，Disease 需要同时保存多项业务属性。
    def _create_disease_nodes(self, disease_infos: List[dict]) -> Tuple[int, int]:
        # 返回当前方法尝试写入的疾病数量和失败数量。
        """创建带完整属性的疾病中心节点。返回 (总数, 失败数)。"""
        # Cypher 使用 MERGE 创建/匹配 Disease 节点，并通过参数接收疾病属性。
        cypher = (
            "MERGE (a:Disease {name: $name, desc: $desc, prevent: $prevent, "
            "cause: $cause, easy_get: $easy_get, cure_lasttime: $cure_lasttime, "
            "cure_department: $cure_department, cure_way: $cure_way, cure_prob: $cure_prob})"
        )
        # n 表示已经处理的疾病记录数，m 表示写入失败的记录数。
        n, m = 0, 0
        # 使用共享 Driver 建立 Neo4j session。
        with self.driver.session() as session:
            # 逐条处理疾病属性字典。
            for d in disease_infos:
                # 每处理一条疾病记录，计数器加 1。
                n += 1
                try:
                    # 执行 Disease 节点写入。
                    session.run(
                        cypher,
                        # 将 Python 字典字段逐一映射到 Cypher 参数，避免字符串拼接带来的特殊字符问题。
                        {
                            # 疾病名称，对应 Disease 节点的 name 属性。
                            "name": d["name"],
                            "desc": d["desc"],
                            "prevent": d["prevent"],
                            "cause": d["cause"],
                            "easy_get": d["easy_get"],
                            "cure_lasttime": d["cure_lasttime"],
                            "cure_department": d["cure_department"],
                            "cure_way": d["cure_way"],
                            "cure_prob": d["cured_prob"],
                        },
                    )
                except Exception:
                    m += 1
                if n % 500 == 0:
                    print("n = ", n)
        print("疾病节点写入 neo4j 完毕, 共计 %d 个, ERROR %d 个" % (n, m))
        return n, m

    # ============================== 关系创建 ==============================
    def create_relationship(
        self,
        start_node: str,
        end_node: str,
        edges: List[List[str]],
        rel_type: str,
        rel_name: str,
    ) -> None:
        """创建两类节点之间的关系边（去重后 MERGE）。"""
        # 用 ### 将一条边的起点和终点临时拼接成字符串，以便利用 set() 去除完全重复的关系。
        # 列表（list）是不可哈希的，不能直接放进 set中，需要先将列表转换成字符串。
        #  set_edges == {
        #     "高血压###芹菜粥",
        #     "高血压###山楂茶",
        #     "糖尿病###苦瓜炒蛋",
        # }
        set_edges = set("###".join(edge) for edge in edges)
        # 输出当前关系类型在去重后的实际处理数量。
        print("创建关系 %s, num_edges = %d" % (rel_name, len(set_edges)))

        # 找到两个节点，然后在这两个节点之间创建一条关系。
        # 找到名字为 $p 的 Disease 节点和名字为 $q 的 Symptom 节点，然后在它们之间建立一个 has_symptom 关系，
        # 并把关系的 name 属性设置成 $rel_name。如果关系已经存在，就不要重复创建。
        # 如果节点不存：不会创建节点，关系也不会创建。
        cypher = (
            # $p 和 $q 分别代表起点、终点名称；参数化可以安全处理引号等特殊字符。
            "MATCH (p:%s), (q:%s) WHERE p.name = $p AND q.name = $q "
            "MERGE (p)-[rel:%s {name: $rel_name}]->(q)"
        ) % (start_node, end_node, rel_type)

        # n 统计关系处理数量，m 统计执行 Cypher 失败的数量。
        n, m = 0, 0
        # 建立 Neo4j session，用于批量执行关系创建语句。
        with self.driver.session() as session:
            # 遍历去重后的每一条关系。
            for edge_str in set_edges:
                # 将临时拼接的字符串拆回起点和终点名称。
                #  "高血压###山楂茶",
                p, q = edge_str.split("###")
                # 每处理一条关系，计数器加 1。
                n += 1
                try:
                    # 使用参数执行关系创建语句，并把中文关系名称写入关系属性 name。
                    session.run(cypher, {"p": p, "q": q, "rel_name": rel_name})
                # 单条关系创建失败时捕获异常，继续处理后续关系。
                except Exception:
                    # 记录失败关系数量。
                    m += 1
                # 关系通常比节点更多，因此每处理 1000 条输出一次进度。
                if n % 1000 == 0:
                    # 输出当前已经处理的关系数量。
                    print("n = ", n)
        # 输出当前关系类型的处理结果以及错误数量。
        print("当前关系: %s, 处理数量: %d, ERROR 数量: %d" % (rel_name, n, m))

    # ============================== 主建图流程 ==============================
    def create_graphnodes_and_graphrels(self) -> None:
        # 主流程负责协调前面的两个阶段：先读取并整理数据，再依次创建节点和关系。
        """主方法：读取数据并批量写入 Neo4j 的所有节点和关系。"""
        # read_nodes() 返回节点集合、疾病属性列表以及所有关系列表。
        (
            Drugs,
            Foods,
            Checks,
            Departments,
            Producers,
            Symptoms,
            disease_infos,
            rels_check,
            rels_recommend_eat,
            rels_no_eat,
            rels_do_eat,
            rels_department,
            rels_common_drug,
            rels_drug_producer,
            rels_recommend_drug,
            rels_symptom,
            rels_acompany,
            rels_category,
        ) = self.read_nodes()

        # 输出各类节点数量，用于确认数据解析阶段是否正常。
        print("Drugs: ", len(Drugs))
        print("Foods: ", len(Foods))
        print("Checks: ", len(Checks))
        print("Departments: ", len(Departments))
        print("Producers: ", len(Producers))
        print("Symptoms: ", len(Symptoms))
        print("-------------------------------------------------------------")
        print("rels_check: ", len(rels_check))
        print("rels_recommend_eat: ", len(rels_recommend_eat))
        print("rels_no_eat: ", len(rels_no_eat))
        print("rels_do_eat: ", len(rels_do_eat))
        print("rels_department: ", len(rels_department))
        print("rels_common_drug: ", len(rels_common_drug))
        print("rels_drug_producer: ", len(rels_drug_producer))
        print("rels_recommend_drug: ", len(rels_recommend_drug))
        print("rels_symptom: ", len(rels_symptom))
        print("rels_acompany: ", len(rels_acompany))
        print("rels_category: ", len(rels_category))

        # 先创建带完整属性的 Disease 节点，因为后续大量关系都以 Disease 作为起点或终点。
        print("开始创建中心疾病节点 ......")
        # 写入 Disease 节点。
        self._create_disease_nodes(disease_infos)
        # 分隔节点创建阶段日志。
        print("-----------------------------------------------")

        # 创建简单的 Drug 节点。
        self._create_nodes("Drug", Drugs)
        # 创建 Food 节点。
        self._create_nodes("Food", Foods)
        # 创建 Symptom 节点。
        self._create_nodes("Symptom", Symptoms)
        # 创建 Check 节点。
        self._create_nodes("Check", Checks)
        # 创建 Department 节点。
        self._create_nodes("Department", Departments)
        # 创建 Producer 节点。
        self._create_nodes("Producer", Producers)
        # 分隔节点和关系两个阶段的日志。
        print("-----------------------------------------------")

        # 建立“疾病 -> 推荐食谱”的 recommand_eat 关系。
        self.create_relationship(
            "Disease", "Food", rels_recommend_eat, "recommand_eat", "推荐食谱"
        )
        # 建立“疾病 -> 推荐药品”的 recommand_drug 关系。
        self.create_relationship(
            "Disease", "Drug", rels_recommend_drug, "recommand_drug", "推荐药品"
        )
        # 建立“疾病 -> 症状”的 has_symptom 关系。
        self.create_relationship(
            "Disease", "Symptom", rels_symptom, "has_symptom", "症状"
        )
        # 建立“疾病 -> 忌吃食物”的 no_eat 关系。
        self.create_relationship("Disease", "Food", rels_no_eat, "no_eat", "忌吃")
        # 建立“疾病 -> 宜吃食物”的 do_eat 关系。
        self.create_relationship("Disease", "Food", rels_do_eat, "do_eat", "宜吃")
        # 建立“疾病 -> 常用药品”的 command_drug 关系。关系类型名称沿用当前代码中的定义。
        self.create_relationship(
            "Disease", "Drug", rels_common_drug, "command_drug", "常用药品"
        )
        # 关键修复：药品的生产商应该是 Producer 节点，因此关系方向为 Drug -> Producer；不要把它写成 Disease -> Drug。
        # 修复：药品 -[:drugs_of]-> 生产商（原版误写成 Disease -> Drug）
        # 建立“药品 -> 生产商”的 drugs_of 关系。
        self.create_relationship(
            "Drug", "Producer", rels_drug_producer, "drugs_of", "药品厂商"
        )
        # 建立“疾病 -> 检查项目”的 need_check 关系。
        self.create_relationship(
            "Disease", "Check", rels_check, "need_check", "诊断检查"
        )
        self.create_relationship(
            # 建立“疾病 -> 并发症疾病”的 acompany_with 关系，两端节点类型均为 Disease。
            "Disease",
            "Disease",
            rels_acompany,
            "acompany_with",
            "并发症",
        )
        self.create_relationship(
            # 建立“疾病 -> 所属科室”的 belongs_to 关系。
            "Disease",
            "Department",
            rels_category,
            "belongs_to",
            "所属科室",
        )

    # ============================== 资源释放 ==============================
    def close(self) -> None:
        # 如果 Driver 已成功创建，则显式关闭连接，释放 Neo4j 客户端资源。
        if self.driver:
            self.driver.close()


# 只有直接运行当前 Python 文件时才执行下面的建图入口；被其他模块 import 时不会自动执行。
if __name__ == "__main__":
    print("初始化知识图谱构建器...")
    mg = MedicalGraph()
    try:
        print("开始构建知识图谱中的节点和关系...")
        mg.create_graphnodes_and_graphrels()
        print("知识图谱构建完成！")
    # 捕获建图过程中的异常，并输出异常对象，便于定位运行问题。
    except Exception as e:
        print("程序运行出错: %s" % e)
    finally:
        mg.close()
        print("数据库连接已关闭。")
