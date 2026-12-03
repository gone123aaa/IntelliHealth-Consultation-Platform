"""策略层：与框架无关的执行策略与纯函数。

职责：
- 存放四模式（rag / graph / hybrid / agent）共用的纯逻辑：模式枚举、查询计划、异构融合、执行前验证。
- 只依赖 `domain/` 内的值对象与端口，不 import 任何第三方 SDK，也不 import application 层。

主要定义：
- mode：Mode 枚举与解析。
- plan / fusion / verification：在后续阶段逐步加入。
"""
