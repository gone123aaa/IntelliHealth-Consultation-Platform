/**
 * 控制台的参考问题与模式说明。
 *
 * 三个用途：
 * 1. **演示题单（默认视图）**：按当前模式给 4 个条目，每个条目带 `watch`（该看页面哪一块）
 *    与 `why`（为什么选它）；成对的那一条带 `follow_up`，要在同一条会话里连着点。
 *    实测耗时写在 `why` 里，来自 2026-12-06 的逐条探测。
 * 2. 按能力探索：常规关系 / 交集 / 比较 / 属性 / 多轮叠加 / 多轮翻页 / 模板兜底 /
 *    查空与叫法 / 边界 九组，走不通的排第二段（淡字、虚线），点了照样发送。
 * 3. 空态时解释当前模式在做什么，避免切了选项卡却不知道差别在哪。
 *
 * 能力标注（`graph` / `rag` / `path`）不是人写的：`scripts/probe_prompts.py` 用实体链接器、
 * 意图分类、资格门槛与真实召回逐条量出来，写回 `prompts.data.json`。改题后跑一次
 * `python scripts/probe_prompts.py --write`。
 *
 * 边界样例的措辞刻意不写「一定会失败」：平台有时给依据不足，有时直接拒答，
 * 两种都算正常，写死了反而会被现实打脸。
 */

import type { ChatMode } from './types'
import promptData from './prompts.data.json'

/** 界面上可选的四种模式；auto 只在服务端用于旧调用方。 */
export type ConsoleMode = Exclude<ChatMode, 'auto'>

/** 一条参考问题，以及它在各条检索路上的能力（标注由脚本体检得出，不手写）。 */
export interface PromptItem {
  text: string
  /** 图谱能不能走通：实体链接 + 意图命中图谱关系 + 资格门槛放行。 */
  graph: 'ok' | 'blocked'
  /** 文献语料里是不是完全没有这个话题（BM25 零命中才标）。 */
  rag?: 'missing'
  /** 实际走的那条路：模板召回 / 生成式查询 / 翻页 / 没走图谱。 */
  path?: 'template' | 'nl2cypher' | 'page' | 'none'
  /** 成对出现的追问：单独看没有实体，必须接着上一句问，别按「走不通」灰掉。 */
  paired?: boolean
  /** 走不通时给用户的一句话原因。 */
  why?: string
}

export interface PromptGroup {
  id: string
  title: string
  /** 该组的补充说明，只对有歧义的组提供。 */
  hint?: string
  items: PromptItem[]
}

/**
 * 参考问题的内容与标注都放在 `prompts.data.json`。
 *
 * 分开的理由：`graph` / `rag` 两个字段是 `scripts/probe_prompts.py` 体检出来的，
 * 不是人判断的；问题改一条就要重跑脚本，标注才不会和真实能力脱节。
 */
export const PROMPT_GROUPS: PromptGroup[] = (promptData.groups as PromptGroup[]).map((group) => ({
  ...group,
  hint: group.hint || undefined,
}))

/** 当前模式下这条问题走不走得通；走不通的会排在第二段。 */
export function fitsMode(item: PromptItem, mode: ConsoleMode): boolean {
  // 成对追问单独量出来必然是 blocked（没有上文就没有实体），按上一句问是能答的
  if (item.paired) return true
  if (mode === 'graph') return item.graph === 'ok'
  // 文献、双路、工具三路都会检索文献：只有「语料里根本没有」才算不行
  return item.rag !== 'missing'
}

/** 一条演示题：题面 + 该看页面哪一块 + 为什么选它；配对题多一个追问句。 */
export interface DemoItem {
  text: string
  /** 该看页面哪一块（演示时照着念的一句话）。 */
  watch: string
  /** 为什么选它，含实测耗时。 */
  why?: string
  /** 配对追问：单独看没有实体，必须接着上一句问。 */
  follow_up?: string
  /** 备选题：不在 4 条主线上，单独一行展示。 */
  bonus?: boolean
  graph?: 'ok' | 'blocked'
  rag?: 'missing'
  path?: 'template' | 'nl2cypher' | 'page' | 'none'
}

const demoData = promptData as typeof promptData & {
  demo?: Record<ConsoleMode, DemoItem[]>
}

/**
 * 演示题单：按模式取，来源与能力标注都在 `prompts.data.json` 的 `demo` 段。
 *
 * 默认视图用它，因为「每个模式能演示什么」比「按能力分组」更贴近现场：
 * 讲解的人只需要知道点哪几枚、每枚看哪一块。
 */
export const DEMO_PROMPTS: Record<ConsoleMode, DemoItem[]> = {
  rag: demoData.demo?.rag ?? [],
  graph: demoData.demo?.graph ?? [],
  hybrid: demoData.demo?.hybrid ?? [],
  agent: demoData.demo?.agent ?? [],
}

export interface ModeGuide {
  /** 一句话定位。 */
  title: string
  /** 它到底在做什么。 */
  lead: string
  /** 适合问什么。 */
  when: string
  /** 期望耗时，按实测中位数量级给，不精确承诺。 */
  cost: string
}

export const MODE_GUIDES: Record<ConsoleMode, ModeGuide> = {
  rag: {
    title: '只查文献，答案带页码',
    lead: '把问题交给文献切片，取出最相关的几段，再组织成一段话并标上出处。',
    when: '适合问「指南怎么说」「有什么依据」「机制是什么」——需要能翻回原文核对的问题。',
    cost: '通常 1–3 秒；首次会加载本地向量模型，可能二十秒。',
  },
  graph: {
    title: '只查图谱，给结构化事实',
    lead: '把问题拆成实体和关系，在知识图谱里走一遍，把命中的连线整理成事实清单。',
    when: '适合问「某病有哪些症状」「某药治什么」「两者有什么关系」——答案本身就是一串关系的问题。',
    cost: '通常 1 秒以内，图谱查询本身很快，慢在最后的汇总。',
  },
  hybrid: {
    title: '图谱给事实，文献给解释',
    lead: '两路各查一遍再融合：图谱负责「是什么」，文献负责「为什么」。任一路挂了，另一路还能顶上。',
    when: '适合大部分真实提问——你不确定该走哪一路的时候，选这个。',
    cost: '通常 3–5 秒，是四种里第二慢的，也是最不容易答不出的。',
  },
  agent: {
    title: '自己选工具，逐条查证',
    lead: '模型先查图谱确认实体，需要细节时再检索文献；每一步调用了什么工具、花了多久，都会列在答案下面。',
    when: '适合一句话里有两三件事、需要串起来查的问题：两种药的区别、药品的厂家、两个病的用药重叠。',
    cost: '通常 5–8 秒，是四种里最慢的；模型偶尔会退回固定编排，那种情况下列表里没有工具记录。',
  },
}
