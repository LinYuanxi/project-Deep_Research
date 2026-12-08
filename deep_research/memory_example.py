# 跨任务自进化实现示例（伪代码）
# 如果要加到项目里，大概需要这些改动

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

class ExperienceMemory:
    """长期经验记忆模块"""

    def __init__(self):
        self.vectorstore = Chroma(
            collection_name="research_experience",
            embedding_function=OpenAIEmbeddings()
        )

    def save_experience(self, task_type: str, mistake: str, solution: str, score: float):
        """任务结束后，保存失败经验"""
        experience = {
            "task_type": task_type,
            "mistake": mistake,
            "solution": solution,
            "score": score,
            "timestamp": datetime.now().isoformat()
        }
        self.vectorstore.add_texts(
            texts=[f"任务类型：{task_type}\n问题：{mistake}\n解决方案：{solution}"],
            metadatas=[experience]
        )

    def retrieve_lessons(self, research_brief: str, top_k: int = 3):
        """新任务开始前，检索相关经验"""
        results = self.vectorstore.similarity_search(research_brief, k=top_k)
        lessons = []
        for doc in results:
            lessons.append(f"- 历史教训：{doc.page_content}")
        return "\n".join(lessons)


# 在 supervisor.py 中的修改（约30行代码）

# 1. 初始化记忆模块
memory = ExperienceMemory()

# 2. 任务开始时，检索历史经验
async def supervisor(state: SupervisorState) -> Command:
    research_brief = state.get("research_brief", "")

    # 新增：检索相关经验
    lessons = memory.retrieve_lessons(research_brief)

    # 注入到 System Prompt
    system_message = MULTI_STEP_DENOISE_PROMPT.format(
        date=get_today_str(),
        max_concurrent_research_units=max_concurrent_researchers,
        max_researcher_iterations=max_researcher_iterations
    )
    if lessons:
        system_message += f"\n\n【历史经验】\n{lessons}"

    messages = [SystemMessage(content=system_message)] + supervisor_messages
    # ... 后续代码不变

# 3. 任务结束时，保存经验
async def supervisor_tools(state: SupervisorState):
    # ... 原有逻辑

    if research_complete:
        # 新增：如果任务完成，分析并保存经验
        final_score = state.get("quality_history", [])[-1].score if state.get("quality_history") else 0

        if final_score < 7.0:  # 如果最终质量不理想
            # 分析失败原因（这里简化了，实际可以用 LLM 分析）
            mistake = "报告质量未达标"
            solution = "建议增加权威来源搜索"
            memory.save_experience(
                task_type="深度研究",
                mistake=mistake,
                solution=solution,
                score=final_score
            )

        return Command(goto=END, update={"notes": final_notes})
