import os
import asyncio
import arxiv
import re
import json
import logging
from langgraph.types import Send
from datetime import date

from agent.tools_and_schemas import SearchQueryList, Reflection
from dotenv import load_dotenv
from langchain_core.messages import AIMessage
from langgraph.types import Send
from langgraph.graph import StateGraph
from langgraph.graph import START, END
from langchain_core.runnables import RunnableConfig

from agent.state import (
    OverallState,
    QueryGenerationState,
    ReflectionState,
    WebSearchState,
)
from agent.configuration import Configuration
from agent.prompts import (
    get_current_date,
    query_writer_instructions,
    web_searcher_instructions,
    reflection_instructions,
    answer_instructions,
)
from langchain_deepseek import ChatDeepSeek

load_dotenv(override=True)

if os.getenv("DEEPSEEK_API_KEY") is None:
    raise ValueError("DEEPSEEK_API_KEY is not set")


async def process_input_paper(state: OverallState, config: RunnableConfig) -> OverallState:
    """根据输入的论文标题搜索arXiv获取发表时间"""
    if not state["messages"]:
        print("没有输出信息")
        return state

    # 获取最后一条用户消息
    last_message = state["messages"][-1]
    content = last_message.content
    parts = content.split('。', 1)  # 只分割第一个句号
    input_title = parts[0].strip()

    if not input_title:
        print("没有输出标题")
        return state

    client = arxiv.Client()
    search = arxiv.Search(
        query=f"ti:\"{input_title}\"",
        max_results=1,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )

    search_result = await asyncio.to_thread(lambda: list(client.results(search)))

    if search_result:
        paper = search_result[0]
        iso_date=paper.published.isoformat()
        formatted_date = iso_date[:10]
        state["publish_date"] = formatted_date
        # if state["publish_date"] is None:
        #     print("一开始就没有")
        #     return state
        return {
            **state,
            "publish_date": formatted_date}
    else:
        print("没有输出日期")
    return {"publish_date": ""}

async def get_research_topic(state: OverallState, config: RunnableConfig) -> OverallState:
    """
    使用DeepSeek大模型API分析论文标题和摘要，生成利于撰写Related Work的主题内容（异步版本）
    """

    configurable = Configuration.from_runnable_config(config)

    # 获取最后一条用户消息（论文标题和摘要）
    user_input = state["messages"]

    published_date = state["publish_date"]

    prompt = f"""You are a professional academic researcher tasked with writing the Related Work section in English for an academic paper.
        Please analyze the following paper's title and abstract and generate thematic content beneficial for writing the Related Work section. 
        Paper Information:
        {user_input}
        Please generate a professional and comprehensive thematic analysis for the Related Work section and keep your answer within 100 words., which will serve as the foundation for writing this part of the paper."""

    llm = ChatDeepSeek(
        model=configurable.query_generator_model,
        temperature=0.36,
        max_retries=2,  # 重试次数最大限制
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )

    result = await llm.ainvoke(prompt)

    return {
        **state,
        "publish_date":published_date,
        "research_topic": result.content}

# Nodes
async def generate_query(state: OverallState, config: RunnableConfig) -> QueryGenerationState:
    """LangGraph node that generates search queries based on the User's question.

    Utilize DeepSeek to perform large-model reasoning on the user-supplied paper title and abstract, thereby generating targeted search queries for literature discovery.

    Args:
        state: Current graph state containing the User's question
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated queries
    """
    configurable = Configuration.from_runnable_config(config)

    # check for custom initial search query count
    if state.get("initial_search_query_count") is None:
        state["initial_search_query_count"] = configurable.number_of_initial_queries

    # init DeepSeek
    llm = ChatDeepSeek(
        model=configurable.query_generator_model,
        temperature=0.6,
        max_retries=2,  #重试次数最大限制
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )

    structured_llm = llm.with_structured_output(SearchQueryList)

    # 获取输入论文的发表日期


    if state["publish_date"] is None:
        print("没有输出输出日期")
        return state

    published_date = state["publish_date"]

    # Format the prompt
    topic = state["research_topic"]

    formatted_prompt = query_writer_instructions.format(
        current_date=published_date,
        research_topic=topic,
        number_queries=state["initial_search_query_count"],
    )
    # Generate the search queries
    result = await structured_llm.ainvoke(formatted_prompt)
    return {
        **state,
        "search_query": result.query}

def continue_to_web_research(state: QueryGenerationState):
    """LangGraph node that sends the search queries to the web research node.

    This is used to spawn n number of web research nodes, one for each search query.
    """
    return [
        Send("web_research", {"search_query": search_query, "id": int(idx)})
        for idx, search_query in enumerate(state["search_query"])
    ]


async def web_research(state: WebSearchState, config: RunnableConfig) -> OverallState:
    """LangGraph node that performs academic literature research using arXiv API.

    Executes an academic literature search using arXiv API and collects scholarly paper information.

    Args:
        state: Current graph state containing the search query
        config: Configuration for the runnable

    Returns:
        Dictionary with state update, including sources_gathered and research_results
    """
    configurable = Configuration.from_runnable_config(config)

    # 执行 arXiv 学术文献搜索
    client = arxiv.Client()
    search = arxiv.Search(
        query=state["search_query"],
        max_results=15,  # 获取最多15篇论文
        sort_by=arxiv.SortCriterion.Relevance
    )
    # 异步执行搜索
    search_results = await asyncio.to_thread(lambda: list(client.results(search)))

    # 提取文献信息
    search_content = ""
    sources_gathered = []

    # 获取输入论文的发表日期
    published_date = state["published_date"]
    base_day = date.fromisoformat(published_date)

    for i, result in enumerate(search_results):
        # 提取论文信息
        title = result.title
        if title == state["messages"]["title"]:
            continue
        paper_submitted_day = result.published.date() # datetime -> dat
        # 3. 排除「比基准日期更新」的论文
        if paper_submitted_day > base_day:  # 更晚 -> 跳过
            continue
        authors = ", ".join(author.name for author in result.authors)
        published = paper_submitted_day.strftime("%Y-%m-%d")
        summary = result.summary
        pdf_url = result.pdf_url
        arxiv_id = result.get_short_id()

        # 构建文献内容摘要
        paper_info = (
            f"Paper {i + 1}: {title}\n"
            f"Authors: {authors}\n"
            f"Published: {published}\n"
            f"Abstract: {summary[:1000]}...\n"   #限制摘要的长度
            f"arXiv ID: {arxiv_id}\n"
            f"PDF URL: {pdf_url}\n\n"
        )

        search_content += paper_info

        # 收集文献信息
        sources_gathered.append({
            "title": title,
            "authors": authors,
            "published": published,
            #"summary": summary,
            "pdf_url": pdf_url,
            "arxiv_id": arxiv_id,
            "citation": f"{authors}. {title}. arXiv preprint arXiv:{arxiv_id} ({published[:4]})"
        })

    # Format prompt for DeepSeek to analyze the search results
    formatted_prompt = web_searcher_instructions.format(
        current_date=state["publish_date"],
        research_topic=state["search_query"],
    )

    # Add search results to the prompt
    analysis_prompt = f"{formatted_prompt}\n\nSearch Results:\n{search_content}"

    # Use DeepSeek to analyze and summarize the search results
    llm = ChatDeepSeek(
        model=configurable.query_generator_model,
        temperature=0,
        max_retries=2,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )

    response = await llm.ainvoke(analysis_prompt)

    return {
        "sources_gathered": sources_gathered,
        "search_query": state["search_query"],
        "web_research_result": [response.content],
    }


async def reflection(state: OverallState, config: RunnableConfig) -> ReflectionState:
    """LangGraph node that identifies knowledge gaps and generates potential follow-up queries.

    Analyzes the current summary to identify areas for further research and generates
    potential follow-up queries. Uses structured output to extract
    the follow-up query in JSON format.

    Args:
        state: Current graph state containing the running summary and research topic
        config: Configuration for the runnable, including LLM provider settings

    Returns:
        Dictionary with state update, including search_query key containing the generated follow-up query
    """
    configurable = Configuration.from_runnable_config(config)
    # Increment the research loop count and get the reasoning model
    state["research_loop_count"] = state.get("research_loop_count", 0) + 1
    reasoning_model = state.get("reasoning_model", configurable.reflection_model)

    # Format the prompt
    published_date = state["published_date"]
    topic = state["research_topic"]

    formatted_prompt = reflection_instructions.format(
        current_date=published_date,
        research_topic=topic,
        summaries="\n\n---\n\n".join(state["web_research_result"]),
    )
    # init Reasoning Model
    llm = ChatDeepSeek(
        model=reasoning_model,
        temperature=0.6,
        max_retries=2,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )
    result = await llm.with_structured_output(Reflection).ainvoke(formatted_prompt)

    return {
        "is_sufficient": result.is_sufficient,
        "knowledge_gap": result.knowledge_gap,
        "follow_up_queries": result.follow_up_queries,
        "research_loop_count": state["research_loop_count"],
        "number_of_ran_queries": len(state["search_query"]),
    }


def evaluate_research(state: ReflectionState,config: RunnableConfig,) -> OverallState:
    """LangGraph routing function that determines the next step in the research flow.

    Controls the research loop by deciding whether to continue gathering information
    or to finalize the summary based on the configured maximum number of research loops.

    Args:
        state: Current graph state containing the research loop count
        config: Configuration for the runnable, including max_research_loops setting

    Returns:
        String literal indicating the next node to visit ("web_research" or "finalize_summary")
    """
    configurable = Configuration.from_runnable_config(config)
    max_research_loops = (
        state.get("max_research_loops")
        if state.get("max_research_loops") is not None
        else configurable.max_research_loops
    )
    if state["is_sufficient"] or state["research_loop_count"] >= max_research_loops:
        return "finalize_answer"
    else:
        return [
            Send(
                "web_research",
                {
                    "search_query": follow_up_query,
                    "id": state["number_of_ran_queries"] + int(idx),
                },
            )
            for idx, follow_up_query in enumerate(state["follow_up_queries"])
        ]


async def finalize_answer(state: OverallState, config: RunnableConfig):
    """LangGraph节点：整理研究总结并生成最终报告"""
    configurable = Configuration.from_runnable_config(config)
    reasoning_model = state.get("reasoning_model") or configurable.answer_model

    current_date = get_current_date()
    topic = state["research_topic"]

    formatted_prompt = answer_instructions.format(
        current_date=current_date,
        research_topic=topic,
        summaries="\n---\n\n".join(state["web_research_result"]),
    )

    # 4. 生成最终内容
    llm = ChatDeepSeek(
        model=reasoning_model,
        temperature=0,
        max_retries=2,
        api_key=os.getenv("DEEPSEEK_API_KEY"),
    )

    result = await llm.ainvoke(formatted_prompt)
    final_content = result.content.strip()

    return {
        "messages": [AIMessage(content=final_content)],
        #"sources_gathered": all_sources,
    }


# 创建图
builder = StateGraph(OverallState, config_schema=Configuration)

# 添加所有节点
builder.add_node("process_input_paper", process_input_paper)
builder.add_node("get_research_topic", get_research_topic)  # 新增节点
builder.add_node("generate_query", generate_query)
builder.add_node("web_research", web_research)
builder.add_node("reflection", reflection)
builder.add_node("finalize_answer", finalize_answer)

# 更新连接关系
builder.add_edge(START, "process_input_paper")
builder.add_edge("process_input_paper", "get_research_topic")  # 新增连接
builder.add_edge("get_research_topic", "generate_query")       # 替代原有连接

builder.add_conditional_edges(
    "generate_query", continue_to_web_research, ["web_research"]
)
builder.add_edge("web_research", "reflection")
builder.add_conditional_edges(
    "reflection", evaluate_research, ["web_research", "finalize_answer"]
)
builder.add_edge("finalize_answer", END)

# 编译图
graph = builder.compile(name="enhanced-pro-search-agent")
