import os
import re
from typing import TypedDict

import streamlit as st
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

from langgraph.graph import StateGraph, END


# 1. Configuration
load_dotenv()

st.set_page_config(
    page_title="Supervisor Multi-AI Agent",
    page_icon="🤖",
    layout="wide"
)

MODEL_NAME = os.getenv("GEMMA_MODEL", "gemini-3.5-flash-lite")
MAX_RESEARCH_ROUNDS = 2
MAX_SEARCH_RESULTS = 5


def get_secret(key):
    """Read credentials from environment variables or Streamlit secrets."""
    value = os.getenv(key)

    if value:
        return value

    try:
        return st.secrets.get(key)
    except Exception:
        return None


google_api_key = get_secret("GOOGLE_API_KEY")
tavily_api_key = get_secret("TAVILY_API_KEY")



# 2. Streamlit Interface

st.title("Supervisor Multi-AI Agent System")

st.caption(
    "An AI-powered multi-agent workflow using LangChain, "
    "LangGraph, Gemini and Tavily."
)

st.markdown(
    "Enter a topic or business problem. The Supervisor coordinates "
    "specialized AI agents to research, analyze and generate a report."
)

with st.sidebar:
    st.header("⚙️ Configuration")

    st.write(f"**LLM:** {MODEL_NAME}")
    st.write("**Framework:** LangGraph")
    st.write("**Research:** Tavily")
    st.write(f"**Maximum research rounds:** {MAX_RESEARCH_ROUNDS}")

    st.divider()

    st.caption("Researcher → Analyst → Writer")

if not google_api_key or not tavily_api_key:
    st.error(
        "Missing API credentials. Add GROQ_API_KEY and "
        "TAVILY_API_KEY to your local .env file."
    )
    st.stop()



# 3. Initialize LLM and Tools

llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0.2,
    api_key=google_api_key
)

search_tool = TavilySearch(
    max_results=MAX_SEARCH_RESULTS,
    api_key=tavily_api_key
)



# 4. Define Shared Agent State

class AgentState(TypedDict):
    current_task: str
    research_data: str
    analysis: str
    final_report: str
    sources: list
    research_rounds: int
    needs_more_research: bool
    next_agent: str
    error: str



# 5. SUPERVISOR AGENT

def supervisor_agent(state: AgentState):

    if state["error"]:
        return {"next_agent": "end"}

    if not state["research_data"]:
        allowed = ["researcher"]

    elif not state["analysis"]:
        allowed = ["analyst"]

    elif (
        state["needs_more_research"]
        and state["research_rounds"] < MAX_RESEARCH_ROUNDS
    ):
        allowed = ["researcher", "writer"]

    elif not state["final_report"]:
        allowed = ["writer"]

    else:
        allowed = ["end"]

    prompt = f"""
    You are the Supervisor managing a multi-agent AI workflow.

    Current task: {state['current_task']}

    Research completed: {bool(state['research_data'])}
    Analysis completed: {bool(state['analysis'])}
    Report completed: {bool(state['final_report'])}
    Research rounds: {state['research_rounds']}
    More research needed: {state['needs_more_research']}

    Available agents: {allowed}

    Choose exactly ONE next agent from the available list.

    Return only its name:
    researcher, analyst, writer, or end.
    """

    try:
        response = llm.invoke(prompt)
        decision = response.content.strip().lower()

        match = re.search(r"\b(researcher|analyst|writer|end)\b", decision)

        if match and match.group(1) in allowed:
            next_agent = match.group(1)
        else:
            next_agent = allowed[0]

    except Exception:
        next_agent = allowed[0]

    return {"next_agent": next_agent}




# 6. RESEARCHER AGENT

def researcher_agent(state: AgentState):

    try:
        task = state["current_task"]
        
        if state["research_rounds"] == 0:
            query = task
            
        else:
            query = f"Additional evidence and recent developments about {task}"

        search_results = search_tool.invoke({"query": query})
        print("TAVILY QUERY:", query)
        print("TAVILY RESPONSE:", search_results)

        if isinstance(search_results, dict):
            results = search_results.get("results", [])
        else:
            results = search_results

        if not isinstance(results, list):
            results = []

        if not results:
            raise ValueError("Tavily returned no search results.")

        formatted_results = []
        new_sources = []

        for item in results:
            if not isinstance(item, dict):
                continue

            title = item.get("title", "Untitled")
            url = item.get("url", "")
            content = item.get("content", "")

            formatted_results.append(
                f"Title: {title}\nURL: {url}\nContent: {content}"
            )

            if url:
                new_sources.append({
                    "title": title,
                    "url": url
                })

        if not formatted_results:
            raise ValueError("No usable research results were returned.")

        
        prompt = f"""
        You are an expert research analyst.

        Research topic:
        {task}

        Web search results:
        {" ".join(formatted_results)}

        Previous research:
        {state['research_data']}

        Your task is to produce a properly structured research report.

        STRICT FORMATTING REQUIREMENTS:

        - Use Markdown formatting throughout your response.
        - Put every main section on a separate line using ### headings.
        - Put subsections on separate lines using #### headings.
        - Use bullet points (-) for individual facts and explanations.
        - Use bold text for important terms and key findings.
        - Leave a blank line between headings, paragraphs, and bullet points.
        - Never combine multiple sections into one paragraph.
        - Do not write the entire response as continuous prose.

        Cover these sections:

        ### 1. Important Facts
        ### 2. Key Information
        ### 3. Relevant Examples
        ### 4. Recent Developments
        ### 5. Supporting Evidence
        ### 6. Uncertainty or Missing Information

        Use only information supported by the search results.
        Clearly identify uncertainty or missing information.
        Do not invent facts or sources.

        Return only the formatted Markdown research findings.
        """

        
        response = llm.invoke(prompt)

        research_data = response.content

        if isinstance(research_data, list):
            research_data = "\n".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in research_data
            )

        research_data = str(research_data)


        if state["research_data"]:
            research_data = (
                state["research_data"]
                + "\n\n---\n\n"
                + "## Additional Research\n\n"
                + research_data
            )
            
        return {
            "research_data": research_data,
            "sources": state["sources"] + new_sources,
            "research_rounds": state["research_rounds"] + 1,
            "analysis": "",
            "needs_more_research": False,
            "next_agent": "supervisor"
        }

    except Exception as e:
        return {
            "error": f"Researcher Agent failed: {str(e)}",
            "next_agent": "end"
        }



# 7. ANALYST AGENT

def analyst_agent(state: AgentState):

    try:
        prompt = f"""
        You are a professional business and data analyst.

        Task:
        {state['current_task']}

        Research findings:
        {state['research_data']}

        Analyze the research and provide:

        1. Key insights
        2. Opportunities
        3. Risks and challenges
        4. Business implications
        5. Actionable recommendations

        At the END of your response, include exactly one line:

        NEEDS_MORE_RESEARCH: YES

        or

        NEEDS_MORE_RESEARCH: NO

        Choose YES only when important evidence is missing or further
        research would materially improve the analysis.
        """

        response = llm.invoke(prompt)

        analysis = response.content

        # Ensure analysis is a string
        if isinstance(analysis, list):
            analysis = "\n".join(
                str(item.get("text", ""))
                if isinstance(item, dict)
                else str(item)
                for item in analysis
            )

        analysis = str(analysis)

        # Extract research decision
        match = re.search(
            r"NEEDS_MORE_RESEARCH:\s*(YES|NO)",
            analysis,
            re.IGNORECASE
        )

        needs_more = (
            match.group(1).upper() == "YES"
            if match
            else False
        )

        needs_more = (
            match.group(1).upper() == "YES"
            if match
            else False
        )

        return {
            "analysis": analysis,
            "needs_more_research": needs_more,
            "next_agent": "supervisor"
        }

    except Exception as e:
        return {
            "error": f"Analyst Agent failed: {str(e)}",
            "next_agent": "end"
        }



# 8. WRITER AGENT

def writer_agent(state: AgentState):

    try:
        prompt = f"""
        You are a professional report writer.

        Create a comprehensive, well-structured report on:
        {state['current_task']}

        Research:
        {state['research_data']}

        Analysis:
        {state['analysis']}

        Structure the report using:

        1. Executive Summary
        2. Introduction
        3. Key Research Findings
        4. Detailed Analysis
        5. Opportunities and Risks
        6. Recommendations
        7. Conclusion

        Requirements:
        - Use professional and clear language.
        - Avoid unnecessary repetition.
        - Use Markdown headings and bullet points.
        - Distinguish facts from analytical opinions.
        - Do not introduce unsupported information.
        """

        response = llm.invoke(prompt)

        content = response.content

        # Extract text from Gemini content blocks
        if isinstance(content, list):
            content = "\n".join(
                item.get("text", "")
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        final_report = str(content)

        return {
            "final_report": final_report,
            "next_agent": "end"
        }

    except Exception as e:
        return {
            "error": f"Writer Agent failed: {str(e)}",
            "next_agent": "end"
        }



# 9. ROUTER
def router(state: AgentState):
    return state["next_agent"]


# 10. Build Langgraph Workflow

workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_agent)
workflow.add_node("researcher", researcher_agent)
workflow.add_node("analyst", analyst_agent)
workflow.add_node("writer", writer_agent)

workflow.set_entry_point("supervisor")

workflow.add_conditional_edges(
    "supervisor",
    router,
    {
        "researcher": "researcher",
        "analyst": "analyst",
        "writer": "writer",
        "end": END
    }
)

workflow.add_edge("researcher", "supervisor")
workflow.add_edge("analyst", "supervisor")
workflow.add_edge("writer", END)

graph = workflow.compile()



# 11. Execute Workflow

def run_workflow(task):

    initial_state = {
        "current_task": task,
        "research_data": "",
        "analysis": "",
        "final_report": "",
        "sources": [],
        "research_rounds": 0,
        "needs_more_research": False,
        "next_agent": "supervisor",
        "error": ""
    }

    latest_state = initial_state.copy()

    agent_labels = {
        "supervisor": "🧠 Supervisor is assigning tasks...",
        "researcher": "🔍 Researcher is searching the web...",
        "analyst": "📊 Analyst is generating insights...",
        "writer": "📝 Writer is preparing the final report..."
    }

    status = st.status(
        "Initializing multi-agent workflow...",
        expanded=True
    )

    try:
        for update in graph.stream(
            initial_state,
            config={"recursion_limit": 20},
            stream_mode="updates"
        ):

            for agent, output in update.items():

                latest_state.update(output)

                status.write(agent_labels.get(agent, agent))

                if latest_state["error"]:
                    raise RuntimeError(latest_state["error"])

        status.update(
            label="Workflow completed successfully!",
            state="complete"
        )

        return latest_state

    except Exception as e:

        status.update(
            label="Workflow failed.",
            state="error"
        )

        latest_state["error"] = str(e)

        return latest_state



# 12. User Input and Results

with st.form("task_form"):

    user_task = st.text_area(
        "Enter your research topic or task",
        placeholder="Example: Analyze the opportunities and risks "
                    "of Generative AI in the healthcare industry.",
        height=120
    )

    submit = st.form_submit_button(
        "🚀 Start Multi-Agent Workflow",
        use_container_width=True
    )


if submit:

    if not user_task.strip():
        st.warning("Please enter a topic or task.")

    else:

        st.divider()
        st.subheader("Agent Execution")

        result = run_workflow(user_task.strip())

        if result["error"]:

            st.error(result["error"])

        elif result["final_report"]:

            st.success("Your report has been generated!")

            st.subheader("📄 Final Research Report")

            st.markdown(result["final_report"])

            report = result["final_report"]

            st.download_button(
                "⬇️ Download Markdown Report",
                data=report,
                file_name="research_report.md",
                mime="text/markdown"
            )

            st.download_button(
                "⬇️ Download TXT Report",
                data=report,
                file_name="research_report.txt",
                mime="text/plain"
            )

            with st.expander("🔍 View Research Findings"):

                st.markdown(result["research_data"])

            with st.expander("📊 View Analysis"):

                st.markdown(result["analysis"])

            with st.expander("🌐 Research Sources"):

                seen_urls = set()

                for source in result["sources"]:

                    if source["url"] not in seen_urls:

                        st.markdown(
                            f"- [{source['title']}]({source['url']})"
                        )

                        seen_urls.add(source["url"])

            st.caption(
                f"Research rounds completed: "
                f"{result['research_rounds']}"
            )

        else:

            st.warning("The workflow ended without generating a report.")