# Supervisor Multi-AI Agent System

A Supervisor-based Multi-AI Agent System built using **LangChain, LangGraph, Google Gemini, and Tavily**.

The application coordinates specialized AI agents to perform web research, analyze findings, identify insights and generate structured reports.

## Live Demo

[Try Supervisor Multi AI Agents App](https://supervisor-multi-ai-agent-cs7sgcuyjofzwbanzeumzv.streamlit.app/)

## Features

- **Supervisor Agent:** Coordinates the workflow and dynamically decides which agent should execute next.
- **Researcher Agent:** Collects relevant information and supporting sources using Tavily Search.
- **Analyst Agent:** Analyzes research findings, identifies opportunities, risks and actionable recommendations.
- **Writer Agent:** Combines research and analysis to generate structured professional reports.
- **Iterative Research:** Allows additional research when the Analyst identifies missing information, with a maximum of two research rounds.
- **Agent Orchestration:** Uses LangGraph for shared state management, conditional routing and workflow execution.
- **Report Download:** Allows users to download generated reports in Markdown and TXT formats.
- **Streamlit UI:** Simple interface with agent execution status, research findings, analysis and source links.

## Tech Stack

- Python
- Streamlit
- LangChain
- LangGraph
- Google Gemini API
- Tavily Search API

## Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/bupendra-d/supervisor-multi-ai-agent.git
cd supervisor-multi-ai-agent
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure environment variables**

Create a `.env` file in the project root using `.env.example` as a reference:

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key
GEMMA_MODEL=your_gemini_model
```

Both Google Gemini and Tavily API keys are required.

**5. Run the application**

```bash
streamlit run app.py
```

## Limitations & Notes

- **LLM Dependency:** The application uses Google Gemini for supervisor decisions, research processing, analysis and report generation.
- **API Usage:** Requests are subject to Google Gemini API quotas, rate limits and usage restrictions.
- **Web Search:** Researcher Agent uses Tavily Search to retrieve external information. Search availability depends on the Tavily API.
- **Research Rounds:** Additional research is limited to a maximum of two rounds to control execution time and API usage.
- **Response Time:** Since multiple agents execute sequentially and perform LLM calls and web searches, generating reports may take some time.
- **Research Accuracy:** Generated reports depend on retrieved web information and LLM outputs. Results should be verified when accuracy is important.

## API Keys

- [Google AI Studio API](https://aistudio.google.com/apikey)
- [Tavily API](https://app.tavily.com/)

## Future Improvements

This project is a work in progress. Planned improvements include:

- Persistent conversational memory.
- Additional specialized AI agents.
- Improved source citations within generated reports.
- Agent performance evaluation.
- Enhanced workflow monitoring and visualization.
- Additional tools and agent capabilities.

---
