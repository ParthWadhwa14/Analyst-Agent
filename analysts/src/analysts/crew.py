"""
Agentic CrewAI assembly for the Autonomous Data Analyst.

The LLM agents drive the decisions — which target, which relationships to probe,
and crucially WHICH ML models and hyperparameter grids to train — while a suite
of tools performs the real computation (profiling, cleaning, EDA charts, sklearn
training, forecasting, PDF generation). No agent invents a number.

Web search (Serper) is attached only to the strategist and only used when domain
context is genuinely ambiguous — never to fabricate data values.
"""

import os
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from dotenv import load_dotenv

from analysts.tools.custom_tool import (
    ProfileDatasetTool, CleanDatasetTool, ExploreDataTool, AnalyzeTextTool,
    PrepareMLDataTool, TrainModelsTool, CompileReportTool, get_web_search_tool,
)
from analysts.fallback_llm import FallbackLLM

load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))


def groq_llm(temperature: float = 0.3) -> FallbackLLM:
    """Groq LLM with a per-model rate-limit fallback ladder (survives free-tier TPM)."""
    return FallbackLLM(api_key=os.getenv("GROQ_API_KEY"), temperature=temperature)


@CrewBase
class DataAnalystCrew:
    """Multi-agent crew: strategist → engineer → analyst → ML scientist → report writer."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    # ------------------------------- agents -------------------------------- #
    @agent
    def data_strategist(self) -> Agent:
        web = get_web_search_tool()
        return Agent(config=self.agents_config["data_strategist"], llm=groq_llm(0.3),
                     tools=[web] if web else [], allow_delegation=False, verbose=True)

    @agent
    def data_engineer(self) -> Agent:
        return Agent(config=self.agents_config["data_engineer"], llm=groq_llm(0.1),
                     tools=[ProfileDatasetTool(), CleanDatasetTool()],
                     allow_delegation=False, verbose=True)

    @agent
    def insight_analyst(self) -> Agent:
        return Agent(config=self.agents_config["insight_analyst"], llm=groq_llm(0.2),
                     tools=[ExploreDataTool(), AnalyzeTextTool()],
                     allow_delegation=False, verbose=True)

    @agent
    def ml_scientist(self) -> Agent:
        return Agent(config=self.agents_config["ml_scientist"], llm=groq_llm(0.2),
                     tools=[PrepareMLDataTool(), TrainModelsTool()],
                     allow_delegation=False, verbose=True)

    @agent
    def report_writer(self) -> Agent:
        return Agent(config=self.agents_config["report_writer"], llm=groq_llm(0.5),
                     tools=[CompileReportTool()], allow_delegation=False, verbose=True)

    # -------------------------------- tasks -------------------------------- #
    @task
    def engineer_data_task(self) -> Task:
        return Task(config=self.tasks_config["engineer_data_task"])

    @task
    def plan_analysis_task(self) -> Task:
        return Task(config=self.tasks_config["plan_analysis_task"])

    @task
    def explore_data_task(self) -> Task:
        return Task(config=self.tasks_config["explore_data_task"])

    @task
    def model_data_task(self) -> Task:
        return Task(config=self.tasks_config["model_data_task"])

    @task
    def report_task(self) -> Task:
        return Task(config=self.tasks_config["report_task"])

    # -------------------------------- crew --------------------------------- #
    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=[
                self.engineer_data_task(),
                self.plan_analysis_task(),
                self.explore_data_task(),
                self.model_data_task(),
                self.report_task(),
            ],
            process=Process.sequential,
            planning=False,
            verbose=True,
        )


Analysts = DataAnalystCrew
