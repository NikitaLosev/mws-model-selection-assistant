from __future__ import annotations

from dataclasses import dataclass

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

from src.agent.tools import MwsDocsToolbox
from src.agent.workflow import build_workflow
from src.config import AppConfig


APP_NAME = "mws-model-selection-assistant"


@dataclass
class AgentBundle:
    app_name: str
    runner: Runner
    session_service: InMemorySessionService
    toolbox: MwsDocsToolbox


def build_agent_bundle(config: AppConfig) -> AgentBundle:
    toolbox = MwsDocsToolbox.build_default(config)
    workflow = build_workflow(config, toolbox)
    session_service = InMemorySessionService()
    runner = Runner(
        app_name=APP_NAME,
        agent=workflow,
        session_service=session_service,
    )
    return AgentBundle(
        app_name=APP_NAME,
        runner=runner,
        session_service=session_service,
        toolbox=toolbox,
    )
