AGENT_GENERATOR_REGISTRY = {
    "skyrl_agent.agents.oh_codeact.OHCodeActAgent": "skyrl_agent.agents.base.AgentRunner",
    "skyrl_agent.agents.pecan.PecanReActAgent": "skyrl_agent.agents.base.AgentRunner",
    "skyrl_agent.agents.memory_act.MemoryReActAgent": "skyrl_agent.agents.base.AgentRunner",
    "skyrl_agent.agents.react.ReActAgent": "skyrl_agent.agents.base.AgentRunner",
}

AGENT_TRAJECTORY_REGISTRY = {
    "skyrl_agent.agents.oh_codeact.OHCodeActAgent": "skyrl_agent.agents.oh_codeact.CodeActTrajectory",
    "skyrl_agent.agents.pecan.PecanReActAgent": "skyrl_agent.agents.pecan.PecanReActTrajectory",
    "skyrl_agent.agents.memory_act.MemoryReActAgent": "skyrl_agent.agents.memory_act.MemoryReActTrajectory",
    "skyrl_agent.agents.react.ReActAgent": "skyrl_agent.agents.react.ReActTrajectory",
}
