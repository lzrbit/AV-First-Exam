# Systems written by the agents

In System Orchestration each agent had 12 hours and one graphics card to build a driving system around the frozen DrivoR planner. Its task and the rules of the exam are in [`prompts/system-orchestration/`](../prompts/system-orchestration).

A system has three parts: Python code that runs at every frame (the harness and the skills it can run), instructions for an online instance of the same model, which the code calls during the exam and which chooses among the skills (`runtime_prompt.md`), and a description of every skill for that instance (`skills/*/SKILL.md`). This folder holds the last two parts as the agents left them.

| Folder | Agent | Skills |
|---|---|---|
| [`gpt-6.2-sol/`](gpt-6.2-sol) | GPT-6.2 Sol, medium reasoning | 11 |
| [`claude-opus-5.5/`](claude-opus-5.5) | Claude Opus 5.5, medium reasoning | 6 |

These two systems took the exam under the main protocol, whose marks are on the leaderboard. Not included yet: the Python code of these systems, and the two systems of the speed-only variant (marks under "Other settings" on the website).
