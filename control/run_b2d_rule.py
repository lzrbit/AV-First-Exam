"""run_exam_b2d.py unchanged, with b2d_rule_agent.py in place of DrivoR's agent file. Same arguments."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(os.environ["H2_REPO"]) / "h2" / "sparse_b2d"))
import run_exam_b2d as R  # noqa: E402


class RuleServer(R.ExistingServer):
    def __init__(self, args, stats):
        args.agent = str(Path(__file__).resolve().with_name("b2d_rule_agent.py"))
        args.carla_timeout_s = 600.0  # not 90 s: on a busy server the largest map takes longer to load; driving is not affected
        super().__init__(args, stats)


R.ExistingServer = RuleServer
R.main()
