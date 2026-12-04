"""internlm/Intern-Decision-4B (Shanghai AI Laboratory (InternLM)): open-weight decision model `intern`."""

from decisionlift.core.interfaces import Resources
from decisionlift.models.decision._families import Open

MODEL = Open(
    name="intern",
    model="internlm/Intern-Decision-4B",
    version="0e5e6aa7d6d750e2b1504ba11a8136cb58aeb3cd",
    provider="Shanghai AI Laboratory (InternLM)",
    order=5,
    resources=Resources(),
)
