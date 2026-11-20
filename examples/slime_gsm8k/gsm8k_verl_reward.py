"""GSM8K reward for slime, scored the way verl's stock GSM8K scorer does.

Port of volcengine/verl@6e7db963 verl/utils/reward_score/gsm8k.py (compute_score with its defaults:
method="strict", format_score=0.0, score=1.0): only the last 300 characters of the response are searched,
the answer is the last match of `#### <number>`, commas and `$` are removed, and the reward is 1.0 when it
equals the label string, else 0.0. Use with slime's `--custom-rm-path gsm8k_verl_reward.gsm8k_reward`
(the module directory must be on PYTHONPATH of the rollout processes); labels come from
make_verl_format.py (the text after "#### " in the GSM8K answer, commas removed).
"""
import re

_SOLUTION_CLIP_CHARS = 300


def extract_solution(solution_str: str) -> str | None:
    if len(solution_str) > _SOLUTION_CLIP_CHARS:
        solution_str = solution_str[-_SOLUTION_CLIP_CHARS:]
    solutions = re.findall("#### (\\-?[0-9\\.\\,]+)", solution_str)
    if len(solutions) == 0:
        return None
    return solutions[-1].replace(",", "").replace("$", "")


def compute_score(solution_str: str, ground_truth: str) -> float:
    answer = extract_solution(solution_str)
    if answer is None:
        return 0.0
    return 1.0 if answer == ground_truth else 0.0


async def gsm8k_reward(args, sample, **kwargs) -> float:
    return compute_score(sample.response, sample.label)
