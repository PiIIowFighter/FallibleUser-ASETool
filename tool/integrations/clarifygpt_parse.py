# -*- coding: utf-8 -*-
"""
Clarification parsing/refinement helpers derived from ClarifyGPT
``external_repos/ClarifyGPT/src/clarify/utils.py`` (parse_cq_mbpp,
parse_clarification_mbpp, refine_prompt_clarify).
"""

from __future__ import annotations


def parse_cq_mbpp(generated_cq: str) -> str:
    assert "### Clarifying Question" in generated_cq
    generated_cq_list = generated_cq.split("\n")
    iidx = 0
    for idx in range(len(generated_cq_list)):
        iidx += 1
        if "### Clarifying Question" in generated_cq_list[idx]:
            break
    cq = "\n".join(generated_cq_list[iidx:])
    return cq


def parse_clarification_mbpp(generated_ask: str, generated_ans: str) -> str:
    generated_ans_list = generated_ans.split("\n")
    assert "### Answer" in generated_ans_list[0]
    generated_ans = "\n".join(generated_ans_list[1:])

    generated_cq = parse_cq_mbpp(generated_ask)
    clarify_string = "Clarification:\n"
    q_lines = generated_cq.strip().split("\n")
    a_lines = generated_ans.strip().split("\n")
    if len(q_lines) != len(a_lines):
        clarify_string += generated_ans.replace("\n\n", "\n")
    else:
        for idx, (q_line, a_line) in enumerate(zip(q_lines, a_lines)):
            clarify_string += f"{q_line}\n{a_line.replace(f'{idx + 1}. ', '- ')}\n"

    return clarify_string.strip()


def refine_prompt_clarify(ori_prompt: str, clarification: str) -> str:
    ori_prompt = ori_prompt.strip()
    assert ori_prompt[-7:] == "    '''"

    clarify_list = clarification.split("\n")
    clarification_blk = "    " + "\n    ".join(clarify_list) + "\n"
    refined_prompt = ori_prompt[:-7] + clarification_blk + "    '''"
    return refined_prompt


def clean_code_fence(generated_code: str) -> str:
    if "```" in generated_code:
        gen = generated_code.split("```")[1].strip()
        if gen.startswith("python"):
            gen = gen[len("python") :].strip()
    else:
        gen = generated_code
    return gen
