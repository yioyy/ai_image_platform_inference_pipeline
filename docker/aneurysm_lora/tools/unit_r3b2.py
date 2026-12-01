#!/usr/bin/env python3
"""CPU checks of the second-review fixes (aneurysm_lora image, no GPU):
1. check_judge_answer: a consistent answer passes; missing lesion, non-finite score, votes / kill not matching the
   scores, another threshold -> RuntimeError.
2. Judge: a failed move to the GPU (no GPU here) unloads the model instead of leaving it half moved.
    python unit_r3b2.py <dir with r3b_stage.py, gate_r3b.py> <dir with judge.py>"""
import copy
import sys

sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import r3b_stage as S  # noqa: E402

good = dict(ok=True, thr=2.0265, vote=3, lesions=[
    dict(label=1, scores=[3.0, 2.5, 2.1, -1.0], votes=3, kill=True),
    dict(label=2, scores=[-7.0, -8.0, 2.0265, 2.03], votes=1, kill=False)])     # 2.0265 itself is not > thr
assert set(S.check_judge_answer(good, [1, 2])) == {1, 2}


def bad(mut, why):
    r = copy.deepcopy(good)
    mut(r)
    try:
        S.check_judge_answer(r, [1, 2])
    except RuntimeError:
        return
    raise AssertionError("accepted: " + why)


bad(lambda r: r["lesions"].pop(), "missing lesion")
bad(lambda r: r["lesions"][0]["scores"].__setitem__(0, float("nan")), "nan score")
bad(lambda r: r["lesions"][0]["scores"].__setitem__(0, True), "bool score")
bad(lambda r: r["lesions"][0].update(votes=0, kill=False), "votes disagree with scores")
bad(lambda r: r["lesions"][1].update(kill=True), "kill disagrees with votes")
bad(lambda r: r.update(thr=3.0), "other threshold")
bad(lambda r: r.update(vote=2), "other vote rule")
bad(lambda r: r["lesions"][0].update(scores=[1, 2, 3]), "three scores")
print("CHECK_ANSWER_OK")

import torch  # noqa: E402
import judge as J  # noqa: E402

jd = J.Judge("/nonexistent", {"f0": "/x"})
jd.model = torch.nn.Linear(4, 4)
jd.on_gpu = False
try:
    jd.to_gpu()
    raise AssertionError("to_gpu worked without a GPU?")
except AssertionError:
    raise
except BaseException:
    pass
assert jd.model is None and jd.on_gpu is False, (jd.model, jd.on_gpu)
print("MOVE_FAIL_UNLOADS_OK")
