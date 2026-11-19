from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
from ggqo.representation import QueryGraph, Solution, decode, one_hot_tree

g = QueryGraph(["customer", "orders", "lineitem"],
               {(0, 1): "c_custkey = o_custkey", (1, 2): "o_orderkey = l_orderkey"})
s = Solution(
    adjacency=one_hot_tree(g, [(0, 1), (1, 2)]),
    device=np.full(3, 1.0),
    algo_gpu=np.tile([1.0, 0.0], (3, 1)),
    algo_cpu=np.tile([1.0, 0.0, 0.0], (3, 1)),
    direction=np.array([0.0, 2.0, 0.0]),
    residency=np.ones(3),
    parallel=np.array([0.0, 1.0]),
)
d = decode(g, s)
print("legal", d["legal"], "problems", d["problems"])
print("joins", d["joins"])
