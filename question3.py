
from lib_piglet.utils.tools import eprint
from typing import List, Tuple
import glob, os, sys, time, json, heapq
from collections import defaultdict  # MOD: 用于快速构建 reservation table

#import necessary modules that this python scripts need.
try:
    from flatland.core.transition_map import GridTransitionMap
    from flatland.envs.agent_utils import EnvAgent
    from flatland.utils.controller import get_action, Train_Actions, Directions, check_conflict, path_controller, evaluator, remote_evaluator
except Exception as e:
    eprint("Cannot load flatland modules!")
    eprint(e)
    exit(1)




#########################
# Debugger and visualizer options
#########################

# Set these debug option to True if you want more information printed
debug = False
visualizer = False

# If you want to test on specific instance, turn test_single_instance to True and specify the level and test number
test_single_instance = False
level = 0
test = 0

#########################
# Reimplementing the content in get_path() function and replan() function.
#
# They both return a list of paths. A path is a list of (x,y) location tuples.
# The path should be conflict free.
# Hint, you could use some global variables to reuse many resources across get_path/replan frunction calls.
#########################

# use manhattan distance as the heuristic
def _manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

# according to the direction, return the next position
def _advance(pos: Tuple[int, int], heading: int) -> Tuple[int, int]:
    
    x, y = pos
    if heading == Directions.NORTH:
        return x - 1, y
    if heading == Directions.EAST:
        return x, y + 1
    if heading == Directions.SOUTH:
        return x + 1, y
    # 默认 WEST
    return x, y - 1

# according to the time, return the position of the agent at the time
def _path_position(path: List[Tuple[int, int]], t: int) -> Tuple[int, int]:
    
    # if the path is empty, return None
    if not path:
        return None
    if t < len(path):
        return path[t]
    return path[-1]

# normalize/clean the path
def _clean_path(path: List[Tuple[int, int]], fallback_start: Tuple[int, int], horizon: int) -> List[Tuple[int, int]]:
    
    # if the path is empty, return the fallback start that is the start position
    # if the path is not empty, no solution, return the fallback start that is the start position
    # clean the path by replacing the None with the last position, waiting at the last position
    # in order to avoid the TypeError: 'NoneType' object is not subscriptable.

    # horizon is the max timestep 
  


    if path is None or len(path) == 0:
        path = [fallback_start]
    cleaned: List[Tuple[int, int]] = []
    last = fallback_start
    # clean the path by replacing the None with the last position
    for p in path:
        if p is None:
            cleaned.append(last)
        else:
            cleaned.append(p)
            last = p
    # if the path is not long enough, extend the path with the last position
    if len(cleaned) < horizon + 1:
        cleaned.extend([cleaned[-1]] * (horizon + 1 - len(cleaned)))
    return cleaned



# check if the next position is conflict with the existing paths
# if the next position is conflict with the existing paths, return True
# detect two types of conflicts: same position conflict and opposite conflict
# candidate_from is the current position
# candidate_to is the next position
def _has_conflict(
    candidate_from: Tuple[int, int],
    candidate_to: Tuple[int, int],
    t: int,
    fixed_paths: List[List[Tuple[int, int]]],
) -> bool:
   
    for p in fixed_paths:
        if not p:
            continue
        other_t = _path_position(p, t)
        other_t1 = _path_position(p, t + 1)
        # same position conflict
        if other_t1 is not None and other_t1 == candidate_to:
            return True
        # opposite conflict
        if (
            other_t is not None
            and other_t1 is not None
            and other_t == candidate_to
            and other_t1 == candidate_from
        ):
            return True
    return False


# MOD: 预构建时空占用表（reservation table），把冲突检测从 O(agents) 降到 O(1)
def _build_reservations(
    paths: List[List[Tuple[int, int]]],
    horizon: int,
):
    """
    将多条路径转换为两类占用信息（仅到 horizon）：
    - vertex_occ[t] = {(x,y), ...} 表示时刻 t 被占用的格子
    - edge_occ[t] = {((x1,y1),(x2,y2)), ...} 表示在 t->t+1 期间占用的边（用于 swap/对向冲突）

    约定：路径结束后列车停在最后一个位置直到 horizon。
    """
    vertex_occ = defaultdict(set)
    edge_occ = defaultdict(set)

    for p in paths:
        if not p:
            continue
        # 把路径补齐到 horizon+1（避免越界，同时表示“到站后等待”）
        padded = _clean_path(p, p[0], horizon)
        last_t = min(horizon, len(padded) - 1)
        for t in range(0, last_t + 1):
            v = padded[t]
            if v is not None:
                vertex_occ[t].add(v)
        for t in range(0, min(horizon - 1, len(padded) - 2) + 1):
            a = padded[t]
            b = padded[t + 1]
            if a is not None and b is not None:
                edge_occ[t].add((a, b))
    return vertex_occ, edge_occ

# use A* to find the path that is no conflict with the existing paths for a single agent
# otherwise return the empty list
def _plan_single_agent(start_pos: Tuple[int, int],
                       start_dir: int,
                       target: Tuple[int, int],
                       rail: GridTransitionMap,
                       occupied_paths: List[List[Tuple[int, int]]],
                       max_timestep: int) -> List[Tuple[int, int]]:


    # only follow the first transition, keep the comment as required

    # path = []
    # loc = start_pos
    # direction = start_dir
    # for t in range(0, int(max_timestep / 10)):
    #     path.append(loc)
    #     if loc == target:
    #         break
    #     valid_transitions = rail.get_transitions(loc[0], loc[1], direction)
    #     for i in range(0, len(valid_transitions)):
    #         if valid_transitions[i]:
    #             new_x, new_y = loc[0], loc[1]
    #             action = i
    #             if action == Directions.NORTH:
    #                 new_x -= 1
    #             elif action == Directions.EAST:
    #                 new_y += 1
    #             elif action == Directions.SOUTH:
    #                 new_x += 1
    #             elif action == Directions.WEST:
    #                 new_y -= 1
    #             conflict = False
    #             for p in occupied_paths:
    #                 if t + 1 < len(p) and p[t + 1] == (new_x, new_y):
    #                     conflict = True
    #                 if (
    #                     t + 1 < len(p)
    #                     and p[t + 1] == (loc[0], loc[1])
    #                     and p[t] == (new_x, new_y)
    #                 ):
    #                     conflict = True
    #             if conflict:
    #                 continue
    #             loc = (new_x, new_y)
    #             direction = action
    #             break
    # return path
    # -

    # MOD: 性能优化（关键）
    # 1) 使用 reservation table 做 O(1) 冲突检测（避免每次都遍历所有 occupied_paths）
    # 2) 使用加权 A*（w>1）更偏向启发式，通常更快得到可行/较优解
    # 3) 加入节点扩展上限，确保单个 agent 不会拖垮整场 2 小时预算
    vertex_occ, edge_occ = _build_reservations(occupied_paths, max_timestep)

    WEIGHT = 1.6  # MOD2: 更强贪心以加速（牺牲部分最优性换取速度）
    MAX_EXPAND = 12000  # MOD2: 更严格的扩展上限，避免极端场景拖慢整轮评测
    expanded = 0

    def fast_conflict(a: Tuple[int, int], b: Tuple[int, int], t: int) -> bool:
        # 顶点冲突：t+1 时刻 b 被占用
        if b in vertex_occ.get(t + 1, ()):
            return True
        # 边冲突：对向交换（别人走 b->a，而我走 a->b）
        if (b, a) in edge_occ.get(t, ()):
            return True
        return False

    # MOD2: 性能关键优化
    # 不在堆里携带整条 path（每次 push 都复制 list 会极慢且耗内存）。
    # 改为记录 parent 指针，终点时回溯重建路径。
    #
    # open 堆元素：(f, g, x, y, dir, t)
    open_heap: List[Tuple[float, int, int, int, int, int]] = []
    start_key = (start_pos[0], start_pos[1], start_dir, 0)
    heapq.heappush(open_heap, (WEIGHT * _manhattan(start_pos, target), 0, start_pos[0], start_pos[1], start_dir, 0))

    parent = {}  # child_key -> parent_key
    best_g = {start_key: 0}  # key -> best known g

    while open_heap:
        f, g, x, y, d, t = heapq.heappop(open_heap)
        key = (x, y, d, t)
        # 如果这个弹出的状态不是当前最优 g，则跳过（避免重复扩展）
        if best_g.get(key, 10**18) != g:
            continue

        expanded += 1
        if expanded > MAX_EXPAND:
            break

        if (x, y) == target:
            # 回溯重建路径（按时间步顺序的 (x,y) 列表）
            rev = []
            cur = key
            while True:
                rev.append((cur[0], cur[1]))
                if cur == start_key:
                    break
                cur = parent[cur]
            rev.reverse()
            return rev
        if t >= max_timestep:
            continue

        cur = (x, y)

        # 1) wait
        if not fast_conflict(cur, cur, t):
            nk = (x, y, d, t + 1)
            ng = g + 1
            if ng < best_g.get(nk, 10**18):
                best_g[nk] = ng
                parent[nk] = key
                h = _manhattan(cur, target)
                heapq.heappush(open_heap, (ng + WEIGHT * h, ng, x, y, d, t + 1))

        # 2) move along rail
        transitions = rail.get_transitions(x, y, d)
        for nd in range(len(transitions)):
            if not transitions[nd]:
                continue
            nxt = _advance(cur, nd)
            if fast_conflict(cur, nxt, t):
                continue
            nk = (nxt[0], nxt[1], nd, t + 1)
            ng = g + 1
            if ng < best_g.get(nk, 10**18):
                best_g[nk] = ng
                parent[nk] = key
                h = _manhattan(nxt, target)
                heapq.heappush(open_heap, (ng + WEIGHT * h, ng, nxt[0], nxt[1], nd, t + 1))

    # failed to find the path, return the empty list
    return []


# This function return a list of location tuple as the solution.
# @param env The flatland railway environment
# @param agents A list of EnvAgent.
# @param max_timestep The max timestep of this episode.
# @return path A list of (x,y) tuple.


# get the all paths for all agents by calling the _plan_single_agent function for each agent
def get_path(agents: List[EnvAgent], rail: GridTransitionMap, max_timestep: int):
    # according to the agent_id, call the _plan_single_agent function for each agent；
    # after planning one agent, add its path to the occupied_paths, so that the subsequent agents can avoid these paths；

    all_paths: List[List[Tuple[int, int]]] = []
    occupied: List[List[Tuple[int, int]]] = []

    for idx, ag in enumerate(agents):
        start = ag.initial_position
        goal = ag.target
        if start is None or goal is None:
            # if the agent is not available, return the empty list
            all_paths.append([])
            occupied.append([])
            continue
        # plan the path for the agent
        planned = _plan_single_agent(start, ag.initial_direction, goal, rail, occupied, max_timestep)
        # clean the path by replacing the None with the last position
        planned = _clean_path(planned, start, max_timestep)
        all_paths.append(planned)
        occupied.append(planned)

    return all_paths

# This function return a list of location tuple as the solution.
# @param rail The flatland railway GridTransitionMap
# @param agents A list of EnvAgent.
# @param current_timestep The timestep that malfunction/collision happens .
# @param existing_paths The existing paths from previous get_plan or replan.
# @param max_timestep The max timestep of this episode.
# @param new_malfunction_agents  The id of agents have new malfunction happened at current time step (Does not include agents already have malfunciton in past timesteps)
# @param failed_agents  The id of agents failed to reach the location on its path at current timestep.
# @return path_all  Return paths that locaitons from current_timestp is updated to handle malfunctions and failed execuations.




# replan the path for the agents that are affected by the malfunction or failure
# for the agents that are not affected by the malfunction or failure, keep the original path
# replan the path for the agents that are affected by the malfunction or failure
# the agent is still in the malfunction period, wait at the current position for extra_wait steps
# then add to the new path
def replan(
    agents: List[EnvAgent],
    rail: GridTransitionMap,
    current_timestep: int,
    existing_paths: List[List[Tuple[int, int]]],
    max_timestep: int,
    new_malfunction_agents: List[int],
    failed_agents: List[int],
):

    agent_count = len(agents)
    # copy the existing_paths to the new_paths, avoid directly modifying the existing_paths
    new_paths: List[List[Tuple[int, int]]] = [list(p) for p in existing_paths]
    # get the agents id that are affected by the malfunction or failure
    affected = set(new_malfunction_agents) | set(failed_agents)

    # fix the prefix path for the agents that are not affected by the malfunction or failure
    fixed_prefix: List[List[Tuple[int, int]]] = []
    for aid in range(agent_count):
        if aid not in affected:
            fixed_prefix.append(existing_paths[aid])

    # for each affected agent, replan the path
    for aid in affected:
        agent = agents[aid]
        old_path = existing_paths[aid] if aid < len(existing_paths) else []

        # no history path or failed before current_timestep, replan from the initial_position
        if not old_path or current_timestep >= len(old_path):
            current_pos = agent.position or agent.initial_position
        else:
            current_pos = old_path[current_timestep]

        if current_pos is None or agent.target is None:
            new_paths[aid] = old_path
            continue

        # if the malfunction_data["malfunction"] > 0, must wait at the current position for extra_wait steps
        extra_wait = 0
        mal_data = getattr(agent, "malfunction_data", None)
        if isinstance(mal_data, dict):
            extra_wait = max(0, int(mal_data.get("malfunction", 0)))

        # keep the prefix path of the current timestep
        prefix = old_path[: current_timestep + 1] if old_path else [current_pos]

        # insert the extra wait steps at the end of the prefix path
        wait_tail: List[Tuple[int, int]] = []
        if extra_wait > 0:
            last = prefix[-1]
            for _ in range(extra_wait):
                wait_tail.append(last)

        # the remaining budget for the replanning: cannot exceed max_timestep
        remaining_budget = max_timestep - (current_timestep + extra_wait)
        if remaining_budget <= 0:
            # no time to replan, only wait at the current position
            new_paths[aid] = prefix + wait_tail
            continue

        # the constraints for the replanning
        #  the full path of the agents that are not affected by the malfunction or failure (fixed_prefix)
        #  the new path of the agents that are affected by the malfunction or failure (gradually added to new_paths)
        constraints: List[List[Tuple[int, int]]] = list(fixed_prefix)
        for other_id in affected:
            # skip the current agent
            if other_id == aid:
                continue
            # id < len(new_paths) means the agent has been replanning
            # add the path of the other agent to the constraints
            if other_id < len(new_paths):
                constraints.append(new_paths[other_id])

        # get the suffix path from the current position
        suffix = _plan_single_agent(
            prefix[-1],  # the current position
            agent.direction or agent.initial_direction,
            agent.target,
            rail,
            constraints,
            remaining_budget,
        )

        completed_path = prefix + wait_tail + suffix
        new_paths[aid] = _clean_path(completed_path, prefix[0], max_timestep)

    # for the agents that are not affected by the malfunction or failure, also do the padding: the old path may be shorter than max_timestep
    for aid in range(agent_count):
        if aid in affected:
            continue
        start0 = agents[aid].initial_position
        if start0 is None:
            # avoid crashing
            start0 = (0, 0)
        new_paths[aid] = _clean_path(new_paths[aid], start0, max_timestep)

    return new_paths


#####################################################################
# Instantiate a Remote Client
# You should not modify codes below, unless you want to modify test_cases to test specific instance.
#####################################################################
if __name__ == "__main__":

    if len(sys.argv) > 1:
        remote_evaluator(get_path,sys.argv, replan = replan)
    else:
        script_path = os.path.dirname(os.path.abspath(__file__))
        test_cases = glob.glob(os.path.join(script_path, "multi_test_case/level*_test_*.pkl"))

        if test_single_instance:
            test_cases = glob.glob(os.path.join(script_path,"multi_test_case/level{}_test_{}.pkl".format(level, test)))
        test_cases.sort()
        deadline_files =  [test.replace(".pkl",".ddl") for test in test_cases]
        evaluator(get_path, test_cases, debug, visualizer, 3, deadline_files, replan = replan)




