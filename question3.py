
from lib_piglet.utils.tools import eprint
from typing import List, Tuple, Dict, Set, Optional
import glob, os, sys, time, json, heapq
from collections import defaultdict, deque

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
debug = False
visualizer = False
test_single_instance = False
level = 0
test = 0


#########################
# Reimplementing the content in get_path() function and replan() function.
#
# They both return a list of paths. A path is a list of (x,y) location tuples.
# The path should be conflict free.
#########################

# ======================================================================
# 原始 dummy 实现（按题目要求保留为注释）
# ======================================================================
# def get_path(agents, rail, max_timestep):
#     path_all = []
#     for agent_id in range(0, len(agents)):
#         path = []
#         loc = agents[agent_id].initial_position
#         direction = agents[agent_id].initial_direction
#         for t in range(0, int(max_timestep/10)):
#             path.append(loc)
#             if loc == agents[agent_id].target:
#                 break
#             valid_transitions = rail.get_transitions(loc[0],loc[1],direction)
#             for i in range(0,len(valid_transitions)):
#                 if valid_transitions[i]:
#                     new_x=loc[0]; new_y=loc[1]; action = i
#                     if action == Directions.NORTH: new_x -= 1
#                     elif action == Directions.EAST: new_y += 1
#                     elif action == Directions.SOUTH: new_x += 1
#                     elif action == Directions.WEST: new_y -= 1
#                     conflict = False
#                     for p in path_all:
#                         if t+1 < len(p) and p[t+1] == (new_x,new_y): conflict = True
#                         if t+1 < len(p) and p[t+1]==(loc[0],loc[1]) and p[t]==(new_x,new_y): conflict = True
#                     if conflict: continue
#                     loc = (new_x,new_y); direction = action; break
#         path_all.append(path)
#     return path_all
#
# def replan(agents, rail, current_timestep, existing_paths, max_timestep, new_malfunction_agents, failed_agents):
#     if debug: print("Replan function not implemented yet!", file=sys.stderr)
#     return existing_paths

# ======================================================================
# 工具函数
# ======================================================================

Position = Tuple[int, int]

def _manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def _advance(pos: Position, heading: int) -> Position:
    x, y = pos
    if heading == Directions.NORTH: return (x - 1, y)
    if heading == Directions.EAST:  return (x, y + 1)
    if heading == Directions.SOUTH: return (x + 1, y)
    return (x, y - 1)

def _pad_path(path: List[Position], fallback: Position, horizon: int) -> List[Position]:
    """补齐路径到 horizon+1 长度，清除 None，不足部分重复最后位置。"""
    if not path:
        path = [fallback]
    cleaned: List[Position] = []
    last = fallback
    for p in path:
        if p is None:
            cleaned.append(last)
        else:
            cleaned.append(p)
            last = p
    if len(cleaned) < horizon + 1:
        cleaned.extend([cleaned[-1]] * (horizon + 1 - len(cleaned)))
    return cleaned

# ======================================================================
# 轨道真实距离启发式（BFS 预计算 + 缓存）
# ======================================================================

_RAIL_GRAPH_CACHE: Dict[int, tuple] = {}
_GOAL_DIST_CACHE: Dict[tuple, Dict] = {}

def _rail_key(rail: GridTransitionMap) -> int:
    return id(rail)

def _build_rail_graph(rail: GridTransitionMap):
    rk = _rail_key(rail)
    if rk in _RAIL_GRAPH_CACHE:
        return _RAIL_GRAPH_CACHE[rk]
    pred = defaultdict(list)
    h = getattr(rail, "height", 0)
    w = getattr(rail, "width", 0)
    for x in range(h):
        for y in range(w):
            for d in range(4):
                tr = rail.get_transitions(x, y, d)
                if not tr:
                    continue
                for nd in range(len(tr)):
                    if not tr[nd]:
                        continue
                    nx, ny = _advance((x, y), nd)
                    pred[(nx, ny, nd)].append((x, y, d))
    _RAIL_GRAPH_CACHE[rk] = pred
    return pred

def _goal_dist(rail: GridTransitionMap, goal: Position) -> Dict:
    rk = _rail_key(rail)
    ck = (rk, goal)
    if ck in _GOAL_DIST_CACHE:
        return _GOAL_DIST_CACHE[ck]
    pred = _build_rail_graph(rail)
    dist: Dict = {}
    q = deque()
    gx, gy = goal
    for d in range(4):
        s = (gx, gy, d)
        dist[s] = 0
        q.append(s)
    while q:
        cur = q.popleft()
        cd = dist[cur]
        for p in pred.get(cur, ()):
            if p not in dist:
                dist[p] = cd + 1
                q.append(p)
    _GOAL_DIST_CACHE[ck] = dist
    return dist

def _h(rail: GridTransitionMap, pos: Position, d: int, goal: Position) -> int:
    """轨道真实距离启发式（可采纳），回退到曼哈顿。"""
    man = _manhattan(pos, goal)
    dt = _goal_dist(rail, goal)
    rd = dt.get((pos[0], pos[1], d))
    if rd is not None:
        return max(rd, man)
    return man

# ======================================================================
# Reservation Table（增量更新）
# ======================================================================

def _reserve(v_occ, e_occ, path: List[Position], horizon: int, goal: Position = None):
    """把一条路径写入顶点/边占用表（增量）。
    agent 到达 goal 后视为从地图消失，后续 timestep 不写入占用。
    """
    if not path:
        return
    # 找到 agent 首次到达 goal 的时刻，之后不再占用
    arrive_t = len(path)
    if goal is not None:
        for t_idx in range(len(path)):
            if path[t_idx] == goal:
                arrive_t = t_idx + 1
                break

    for t in range(min(arrive_t, len(path))):
        v = path[t]
        if v is not None:
            v_occ[t].add(v)
    for t in range(min(arrive_t, len(path)) - 1):
        a, b = path[t], path[t + 1]
        if a is not None and b is not None and a != b:
            e_occ[t].add((a, b))

# ======================================================================
# 核心：单车时空 A*（加权，父指针回溯，状态上限）
# ======================================================================

def _plan_one(
    rail: GridTransitionMap,
    start: Position,
    start_dir: int,
    goal: Position,
    v_occ,
    e_occ,
    max_t: int,
    t_offset: int = 0,
    _agent_id: int = -1,
) -> List[Position]:
    """
    全时域单车 A*，使用 reservation table 做 O(1) 冲突检测。
    t_offset: 搜索起始的绝对时间（get_path 为 0，replan 为 current_timestep+extra_wait）
              v_occ/e_occ 存的都是绝对时间，conflict 查询时 t -> t + t_offset
    agent 到达 goal 后从地图消失，不占位。
    """
    _t_start = time.time()
    if goal is None:
        return [start]

    if max_t >= 1000:
        WEIGHT, MAX_EXPAND, MAX_STATES = 1.3, 25000, 55000
    elif max_t >= 700:
        WEIGHT, MAX_EXPAND, MAX_STATES = 1.4, 20000, 42000
    else:
        WEIGHT, MAX_EXPAND, MAX_STATES = 1.5, 15000, 28000

    base_h = _h(rail, start, start_dir, goal)
    local_horizon = min(max_t, base_h * 5 + 100)

    def conflict(a: Position, b: Position, t: int) -> bool:
        abs_t = t + t_offset
        if b in v_occ.get(abs_t + 1, ()):
            return True
        if (b, a) in e_occ.get(abs_t, ()):
            return True
        return False

    open_q: list = []
    sk = (start[0], start[1], start_dir, 0)
    best_g = {sk: 0}
    parent: Dict[tuple, tuple] = {}
    heapq.heappush(open_q, (WEIGHT * base_h, 0, start[0], start[1], start_dir, 0))

    expanded = 0
    while open_q:
        f, g, x, y, d, t = heapq.heappop(open_q)
        key = (x, y, d, t)
        if best_g.get(key, 10**18) != g:
            continue

        expanded += 1
        if expanded > MAX_EXPAND or len(best_g) > MAX_STATES:
            break

        if (x, y) == goal:
            _elapsed = time.time() - _t_start
            print(f"  [Q3] Agent {_agent_id}: {_elapsed:.3f}s expand={expanded} states={len(best_g)} h={base_h} horizon={local_horizon} max_t={max_t} W={WEIGHT} | FOUND", file=sys.stderr)
            rev = []
            cur = key
            while True:
                rev.append((cur[0], cur[1]))
                if cur == sk:
                    break
                cur = parent[cur]
            rev.reverse()
            return rev

        if t >= local_horizon:
            continue

        cur = (x, y)

        if not conflict(cur, cur, t):
            nk = (x, y, d, t + 1)
            ng = g + 1
            if ng < best_g.get(nk, 10**18):
                best_g[nk] = ng
                parent[nk] = key
                heapq.heappush(open_q, (ng + WEIGHT * _h(rail, cur, d, goal) + 0.05, ng, x, y, d, t + 1))

        tr = rail.get_transitions(x, y, d)
        for nd in range(len(tr)):
            if not tr[nd]:
                continue
            nxt = _advance(cur, nd)
            if conflict(cur, nxt, t):
                continue
            nk = (nxt[0], nxt[1], nd, t + 1)
            ng = g + 1
            if ng < best_g.get(nk, 10**18):
                best_g[nk] = ng
                parent[nk] = key
                heapq.heappush(open_q, (ng + WEIGHT * _h(rail, nxt, nd, goal), ng, nxt[0], nxt[1], nd, t + 1))

    _elapsed = time.time() - _t_start
    _reason = "EXPAND_LIMIT" if expanded > MAX_EXPAND else ("STATE_LIMIT" if len(best_g) > MAX_STATES else "HORIZON/EMPTY")
    print(f"  [Q3] Agent {_agent_id}: {_elapsed:.3f}s expand={expanded} states={len(best_g)} h={base_h} horizon={local_horizon} max_t={max_t} W={WEIGHT} | FAIL({_reason})", file=sys.stderr)
    return []

# ======================================================================
# get_path：优先级调度 + 全时域单车 A* + 增量 reservation
# ======================================================================

def get_path(agents: List[EnvAgent], rail: GridTransitionMap, max_timestep: int):
    _GOAL_DIST_CACHE.clear()

    n = len(agents)
    all_paths: List[List[Position]] = [[] for _ in range(n)]
    v_occ = defaultdict(set)
    e_occ = defaultdict(set)

    order = list(range(n))
    def _priority(aid):
        ag = agents[aid]
        s = ag.initial_position
        g = ag.target
        if s is None or g is None:
            return -1
        return _h(rail, s, ag.initial_direction, g)
    order.sort(key=_priority, reverse=True)

    _gp_start = time.time()
    for idx, aid in enumerate(order):
        ag = agents[aid]
        s = ag.initial_position
        g = ag.target
        if s is None or g is None:
            all_paths[aid] = []
            continue

        _r0 = time.time()
        planned = _plan_one(rail, s, ag.initial_direction, g, v_occ, e_occ, max_timestep, _agent_id=aid)
        planned = _pad_path(planned, s, max_timestep)
        all_paths[aid] = planned
        _r1 = time.time()
        _reserve(v_occ, e_occ, planned, max_timestep, goal=g)
        _r2 = time.time()

        if _r2 - _r0 > 0.5:
            print(f"  [Q3] get_path #{idx}/{n} aid={aid}: plan={_r1-_r0:.3f}s reserve={_r2-_r1:.3f}s", file=sys.stderr)

    # 验证 + 修复：快速检查路径冲突（只检查活跃时间段）
    # 找到每个 agent 真正在移动的最后 timestep
    active_end = 0
    for aid in range(n):
        p = all_paths[aid]
        if not p or len(p) < 2:
            continue
        for t in range(len(p) - 1, 0, -1):
            if p[t] != p[t - 1]:
                active_end = max(active_end, t + 1)
                break
    check_horizon = min(active_end + 10, max_timestep + 1)

    for repair_round in range(3):
        conflict_agents = set()
        first_conflict_t = -1
        for t in range(check_horizon):
            seen: Dict = {}
            for aid in range(n):
                p = all_paths[aid]
                if not p or t >= len(p):
                    continue
                pos = p[t]
                if pos is None:
                    continue
                if pos in seen:
                    conflict_agents.add(aid)
                    first_conflict_t = t
                else:
                    seen[pos] = aid
            if conflict_agents:
                break
        if not conflict_agents:
            for t in range(check_horizon - 1):
                edges: Dict = {}
                for aid in range(n):
                    p = all_paths[aid]
                    if not p or t + 1 >= len(p):
                        continue
                    a, b = p[t], p[t + 1]
                    if a is None or b is None or a == b:
                        continue
                    rev = (b, a)
                    if rev in edges:
                        conflict_agents.add(aid)
                        first_conflict_t = t
                        break
                    edges[(a, b)] = aid
                if conflict_agents:
                    break

        if not conflict_agents:
            break

        print(f"  [Q3] Repair round {repair_round}: fixing {len(conflict_agents)} agents: {sorted(conflict_agents)}", file=sys.stderr)
        for aid in sorted(conflict_agents):
            v2 = defaultdict(set)
            e2 = defaultdict(set)
            for other in range(n):
                if other != aid and all_paths[other]:
                    _reserve(v2, e2, all_paths[other], max_timestep, goal=agents[other].target)

            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue
            replanned = _plan_one(rail, s, ag.initial_direction, g, v2, e2, max_timestep, _agent_id=aid)
            all_paths[aid] = _pad_path(replanned, s, max_timestep)

        v_occ.clear()
        e_occ.clear()
        for aid in range(n):
            if all_paths[aid]:
                _reserve(v_occ, e_occ, all_paths[aid], max_timestep, goal=agents[aid].target)

    _gp_total = time.time() - _gp_start
    print(f"  [Q3] get_path TOTAL: {_gp_total:.2f}s  agents={n}  max_t={max_timestep}", file=sys.stderr)
    return all_paths

# ======================================================================
# replan：局部窗口重规划（只改受影响 agent，其他路径固定作为约束）
# ======================================================================

def replan(
    agents: List[EnvAgent],
    rail: GridTransitionMap,
    current_timestep: int,
    existing_paths: List[List[Position]],
    max_timestep: int,
    new_malfunction_agents: List[int],
    failed_agents: List[int],
):
    n = len(agents)
    new_paths: List[List[Position]] = [list(p) for p in existing_paths]
    affected = set(new_malfunction_agents) | set(failed_agents)

    if not affected:
        for aid in range(n):
            s = agents[aid].initial_position or (0, 0)
            new_paths[aid] = _pad_path(new_paths[aid], s, max_timestep)
        return new_paths

    v_occ = defaultdict(set)
    e_occ = defaultdict(set)
    for aid in range(n):
        if aid not in affected:
            g = agents[aid].target
            _reserve(v_occ, e_occ, existing_paths[aid], max_timestep, goal=g)

    order = sorted(
        affected,
        key=lambda aid: _manhattan(
            agents[aid].target or (0, 0),
            existing_paths[aid][current_timestep] if existing_paths[aid] and current_timestep < len(existing_paths[aid]) else (agents[aid].initial_position or (0, 0)),
        ),
        reverse=True,
    )

    for aid in order:
        ag = agents[aid]
        old = existing_paths[aid] if aid < len(existing_paths) else []

        # 已到达目标的 agent 不需要重规划（status==3 → removed from map）
        status = getattr(ag, "status", None)
        if status == 3:
            new_paths[aid] = _pad_path(old, ag.initial_position or (0, 0), max_timestep)
            continue

        # 关键：使用 agent 的实际位置，而非规划中的位置
        # 因为执行失败意味着 agent 没到规划位置，check_conflict 比较的是实际位置
        actual_pos = ag.position
        if actual_pos is None:
            actual_pos = ag.initial_position

        if actual_pos is None or ag.target is None:
            new_paths[aid] = _pad_path(old, ag.initial_position or (0, 0), max_timestep)
            continue

        # 如果 agent 已经在目标位置，不需要规划
        if actual_pos == ag.target:
            prefix = old[: current_timestep] if old else []
            prefix.append(actual_pos)
            new_paths[aid] = _pad_path(prefix, actual_pos, max_timestep)
            continue

        extra_wait = 0
        mal = getattr(ag, "malfunction_data", None)
        if isinstance(mal, dict):
            extra_wait = max(0, int(mal.get("malfunction", 0)))

        # 构建 prefix：保留历史路径到 current_timestep-1，最后一步用实际位置
        if old and current_timestep > 0:
            prefix = old[: current_timestep]
            prefix.append(actual_pos)
        else:
            prefix = [actual_pos]

        wait_tail = [actual_pos] * extra_wait

        replan_start_t = current_timestep + extra_wait
        remaining = max_timestep - replan_start_t
        if remaining <= 0:
            new_paths[aid] = _pad_path(prefix + wait_tail, actual_pos, max_timestep)
            _reserve(v_occ, e_occ, new_paths[aid], max_timestep, goal=ag.target)
            continue

        cur_dir = ag.direction if getattr(ag, "direction", None) is not None else ag.initial_direction

        suffix = _plan_one(rail, actual_pos, cur_dir, ag.target,
                           v_occ, e_occ,
                           remaining, t_offset=replan_start_t, _agent_id=aid)

        stitched = prefix + wait_tail + suffix
        new_paths[aid] = _pad_path(stitched, actual_pos, max_timestep)
        _reserve(v_occ, e_occ, new_paths[aid], max_timestep, goal=ag.target)

    # 未受影响 agent 也补齐
    for aid in range(n):
        if aid not in affected:
            s = agents[aid].initial_position or (0, 0)
            new_paths[aid] = _pad_path(new_paths[aid], s, max_timestep)

    return new_paths

#####################################################################
# You should not modify codes below
#####################################################################
if __name__ == "__main__":
    if len(sys.argv) > 1:
        remote_evaluator(get_path, sys.argv, replan=replan)
    else:
        script_path = os.path.dirname(os.path.abspath(__file__))
        test_cases = glob.glob(os.path.join(script_path, "multi_test_case/level*_test_*.pkl"))
        if test_single_instance:
            test_cases = glob.glob(os.path.join(script_path, "multi_test_case/level{}_test_{}.pkl".format(level, test)))
        test_cases.sort()
        deadline_files = [test.replace(".pkl", ".ddl") for test in test_cases]
        evaluator(get_path, test_cases, debug, visualizer, 3, deadline_files, replan=replan)
