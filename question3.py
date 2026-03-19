
from lib_piglet.utils.tools import eprint
from typing import List, Tuple, Dict, Set, Optional
import glob, os, sys, time, json, heapq, random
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

# MOD-V3: debug 日志开关
_LOG = False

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
    if not path:
        return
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
# MOD-V3: 核心 A*（DDL 感知的 WEIGHT + horizon）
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
    n_agents: int = 0,
    slack: int = 999,
) -> List[Position]:
    """
    全时域单车 A*。
    MOD-V3: 新增 slack 参数（DDL - h_val），控制 WEIGHT 和 horizon。
    """
    if goal is None:
        return [start]

    # MOD-V3 方案2: DDL 感知的 WEIGHT
    # 紧急 agent（slack 小）用低 WEIGHT 找更短路径，降低 SIC
    # 全面降低 WEIGHT 上限到 1.3，避免路径过长推高 SIC
    if n_agents >= 100:
        if slack < 20:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 40000, 80000
        elif slack < 50:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.1, 35000, 70000
        else:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.3, 30000, 60000
    elif n_agents >= 30:
        if slack < 20:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 50000, 100000
        elif slack < 50:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.05, 45000, 90000
        else:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.2, 40000, 80000
    else:
        WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 50000, 100000

    base_h = _h(rail, start, start_dir, goal)

    # MOD-V3 方案3: DDL 作为 local_horizon 参考
    # 确保搜索至少覆盖到 deadline 附近
    deadline_horizon = t_offset + base_h + max(0, slack) + 20
    local_horizon = min(max_t, max(base_h * 5 + 100, deadline_horizon))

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
                heapq.heappush(open_q, (ng + WEIGHT * _h(rail, cur, d, goal) + 0.2, ng, x, y, d, t + 1))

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

    return []

# ======================================================================
# MOD-V2: 延迟出发 A*（fail 时加 delay 重试，避免起点堵塞）
# ======================================================================

def _plan_with_delay(
    rail: GridTransitionMap,
    start: Position,
    start_dir: int,
    goal: Position,
    v_occ,
    e_occ,
    max_t: int,
    n_agents: int,
    slack: int = 999,
    _agent_id: int = -1,
) -> List[Position]:
    for delay in [5, 15, 30, 60]:
        if delay >= max_t:
            break
        wait_prefix = [start] * delay
        remaining = max_t - delay
        result = _plan_one(rail, start, start_dir, goal, v_occ, e_occ,
                           remaining, t_offset=delay, _agent_id=_agent_id,
                           n_agents=n_agents, slack=max(0, slack - delay))
        if result:
            return wait_prefix + result
    return []

# ======================================================================
# MOD-V3: get_path — DDL 感知规划 + 两阶段优化
# ======================================================================

def get_path(agents: List[EnvAgent], rail: GridTransitionMap, max_timestep: int):
    _GOAL_DIST_CACHE.clear()

    n = len(agents)
    if n == 0:
        return []

    all_paths: List[List[Position]] = [[] for _ in range(n)]
    v_occ = defaultdict(set)
    e_occ = defaultdict(set)

    # 预计算每个 agent 的启发式距离和 DDL 余量
    h_vals = []
    deadlines = []
    slacks = []
    for aid in range(n):
        ag = agents[aid]
        s, g = ag.initial_position, ag.target
        ddl = getattr(ag, "deadline", None)
        if s is None or g is None:
            h_vals.append(-1)
            deadlines.append(max_timestep)
            slacks.append(max_timestep)
        else:
            hv = _h(rail, s, ag.initial_direction, g)
            h_vals.append(hv)
            dl = ddl if ddl is not None else max_timestep
            deadlines.append(dl)
            # MOD-V3 方案1: slack = DDL - 最短路径距离
            slacks.append(dl - hv)

    # MOD-V3 方案1: 按 slack 从小到大排序（最紧急的先规划）
    order = sorted(range(n), key=lambda a: slacks[a])

    failed_agents = []

    for aid in order:
        ag = agents[aid]
        s = ag.initial_position
        g = ag.target
        if s is None or g is None:
            all_paths[aid] = []
            continue

        planned = _plan_one(rail, s, ag.initial_direction, g, v_occ, e_occ,
                            max_timestep, _agent_id=aid, n_agents=n,
                            slack=slacks[aid])

        if not planned:
            failed_agents.append(aid)
            all_paths[aid] = _pad_path([s], s, max_timestep)
            continue

        planned = _pad_path(planned, s, max_timestep)
        all_paths[aid] = planned
        _reserve(v_occ, e_occ, planned, max_timestep, goal=g)

    # 第二轮 — 对 fail 的 agent 尝试延迟出发
    if failed_agents:
        failed_agents.sort(key=lambda a: slacks[a])

        for aid in failed_agents:
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue

            planned = _plan_with_delay(rail, s, ag.initial_direction, g,
                                       v_occ, e_occ, max_timestep,
                                       n_agents=n, slack=slacks[aid],
                                       _agent_id=aid)

            if planned:
                planned = _pad_path(planned, s, max_timestep)
                all_paths[aid] = planned
                _reserve(v_occ, e_occ, planned, max_timestep, goal=g)

    # MOD-V3 方案4: 两阶段 — 检查哪些 agent 会迟到，用 WEIGHT=1.0 重搜
    late_agents = []
    for aid in range(n):
        ag = agents[aid]
        if ag.initial_position is None or ag.target is None:
            continue
        p = all_paths[aid]
        if not p:
            continue
        # 计算路径中到达 goal 的时间
        arrive_t = -1
        for t_idx in range(len(p)):
            if p[t_idx] == ag.target:
                arrive_t = t_idx
                break
        if arrive_t < 0:
            late_agents.append(aid)
        elif arrive_t > deadlines[aid]:
            late_agents.append(aid)

    if late_agents and n <= 80:
        # 对迟到的 agent 按 slack 排序（最紧急的先重搜）
        late_agents.sort(key=lambda a: slacks[a])

        for aid in late_agents:
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue

            # 清除旧 reservation，重建排除自己的 reservation
            v2 = defaultdict(set)
            e2 = defaultdict(set)
            for other in range(n):
                if other != aid and all_paths[other]:
                    _reserve(v2, e2, all_paths[other], max_timestep, goal=agents[other].target)

            # 用 slack=-1 强制 WEIGHT=1.0 精确搜索
            replanned = _plan_one(rail, s, ag.initial_direction, g, v2, e2,
                                  max_timestep, _agent_id=aid, n_agents=n,
                                  slack=-1)
            if replanned:
                replanned = _pad_path(replanned, s, max_timestep)
                # 检查新路径是否更好（更早到达）
                new_arrive = -1
                for t_idx in range(len(replanned)):
                    if replanned[t_idx] == g:
                        new_arrive = t_idx
                        break
                old_arrive = -1
                old_p = all_paths[aid]
                for t_idx in range(len(old_p)):
                    if old_p[t_idx] == g:
                        old_arrive = t_idx
                        break
                if old_arrive < 0 or (new_arrive >= 0 and new_arrive < old_arrive):
                    all_paths[aid] = replanned

        # 重建全局 reservation
        v_occ = defaultdict(set)
        e_occ = defaultdict(set)
        for aid in range(n):
            if all_paths[aid]:
                _reserve(v_occ, e_occ, all_paths[aid], max_timestep, goal=agents[aid].target)

    # 验证 + 修复：快速检查路径冲突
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
                    conflict_agents.add(seen[pos])
                else:
                    seen[pos] = aid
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
                        conflict_agents.add(edges[rev])
                    edges[(a, b)] = aid

        if not conflict_agents:
            break

        v_fix = defaultdict(set)
        e_fix = defaultdict(set)
        for other in range(n):
            if other not in conflict_agents and all_paths[other]:
                _reserve(v_fix, e_fix, all_paths[other], max_timestep, goal=agents[other].target)

        for aid in sorted(conflict_agents, key=lambda a: slacks[a]):
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue
            replanned = _plan_one(rail, s, ag.initial_direction, g, v_fix, e_fix,
                                  max_timestep, _agent_id=aid, n_agents=n,
                                  slack=slacks[aid])
            if not replanned:
                replanned = _plan_with_delay(rail, s, ag.initial_direction, g,
                                             v_fix, e_fix, max_timestep,
                                             n_agents=n, slack=slacks[aid],
                                             _agent_id=aid)
            if replanned:
                replanned = _pad_path(replanned, s, max_timestep)
            else:
                replanned = _pad_path([s], s, max_timestep)
            all_paths[aid] = replanned
            _reserve(v_fix, e_fix, replanned, max_timestep, goal=g)

    return all_paths

# ======================================================================
# MOD-V3 方案5: replan — DDL 感知排序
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

    # MOD-V3 方案5: 按剩余 slack 排序（最紧急的先重规划）
    def _remaining_slack(aid):
        ag = agents[aid]
        ddl = getattr(ag, "deadline", None)
        if ddl is None:
            ddl = max_timestep
        actual_pos = ag.position or ag.initial_position
        if actual_pos is None or ag.target is None:
            return max_timestep
        cur_dir = ag.direction if getattr(ag, "direction", None) is not None else ag.initial_direction
        remaining_h = _h(rail, actual_pos, cur_dir, ag.target)
        return ddl - current_timestep - remaining_h

    order = sorted(affected, key=_remaining_slack)

    for aid in order:
        ag = agents[aid]
        old = existing_paths[aid] if aid < len(existing_paths) else []

        status = getattr(ag, "status", None)
        if status == 3:
            new_paths[aid] = _pad_path(old, ag.initial_position or (0, 0), max_timestep)
            continue

        actual_pos = ag.position
        if actual_pos is None:
            actual_pos = ag.initial_position

        if actual_pos is None or ag.target is None:
            new_paths[aid] = _pad_path(old, ag.initial_position or (0, 0), max_timestep)
            continue

        if actual_pos == ag.target:
            prefix = old[: current_timestep] if old else []
            prefix.append(actual_pos)
            new_paths[aid] = _pad_path(prefix, actual_pos, max_timestep)
            continue

        extra_wait = 0
        mal = getattr(ag, "malfunction_data", None)
        if isinstance(mal, dict):
            extra_wait = max(0, int(mal.get("malfunction", 0)))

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

        # 计算 replan 时的 slack
        ddl = getattr(ag, "deadline", None)
        if ddl is None:
            ddl = max_timestep
        remaining_h = _h(rail, actual_pos, cur_dir, ag.target)
        replan_slack = ddl - replan_start_t - remaining_h

        suffix = _plan_one(rail, actual_pos, cur_dir, ag.target,
                           v_occ, e_occ,
                           remaining, t_offset=replan_start_t, _agent_id=aid,
                           n_agents=n, slack=replan_slack)

        if not suffix:
            for delay in [3, 10, 25]:
                if delay >= remaining:
                    break
                wait_extra = [actual_pos] * delay
                sub_remaining = remaining - delay
                suffix = _plan_one(rail, actual_pos, cur_dir, ag.target,
                                   v_occ, e_occ,
                                   sub_remaining, t_offset=replan_start_t + delay,
                                   _agent_id=aid, n_agents=n,
                                   slack=max(0, replan_slack - delay))
                if suffix:
                    wait_tail = wait_tail + wait_extra
                    break

        if not suffix:
            suffix = []

        stitched = prefix + wait_tail + suffix
        new_paths[aid] = _pad_path(stitched, actual_pos, max_timestep)
        _reserve(v_occ, e_occ, new_paths[aid], max_timestep, goal=ag.target)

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
