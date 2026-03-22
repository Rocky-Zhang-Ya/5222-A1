
from lib_piglet.utils.tools import eprint
from typing import List, Tuple, Dict, Set, Optional
import glob, os, sys, time, json, heapq, random, gc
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
# 轨道真实距离启发式（BFS 预计算 + LRU 缓存）
# MEM-FIX-V2: _GOAL_DIST_CACHE 使用 LRU 淘汰，限制缓存条目数
# ======================================================================

_RAIL_GRAPH_CACHE: Dict[int, tuple] = {}
_GOAL_DIST_CACHE: Dict[tuple, Dict] = {}
_GOAL_DIST_ORDER: list = []
# MEM-FIX-V2:
# - 之前固定 40 会在 replan 高频调用时产生「LRU 抖动」：不断淘汰/重算 BFS，服务器会非常慢
# - 现在按实例动态设置（在 get_path 开头根据 n 调整），既控内存也控时间
_GOAL_DIST_MAX = 60

def _rail_key(rail: GridTransitionMap) -> int:
    return id(rail)

def _clear_all_caches():
    """MEM-FIX-V2: 清理所有全局缓存。"""
    _RAIL_GRAPH_CACHE.clear()
    _GOAL_DIST_CACHE.clear()
    _GOAL_DIST_ORDER.clear()

def _set_goal_cache_limit(n_agents: int):
    """MEM-FIX-V4: 针对 Level 6 (150 agents) 实施更激进的缓存清理，防止 OOM。"""
    global _GOAL_DIST_MAX

    if n_agents >= 100:
        # 大地图极端限制：最多只缓存 25 个终点的 BFS 树
        _GOAL_DIST_MAX = 25
    else:
        # 中小地图可以稍微多存一点，但最高不超过 60
        _GOAL_DIST_MAX = min(60, max(25, int(n_agents)))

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
    # MEM-FIX-V2: LRU 淘汰 — 超过上限时丢弃最早的缓存
    if len(_GOAL_DIST_CACHE) >= _GOAL_DIST_MAX:
        while _GOAL_DIST_ORDER and len(_GOAL_DIST_CACHE) >= _GOAL_DIST_MAX:
            old_key = _GOAL_DIST_ORDER.pop(0)
            _GOAL_DIST_CACHE.pop(old_key, None)
    _GOAL_DIST_CACHE[ck] = dist
    _GOAL_DIST_ORDER.append(ck)
    return dist

def _h(rail: GridTransitionMap, pos: Position, d: int, goal: Position) -> int:
    man = _manhattan(pos, goal)
    dt = _goal_dist(rail, goal)
    rd = dt.get((pos[0], pos[1], d))
    if rd is not None:
        return max(rd, man)
    return man

def _h_fast(pos: Position, goal: Position) -> int:
    """MEM/CPU-FIX: replan 用 Manhattan，避免频繁 BFS。"""
    return _manhattan(pos, goal)

# def _h_select(fast_h: bool, rail: GridTransitionMap, pos: Position, d: int, goal: Position) -> int:
#     """OPT-V6: fast_h 时用 Manhattan 作启发式，加速大批量 solo/subset（仍 admissible 下界）。"""
#     if fast_h:
#         return _manhattan(pos, goal)
#     return _h(rail, pos, d, goal)



# 把 _agent_id 传进去，以便它去 agent_h_maps 里找自己的地图
def _h_select(fast_h: bool, rail: GridTransitionMap, pos: Position, d: int, goal: Position, _agent_id: int = -1) -> int:
    global agent_h_maps
    # 强制使用我们在 get_path 开头预计算的真实距离
    if _agent_id >= 0 and _agent_id < len(agent_h_maps):
        rd = agent_h_maps[_agent_id].get((pos[0], pos[1], d))
        if rd is not None:
            return rd
            
    # 只有在万不得已（比如获取失败）才用曼哈顿距离兜底
    return _manhattan(pos, goal)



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

def _rebuild_reservations(all_paths, agents, n: int, max_timestep: int):
    """OPT-V5: 根据当前 all_paths 从零重建 reservation（修复 greedy/solo 改路径后 v_occ 陈旧）。"""
    v_occ = defaultdict(set)
    e_occ = defaultdict(set)
    for aid in range(n):
        p = all_paths[aid]
        if not p:
            continue
        g = agents[aid].target
        _reserve(v_occ, e_occ, p, max_timestep, goal=g)
    return v_occ, e_occ

def _unreserve(v_occ, e_occ, path: List[Position], goal: Position = None):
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
            s = v_occ.get(t)
            if s is not None:
                s.discard(v)
    for t in range(min(arrive_t, len(path)) - 1):
        a, b = path[t], path[t + 1]
        if a is not None and b is not None and a != b:
            s = e_occ.get(t)
            if s is not None:
                s.discard((a, b))

# ======================================================================
# 核心 A*（follow 冲突检测 + 内存控制）
# MEM-FIX-V2: 大幅降低大 level 的 MAX_STATES 以控制峰值内存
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
    fast_h: bool = False,
    is_replan: bool = False,
) -> List[Position]:
    if goal is None:
        return [start]

    # OPT-V4: 重新平衡 — 初始规划时给够搜索空间（路径质量决定 penalty 高低）
    # replan 用 n_agents>=100 档位触发低 MAX_STATES（通过 replan_n）
    # 内存估算：30000 states × 200 bytes ≈ 6MB/call，get_path 串行调用故同时只有 1 个
    if n_agents >= 100:
        if slack < 20:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 30000, 40000
        elif slack < 50:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.05, 25000, 35000
        else:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.15, 20000, 30000
    elif n_agents >= 50:
        if slack < 20:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 35000, 50000
        elif slack < 50:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 30000, 40000
        else:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.1, 25000, 35000
    elif n_agents >= 30:
        if slack < 20:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 40000, 60000
        elif slack < 50:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 35000, 50000
        else:
            WEIGHT, MAX_EXPAND, MAX_STATES = 1.1, 30000, 40000
    else:
        WEIGHT, MAX_EXPAND, MAX_STATES = 1.0, 50000, 80000



    # 修改
    # ==========================================
    # OPT-FAST: 极速试错模式！绝不钻牛角尖！
    # 如果搜了 5000 步还找不到路，说明这条路被别人堵死了，直接放弃，交给下个宇宙！
    # ==========================================
    # WEIGHT = 1.05
    # MAX_EXPAND = 5000
    # MAX_STATES = 8000
    
    # # 游戏运行中的 replan 需要更快
    # if is_replan:
    #     MAX_EXPAND = 3000
    #     MAX_STATES = 5000





    # 保护机制：如果是 replan 阶段，适度压缩防 OOM
    if is_replan:
        MAX_STATES = min(MAX_STATES, 5000)
        MAX_EXPAND = min(MAX_EXPAND, 4000)

    base_h = _h_select(fast_h, rail, start, start_dir, goal, _agent_id)

    deadline_horizon = t_offset + base_h + max(0, slack) + 20
    local_horizon = min(max_t, max(base_h * 5 + 100, deadline_horizon))

    def conflict(a: Position, b: Position, t: int) -> bool:
        abs_t = t + t_offset
        if b in v_occ.get(abs_t + 1, ()):
            return True
        if a != b and b in v_occ.get(abs_t, ()):
            return True
        if (b, a) in e_occ.get(abs_t, ()):
            return True
        return False

    open_q: list = []
    sk = (start[0], start[1], start_dir, 0)
    best_g = {sk: 0}
    parent: Dict[tuple, tuple] = {}
    heapq.heappush(open_q, (WEIGHT * float(base_h), 0, start[0], start[1], start_dir, 0))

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
            ng = g + 1  # 恢复为 +1，让火车敢于等待！
            if ng < best_g.get(nk, 10**18):
                best_g[nk] = ng
                parent[nk] = key
                heapq.heappush(open_q, (ng + WEIGHT * _h_select(fast_h, rail, cur, d, goal, _agent_id) + 0.2, ng, x, y, d, t + 1))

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
                heapq.heappush(open_q, (ng + WEIGHT * _h_select(fast_h, rail, nxt, nd, goal, _agent_id), ng, nxt[0], nxt[1], nd, t + 1))

    return []

# ======================================================================
# 延迟出发 A*
# MEM-FIX-V2: 大 level 减少尝试次数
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
    # OPT-V4: 恢复更多延迟选项，初始规划时路径质量很重要
    if n_agents >= 100:
        delays = [3, 10, 30, 80, 150]
    else:
        delays = [3, 8, 15, 30, 60, 120, 200]
    for delay in delays:
        if delay >= max_t:
            break
        wait_prefix = [start] * delay
        remaining = max_t - delay
        result = _plan_one(rail, start, start_dir, goal, v_occ, e_occ,
                           remaining, t_offset=delay, _agent_id=_agent_id,
                           n_agents=n_agents, slack=max(0, slack - delay),
                           fast_h=False)
        if result:
            return wait_prefix + result
    return []

# ======================================================================
# 贪心前进（fail agent fallback）
# ======================================================================

def _greedy_move(rail: GridTransitionMap, start: Position, start_dir: int,
                 goal: Position, v_occ, e_occ, max_t: int,
                 t_offset: int = 0) -> List[Position]:
    path = [start]
    pos = start
    d = start_dir
    for t in range(max_t):
        if pos == goal:
            break
        abs_t = t + t_offset
        best_nxt = None
        best_nd = d
        best_dist = 10**9
        tr = rail.get_transitions(pos[0], pos[1], d)
        for nd in range(len(tr)):
            if not tr[nd]:
                continue
            nxt = _advance(pos, nd)
            if nxt in v_occ.get(abs_t + 1, ()):
                continue
            if nxt in v_occ.get(abs_t, ()):
                continue
            if (nxt, pos) in e_occ.get(abs_t, ()):
                continue
            dist = _manhattan(nxt, goal)
            if dist < best_dist:
                best_dist = dist
                best_nxt = nxt
                best_nd = nd
        if best_nxt is not None:
            pos = best_nxt
            d = best_nd
        path.append(pos)
    return path

# ======================================================================
# 找 blocker
# ======================================================================

def _find_blocker(aid: int, agents, all_paths, v_occ, rail, n: int):
    ag = agents[aid]
    s = ag.initial_position
    if s is None:
        return -1
    d = ag.initial_direction
    tr = rail.get_transitions(s[0], s[1], d)
    neighbors = set()
    neighbors.add(s)
    for nd in range(len(tr)):
        if tr[nd]:
            neighbors.add(_advance(s, nd))
    blocker_score: Dict[int, int] = defaultdict(int)
    check_len = min(20, len(all_paths[0]) if all_paths[0] else 1)
    for t in range(check_len):
        for other in range(n):
            if other == aid:
                continue
            p = all_paths[other]
            if not p or t >= len(p):
                continue
            if p[t] in neighbors:
                blocker_score[other] += 1
    if not blocker_score:
        return -1
    return max(blocker_score, key=blocker_score.get)

# ======================================================================
# 辅助：计算路径到达时间
# ======================================================================

def _arrive_time(path: List[Position], goal: Position) -> int:
    for t in range(len(path)):
        if path[t] == goal:
            return t
    return -1




# def _evaluate_plan(paths, agents, max_timestep, rail):
#     """客观评价一个平行宇宙的好坏：分数越低越好"""
#     score = 0
#     failed_count = 0
#     T_max = 8 * (getattr(rail, 'width', 0) + getattr(rail, 'height', 0))
#     if T_max <= 0: T_max = max_timestep
    
#     for aid in range(len(agents)):
#         ag = agents[aid]
#         if ag.initial_position is None or ag.target is None:
#             failed_count += 1
#             continue
#         p = paths[aid]
#         # 找到达时间
#         at = -1
#         if p:
#             for t_idx in range(len(p)):
#                 if p[t_idx] == ag.target:
#                     at = t_idx
#                     break
                    
#         if at < 0:
#             failed_count += 1
#             score += T_max  # 失败吃满罚分
#         else:
#             score += at
#             ddl = getattr(ag, "deadline", max_timestep)
#             if at > ddl:
#                 score += 2 * (at - ddl)  # 迟到双倍罚分
                
#     # 给失败加上极大的权重，确保裁判永远偏好失败人数少的宇宙
#     return score + failed_count * 1000000




# ======================================================================
# get_path — 内存安全版本 V2
# ======================================================================

# 在文件最上方，和你的 debug = False 等全局变量放在一起，加上这行：
agent_h_maps = []

# 然后找到你的 get_path 函数，像下面这样修改：
def get_path(agents: List[EnvAgent], rail: GridTransitionMap, max_timestep: int):
    global agent_h_maps  # 声明使用全局变量
    _clear_all_caches()
    gc.collect()
    gp_start = time.time()

    n = len(agents)
    if n == 0:
        return []

    # MEM/CPU-FIX: 根据本实例 agent 数量调整 BFS 缓存上限
    _set_goal_cache_limit(n)

    # ==========================================================
    # OPT-ULTIMATE 1: 完美启发式预计算 (True Distance BFS)
    # 为每个 agent 预计算真实的铁路距离，让 A* 变成精准制导导弹！
    # ==========================================================
    agent_h_maps = []
    pred_graph = _build_rail_graph(rail) # 建立一次反向图
    
    for ag in agents:
        g = ag.target
        if g is None:
            agent_h_maps.append({})
            continue
        
        # 极简缓存，只存 (x, y, dir) -> dist
        dist_map = {}
        q = deque()
        for d in range(4):
            s = (g[0], g[1], d)
            dist_map[s] = 0
            q.append(s)
            
        while q:
            cur = q.popleft()
            cd = dist_map[cur]
            for p in pred_graph.get(cur, ()):
                if p not in dist_map:
                    dist_map[p] = cd + 1
                    q.append(p)
        agent_h_maps.append(dist_map)
        
    # 清理反向图释放内存，防止 OOM
    _RAIL_GRAPH_CACHE.clear()
    pred_graph = None
    gc.collect()
    # ==========================================================

    all_paths: List[List[Position]] = [[] for _ in range(n)]
    v_occ = defaultdict(set)
    e_occ = defaultdict(set)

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
            # 💡 这里非常关键：初始 Slack 计算也必须用刚才算好的真实距离！
            hv = agent_h_maps[aid].get((s[0], s[1], ag.initial_direction))
            if hv is None: 
                hv = _manhattan(s, g) # 兜底保护
            
            h_vals.append(hv)
            dl = ddl if ddl is not None else max_timestep
            deadlines.append(dl)
            slacks.append(dl - hv)

    # ---- 第一轮：按 slack 从小到大 ----
    order = sorted(range(n), key=lambda a: slacks[a])
    
    failed_set = set()

    for aid in order:
        ag = agents[aid]
        s, g = ag.initial_position, ag.target
        if s is None or g is None:
            all_paths[aid] = []
            continue
        planned = _plan_one(rail, s, ag.initial_direction, g, v_occ, e_occ,
                            max_timestep, _agent_id=aid, n_agents=n,
                            slack=slacks[aid])
        if not planned:
            failed_set.add(aid)
            all_paths[aid] = _pad_path([s], s, max_timestep)
            continue
        planned = _pad_path(planned, s, max_timestep)
        all_paths[aid] = planned
        _reserve(v_occ, e_occ, planned, max_timestep, goal=g)

    # ---- 第二轮：延迟出发 ----
    if failed_set:
        for aid in sorted(failed_set, key=lambda a: slacks[a]):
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
                failed_set.discard(aid)


 




    # ---- 方案D: blocker 交换 (OPT-V4: 增加 swap 预算) ----  
     
    if failed_set and (time.time() - gp_start) < 25:  # 超过 25 秒就不做交换了，直接下一轮
        swap_budget = min(len(failed_set), 10)        # 最多只尝试交换 10 次
        swap_tried = 0
        for aid in sorted(failed_set, key=lambda a: slacks[a]):
            if swap_tried >= swap_budget or (time.time() - gp_start) > 55:
                break
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue
            blocker = _find_blocker(aid, agents, all_paths, v_occ, rail, n)
            if blocker < 0 or blocker in failed_set:
                continue
            swap_tried += 1
            old_blocker_path = all_paths[blocker]
            bg = agents[blocker].target
            _unreserve(v_occ, e_occ, old_blocker_path, goal=bg)
            new_a = _plan_one(rail, s, ag.initial_direction, g, v_occ, e_occ,
                              max_timestep, _agent_id=aid, n_agents=n,
                              slack=slacks[aid])
            if not new_a:
                _reserve(v_occ, e_occ, old_blocker_path, max_timestep, goal=bg)
                continue
            new_a = _pad_path(new_a, s, max_timestep)
            _reserve(v_occ, e_occ, new_a, max_timestep, goal=g)
            bs = agents[blocker].initial_position
            new_b = _plan_one(rail, bs, agents[blocker].initial_direction, bg,
                              v_occ, e_occ, max_timestep, _agent_id=blocker,
                              n_agents=n, slack=slacks[blocker])
            if not new_b:
                new_b = _plan_with_delay(rail, bs, agents[blocker].initial_direction, bg,
                                         v_occ, e_occ, max_timestep, n_agents=n,
                                         slack=slacks[blocker], _agent_id=blocker)
            if new_b:
                new_b = _pad_path(new_b, bs, max_timestep)
                all_paths[aid] = new_a
                all_paths[blocker] = new_b
                _reserve(v_occ, e_occ, new_b, max_timestep, goal=bg)
                failed_set.discard(aid)
            else:
                _unreserve(v_occ, e_occ, new_a, goal=g)
                all_paths[aid] = _pad_path([s], s, max_timestep)
                _reserve(v_occ, e_occ, old_blocker_path, max_timestep, goal=bg)
                all_paths[blocker] = old_blocker_path

    # ---- 第三轮：反转顺序 (OPT-V5: Level6 也跑 — n<=150，控制 involved 规模) ----  
    if failed_set and len(failed_set) <= 45 and n <= 150 and (time.time() - gp_start) < 30: # 压缩到 30 秒
        involved = set(failed_set)
        for aid in list(failed_set):
            b = _find_blocker(aid, agents, all_paths, v_occ, rail, n)
            if b >= 0:
                involved.add(b)

        for aid in involved:
            _unreserve(v_occ, e_occ, all_paths[aid], goal=agents[aid].target)

        reorder = sorted(involved, key=lambda a: slacks[a])
        for aid in reorder:
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue
            p = _plan_one(rail, s, ag.initial_direction, g, v_occ, e_occ,
                          max_timestep, _agent_id=aid, n_agents=n,
                          slack=slacks[aid])
            if not p:
                p = _plan_with_delay(rail, s, ag.initial_direction, g,
                                     v_occ, e_occ, max_timestep, n_agents=n,
                                     slack=slacks[aid], _agent_id=aid)
            if p:
                p = _pad_path(p, s, max_timestep)
                all_paths[aid] = p
                _reserve(v_occ, e_occ, p, max_timestep, goal=g)
                failed_set.discard(aid)
            else:
                all_paths[aid] = _pad_path([s], s, max_timestep)
                _reserve(v_occ, e_occ, all_paths[aid], max_timestep, goal=g)

    # ---- 方案C+F: 两阶段重搜 (OPT-V4: 增加时间预算) ----
    phase2_budget = 12.0   # 只给 12 秒的预算！救不活直接放弃
    phase2_start = time.time()

    late_agents = []
    for aid in range(n):
        ag = agents[aid]
        if ag.initial_position is None or ag.target is None:
            continue
        p = all_paths[aid]
        if not p:
            continue
        at = _arrive_time(p, ag.target)
        if at < 0:
            continue
        if at > deadlines[aid] * 0.9:
            late_agents.append((aid, at))

    # 
    if late_agents:
        late_agents.sort(key=lambda x: slacks[x[0]])
        for aid, old_at in late_agents:
            if (time.time() - phase2_start) > phase2_budget:
                break
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue
            _unreserve(v_occ, e_occ, all_paths[aid], goal=g)
            replanned = _plan_one(rail, s, ag.initial_direction, g, v_occ, e_occ,
                                  max_timestep, _agent_id=aid, n_agents=n,
                                  slack=-1)
            if replanned:
                replanned = _pad_path(replanned, s, max_timestep)
                new_at = _arrive_time(replanned, g)
                if new_at >= 0 and new_at < old_at:
                    all_paths[aid] = replanned
                    _reserve(v_occ, e_occ, replanned, max_timestep, goal=g)
                else:
                    _reserve(v_occ, e_occ, all_paths[aid], max_timestep, goal=g)
            else:
                _reserve(v_occ, e_occ, all_paths[aid], max_timestep, goal=g)

    # ---- 方案E: fail agent 贪心前进 ----
    for aid in range(n):
        ag = agents[aid]
        if ag.initial_position is None or ag.target is None:
            continue
        p = all_paths[aid]
        at = _arrive_time(p, ag.target)
        if at >= 0:
            continue
        s, g = ag.initial_position, ag.target
        greedy = _greedy_move(rail, s, ag.initial_direction, g,
                              v_occ, e_occ, max_timestep)
        if greedy and len(greedy) > 1:
            greedy = _pad_path(greedy, s, max_timestep)
            all_paths[aid] = greedy

    # ---- OPT-V4/V5: solo 抢救 + 时间上限（避免 level_6/test_0 类 1000s+ plan time）----
    # 未完成 agent 的 SIC = max_timestep（2400），远比 penalty 可怕
    rescue_start = time.time()
    not_done = []
    for aid in range(n):
        ag = agents[aid]
        if ag.initial_position is None or ag.target is None:
            continue
        at = _arrive_time(all_paths[aid], ag.target)
        if at < 0:
            not_done.append(aid)

    # 
    if  not_done:
        not_done.sort(key=lambda a: slacks[a])
        elapsed_pre = time.time() - gp_start
        rescue_budget = 10.0  # 统一压缩到 10 秒
        if n >= 100:
            if elapsed_pre > 400:
                rescue_budget = 5.0
            elif elapsed_pre > 280:
                rescue_budget = 9.0
            # 大实例只抢救最紧急的一批，避免 150×solo×大搜索
            if len(not_done) > 45:
                not_done = not_done[:45]
        empty_v = defaultdict(set)
        empty_e = defaultdict(set)
        for aid in not_done:
            if (time.time() - rescue_start) > rescue_budget:
                break
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            solo = _plan_one(rail, s, ag.initial_direction, g, empty_v, empty_e,
                             max_timestep, _agent_id=aid, n_agents=1, slack=999,
                             fast_h=True)
            if solo:
                solo = _pad_path(solo, s, max_timestep)
                all_paths[aid] = solo

    # ---- OPT-V5/V6: 子集重规划 — 含「从未到达」+「路径到过终点但太晚（仿真易挂）」----
    # 原因：贪心可能让 _arrive_time>=0，但路径与全局冲突/过晚，评测 done 仍低；旧逻辑 still 为空则完全不跑
    






    # # ---- OPT-TIME: 迭代式大邻域搜索 (Iterative LNS) - 专门利用剩余的一小时算力！ ----
    # def _subset_candidates():
    #     out = []
    #     for aid in range(n):
    #         ag = agents[aid]
    #         if ag.initial_position is None or ag.target is None:
    #             continue
    #         at = _arrive_time(all_paths[aid], ag.target)
    #         ddl = deadlines[aid]
    #         # 0 代表完全失败 (Failed)，最优先抢救；1 代表严重迟到，次优先
    #         if at < 0:
    #             out.append((0, 10**9, aid))
    #         elif at > int(ddl * 0.92):
    #             out.append((1, at - ddl, aid))
    #     out.sort(key=lambda x: (x[0], -x[1]))
    #     return [t[2] for t in out]

    # # 把闲置的时间预算给足：Level 6 给 5 分钟，Level 4/5 给 2-3 分钟
    # lns_time_budget = 300.0 if n >= 100 else 150.0 
    
    # # 开始车轮战：最多抢救 8 轮，榨干多余算力
    # for lns_iter in range(8):
    #     if (time.time() - gp_start) > lns_time_budget:
    #         break
            
    #     still = _subset_candidates()
    #     if not still:
    #         break  # 如果所有人都按时到了，完美通关，直接提前结束！
            
    #     def _sub_order(aid):
    #         # 💡 核心机制：大盘依然尊重 slack 保证 deadline，但加入局部随机扰动
    #         # 只在这些死锁的车辆内部打乱顺序，让他们互相让路
    #         ag = agents[aid]
    #         at = _arrive_time(all_paths[aid], ag.target)
    #         return (0 if at < 0 else 1, slacks[aid] + random.randint(-20, 20))
            
    #     still.sort(key=_sub_order)
        
    #     # 限制每次重搜的规模，防止内存 OOM
    #     if n >= 100:
    #         current_batch = still[:45]
    #     else:
    #         current_batch = still[:25]
            
    #     v_sub = defaultdict(set)
    #     e_sub = defaultdict(set)
        
    #     # 💡 保护机制：将健康的、没迟到的车辆路径【彻底锁死】！
    #     # 绝不影响他们的 Deadline
    #     others = [a for a in range(n) if a not in current_batch]
    #     for aid in others:
    #         if all_paths[aid]:
    #             _reserve(v_sub, e_sub, all_paths[aid], max_timestep, goal=agents[aid].target)
                
    #     # 针对当前烂摊子进行重排
    #     for aid in current_batch:
    #         if (time.time() - gp_start) > lns_time_budget:
    #             break
    #         ag = agents[aid]
    #         s, g = ag.initial_position, ag.target
    #         if s is None or g is None:
    #             continue
                
    #         # 重新规划这些被卡住的车
    #         p = _plan_one(rail, s, ag.initial_direction, g, v_sub, e_sub,
    #                       max_timestep, _agent_id=aid, n_agents=n, slack=slacks[aid],
    #                       fast_h=(n >= 80))
    #         if not p:
    #             p = _plan_with_delay(rail, s, ag.initial_direction, g, v_sub, e_sub,
    #                                  max_timestep, n_agents=n, slack=slacks[aid], _agent_id=aid)
    #         if p:
    #             p = _pad_path(p, s, max_timestep)
    #             all_paths[aid] = p
    #             _reserve(v_sub, e_sub, p, max_timestep, goal=g)
                
    # ======================================================================





    # ---- OPT-ULTIMATE LNS: 破坏与重建 (Ruin & Recreate) ----
    import copy

    def _quick_eval(paths_to_eval):
        """光速裁判：只评估 Fail 数量和总迟到 Penalty，越低越好"""
        f_count, pen = 0, 0
        for aid in range(n):
            if not paths_to_eval[aid]: 
                f_count += 1
                continue
            ag = agents[aid]
            if ag.target is None: continue
            
            at = _arrive_time(paths_to_eval[aid], ag.target)
            if at < 0:
                f_count += 1
            else:
                dl = deadlines[aid]
                if at > dl:
                    pen += (at - dl)
        return f_count * 100000 + pen  # Fail 的权重极高，优先保证存活

    # 保存当前已知的最好状态
    best_all_paths = copy.deepcopy(all_paths)
    best_score = _quick_eval(best_all_paths)

    # 榨干 80 分钟闲置算力：大图单局给 5 分钟的反复破坏重建预算！
    lns_budget = 300.0 if n >= 100 else 120.0
    
    # 开启车轮战，最多循环 20 次（由于我们搜得快，大概率能跑完）
    for lns_iter in range(20):
        if (time.time() - gp_start) > lns_budget:
            break
            
        # 1. 挑出烂摊子（Failed 和 Late 的车辆）
        failed = [a for a in range(n) if agents[a].target is not None and _arrive_time(all_paths[a], agents[a].target) < 0]
        late = [a for a in range(n) if agents[a].target is not None and 0 <= _arrive_time(all_paths[a], agents[a].target) > deadlines[a]]
        
        if not failed and not late:
            break # 0 失败 0 迟到，直接完美通关！
            
        ruin_set = set(failed + late)
        
        # 2. 💡 核心机制：随机拖无辜的“健康车辆”下水！
        # 强行破坏 20% 健康车辆的路径，逼迫他们把主干道让出来！
        healthy = [a for a in range(n) if a not in ruin_set and agents[a].target is not None]
        num_to_ruin = min(len(healthy), max(5, int(n * 0.20))) # 撕毁 20%
        if num_to_ruin > 0:
            ruin_set.update(random.sample(healthy, num_to_ruin))
            
        ruin_list = list(ruin_set)
        
        # 3. 重新决定这些车辆的发车顺序
        # Failed 最先走，其次是迟到的，最后是被无辜拖下水的，且加入高强度随机扰动
        def ruin_sort_key(aid):
            status = 0 if aid in failed else (1 if aid in late else 2)
            return (status, slacks[aid] + random.randint(-80, 80))
        ruin_list.sort(key=ruin_sort_key)
        
        # 4. 把剩下那些没被撕毁的健康车辆锁死在时间表里
        v_sub = defaultdict(set)
        e_sub = defaultdict(set)
        for aid in range(n):
            if aid not in ruin_set and all_paths[aid]:
                _reserve(v_sub, e_sub, all_paths[aid], max_timestep, goal=agents[aid].target)
                
        # 5. 对废墟中的车辆进行重新规划！
        new_paths_for_this_iter = copy.deepcopy(all_paths)
        for aid in ruin_list:
            if (time.time() - gp_start) > lns_budget: break
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None: continue
            
            p = _plan_one(rail, s, ag.initial_direction, g, v_sub, e_sub,
                          max_timestep, _agent_id=aid, n_agents=n, slack=slacks[aid],
                          fast_h=False) # 坚持使用真实距离
            if not p:
                p = _plan_with_delay(rail, s, ag.initial_direction, g, v_sub, e_sub,
                                     max_timestep, n_agents=n, slack=slacks[aid], _agent_id=aid)
            if p:
                p = _pad_path(p, s, max_timestep)
                _reserve(v_sub, e_sub, p, max_timestep, goal=g)
            else:
                p = _pad_path([s], s, max_timestep)
                _reserve(v_sub, e_sub, p, max_timestep, goal=g)
                
            new_paths_for_this_iter[aid] = p
            
        # 6. 💡 优胜劣汰 (Accept or Reject)
        current_score = _quick_eval(new_paths_for_this_iter)
        if current_score < best_score:
            # 这个新宇宙更好！Fail 变少了！我们接受它！
            best_score = current_score
            best_all_paths = copy.deepcopy(new_paths_for_this_iter)
            all_paths = copy.deepcopy(best_all_paths)
        else:
            # 改得更糟了，拒绝！恢复上一次的好状态，下一轮重试其他扰动！
            all_paths = copy.deepcopy(best_all_paths)

    # 最终采用得分最好的那套路径
    all_paths = best_all_paths
    # ======================================================================










    # OPT-V5: greedy/solo/subset 改过路径后必须重建 reservation，否则 repair 在错误表上工作
    v_occ, e_occ = _rebuild_reservations(all_paths, agents, n, max_timestep)

    # ---- 验证 + 修复（最多 2 轮）----
    # OPT-V6: 必须用完整 horizon 检测顶点/边冲突。active_end+10 会漏掉中后期冲突，
    # 导致「静态路径看起来能到终点」但与其他 agent 时空冲突 → 仿真 done 低、分数不变。
    check_horizon = max_timestep + 1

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

        for aid in conflict_agents:
            _unreserve(v_occ, e_occ, all_paths[aid], goal=agents[aid].target)

        for aid in sorted(conflict_agents, key=lambda a: slacks[a]):
            ag = agents[aid]
            s, g = ag.initial_position, ag.target
            if s is None or g is None:
                continue
            replanned = _plan_one(rail, s, ag.initial_direction, g, v_occ, e_occ,
                                  max_timestep, _agent_id=aid, n_agents=n,
                                  slack=slacks[aid])
            if not replanned:
                replanned = _plan_with_delay(rail, s, ag.initial_direction, g,
                                             v_occ, e_occ, max_timestep,
                                             n_agents=n, slack=slacks[aid],
                                             _agent_id=aid)
            if replanned:
                replanned = _pad_path(replanned, s, max_timestep)
            else:
                replanned = _pad_path([s], s, max_timestep)
            all_paths[aid] = replanned
            _reserve(v_occ, e_occ, replanned, max_timestep, goal=g)

    # MEM-FIX-V2: get_path 完成后释放 reservation 内存
    del v_occ, e_occ
    gc.collect()

    return all_paths

# ======================================================================
# CPU/MEM-FIX-V3: 轻量 reservation 构建（只 reserve current_timestep 之后的部分）
# ======================================================================

def _reserve_from(v_occ, e_occ, path: List[Position], start_t: int, goal: Position = None):
    """只 reserve path 从 start_t 开始的部分，跳过已经过去的时间步。"""
    if not path:
        return
    arrive_t = len(path)
    if goal is not None:
        for t_idx in range(len(path)):
            if path[t_idx] == goal:
                arrive_t = t_idx + 1
                break
    for t in range(max(start_t, 0), min(arrive_t, len(path))):
        v = path[t]
        if v is not None:
            v_occ[t].add(v)
    for t in range(max(start_t, 0), min(arrive_t, len(path)) - 1):
        a, b = path[t], path[t + 1]
        if a is not None and b is not None and a != b:
            e_occ[t].add((a, b))

# ======================================================================
# replan — CPU/MEM-FIX-V3: 极速 replan
# - reservation 只构建 current_timestep 之后的部分
# - _plan_one 内部用更小 MAX_STATES（通过 replan 标记）
# - 延迟重试减少到 2 次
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
    affected = set(new_malfunction_agents) | set(failed_agents)

    # ======================================================================
    # OPT-BUGFIX: 修复 Malfunction 导致的连环追尾死锁 (Cascading Detection)
    # ======================================================================
    if affected:
        # 1. 建立一个快速查找表，记录正常 agent 在未来时间步打算去哪个坐标
        # 格式: (time, pos) -> agent_id
        normal_future_occ = {}
        for aid in range(n):
            if aid not in affected:
                p = existing_paths[aid]
                if not p:
                    continue
                g = agents[aid].target
                arrive_t = len(p)
                if g is not None:
                    for t_idx in range(len(p)):
                        if p[t_idx] == g:
                            arrive_t = t_idx + 1
                            break
                # 记录从当前时间开始的未来占用
                for t in range(max(current_timestep, 0), min(arrive_t, len(p))):
                    if p[t] is not None:
                        normal_future_occ[(t, p[t])] = aid

        # 2. 检查故障 agent 原地停留期间，是否挡住了正常的 agent
        cascaded_affected = set()
        for mal_aid in new_malfunction_agents:
            ag = agents[mal_aid]
            actual_pos = ag.position or ag.initial_position
            if actual_pos is None:
                continue
            
            # 获取故障停留时长
            mal = getattr(ag, "malfunction_data", None)
            extra_wait = max(0, int(mal.get("malfunction", 0))) if isinstance(mal, dict) else 0

            # 检查故障停留的这段时间内，有没有正常 agent 原计划路过这里
            # 多检查 1 个 timestep 以确保安全裕度
            for t in range(current_timestep, current_timestep + extra_wait + 1):
                if (t, actual_pos) in normal_future_occ:
                    blocked_aid = normal_future_occ[(t, actual_pos)]
                    cascaded_affected.add(blocked_aid)

        # 3. 将被挡住的正常 agent 也强制加入重规划列表！
        affected.update(cascaded_affected)
    # ======================================================================

    if not affected:
        new_paths = []
        for aid in range(n):
            s = agents[aid].initial_position or (0, 0)
            new_paths.append(_pad_path(existing_paths[aid], s, max_timestep))
        return new_paths

    new_paths: List[List[Position]] = list(existing_paths)

    # CPU-FIX-V3: 只构建 current_timestep 之后的 reservation
    v_occ = defaultdict(set)
    e_occ = defaultdict(set)
    for aid in range(n):
        if aid not in affected:
            g = agents[aid].target
            _reserve_from(v_occ, e_occ, existing_paths[aid], current_timestep, goal=g)
    
   

    def _remaining_slack(aid):
        ag = agents[aid]
        ddl = getattr(ag, "deadline", None)
        if ddl is None:
            ddl = max_timestep
        actual_pos = ag.position or ag.initial_position
        if actual_pos is None or ag.target is None:
            return max_timestep
        remaining_h = _h_fast(actual_pos, ag.target)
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
            _reserve_from(v_occ, e_occ, new_paths[aid], current_timestep, goal=ag.target)
            continue

        cur_dir = ag.direction if getattr(ag, "direction", None) is not None else ag.initial_direction

        ddl = getattr(ag, "deadline", None)
        if ddl is None:
            ddl = max_timestep
        remaining_h = _h_fast(actual_pos, ag.target)
        replan_slack = ddl - replan_start_t - remaining_h

        # OPT-V4: replan 用 n_agents=150 触发 n>=100 档（MAX_EXPAND=30000）
        # 但单次 replan 只规划少量 affected agents，内存可控
        replan_n = 150

        suffix = _plan_one(rail, actual_pos, cur_dir, ag.target,
                           v_occ, e_occ,
                           remaining, t_offset=replan_start_t, _agent_id=aid,
                           n_agents=replan_n, slack=replan_slack,
                           is_replan=True)

        # CPU-FIX-V3: replan 延迟重试减少到 2 次
        if not suffix:
            for delay in [5, 20]:
                if delay >= remaining:
                    break
                wait_extra = [actual_pos] * delay
                sub_remaining = remaining - delay
                suffix = _plan_one(rail, actual_pos, cur_dir, ag.target,
                                   v_occ, e_occ,
                                   sub_remaining, t_offset=replan_start_t + delay,
                                   _agent_id=aid, n_agents=replan_n,
                                   slack=max(0, replan_slack - delay),
                                   is_replan=True)
                if suffix:
                    wait_tail = wait_tail + wait_extra
                    break

        if not suffix:
            suffix = []

        stitched = prefix + wait_tail + suffix
        new_paths[aid] = _pad_path(stitched, actual_pos, max_timestep)
        _reserve_from(v_occ, e_occ, new_paths[aid], current_timestep, goal=ag.target)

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
