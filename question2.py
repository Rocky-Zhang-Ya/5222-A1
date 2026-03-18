"""
This is the python script for question 2. In this script, you are required to implement a multi-agent path-finding algorithm with basic scheduling.
"""

from lib_piglet.utils.tools import eprint
import glob, os, sys
import heapq  # 用于带时间维度的优先队列搜索
from collections import defaultdict, deque  # MOD-Q2: reservation table + BFS 启发式


#import necessary modules that this python scripts need.
try:
    from flatland.core.transition_map import GridTransitionMap
    from flatland.utils.controller import get_action, Train_Actions, Directions, check_conflict, path_controller, evaluator, remote_evaluator
except Exception as e:
    eprint("Cannot load flatland modules!", e)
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
# Reimplementing the content in get_path() function.
#
# Return a list of (x,y) location tuples which connect the start and goal locations.
# The path should avoid conflicts with existing paths.
#########################

# MOD-Q2: 全局缓存轨道前驱图与 BFS 距离表，避免每个 agent 重复构建
_RAIL_PRED_CACHE = {}   # rail_id -> pred_map
_BFS_DIST_CACHE = {}    # (rail_id, goal) -> bfs_dist dict

def _get_pred_map(rail):
    rk = id(rail)
    if rk in _RAIL_PRED_CACHE:
        return _RAIL_PRED_CACHE[rk]
    def _adv(pos, heading):
        x, y = pos
        if heading == 0: return (x - 1, y)
        if heading == 1: return (x, y + 1)
        if heading == 2: return (x + 1, y)
        return (x, y - 1)
    pred = defaultdict(list)
    h_r = getattr(rail, "height", 0)
    w_r = getattr(rail, "width", 0)
    for rx in range(h_r):
        for ry in range(w_r):
            for rd in range(4):
                tr = rail.get_transitions(rx, ry, rd)
                if not tr:
                    continue
                for nd in range(len(tr)):
                    if not tr[nd]:
                        continue
                    npos = _adv((rx, ry), nd)
                    pred[(npos[0], npos[1], nd)].append((rx, ry, rd))
    _RAIL_PRED_CACHE[rk] = pred
    return pred

def _get_bfs_dist(rail, goal):
    rk = id(rail)
    ck = (rk, goal)
    if ck in _BFS_DIST_CACHE:
        return _BFS_DIST_CACHE[ck]
    pred = _get_pred_map(rail)
    dist = {}
    q = deque()
    gx, gy = goal
    for gd in range(4):
        s = (gx, gy, gd)
        dist[s] = 0
        q.append(s)
    while q:
        cur = q.popleft()
        cd = dist[cur]
        for prev in pred.get(cur, ()):
            if prev not in dist:
                dist[prev] = cd + 1
                q.append(prev)
    _BFS_DIST_CACHE[ck] = dist
    return dist

# This function return a list of location tuple as the solution.
# @param start A tuple of (x,y) coordinates
# @param start_direction An Int indicate direction.
# @param goal A tuple of (x,y) coordinates
# @param rail The flatland railway GridTransitionMap
# @param agent_id The id of given agent
# @param existing_paths A list of lists of locations indicate existing paths. The index of each location is the time that
# @param max_timestep The max timestep of this episode.
# @return path A list of (x,y) tuple.
def get_path(start: tuple, start_direction: int, goal: tuple, rail: GridTransitionMap, agent_id: int, existing_paths: list, max_timestep: int):
    
    ############
    # Below is an dummy path finding implementation,
    # which always choose the first available transition of current state, do simple conflict detection.
    # result in few agents done, large SIC, high p_score, low f_score.
    ############ 
   
    # path = []
    # loc = start
    # direction = start_direction
    # for t in range(0, int(max_timestep/10)):
    #     path.append(loc)
    #     if loc == goal:
    #         break
    #     valid_transitions = rail.get_transitions(loc[0], loc[1], direction)
    #     for i in range(0, len(valid_transitions)):
    #         if valid_transitions[i]:
    #             new_x = loc[0]
    #             new_y = loc[1]
    #             action = i
    #             if action == Directions.NORTH:
    #                 new_x -= 1
    #             elif action == Directions.EAST:
    #                 new_y += 1
    #             elif action == Directions.SOUTH:
    #                 new_x += 1
    #             elif action == Directions.WEST:
    #                 new_y -= 1
    #
    #             conflict = False
    #             for p in existing_paths:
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
    #
    #             loc = (new_x, new_y)
    #             direction = action
    #             break
    # return path


    # =====================================================================
    # 旧版 A*（保留为注释 —— 有两个性能瓶颈：
    #   1. check_conflict 遍历所有 existing_paths → O(N) per expand
    #   2. path + [next_pos] 每次拷贝整条路径 → O(L²) 内存/时间
    # =====================================================================
    # def heuristic(pos, goal_pos):
    #     return abs(pos[0] - goal_pos[0]) + abs(pos[1] - goal_pos[1])
    # def move(pos, direction):
    #     x, y = pos
    #     if direction == Directions.NORTH: return (x - 1, y)
    #     if direction == Directions.EAST:  return (x, y + 1)
    #     if direction == Directions.SOUTH: return (x + 1, y)
    #     return (x, y - 1)
    # def existing_pos_at_time(path, t):
    #     if not path: return None
    #     return path[t] if t < len(path) else path[-1]
    # def check_conflict(curr_pos, next_pos, t):
    #     for p in existing_paths:
    #         if not p: continue
    #         other_t = existing_pos_at_time(p, t)
    #         other_t1 = existing_pos_at_time(p, t + 1)
    #         if other_t1 is not None and other_t1 == next_pos: return True
    #         if other_t is not None and other_t1 is not None and other_t == next_pos and other_t1 == curr_pos: return True
    #     return False
    # start_state = (start[0], start[1], start_direction, 0)
    # open_heap = []; autoincre_id = 0
    # def push_state(g_cost, state, path):
    #     nonlocal autoincre_id
    #     x, y, d, t = state; h = heuristic((x, y), goal); f = g_cost + h
    #     autoincre_id += 1; heapq.heappush(open_heap, (f, autoincre_id, g_cost, state, path))
    # closed = set(); push_state(0, start_state, [start])
    # while open_heap:
    #     f, _, g, (x, y, d, t), path = heapq.heappop(open_heap)
    #     state = (x, y, d, t)
    #     if state in closed: continue
    #     closed.add(state)
    #     if (x, y) == goal: return path
    #     if t >= max_timestep: continue
    #     curr_pos = (x, y)
    #     if not check_conflict(curr_pos, curr_pos, t):
    #         ns = (curr_pos[0], curr_pos[1], d, t + 1)
    #         if ns not in closed: push_state(g + 1, ns, path + [curr_pos])
    #     valid_transitions = rail.get_transitions(x, y, d)
    #     for action in range(len(valid_transitions)):
    #         if not valid_transitions[action]: continue
    #         nxt = move(curr_pos, action)
    #         if check_conflict(curr_pos, nxt, t): continue
    #         ns = (nxt[0], nxt[1], action, t + 1)
    #         if ns in closed: continue
    #         push_state(g + 1, ns, path + [nxt])
    # return []

    # =====================================================================
    # MOD-Q2: 优化版 A*（四大改进，解决 level5/6 超时问题）
    #   改进1: Reservation Table — existing_paths 预处理为 dict，冲突检测 O(1)
    #   改进2: 父指针回溯 — 不在堆里存 path，到达目标后沿 parent 重建
    #   改进3: BFS 真实距离启发式 — 沿轨道反向 BFS 预计算到 goal 的最短距离
    #   改进4: 自适应加权 A* — agent 多时加大权重加速搜索
    # =====================================================================

    # --- 改进1: 构建 Reservation Table（O(1) 冲突检测）---
    v_occ = defaultdict(set)   # v_occ[t] = set of occupied (x,y)
    e_occ = defaultdict(set)   # e_occ[t] = set of (from_pos, to_pos) 被占用的边
    parked = {}                # pos -> 最早停靠时间（t >= parked[pos] 时该位置被永久占用）
    for p in existing_paths:
        if not p:
            continue
        for t_idx in range(len(p)):
            if p[t_idx] is not None:
                v_occ[t_idx].add(p[t_idx])
        last = p[-1]
        if last is not None:
            t_park = len(p) - 1
            if last not in parked or t_park < parked[last]:
                parked[last] = t_park
        for t_idx in range(len(p) - 1):
            a, b = p[t_idx], p[t_idx + 1]
            if a is not None and b is not None:
                e_occ[t_idx].add((a, b))

    def has_conflict(cur_pos, nxt_pos, t):
        occ_set = v_occ.get(t + 1)
        if occ_set is not None and nxt_pos in occ_set:
            return True
        pk_t = parked.get(nxt_pos)
        if pk_t is not None and t + 1 >= pk_t:
            return True
        edge_set = e_occ.get(t)
        if edge_set is not None and (nxt_pos, cur_pos) in edge_set:
            return True
        return False

    # --- 改进3: BFS 轨道真实距离启发式（使用全局缓存）---
    def _advance(pos, heading):
        x, y = pos
        if heading == Directions.NORTH: return (x - 1, y)
        if heading == Directions.EAST:  return (x, y + 1)
        if heading == Directions.SOUTH: return (x + 1, y)
        return (x, y - 1)

    bfs_dist = _get_bfs_dist(rail, goal)

    def h_val(pos, d):
        man = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        rd = bfs_dist.get((pos[0], pos[1], d))
        if rd is not None:
            return max(rd, man)
        return man

    # --- 改进4: 自适应加权 ---
    n_existing = len(existing_paths)
    if n_existing >= 100:
        W = 1.4
    elif n_existing >= 30:
        W = 1.3
    else:
        W = 1.0

    # --- 改进2: 父指针回溯 A* ---
    sk = (start[0], start[1], start_direction, 0)
    best_g = {sk: 0}
    parent = {}
    open_heap = []
    heapq.heappush(open_heap, (W * h_val(start, start_direction), 0, start[0], start[1], start_direction, 0))

    base_h = h_val(start, start_direction)
    local_horizon = min(max_timestep, base_h * 5 + 80)

    while open_heap:
        f, g, x, y, d, t = heapq.heappop(open_heap)
        key = (x, y, d, t)
        if best_g.get(key, 10**18) != g:
            continue

        if (x, y) == goal:
            rev = []
            cur_key = key
            while True:
                rev.append((cur_key[0], cur_key[1]))
                if cur_key == sk:
                    break
                cur_key = parent[cur_key]
            rev.reverse()
            return rev

        if t >= local_horizon:
            continue

        cur_pos = (x, y)

        # wait
        if not has_conflict(cur_pos, cur_pos, t):
            nk = (x, y, d, t + 1)
            ng = g + 1
            if ng < best_g.get(nk, 10**18):
                best_g[nk] = ng
                parent[nk] = key
                heapq.heappush(open_heap, (ng + W * h_val(cur_pos, d) + 0.05, ng, x, y, d, t + 1))

        # move
        valid_transitions = rail.get_transitions(x, y, d)
        for action in range(len(valid_transitions)):
            if not valid_transitions[action]:
                continue
            nxt = _advance(cur_pos, action)
            if has_conflict(cur_pos, nxt, t):
                continue
            nk = (nxt[0], nxt[1], action, t + 1)
            ng = g + 1
            if ng < best_g.get(nk, 10**18):
                best_g[nk] = ng
                parent[nk] = key
                heapq.heappush(open_heap, (ng + W * h_val(nxt, action), ng, nxt[0], nxt[1], action, t + 1))

    return []


#########################
# You should not modify codes below, unless you want to modify test_cases to test specific instance. You can read it know how we ran flatland environment.
########################
if __name__ == "__main__":
    if len(sys.argv) > 1:
        remote_evaluator(get_path,sys.argv)
    else:
        script_path = os.path.dirname(os.path.abspath(__file__))
        test_cases = glob.glob(os.path.join(script_path,"multi_test_case/level*_test_*.pkl"))
        if test_single_instance:
            test_cases = glob.glob(os.path.join(script_path,"multi_test_case/level{}_test_{}.pkl".format(level, test)))
        test_cases.sort()
        evaluator(get_path,test_cases,debug,visualizer,2)


















