"""
This is the python script for question 2. In this script, you are required to implement a multi-agent path-finding algorithm with basic scheduling.
"""

from lib_piglet.utils.tools import eprint
import glob, os, sys
import heapq  # 用于带时间维度的优先队列搜索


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


    # use A* to find the path that is no conflict with the existing paths
    # otherwise return the empty list
    # deccrease the failed agents and the completed agents SIC


    # use manhattan distance as the heuristic
    def heuristic(pos: tuple, goal_pos: tuple) -> int:
        
        return abs(pos[0] - goal_pos[0]) + abs(pos[1] - goal_pos[1])

    # according to the direction, return the next position
    def move(pos: tuple, direction: int) -> tuple:
        
        x, y = pos
        if direction == Directions.NORTH:
            return (x - 1, y)
        if direction == Directions.EAST:
            return (x, y + 1)
        if direction == Directions.SOUTH:
            return (x + 1, y)
        # WEST
        return (x, y - 1)

    # according to the path and the time, return the position of the agent at the time
    # if the time is greater than the length of the path, return the last position of the path
    def existing_pos_at_time(path: list, t: int):

        if not path:
            return None
        if t < len(path):
            return path[t]
        return path[-1]

    # check if the next position is conflict with the existing paths
    # if the next position is conflict with the existing paths, return True
    # dectect two types of conflicts: same position conflict and opposite conflict
    def check_conflict(curr_pos: tuple, next_pos: tuple, t: int) -> bool:
        
        
        for p in existing_paths:
            if not p:
                continue
            other_t = existing_pos_at_time(p, t)
            other_t1 = existing_pos_at_time(p, t + 1)
            # same position conflict
            if other_t1 is not None and other_t1 == next_pos:
                return True
            # opposite conflict
            if (
                other_t is not None
                and other_t1 is not None
                and other_t == next_pos
                and other_t1 == curr_pos
            ):
                return True
        return False

    # define the start state as (x, y, direction, time)
    start_state = (start[0], start[1], start_direction, 0)

    # define the open list as a priority queue
    open_heap = []
    autoincre_id = 0
    # push the state to the priority queue
    def push_state(g_cost: int, state, path: list):
        nonlocal autoincre_id
        x, y, d, t = state
        h = heuristic((x, y), goal)
        f = g_cost + h
        autoincre_id += 1
        heapq.heappush(open_heap, (f, autoincre_id, g_cost, state, path))

    # define the closed list as a set
    closed = set()

    # push the start state to the open list
    push_state(0, start_state, [start])

    while open_heap:
        f, _, g, (x, y, d, t), path = heapq.heappop(open_heap)
        state = (x, y, d, t)
        # if the state is in the closed list, continue
        if state in closed:
            continue
        closed.add(state)

        # if the state is the goal, return the path
        if (x, y) == goal:
            return path

        # if the time is greater than the max timestep, continue
        if t >= max_timestep:
            continue
        # get the current position
        curr_pos = (x, y)

        # check the conflict of the next position is wait action
        next_pos_is_wait = curr_pos
        if not check_conflict(curr_pos, next_pos_is_wait, t):
            next_state = (next_pos_is_wait[0], next_pos_is_wait[1], d, t + 1)
            if next_state not in closed:
                push_state(g + 1, next_state, path + [next_pos_is_wait])

        # check the conflict of the next position is move action
        valid_transitions = rail.get_transitions(x, y, d)
        for action in range(len(valid_transitions)):
            if not valid_transitions[action]:
                continue
            next_pos = move(curr_pos, action)
            if check_conflict(curr_pos, next_pos, t):
                continue
            next_state = (next_pos[0], next_pos[1], action, t + 1)
            if next_state in closed:
                continue
            push_state(g + 1, next_state, path + [next_pos])

    # failed to find the path, return the empty list
    return []


#########################
# You should not modify codes below, unless you want to modify test_cases to test specific instance. You can read it know how we ran flatland environment.
########################
# if __name__ == "__main__":
#     if len(sys.argv) > 1:
#         remote_evaluator(get_path,sys.argv)
#     else:
#         script_path = os.path.dirname(os.path.abspath(__file__))
#         test_cases = glob.glob(os.path.join(script_path,"multi_test_case/level*_test_*.pkl"))
#         if test_single_instance:
#             test_cases = glob.glob(os.path.join(script_path,"multi_test_case/level{}_test_{}.pkl".format(level, test)))
#         test_cases.sort()
#         evaluator(get_path,test_cases,debug,visualizer,2)


















