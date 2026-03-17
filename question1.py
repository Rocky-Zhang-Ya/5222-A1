"""
This is the python script for question 1. In this script, you are required to implement a single agent path-finding algorithm
"""
from lib_piglet.utils.tools import eprint
import glob, os, sys
import heapq  # 用于 A* 的优先队列

#import necessary modules that this python scripts need.
try:
    from flatland.core.transition_map import GridTransitionMap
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
# Reimplementing the content in get_path() function.
#
# Return a list of (x,y) location tuples which connect the start and goal locations.
#########################


# This function return a list of location tuple as the solution.
# @param start A tuple of (x,y) coordinates
# @param start_direction An Int indicate direction.
# @param goal A tuple of (x,y) coordinates
# @param rail The flatland railway GridTransitionMap
# @param max_timestep The max timestep of this episode.
# @return path A list of (x,y) tuple.
def get_path(start: tuple, start_direction: int, goal: tuple, rail: GridTransitionMap, max_timestep: int):
    ############
    # Below is an dummy path finding implementation,
    # which always choose the first available transition of current state.
    # result in few agents done, large SIC, high p_score, low f_score.
    ############
    # path = []
    # loc = start
    # direction = start_direction
    # for t in range(0, int(max_timestep/10)):
    #     path.append(loc)
    #     if loc == goal:
    #         break;
    #     valid_transitions = rail.get_transitions(loc[0],loc[1],direction)
    #     for i in range(0,len(valid_transitions)):
    #         if valid_transitions[i]:
    #             new_x=loc[0]
    #             new_y=loc[1]
    #             action = i
    #             if action == Directions.NORTH:
    #                 new_x -= 1
    #             elif action == Directions.EAST:
    #                 new_y += 1
    #             elif action == Directions.SOUTH:
    #                 new_x += 1
    #             elif action == Directions.WEST:
    #                 new_y -= 1
    #             loc = (new_x,new_y)
    #             direction = action
    #             break;
    # return path

    # use A* to find the path
    # deccrease the failed agents and the completed agents SIC

    def _heuristic(pos: tuple, goal: tuple) -> int:
        # use manhattan distance as the heuristic
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    def _move(pos: tuple, direction: int) -> tuple:
        # according to the direction, return the next position
        x, y = pos[0], pos[1]
        if direction == Directions.NORTH:
            return (x - 1, y)
        elif direction == Directions.EAST:
            return (x, y + 1)
        elif direction == Directions.SOUTH:
            return (x + 1, y)
        else:  # Directions.WEST
            return (x, y - 1)

    # define the state, the successor of the same grid with different next direction
    start_state = (start[0], start[1], start_direction)

    # defihe the unique id for the state
    autoincre_id = [0]
    # push the state to the priority queue
    def _push(pq, g, state, path):
        x, y, d = state
        h = _heuristic((x, y), goal)
        autoincre_id[0] += 1
        heapq.heappush(pq, (g + h, autoincre_id[0], g, state, path))

    # define the open list
    open_heap = []
    _push(open_heap, 0, start_state, [start])
    # define the closed list
    closed = set()  # the states that have been expanded

    while open_heap:
        f, _, g, (x, y, d), path = heapq.heappop(open_heap)
        state = (x, y, d)
        if state in closed:
            continue
        closed.add(state)
        # if the state is the goal, return the path
        if (x, y) == goal:
            return path
        # if the timestep is greater than the max timestep, continue
        if g >= max_timestep:
            continue
        valid_transitions = rail.get_transitions(x, y, d)
        # for each valid transition, push the new state to the open list
        for action in range(len(valid_transitions)):
            if not valid_transitions[action]:
                continue
            new_pos = _move((x, y), action)
            new_state = (new_pos[0], new_pos[1], action)
            # if the new state is in the closed list, continue
            if new_state in closed:
                continue
            # update the path
            new_path = path + [new_pos]
            # push the new state to the open list
            _push(open_heap, g + 1, new_state, new_path)

    # if the path is not found, return the start position
    return path if path else [start]


#########################
# You should not modify codes below, unless you want to modify test_cases to test specific instance. You can read it know how we ran flatland environment.
########################
# if __name__ == "__main__":
#     if len(sys.argv) > 1:
#         remote_evaluator(get_path,sys.argv)
#     else:
#         script_path = os.path.dirname(os.path.abspath(__file__))
#         test_cases = glob.glob(os.path.join(script_path,"single_test_case/level*_test_*.pkl"))
#         if test_single_instance:
#             test_cases = glob.glob(os.path.join(script_path,"single_test_case/level{}_test_{}.pkl".format(level, test)))
#         test_cases.sort()
#         evaluator(get_path,test_cases,debug,visualizer,1)



















