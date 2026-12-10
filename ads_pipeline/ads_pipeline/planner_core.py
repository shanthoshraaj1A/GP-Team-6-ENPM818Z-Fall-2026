"""GP4 Task 2: the route planner's search and its two re-planning triggers.

The graph is route_graph.RouteGraph: neighbors(i) gives the open edges out
of node i with their costs, xy[i] each node's map position.
"""
import heapq
import itertools
import math

import numpy as np


def astar_waypoints(graph, start, goal, max_nodes=10000):
    """YOURS. A* from node start to node goal on graph (route_graph.RouteGraph:
    neighbors(i) gives [(j, cost)], xy[i] the node's map position). Use the
    straight-line distance to the goal as the heuristic. Return (path,
    expanded): the node list from start to goal, or None when no route exists
    or after max_nodes expansions; and how many nodes you expanded.
    """
    xy = graph.xy
    # Straight-line distance from every node to the goal, once. Every edge
    # costs at least the straight line between its ends, so the heuristic
    # never overestimates and the first time the goal is popped its route is
    # the shortest.
    h = np.hypot(xy[:, 0] - xy[goal, 0], xy[:, 1] - xy[goal, 1])
    tie = itertools.count()          # equal f: first pushed, first popped
    frontier = [(float(h[start]), next(tie), start)]
    g = {start: 0.0}                 # best known cost from start
    parent = {start: None}
    closed = set()
    expanded = 0
    while frontier:
        _, _, i = heapq.heappop(frontier)
        if i in closed:              # a stale entry: i was reached cheaper
            continue
        if i == goal:
            path = [i]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1], expanded
        if expanded >= max_nodes:    # search budget used up
            return None, expanded
        closed.add(i)
        expanded += 1
        for j, cost in graph.neighbors(i):
            if j in closed:
                continue
            cand = g[i] + cost
            if cand < g.get(j, math.inf):
                g[j] = cand
                parent[j] = i
                heapq.heappush(frontier, (cand + float(h[j]), next(tie), j))
    return None, expanded            # goal not reachable on the open edges


def obstacle_on_path(path_xy, objects_xy, clearance):
    """YOURS. Trigger 1: True when any object's center is within clearance meters of
    any waypoint of the path.
    """
    path = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    objs = np.asarray(objects_xy, dtype=float).reshape(-1, 2)
    if len(path) == 0 or len(objs) == 0:
        return False
    d = np.hypot(objs[:, None, 0] - path[None, :, 0], objs[:, None, 1] - path[None, :, 1])
    return bool((d <= clearance).any())


def off_path(path_xy, car_xy, max_deviation):
    """YOURS. Trigger 2: True when the car is more than max_deviation meters from the
    nearest waypoint of the path.
    """
    path = np.asarray(path_xy, dtype=float).reshape(-1, 2)
    if len(path) == 0:               # no route: no waypoint near the car either
        return True
    d = np.hypot(path[:, 0] - car_xy[0], path[:, 1] - car_xy[1])
    return bool(d.min() > max_deviation)


class Hysteresis:
    """Given. Turns a trigger into re-plans: a re-plan when the trigger fires,
    then none until the trigger has been false for clear_s seconds. Without
    it, an object that stays near the new route too would start a new
    search at every check."""

    def __init__(self, clear_s=1.0):
        self.clear_s = clear_s
        self.armed = True
        self.clear_since = None

    def should_replan(self, triggered, t):
        if triggered:
            self.clear_since = None
            if self.armed:
                self.armed = False
                return True
            return False
        if self.clear_since is None:
            self.clear_since = t
        if t - self.clear_since >= self.clear_s:
            self.armed = True
        return False
