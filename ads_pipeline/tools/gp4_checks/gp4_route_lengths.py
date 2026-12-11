"""GP4 scratch: A* length of each rig's route vs the page's table."""
import time

import yaml

from ads_pipeline.planner_core import astar_waypoints
from ads_pipeline.route_graph import RouteGraph

g = RouteGraph.from_xodr('ads_pipeline/maps/Town01.xodr')
for rig in 'ABCDE':
    r = yaml.safe_load(open(f'routes/{rig}.yaml'))
    t = time.time()
    p, n = astar_waypoints(g, g.nearest(*r['start_xy']), g.nearest(*r['goal_xy']))
    length = sum(g.cost(a, b) for a, b in zip(p, p[1:]))
    print(f"rig {rig}: {length:.1f} m (page {r['length_m']}), {len(p)} nodes, "
          f"{n} expanded, {1000 * (time.time() - t):.0f} ms")
