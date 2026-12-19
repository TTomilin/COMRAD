# DoomGen2 examples

Two self-contained generators covering the main geometry, placement and ViZDoom
scenario patterns. Every script accepts `--output <path.wad>` (defaulting to
`examples/output/<name>.wad`, git-ignored).

| File | Patterns demonstrated |
|---|---|
| `geometry_and_placement.py` | Exact shapes (`rect`, `circle`), damaging floor, `connect_adjacent`, `add_corridor`, `add_stairs`, `ConnectionType.DOOR`, Voronoi `scatter_obstacles`, `nav_graph`, `pick_spawn_pairs`, `get_spots`, `clearance_spots`, optional `--plot` |
| `key_maze.py` | Seedable grid maze (`random.Random`), reachability-checked key placement, locked door (`Door_LockedRaise`), compiled ACS with fixed-point `global int 0:reward` |

From the repository root:

```sh
PYTHONPATH=DoomGen2/src python DoomGen2/examples/key_maze.py --output /tmp/key_maze.wad
```
