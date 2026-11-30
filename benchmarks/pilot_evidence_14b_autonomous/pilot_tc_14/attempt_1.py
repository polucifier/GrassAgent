from grass.tools import Tools
tools = Tools()

# Inspect the roadsmajor vector map to verify its structure
roads_info = tools.describe_vector(map_name="roadsmajor")

# Retrieve the authoritative ManualCard for v.clean
v_clean_card = tools.get_manual_card(module_name="v.clean")

# Clean the road network vector by removing duplicate line segments and snapping nodes
tools.v_clean(input="roadsmajor", output="pilot_roads_clean", tool="snap", threshold="1.0", rmdup="yes", flags="c")
