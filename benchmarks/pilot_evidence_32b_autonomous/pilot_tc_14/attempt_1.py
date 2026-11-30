from grass.tools import Tools
tools = Tools()
tools.v_clean(input="roadsmajor", output="roadsmajor_clean", tool="rm_duplicates")
tools.v_clean(input="roadsmajor_clean", output="roadsmajor_snapped", tool="snap", threshold="1")
tools.v_type(input="roadsmajor_snapped", output="pilot_roads_clean", type="line")
