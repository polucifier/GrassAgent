from grass.tools import Tools
tools = Tools()
tools.v_clean(input="roadsmajor", output="roadsmajor_clean", tool="rmarea", threshold=0.0001)
tools.v_clean(input="roadsmajor_clean", output="roadsmajor_clean", tool="rmdupl")
tools.v_snap(input="roadsmajor_clean", output="pilot_roads_clean", snap="roadsmajor_clean", threshold="1")
