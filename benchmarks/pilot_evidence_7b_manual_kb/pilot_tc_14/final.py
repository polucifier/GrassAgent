from grass.tools import Tools
tools = Tools()

# Clean the road network vector by removing duplicate line segments and snapping nodes with a 1-meter threshold
tools.v_clean(input="streets", output="pilot_roads_clean", tool=["rmdupl", "snap"], threshold=1)
