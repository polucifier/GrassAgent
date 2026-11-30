from grass.tools import Tools
tools = Tools()

# Clean the road network vector by removing duplicate line segments and snapping nodes
tools.v_clean(input="roadsmajor", output="pilot_roads_clean", tool=["snap", "rmdupl"], threshold=[1.0, 1.0], flags="c")
