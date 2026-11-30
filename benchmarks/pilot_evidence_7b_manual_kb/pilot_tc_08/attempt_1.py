from grass.tools import Tools
tools = Tools()

tools.r_viewshed(input="elevation", output="pilot_viewshed", coordinates="635000,216500", max_distance=-1, flags="b")
