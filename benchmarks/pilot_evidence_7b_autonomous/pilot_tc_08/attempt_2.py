from grass.tools import Tools
tools = Tools()

# Use r.viewshed to calculate the viewshed
tools.r_viewshed(input="elevation", coordinates="635000,216500", output="pilot_viewshed", flags="b")
