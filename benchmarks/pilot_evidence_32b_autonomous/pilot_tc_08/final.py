from grass.tools import Tools
tools = Tools()
tools.r_viewshed(input="elevation", output="viewshed", coordinates="635000,216500", flags="b")
tools.r_mapcalc(expression="pilot_viewshed = if(viewshed > 0, 1, 0)")
