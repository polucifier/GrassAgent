from grass.tools import Tools
tools = Tools()
tools.r_slope_aspect(elevation="elevation", slope="slope")
tools.r_mapcalc(expression="steep = if(slope > 15, 1, null())")
tools.r_to_vect(input="steep", output="pilot_steep", type="area")
