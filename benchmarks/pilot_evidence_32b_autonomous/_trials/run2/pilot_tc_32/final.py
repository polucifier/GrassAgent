from grass.tools import Tools
tools = Tools()
tools.r_slope_aspect(elevation="elevation", slope="pilot_steep_slope", format="degrees", precision="FCELL")
tools.r_mapcalc(expression="steep_areas = if(pilot_steep_slope > 15, 1, null())")
tools.r_to_vect(input="steep_areas", output="pilot_steep", type="area")
