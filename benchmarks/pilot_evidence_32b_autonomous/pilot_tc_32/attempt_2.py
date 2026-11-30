from grass.tools import Tools
tools = Tools()
slope_raster = "pilot_steep_slope"
steep_vector = "pilot_steep"
tools.r_slope_aspect(elevation="elevation", slope=slope_raster)
tools.r_mapcalc(expression=f"steep_areas = if({slope_raster} > 15, 1, null())")
tools.r_to_vect(input="steep_areas", output=steep_vector, type="area", column="value")
