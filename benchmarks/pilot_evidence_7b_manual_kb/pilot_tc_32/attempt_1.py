from grass.tools import Tools
tools = Tools()

# Calculate slope from the elevation raster
tools.r_slope_aspect(elevation="elevation", slope="pilot_steep_slope", format="degrees", precision="FCELL", min_slope=15)

# Reclassify slopes greater than 15 degrees into steep areas
reclass_rules = """
>15 1
* 0
"""
tools.r_reclass(input="pilot_steep_slope", output="pilot_steep", rules=reclass_rules)

# Convert the steep areas to vector polygons
tools.r_to_vect(input="pilot_steep", output="pilot_steep", type="area")
