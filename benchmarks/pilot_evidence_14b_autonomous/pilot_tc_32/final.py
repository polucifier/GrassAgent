from grass.tools import Tools
tools = Tools()

# Inspect the elevation raster to verify its data type and extent
elevation_info = tools.describe_raster(map_name="elevation")
print(elevation_info)

# Calculate slope from the elevation raster
tools.r_slope_aspect(map_name="elevation", slope="slope")

# Reclassify slopes greater than 15 degrees into steep areas
tools.r_recode(input="slope", output="pilot_steep_slope", rules="15:1000")

# Convert the steep areas to vector polygons
tools.r_to_vect(input="pilot_steep_slope", output="pilot_steep", type="area")
