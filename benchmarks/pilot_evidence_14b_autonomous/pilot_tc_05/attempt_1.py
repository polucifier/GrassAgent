from grass.tools import Tools
tools = Tools()

# Inspect the elevation raster to get its details
elevation_info = tools.describe_raster(map_name="elevation")
print(elevation_info)

# Compute slope from the elevation raster
tools.r_slope_aspect(input="elevation", elevation="pilot_slope", format="percent")

# Generate 10-meter contour lines from the elevation raster
tools.contour(input="elevation", output="pilot_contours", step=10)
