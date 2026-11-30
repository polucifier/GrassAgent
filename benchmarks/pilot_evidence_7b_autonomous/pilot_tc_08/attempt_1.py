from grass.tools import Tools
tools = Tools()

# Inspect the elevation raster to ensure it's not floating-point
tools.describe_raster(map_name="elevation")

# Use r.viewshed to calculate the viewshed
tools.r_viewshed(input="elevation", coordinates="635000,216500", output="pilot_viewshed", flags="z")
