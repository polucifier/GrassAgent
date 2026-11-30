from grass.tools import Tools
tools = Tools()

# Inspect the elevation raster to verify its data type
tools.describe_raster(map_name="elevation")

# Multiply the elevation raster by 2 using r.mapcalc
tools.r_mapcalc(expression="pilot_elevation_double = elevation * 2")
