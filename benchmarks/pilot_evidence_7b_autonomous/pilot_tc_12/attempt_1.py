from grass.tools import Tools
tools = Tools()

# Describe the elevation raster to ensure it is FCELL/DCELL
tools.describe_raster(map_name="elevation")

# Compute shaded relief using r.shaded.relief
tools.r_shaded_relief(input="elevation", azimuth=315, altitude=45, output="pilot_relief")
