from grass.tools import Tools
tools = Tools()

# Multiply the elevation raster by 2 using r.mapcalc
tools.r_mapcalc(expression="pilot_elevation_double = elevation * 2")
