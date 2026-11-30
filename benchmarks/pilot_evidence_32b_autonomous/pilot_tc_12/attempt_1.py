from grass.tools import Tools
tools = Tools()
tools.r_slope_aspect(elevation="elevation", aspect="aspect", slope="slope")
tools.r_relief(elevation="elevation", slope="slope", aspect="aspect", relief="pilot_relief", zscale=1, sun_elevation=45, sun_azimuth=315)
