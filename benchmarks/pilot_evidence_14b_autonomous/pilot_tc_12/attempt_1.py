from grass.tools import Tools
tools = Tools()

# Get the manual card for r.relief
manual_card = tools.get_manual_card(module_name="r.relief")

# Compute shaded relief from the elevation raster
tools.r_relief(input="elevation", output="pilot_relief", azimuth=315, altitude=45)
