from grass.tools import Tools
tools = Tools()

# Get manual cards for the required modules
slope_manual = tools.get_manual_card(module_name='r.slope.aspect')
reclass_manual = tools.get_manual_card(module_name='r.recode')
v_export_manual = tools.get_manual_card(module_name='v.to.ogr')

# Inspect the elevation raster
elevation_info = tools.describe_raster(map_name='elevation')
slope_output = 'pilot_steep_slope'

# Calculate slope
tools.r_slope_aspect(elevation='elevation', aspect='aspect', slope=slope_output)

# Reclassify slopes greater than 15 degrees
slope_reclassified = 'pilot_steep_slope_reclassified'
slope_threshold = 15
slope_recode_rule = f"0 thru {slope_threshold} = 0\n{slope_threshold} thru 90 = 1"
tools.r_recode(input=slope_output, output=slope_reclassified, rules=slope_recode_rule)

# Convert reclassified raster to vector
steep_polygons = 'pilot_steep'
tools.v_to_ogr(input=slope_reclassified, type='area', output=steep_polygons)
