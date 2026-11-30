from grass.tools import Tools
tools = Tools()

# Inspect the geology vector map to verify attribute columns
geology_info = tools.describe_vector(map_name="geology")
print(geology_info)

# Get the ManualCard for v.dissolve
dissolve_card = tools.get_manual_card(module_name="v.dissolve")
print(dissolve_card)

# Dissolve adjacent geology polygons that share the same GEO_NAME attribute
tools.v_dissolve(input="geology", output="pilot_geology_dissolved", column="GEO_NAME")
