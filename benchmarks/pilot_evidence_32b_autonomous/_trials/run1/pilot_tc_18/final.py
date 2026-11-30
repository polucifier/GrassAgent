from grass.tools import Tools
tools = Tools()

# Inspect the geology vector map
# tools.describe_vector(map_name="geology")

# Get the manual card for v.dissolve
# tools.get_manual_card(module_name="v_dissolve")

# Dissolve adjacent geology polygons that share the same GEO_NAME attribute
tools.v_dissolve(input="geology", output="pilot_geology_dissolved", column="GEO_NAME")
