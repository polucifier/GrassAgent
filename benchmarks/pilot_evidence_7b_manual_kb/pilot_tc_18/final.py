from grass.tools import Tools
tools = Tools()

# Dissolve adjacent geology polygons that share the same GEO_NAME attribute
tools.v_dissolve(input="geology", output="pilot_geology_dissolved", column="GEO_NAME")
