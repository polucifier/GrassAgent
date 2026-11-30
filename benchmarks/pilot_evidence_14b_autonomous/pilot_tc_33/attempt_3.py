from grass.tools import Tools
tools = Tools()

# Convert hospitals vector points to raster
tools.v_to_rast(input="hospitals", output="pilot_hospitals_raster", use="cat")

# Calculate the minimum Euclidean distance from each cell to the nearest hospital
tools.v_distance(**{"from": "pilot_hospitals_raster", "to": "hospitals", "upload": "dist", "output": "pilot_distance"})
