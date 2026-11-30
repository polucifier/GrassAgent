from grass.tools import Tools
tools = Tools()

# Convert hospitals vector points to raster
tools.v_to_rast(map="hospitals", output="pilot_hospitals_raster", use="cat")

# Calculate the minimum Euclidean distance from each cell to the nearest hospital
tools.v_distance(**{"from": "hospitals", "to": "pilot_hospitals_raster", "upload": "dist", "output": "pilot_distance"})
