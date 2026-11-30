from grass.tools import Tools
tools = Tools()

# Inspect the hospitals vector layer
hospitals_info = tools.describe_vector(map_name="hospitals")

# Convert hospitals vector points to raster
tools.v_to_rast(map="hospitals", output="pilot_hospitals_raster", use="cat")

# Calculate the minimum Euclidean distance from each cell to the nearest hospital
tools.r_distance(input="pilot_hospitals_raster", output="pilot_distance", method="euclidean")
