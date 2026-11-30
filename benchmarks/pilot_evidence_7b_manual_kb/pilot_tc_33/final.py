from grass.tools import Tools
tools = Tools()

# Convert the hospitals vector points into a raster map
hospitals_raster = tools.v_to_rast(input="hospitals", layer="1", type="point", use="cat", output="pilot_hospitals_raster", value=1)

# Calculate the minimum Euclidean distance from each cell to the nearest hospital
tools.r_grow_distance(input="pilot_hospitals_raster", distance="pilot_distance", metric="euclidean")
