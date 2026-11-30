from grass.tools import Tools
tools = Tools()
tools.v_to_rast(input="hospitals", output="pilot_hospitals_raster", use="cat", type="point")
tools.r_grow_distance(input="pilot_hospitals_raster", distance="pilot_distance", metric="euclidean")
